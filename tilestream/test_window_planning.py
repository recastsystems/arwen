"""A clamped NSSL child's forecast, build and carrier inventory share one budget."""

from dataclasses import replace

import pytest

from tilestream import autoplan as ap, spec


@pytest.fixture
def child(monkeypatch):
    from gpuwm import downscale_pricing as dp
    from gpuwm.core import preflight as pf, regional_speed, streaming as st
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    cfg = ap._config_for_rung(
        699, 630, 49, "full+mynn+noahmp", dx=300., dy=300., dt=1.2,
        mp_physics=18, sf_surface_physics=3, num_soil_layers=9,
        periodic=False, specified=True, cu_physics=0, time_step_sound=4,
        hybrid_opt=2, terrain_opt=1, map_proj=1, use_theta_m=1, run_seconds=60.)
    profile = pf.DeviceLocalMemoryProfile(
        "NVIDIA GeForce RTX 5070 Ti", 70, 1536, compile_platform=("120", "13.4.92"))
    card = ap.Machine(16369909760, 32 * ap.GIB, device_profile=profile)
    with mynn_pricing_memory(total_bytes=16611278848, free_bytes=card.vram_bytes):
        p = dp.price_child(cfg, st.StreamingOptions(mode="auto"), machine=card,
                           basis="test", profile=profile, forcing_intervals=1)
        yield cfg, card, p


def test_balanced_windows_respect_ownership_and_footprint(child):
    from gpuwm.core import streaming as st
    from tilestream import harness

    cfg, card, p = child
    d = p.decision
    windows = st.tile_specs(cfg, d)
    assert d.store == "device" and d.nbuffers == 1
    spec.validate_plan(windows, cfg.ny, cfg.nx)
    h = harness.halo_radius(cfg)
    assert d.halo == h == 10 + 6 + 1        # 4 substeps, and the cell the limited transport reads
    assert (d.ntiles, d.tile_nx, d.tile_ny) == (6, 233, 315)
    assert (windows[0].cnx, windows[0].cny) == (256, 332)      # (699 + 4 * 17) / 3 rounded up, (630 + 2 * 17) / 2
    for w in windows:
        assert w.ci0 == 0 or w.halo_left >= h
        assert w.cj0 == 0 or w.halo_south >= h
        assert w.ci0 + w.cnx == cfg.nx or w.halo_right >= h
        assert w.cj0 + w.cny == cfg.ny or w.halo_north >= h
    assert d.redundancy == sum(w.cnx * w.cny for w in windows) / (cfg.nx * cfg.ny)
    env = st.streamed_envelope(cfg, p.options, machine=card, decision=d,
                               resident_estimate=p.estimate)
    assert d.resident_bytes == env.peak_vram_bytes <= d.budget_bytes
    terms = d.detail["device_terms"]
    assert terms["sweep_bytes"] == sum(terms[k + "_bytes"] for k in (
        "store", "ring", "fixed", "window", "retained_margin"))
    assert terms["vram_bytes"] == max(terms["sweep_bytes"], terms["build_bytes"])


def test_device_search_enforces_exact_limit_and_budget(child):
    from gpuwm.core import streaming as st

    cfg, card, p = child
    fp = st.radiation_footprint(cfg, p.options, resident_estimate=p.estimate, machine=card)
    opts = replace(p.options, max_redundancy=1.0)
    assert ap.balanced_device_plan(cfg, opts, card, fp, 16) is None
    price = p.decision.resident_bytes
    m = replace(card, vram_bytes=price, vram_headroom=0.)
    plan = ap.balanced_device_plan(cfg, p.options, m, fp, 16)
    assert plan[5]["vram_bytes"] <= price
    smaller = replace(m, vram_bytes=price - 1)
    next_plan = ap.balanced_device_plan(cfg, p.options, smaller, fp, 16)
    assert next_plan is None or next_plan[5]["vram_bytes"] < price


def test_balanced_search_rejects_unowned_relaxation_band():
    from types import SimpleNamespace

    cfg = SimpleNamespace(nx=181, ny=133, specified=True, relax_zone=27)
    seen = 0
    for tx, ty, ax, ay, wx, wy, h, red in ap._window_shapes(cfg, 16, False):
        windows = spec.plan_tiles(cfg.nx, cfg.ny, tx, ty, h, False, balance_edges=True)
        assert len(windows) == ax * ay
        assert all((w.cnx, w.cny) == (wx, wy) for w in windows)
        for w in windows:
            assert w.ci0 == 0 or w.i0 - h >= cfg.relax_zone
            assert w.cj0 == 0 or w.j0 - h >= cfg.relax_zone
            assert w.ci0 + wx == cfg.nx or w.i1 + h <= cfg.nx - cfg.relax_zone
            assert w.cj0 + wy == cfg.ny or w.j1 + h <= cfg.ny - cfg.relax_zone
        seen += 1
    assert seen


@pytest.mark.parametrize("halo", (9, 15, 18, 24))
@pytest.mark.parametrize("zone", (4, 10, 20))
@pytest.mark.parametrize("aligned", (False, True))
def test_the_sentence_names_the_smallest_window_the_searches_offer(halo, zone, aligned):
    """A refusal named 76 x 76 where windows of 57 are offered, cut and run. The run's own guard is the judge."""
    from types import SimpleNamespace
    from gpuwm.core.streaming import tile_seam_sides

    edges, offered = SimpleNamespace(spec_zone=1, relax_zone=zone), 0
    for nx, ny in ((200, 200), (118, 118), (119, 160), (136, 136), (181, 133), (260, 97), (75, 420)):
        cfg = SimpleNamespace(nx=nx, ny=ny, specified=True, relax_zone=zone)
        named, counts = ap.smallest_legal_window(cfg, halo, balanced=True, aligned=aligned)
        sizes = []
        for tx, ty, ax, ay, wx, wy, h, _ in ap._window_shapes(cfg, halo, False, aligned):
            cuts = spec.plan_tiles(nx, ny, tx, ty, h, False, balance_edges=True, align_writeback=aligned)
            assert len(cuts) == ax * ay
            for w in cuts:
                tile_seam_sides(edges, w)               # refuses a window whose seam lies in reach of the zone
                assert w.cnx <= wx and w.cny <= wy
            sizes.append(wx * wy)
        equal, none = ap.smallest_legal_window(cfg, halo, balanced=False, aligned=aligned)
        assert none is None and named[0] * named[1] == min([*sizes, equal[0] * equal[1]])
        assert counts is None or named[0] * named[1] in sizes
        offered += len(sizes)
    assert offered


def test_the_refused_nest_of_the_report():
    from types import SimpleNamespace
    cfg = SimpleNamespace(nx=200, ny=200, specified=True, relax_zone=20)
    assert ap.smallest_legal_window(cfg, 18, balanced=False) == ((76, 76), None)
    assert min(w for _, _, w in ap._balanced_axes(200, 18, 20, 32)) == 57
    (x, y), (across, up) = ap.smallest_legal_window(cfg, 18, balanced=True)
    assert x * y < 76 * 76 and min(x, y) >= 57 and across * up <= 32


@pytest.mark.parametrize("flag,value", [
    ("GPUWM_FAST_DEFAULTS", "0"), ("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict"),
])
def test_strict_and_unaccelerated_runs_keep_their_plan(monkeypatch, flag, value):
    from gpuwm.core import streaming as st
    cfg = ap._config_for_rung(
        180, 148, 49, "full+mynn+noahmp", mp_physics=18, sf_surface_physics=3,
        num_soil_layers=9, periodic=False, specified=True, cu_physics=0)
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv(flag, value)

    def unexpected(*args):
        pytest.fail("balanced search reached a protected configuration")

    monkeypatch.setattr(ap, "balanced_device_plan", unexpected)
    opts = st.StreamingOptions(mode="auto", resident_snapshot_bytes=1)
    st.decide(cfg, opts, machine=ap.Machine(16 * ap.GIB, 32 * ap.GIB))


def test_measured_device_peak_is_covered():
    """Five strips needed 15,169 MiB before scratch reuse on this suite."""
    from tilestream import device_window
    from types import SimpleNamespace

    cfg = SimpleNamespace(mp_physics=18, bl_pbl_physics=5, sf_sfclay_physics=5,
                          sf_surface_physics=3, cu_physics=0, nz=49)
    fp = SimpleNamespace(prepared_memory=SimpleNamespace(cfg=cfg))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(device_window, "price", lambda *args: {
            "build_bytes": 12179065905, "window_bytes": 5429 * ap.MIB,
            "sweep_bytes": 14260403843})
        price = ap.device_window_price(fp, ())
    assert price["vram_bytes"] >= 15169 * ap.MIB


def test_transfer_rates_move_the_choice(child):
    from gpuwm.core import streaming as st
    cfg, card, p = child
    opts = replace(p.options, mode="on", store="host")

    def pick(rates):
        m = replace(card, transfer_rates=rates, vram_bytes=13800 * ap.MIB, vram_headroom=0.)
        d = st.decide(cfg, opts, machine=m, resident_estimate=p.estimate)
        env = st.streamed_envelope(cfg, opts, machine=m, decision=d, resident_estimate=p.estimate)
        assert d.resident_bytes == env.peak_vram_bytes <= d.budget_bytes
        assert env.pinned_bytes <= m.host_budget_bytes
        assert d.detail["balanced_window"] == (env.window_nx, env.window_ny)
        assert (d.ntiles, d.redundancy) == (env.ntiles, env.redundancy)
        return d

    fast = pick(ap.TransferRates(40., 35., 33., 30., 2., 6., 47.))
    slow = pick(ap.TransferRates(10., 10., 9., 8., 1., 3., 20.))
    assert fast.tile_nx == cfg.nx
    assert slow.nbuffers > fast.nbuffers
    assert fast.detail['predicted_ms'] < slow.detail['predicted_ms']


# n = 4, 5, 6 and 8 windows of (630 + 2 * (n - 1) * 17) / n rows, rounded up.
@pytest.mark.parametrize("height,nb,rows", [(158, 2, 183), (126, 2, 154),
                                            (105, 2, 134), (79, 3, 109)])
def test_full_span_pins_use_actual_windows(child, height, nb, rows):
    from gpuwm.core import streaming as st

    cfg, card, p = child
    opts = replace(p.options, mode="on", tile_nx=699, tile_ny=height, nbuffers=nb)
    d = st.decide(cfg, opts, machine=card, resident_estimate=p.estimate)
    specs = st.tile_specs(cfg, d)
    assert d.detail["balanced_window"] == (699, rows)
    assert all(w.cnx == cfg.nx and w.cny == rows and w.ci0 == 0 for w in specs)
    assert d.redundancy == len(specs) * rows / cfg.ny
    price = st.admit_pinned_road(cfg, opts, d, machine=card, resident_estimate=p.estimate)
    env = st.streamed_envelope(cfg, opts, machine=card, decision=d, resident_estimate=p.estimate)
    assert price['window'] == [699, rows]
    assert price['need_bytes'] == env.peak_vram_bytes


def test_fallback_prices_the_same_build(child, monkeypatch):
    from gpuwm.core import streaming as st

    cfg, card, p = child
    opts = replace(p.options, mode="on", store="host")
    monkeypatch.setattr(ap, "balanced_host_plan", lambda *a: None)
    d = st.decide(cfg, opts, machine=card, resident_estimate=p.estimate)
    env = st.streamed_envelope(cfg, opts, decision=d, machine=card,
                               resident_estimate=p.estimate)
    assert d.resident_bytes == env.peak_vram_bytes
    assert d.resident_bytes <= d.budget_bytes


def test_pinning_both_full_axes_is_not_a_strip(child):
    from gpuwm.core import streaming as st

    cfg, card, p = child
    opts = replace(p.options, mode="on", tile_nx=699, tile_ny=630, nbuffers=2)
    with pytest.raises(st.StreamingRefused, match="split at least one axis"):
        st.decide(cfg, opts, machine=card, resident_estimate=p.estimate)


def test_low_budget_binds_host_build_and_decision(child):
    from gpuwm.core import streaming as st

    cfg, card, p = child
    opts = replace(p.options, mode="on", store="host")
    m = replace(card, vram_bytes=10 * ap.GIB, vram_headroom=0.)
    d = st.decide(cfg, opts, machine=m, resident_estimate=p.estimate)
    env = st.streamed_envelope(cfg, opts, machine=m, decision=d,
                               resident_estimate=p.estimate)
    assert env.build_host_bytes == d.detail["child_build"]["host_bytes"] > 0
    assert abs(env.pinned_bytes - st.pinned_host_claim_bytes(cfg, d)) <= 1
    assert env.peak_vram_bytes == d.resident_bytes <= d.budget_bytes


def test_no_probe_when_rates_are_supplied_or_no_live_card(monkeypatch):
    def unexpected(*args):
        pytest.fail("review-only and explicitly calibrated plans never touch CUDA")

    m = ap.Machine(16 * ap.GIB, 32 * ap.GIB)
    monkeypatch.setattr(ap, "_probe_rates", unexpected)
    rates = ap._transfer_rates(m, 699, 16)
    assert rates.h2d < rates.h2d_pitch
    live = replace(m, transfer_rates=rates, probe_device=0)
    assert ap._transfer_rates(live, 699, 16) == rates
    with pytest.raises(ValueError):
        replace(rates, h2d=0)


# Two windows: a tile of 350 columns, or of 22 * 16 = 352 where its edge is aligned, and one halo of 17.
@pytest.mark.parametrize("alignment,width", [(False, 367), (True, 369)])
def test_pitched_rows_can_win_over_full_width_and_avoid_a_spare_buffer(
        child, monkeypatch, alignment, width):
    from gpuwm.core import streaming as st

    cfg, card, p = child
    if not alignment:
        monkeypatch.setattr(ap, "align_host_rows", lambda cfg, options: False)
    rates = ap.TransferRates(11.95, 37.23, 36.81, 32.47, 5.96, 4.93, 18.01)
    m = replace(card, transfer_rates=rates)
    opts = replace(p.options, mode="on")
    d = st.decide(cfg, opts, machine=m, resident_estimate=p.estimate)
    assert (d.tile_nx, d.tile_ny, d.nbuffers) == (350, 630, 1)
    assert d.detail["align_writeback"] is alignment
    assert d.detail["balanced_window"] == (width, 630)
    assert d.detail["host_claim_bytes"] <= m.host_budget_bytes
    assert d.resident_bytes <= d.budget_bytes
    assert st.decide(cfg, p.options, machine=m, resident_estimate=p.estimate).store == "device"


def test_host_radiation_peak_and_build_are_alternatives():
    """Actual 300m-storms host inventory at 366x331, two buffers."""
    from types import SimpleNamespace

    model = SimpleNamespace(
        process_overhead_bytes=1050 * ap.MIB,
        buffer_bytes=lambda cells, shape: 6206 * ap.MIB,
        vram_bytes=lambda cells, nb, shape: max(13269, 1050 + nb * 6206) * ap.MIB,
        terms=lambda cells, nb, shape: {"vram_bytes": max(13269, 1050 + nb * 6206) * ap.MIB})
    fp = replace(ap.FOOTPRINTS["full+mynn+noahmp"], prepared_memory=model,
                 host_window_high_water=True)
    shape = (366, 331)
    cells = 366 * 331 * 49
    assert fp.vram_bytes(cells, 1, shape) == 13269 * ap.MIB
    price = fp.vram_bytes(cells, 2, shape)
    assert price >= 14633 * ap.MIB
    terms = fp.terms(cells, 2, shape)
    assert terms["vram_bytes"] == price
    assert terms["window_margin_bytes"] == price - 13462 * ap.MIB
    card = ap.Machine(16369909760, 32 * ap.GIB)
    assert price <= ap.budget_for(card, fp) <= card.vram_bytes
    explicit = replace(card, vram_bytes=price - 1, vram_headroom=0.)
    assert ap.budget_for(explicit, fp) < price
    cautious = replace(card, vram_headroom=.20)
    assert ap.budget_for(cautious, fp) == cautious.vram_budget_bytes


def test_large_host_window_credits_shared_workspace_and_stays_monotone(monkeypatch):
    from gpuwm import downscale_pricing as dp
    from gpuwm.core import preflight as pf, regional_speed, streaming as st
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    cfg = ap._config_for_rung(
        924, 840, 49, "full+mynn+noahmp", dx=300., dy=300., dt=1.2,
        mp_physics=18, sf_surface_physics=3, num_soil_layers=9,
        ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1,
        ra_rrtmg_variant="rte-rrtmgp", bl_mynn_version="wrf_461",
        periodic=False, specified=True, cu_physics=0, time_step_sound=4,
        hybrid_opt=2, terrain_opt=1, map_proj=1, use_theta_m=1, run_seconds=60.)
    profile = pf.DeviceLocalMemoryProfile(
        "NVIDIA GeForce RTX 5070 Ti", 70, 1536, compile_platform=("120", "13.4.92"))
    card = ap.Machine(16369909760, 64 * ap.GIB, device_profile=profile)
    opts = st.StreamingOptions(mode="on", store="host", tile_nx=308, tile_ny=420, nbuffers=2)
    with mynn_pricing_memory(total_bytes=16611278848, free_bytes=card.vram_bytes):
        priced = dp.price_child(cfg, opts, machine=card, basis="measured-local",
                                profile=profile, forcing_intervals=1)
        env = st.streamed_envelope(cfg, priced.options, machine=card,
                                   decision=priced.decision,
                                   resident_estimate=priced.estimate)
        terms = dict(env.terms)
        assert terms.get("buffers/shared_saved_bytes", 0) > 2 * ap.GIB
        assert env.vram_bytes <= card.vram_bytes
        fp = st.radiation_footprint(cfg, priced.options,
                                    resident_estimate=priced.estimate, machine=card)
        prev = 0
        for cols in (50_000, 91_955, 100_000, 100_001, 120_000, 153_680, 180_000):
            val = fp.vram_bytes(cols * 49, 2)
            assert val >= prev, f"non-monotone at {cols}: {val} < {prev}"
            prev = val
        # Below the 100k threshold, shared deduction stays zero.
        assert fp.prepared_memory.shared_buffer_savings_bytes(91_955 * 49, 2, (265, 347)) == 0
