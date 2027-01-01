"""Minimum clamped child tiling on the offline workspace inventory."""
from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import arwen_plus, preflight as pf, regional_speed, streaming as st
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from gpuwm.core.child_memory import child_forcing_words
from tilestream import autoplan as ap, spec


@pytest.fixture(params=[False, True], ids=["full-forcing", "edges-only"])
def edge_cache(request, monkeypatch):
    if not request.param:
        monkeypatch.setattr(ap, "compact_forcing", lambda: False)
    return request.param


def row_sizes(cfg, d):
    """Independent per-tile byte census including staggered tangents."""
    for tile in st.tile_specs(cfg, d):
        edges = st.owned_edges(tile)
        words = 0
        for kind in pf.nest_field_kinds(cfg):
            z, y, x = pf._kind_dims(kind, cfg.nz, tile.cny, tile.cnx)
            words += 2 * cfg.spec_bdy_width * z * (
                (edges["west"] + edges["east"]) * y +
                (edges["north"] + edges["south"]) * x)
        yield 4 * words


def device_bank_bytes(cfg, d):
    """One copy of the whole domain's edge data, whatever the windows."""
    assert d.detail["edge_data"] == "domain"
    return (4 * child_forcing_words(cfg) + 511) // 512 * 512


@pytest.fixture
def window_machine(monkeypatch):
    # Exercise the tile path independently of the measured whole-grid
    # eligibility. The explicit profile and estimate keep this CPU-only.
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    profile = pf.DeviceLocalMemoryProfile(
        "RTX 5070 Ti", 70, 1536, compile_platform=("120", "13.4.92"))
    machine = ap.Machine(16369909760, 62 * ap.GIB, device_profile=profile)

    def estimate(exp, *, parent_top_pa=None, **kwargs):
        e = pf.estimate_experiment(exp, **kwargs)
        if exp.root.run.nz <= 64:
            e = replace(e, non_pool_device_bytes=576 * ap.MIB)
        object.__setattr__(e, "offline_workspace", True)
        return e

    monkeypatch.setattr(dp, "estimate_child", estimate)
    with mynn_pricing_memory(total_bytes=16611278848, free_bytes=machine.vram_bytes):
        yield machine


def child(nx, ny, nz=49, mp=18, diagnostics=0, moist_theta=1):
    return ap._config_for_rung(
        nx, ny, nz, "full+mynn+noahmp", dx=300., dy=300., dt=1.2,
        mp_physics=mp, sf_surface_physics=3, num_soil_layers=9,
        bl_mynn_version="wrf_461", periodic=False, specified=True,
        time_step_sound=4, hybrid_opt=2, terrain_opt=1, map_proj=1,
        ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1,
        ra_rrtmg_variant="rte-rrtmgp", cu_physics=0, spec_bdy_width=7,
        relax_zone=6, use_theta_m=moist_theta, run_seconds=60.,
        nwp_diagnostics=diagnostics, uh_layers=diagnostics)


def price(cfg, machine, **kw):
    options = st.StreamingOptions(**kw)
    p = dp.price_child(cfg, options, machine=machine,
                       basis=dp.MEASURED_BASIS, forcing_intervals=1)
    d = p.decision
    assert d.stream, p.pricing_error
    env = st.streamed_envelope(cfg, p.options, machine=machine,
                               decision=d, resident_estimate=p.estimate)
    assert env.peak_vram_bytes == d.resident_bytes <= d.budget_bytes
    assert env.pinned_bytes <= machine.host_budget_bytes
    assert abs(env.pinned_bytes - st.pinned_host_claim_bytes(cfg, d)) <= 1
    assert d.ntiles == env.ntiles
    windows = st.tile_specs(cfg, d)
    spec.validate_plan(windows, cfg.ny, cfg.nx)
    assert all((w.cnx, w.cny) == (env.window_nx, env.window_ny) for w in windows)
    return p, env


@pytest.mark.parametrize("args", [
    (750, 660, 49, 18, 0), (699, 630, 65, 18, 1),
    (300, 1800, 49, 8, 0), (1791, 297, 40, 18, 1),
])
@pytest.mark.parametrize("moist_theta, fast", [(1, True), (0, True), (0, False)], ids=["moist theta", "dry theta", "ordinary"])
def test_forced_host_windows_and_their_exact_cost(window_machine, args, moist_theta, fast, edge_cache, monkeypatch):
    """Tiles asked for with "on": a nest that takes the fast steps by itself runs the windows expected to be fastest, as
    under "auto", and any other nest the fewest that fit."""
    if not fast:
        monkeypatch.setattr(arwen_plus, "_automatic_child", lambda cfg: False)
    cfg = child(*args, moist_theta=moist_theta)
    p, env = price(cfg, window_machine, mode="on", store="host")
    d = p.decision
    assert d.store == "host" and "balanced_window" in d.detail
    fp = st.radiation_footprint(cfg, p.options, resident_estimate=p.estimate,
                                machine=window_machine)
    fp = ap.with_build_budget(ap.host_snapshot_reserve(fp), d.budget_bytes)
    shapes = ap._window_shapes(cfg, d.halo, 4.)
    if fast:
        # Fewer windows fit too; what the smaller ones leave free holds more fields on the card, which is faster.
        taken = d.detail["predicted_ms"]
        with monkeypatch.context() as patch:
            every = ap._window_shapes
            patch.setattr(ap, "_window_shapes", lambda *a, **k: [s for s in every(*a, **k) if s[2] * s[3] == 2])
            two, _ = price(cfg, window_machine, mode="on", store="host")
        assert two.decision.ntiles == 2 and taken <= ap.TIED * two.decision.detail["predicted_ms"]
        shapes = ()
    else:
        assert d.ntiles <= 4
    for tx, ty, ax, ay, wx, wy, _, _ in shapes:
        if ax * ay >= d.ntiles:
            continue
        # A single buffer is the least one can pay for this rectangle.
        smaller = ap.with_child_window_count(fp, ax * ay, edges=(2 * ay, 2 * ax))
        assert smaller.vram_bytes(wx * wy * cfg.nz, 1, (wx, wy)) > d.budget_bytes
    terms = dict(env.terms)
    assert (terms["fixed/local_memory_bytes"] + terms["fixed/cuda_context_bytes"]
            == p.estimate.non_pool_device_bytes)
    window_cfg = replace(cfg, nx=env.window_nx, ny=env.window_ny)
    domain = fp.prepared_memory._domain(env.window_nx, env.window_ny, tile_buffer=True)
    tables = next(i for i in domain.items if i.name == "lbc_forcing_tables")
    assert tables.nbytes == 4 * child_forcing_words(window_cfg)
    assert tables.nbytes > 4 * pf.lbc_interval_values(window_cfg)
    if cfg.nwp_diagnostics:
        assert terms["fixed/forcing_bank_bytes"] == 0
    elif cfg.mp_physics == 18 and d.ntiles > d.nbuffers:
        kept = d.detail["edge_data"] == "domain"
        assert terms["fixed/forcing_bank_bytes"] == (device_bank_bytes(cfg, d) if kept else 0)


def test_host_shortage_preserves_device_window_option(window_machine):
    cfg = child(600, 600)
    machine = replace(window_machine, host_bytes=1024**3)
    p, env = price(cfg, machine, mode="auto")
    assert p.decision.store == "device" and p.decision.detail["compact_device"]
    assert env.pinned_bytes == 0


def test_explicit_budget_and_pin_use_the_same_child_cache(window_machine, edge_cache):
    cfg = child(750, 660)
    p, env = price(cfg, window_machine, mode="on", tile_nx=250, tile_ny=660,
                   nbuffers=1, vram_budget_bytes=14 * ap.GIB)
    assert p.decision.ntiles == 3
    assert env.peak_vram_bytes <= 14 * ap.GIB
    assert dict(env.terms)["fixed/forcing_bank_bytes"] == device_bank_bytes(cfg, p.decision)


def test_initialized_nwp_storage_is_in_the_build(window_machine):
    from gpuwm.core.output_diagnostics import scratch_shapes
    from gpuwm.core.uh_diag import TRACKER_WINDOW_SLOTS

    cfg = child(699, 630, diagnostics=1)
    p, _ = price(cfg, window_machine, mode="on")
    from gpuwm.ingest.lateral_outflow import storage_shapes
    exp = p.options.resident_context.experiment
    # Snapshot sizing uses the domain inventory before forecast-window
    # exclusions (such as eclipse timing) are applied to the experiment.
    items = pf.estimate_domain(exp.root, n_lbc_intervals=1,
                               spec_bdy_width=exp.spec_bdy_width,
                               p_top=exp.vertical.p_top, column_chunk=exp.column_chunk).items
    allocated = set(scratch_shapes(cfg)) | set(TRACKER_WINDOW_SLOTS)
    baseline = sum(i.nbytes for i in items
                   if i.name not in dp.STEP_WORKSPACES and
                   (i.category in dp.SNAPSHOT_CATEGORIES or
                    (i.category == "scratch" and i.name.endswith(dp.SNAPSHOT_SCRATCH_SUFFIXES))))
    from math import prod
    words = child_forcing_words(cfg)
    tables = {"lbc_forcing_tables": (words,), **storage_shapes(cfg, words)}
    added = sum(4 * prod(tables[i.name]) - i.nbytes for i in items if i.name in tables)
    added += sum(i.nbytes for i in items if i.category == "scratch" and i.name in allocated)
    assert added > 4 * cfg.nx * cfg.ny * cfg.nz
    assert p.options.resident_snapshot_bytes == int((baseline + added) * dp.SNAPSHOT_RESIDUAL)
