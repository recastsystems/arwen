"""Standalone severe children choose the fastest admitted buffer class."""
from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import arwen_plus, streaming as st
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from tilestream import autoplan as ap
from test_child_workspace import DEVICE, door, mapped  # noqa: F401
from test_child_window_inventory import edge_cache, device_bank_bytes  # noqa: F401
from test_whole_nssl_pricing import measured_mode  # noqa: F401


@pytest.fixture(params=[False, True], ids=["dense", "aligned"])
def alignment(request, monkeypatch):
    if not request.param:
        monkeypatch.setattr(ap, "align_host_rows", lambda cfg, options: False)
    return request.param


def _child(mp):
    return mapped(nx=700, ny=630, dt=1.5, mp_physics=mp,
                  nssl_ccn_on=0 if mp == 18 else -1, run_seconds=900.,
                  epssm=.2, damp_opt=3, output_interval_s=60., restart_interval_s=900.,
                  spec_bdy_width=21, relax_zone=20, radt=3., ra_call_offset=-1,
                  usemonalb=True, rdlai2d=True, seaice_prognostic=False,
                  nwp_diagnostics=1, uh_layers=1, enable_severe_diagnostics=True,
                  severe_diagnostics_start_minutes=0., lbc_hydrometeor_envelope_km=0.)


def _plan(cfg, free, mode, *, host=62, **kw):
    machine = ap.Machine(int(free * ap.GIB), int(host * ap.GIB), device_profile=DEVICE)
    with arwen_plus.offline_child_scope(), mynn_pricing_memory(
            total_bytes=16611278848, free_bytes=machine.vram_bytes):
        arwen_plus.settle_child(cfg)
        p = dp.price_child(cfg, st.StreamingOptions(mode=mode, **kw),
                           machine=machine, basis=dp.MEASURED_BASIS,
                           profile=DEVICE, parent_top_pa=5000., forcing_intervals=1)
        assert not p.pricing_error
        d = p.decision
        if d.stream:
            e = st.streamed_envelope(cfg, p.options, machine=machine,
                                     decision=d, resident_estimate=p.estimate)
            assert e.peak_vram_bytes == d.resident_bytes <= d.budget_bytes
            assert st.pinned_host_claim_bytes(cfg, d) <= machine.host_budget_bytes
        return d


@pytest.mark.parametrize("mp", [8, 18])
@pytest.mark.parametrize("free", [12, 13, 14, 15.23])
@pytest.mark.parametrize("mode", ["auto", "on"])
def test_700x630_severe_store_and_buffers(door, mp, free, mode, alignment, edge_cache):
    cfg = _child(mp)
    d = _plan(cfg, free, mode)
    if mode == "auto" and (free == 15.23 or mp == 8 and free == 14):
        assert not d.stream
        return
    # 4 substeps, the limiter's cell, and the two cells the gust reads beyond it.
    assert d.stream and d.store == "host" and d.halo == 10 + 6 + 1 + 2 and d.ntiles <= 9
    assert st.host_duplex_enabled(cfg, d) == (d.nbuffers == 2)
    assert d.detail["align_writeback"] is alignment
    if d.nbuffers == 1:
        # One window at a time only where it is the faster plan: the fields that move most stay on the card.
        two = _plan(cfg, free, "on", nbuffers=2)
        assert d.detail["card_home_bytes"] > 0 and d.detail["predicted_ms"] <= two.detail["predicted_ms"]
    if d.detail["edge_data"] == "domain":
        assert d.detail["forcing_bank_bytes"] == device_bank_bytes(cfg, d)


@pytest.mark.parametrize("mode", ["auto", "on"])
def test_host_shortfall_is_printed_in_the_actual_start_line(door, mode):
    cfg = _child(18)
    d = _plan(cfg, 14, mode, host=4)
    assert d.store == "device" and d.nbuffers == 1
    assert not st.host_duplex_enabled(cfg, d)
    short = d.detail["device_terms"]["host_shortfall_bytes"]
    assert short > 0
    line = st.tiles_in_plain_words({cfg.grid_id: d})
    assert "One buffer" in line and "system memory" in line and st._gib_up(short) in line
    assert len(line.splitlines()) == 1


def test_explicit_layout_wins(door):
    d = _plan(_child(18), 15.23, "on", vram_budget_bytes=15 * ap.GIB, tile_nx=350, tile_ny=630, nbuffers=1)
    assert (d.tile_nx, d.tile_ny, d.nbuffers) == (350, 630, 1)


def test_explicit_two_buffers_without_geometry_use_the_ranked_search(door, alignment):
    d = _plan(_child(18), 15.23, "on", nbuffers=2)
    # Six windows either way.  With 19 cells of halo 234 x 315 computes fewer columns: windows of 262 x 334 against
    # 371 x 236 aligned, 259 x 334 against 369 x 236 dense.  (With 18, aligned, they tied: 260 x 333 = 370 x 234.)
    assert (d.tile_nx, d.tile_ny, d.halo, d.nbuffers) == (234, 315, 19, 2)


@pytest.mark.parametrize("mp", [8, 18])
def test_forcing_charge_is_one_copy_whatever_the_windows(door, mp, edge_cache):
    cfg = _child(mp)
    d = _plan(cfg, 14, "on")
    if d.detail["edge_data"] == "windows":      # Each window's own edges, never more than its part of the domain's.
        d = _plan(cfg, 14, "on", tile_nx=d.tile_nx, tile_ny=d.tile_ny, nbuffers=2)
    assert d.detail["forcing_bank_bytes"] == device_bank_bytes(cfg, d)


def _held_to(monkeypatch, tile):
    shapes = ap._window_shapes
    monkeypatch.setattr(ap, "_window_shapes", lambda *args: (s for s in shapes(*args) if s[:2] == tile))


def test_edge_data_are_sent_when_only_their_copy_does_not_fit(door, monkeypatch, alignment):
    cfg = _child(18)
    # Hold the windows: in an open search smaller ones that leave room for the copy win instead.
    _held_to(monkeypatch, (234, 315))
    # What a window hands the next lies on the card too: the copy fits from a little above 14 GiB.
    kept = next(plan for free in (14, 14.5, 15, 15.23) if (
        plan := _plan(cfg, free, "on", nbuffers=2)).detail["edge_data"] == "domain")
    sent = next(plan for free in (13.5, 13, 12.5, 11.5, 10.5) if (
        plan := _plan(cfg, free, "on", nbuffers=2)).detail["edge_data"] == "sent")
    assert kept.detail["edge_data"] != "sent" and kept.detail["forcing_bank_bytes"] > 0
    if kept.detail["edge_data"] == "domain":
        assert kept.detail["forcing_bank_bytes"] == device_bank_bytes(cfg, kept)
    assert (sent.nbuffers, sent.detail["edge_data"], sent.detail["forcing_bank_bytes"]) == (2, "sent", 0)
    assert sent.detail["predicted_ms"] > kept.detail["predicted_ms"]


def test_fifteen_windows_keep_the_copy(door):
    cfg = _child(18)
    d = _plan(cfg, 15, "on", vram_budget_bytes=14 * ap.GIB,
              tile_nx=140, tile_ny=210, nbuffers=2)
    assert d.ntiles == 15
    assert d.detail["forcing_bank_bytes"] == device_bank_bytes(cfg, d)


def test_one_buffer_shortfall_is_explained(door):
    cfg = replace(_child(18), nx=750, ny=660, nwp_diagnostics=0,
                  enable_severe_diagnostics=False, uh_layers=0)
    # Three windows side by side have four inner edges of 17 cells: 750 + 68 columns, 274 to a window in whole pairs,
    # 1.096 of the work.
    d = _plan(cfg, 12, "auto", max_redundancy=1.10)
    assert d.nbuffers == 1 and d.store == "host"
    line = st.tiles_in_plain_words({cfg.grid_id: d})
    assert "One buffer" in line and "more GPU memory" in line


@pytest.mark.parametrize("free,way", [(12, "domain"), (10.2, "sent")])
def test_late_pinned_admission_forwards_the_way_of_the_edge_data(door, free, way):
    cfg = _child(18)
    opts = st.StreamingOptions(mode="on", tile_nx=234, tile_ny=315, nbuffers=2)
    m = ap.Machine(int(free * ap.GIB), 62 * ap.GIB, device_profile=DEVICE)
    with arwen_plus.offline_child_scope(), mynn_pricing_memory(
            total_bytes=16611278848, free_bytes=m.vram_bytes):
        arwen_plus.settle_child(cfg)
        p = dp.price_child(cfg, opts, machine=m, basis=dp.MEASURED_BASIS,
                           profile=DEVICE, parent_top_pa=5000., forcing_intervals=1)
        accepted = st.admit_pinned_road(cfg, p.options, p.decision, machine=m,
                                        resident_estimate=p.estimate)
        assert accepted["edge_data"] == p.decision.detail["edge_data"] == way
        expected = device_bank_bytes(cfg, p.decision) if way == "domain" else 0
        assert accepted["forcing_bank_bytes"] == p.decision.detail["forcing_bank_bytes"] == expected
        envelope = st.streamed_envelope(cfg, p.options, machine=m,
                                        decision=p.decision, resident_estimate=p.estimate)
        assert envelope.peak_vram_bytes == accepted["need_bytes"] <= accepted["budget_bytes"]


def _child_under(gib, *, system=62, mp=18):
    """A 700 x 630 child's decision under the limit, its line's figures and its price's terms."""
    from gpuwm.tiles_flags import TilesUse

    cfg = _child(mp)
    card = ap.Machine(24 * ap.GIB, system * ap.GIB, device_profile=DEVICE)
    options = st.StreamingOptions(mode="on", vram_budget_bytes=gib * ap.GIB)
    with arwen_plus.offline_child_scope(), mynn_pricing_memory(total_bytes=24 * ap.GIB, free_bytes=24 * ap.GIB):
        arwen_plus.settle_child(cfg)
        priced = dp.price_child(cfg, options, machine=card, basis=dp.MEASURED_BASIS, profile=DEVICE,
                                parent_top_pa=5000., forcing_intervals=1)
        assert not priced.pricing_error
        use = TilesUse.of(cfg, priced.options, priced.decision, machine=card, estimate=priced.estimate)
        terms = dict(st.streamed_envelope(cfg, priced.options, machine=card, decision=priced.decision,
                                                 resident_estimate=priced.estimate).terms)
    return priced.decision, use, terms, st.tiles_in_plain_words({cfg.grid_id: priced.decision}, use)


@pytest.mark.parametrize("gib,mp", [(10, 18), (12, 18), (10, 8)])
def test_a_childs_boundary_cache_is_inside_the_pool_it_is_held_to(door, gib, mp):
    decision, use, terms, _ = _child_under(gib, mp=mp)
    bank = decision.detail["forcing_bank_bytes"]
    assert (bank > 0) == (decision.detail["edge_data"] != "sent")
    assert bank in (terms["fixed/forcing_bank_bytes"], terms["optional/forcing_bank_bytes"])
    held = bank + sum(terms[name] for name in ("buffers_bytes", "fixed/template_resident_bytes",
                                               "fixed/k_tables_bytes", "fixed/physics_tables_bytes"))
    assert use.card_bytes <= gib * ap.GIB and 0 < use.outside_pool_bytes
    assert held <= gib * ap.GIB - use.outside_pool_bytes


def test_one_line_has_the_limit_and_what_two_buffers_need(door):
    decision, use, terms, line = _child_under(14, system=4)
    assert decision.store == "device" and decision.nbuffers == 1 and "\n" not in line
    assert " tiles of 350 x 210 cells" in line and "(limit 14.00 GiB)" in line
    assert line.count("system memory") == 2 and "Overlapping them with two buffers needs" in line
    assert 0 < use.outside_pool_bytes <= terms["fixed_bytes"]
