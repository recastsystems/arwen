"""Aligned seams, padded host stores, and explicit child tile sizing."""
from dataclasses import replace

import pytest

from gpuwm.core import streaming as st, regional_speed
from tilestream import autoplan as ap, spec
from test_child_store_choice import _child, _plan, door, measured_mode  # noqa: F401


@pytest.mark.parametrize("width,count", [(233, 4), (234, 3), (350, 2), (175, 4)])
def test_hand_supplied_seams_are_unchanged(door, width, count):
    cfg = _child(18)
    opts = st.StreamingOptions(mode="on", tile_nx=width, tile_ny=315, nbuffers=2)
    d = st.decide(cfg, opts)
    assert d.ntiles == count * 2
    assert not d.detail.get("align_writeback")
    assert st.tile_specs(cfg, d) == spec.plan_tiles(
        cfg.nx, cfg.ny, width, 315, d.halo, periodic=False)
    line = st.tiles_in_plain_words({2: d})
    assert "rounded" not in line and len(line.splitlines()) == 1


@pytest.mark.parametrize("count,rows", [(4, 2), (3, 2), (2, 2), (4, 3)])
def test_planner_aligns_cuts_and_preserves_halos(door, monkeypatch, count, rows):
    cfg = _child(18)
    # Select a candidate class without pinning a public tile width.
    shapes = ap._window_shapes
    monkeypatch.setattr(ap, "_window_shapes", lambda *args: (
        s for s in shapes(*args) if s[2:4] == (count, rows)))
    d = _plan(cfg, 24, "on", nbuffers=2)
    assert d.ntiles == count * rows and d.detail["align_writeback"]
    windows = st.tile_specs(cfg, d)
    assert len(windows) == d.ntiles
    spec.validate_plan(windows, cfg.ny, cfg.nx)
    assert all(w.i0 % 16 == 0 and (w.i1 == cfg.nx or w.i1 % 16 == 0) for w in windows)
    assert all(w.ci0 == 0 or w.halo_left >= 19 for w in windows)
    assert all(w.ci0 + w.cnx == cfg.nx or w.halo_right >= 19 for w in windows)
    assert {(w.cnx, w.cny) for w in windows} == {d.detail["balanced_window"]}


@pytest.mark.parametrize("mp", [8, 18])
def test_pinned_and_planned_charges_match_envelope_and_slots(door, mp, monkeypatch):
    cfg = _child(mp)
    opts = st.StreamingOptions(mode="on", tile_nx=234, tile_ny=315, nbuffers=2)
    pin = _plan(cfg, 15, "on", tile_nx=234, tile_ny=315, nbuffers=2,
                vram_budget_bytes=14 * ap.GIB)
    assert not pin.detail.get("align_writeback")
    assert pin.detail["padded_host_store"]
    # Only MP18 qualified for balanced severe pins before aligned writes.
    # 19 cells of halo (the gust's two on top of the limiter's one): (700 + 4 * 19) / 3 by (630 + 2 * 19) / 2.
    assert pin.detail.get("balanced_window") == ((259, 334) if mp == 18 else None)
    assert st.tile_specs(cfg, pin) == spec.plan_tiles(
        700, 630, 234, 315, 19, periodic=False, balance_edges=mp == 18)
    shapes = ap._window_shapes
    monkeypatch.setattr(ap, "_window_shapes", lambda *args: (
        s for s in shapes(*args) if s[:2] == (234, 315)))
    d = _plan(cfg, 15, "on", nbuffers=2, vram_budget_bytes=14 * ap.GIB)
    assert d.detail["align_writeback"]
    # Aligned, the middle tile is 14 * 16 = 224 columns wide: 224 + 2 * 19.
    assert d.detail["balanced_window"] == (262, 334)
    fp = ap.footprint_for(cfg)
    host = st._pinned_host_rows(fp, cfg, opts)
    priced = ap.with_aligned_rows(fp, cfg, opts)
    n = cfg.nx * cfg.ny * cfg.nz
    assert host.buffer_bytes(n) == fp.buffer_bytes(n)
    assert host.store_bytes(n) == priced.store_bytes(n) == st._store_and_arena_bytes(cfg, pin)[0]
    assert priced.buffer_bytes(n) == fp.buffer_bytes(n) + 16 * ap.MIB
    assert priced.store_bytes(n) - fp.store_bytes(n) == pytest.approx(
        ap.host_row_padding_bytes(cfg) * ap.STORE_SAFETY)
    assert ap.with_aligned_rows(priced, cfg, opts) is priced
    if mp == 18:
        assert 33.55 * ap.MIB <= ap.host_row_padding_bytes(cfg) < 34 * ap.MIB


def test_aligned_writeback_excludes_strict_exact_adjoint_and_device(door, monkeypatch):
    from gpuwm import wrf_exact
    cfg = _child(18)
    opts = st.StreamingOptions(mode="on")
    assert ap.align_host_rows(cfg, opts)
    assert not ap.align_host_rows(cfg, replace(opts, store="device"))
    assert not ap.align_host_rows(cfg, replace(opts, write_mode="shadow"))
    with monkeypatch.context() as m:
        m.setattr(wrf_exact, "ENABLED", True)
        assert not ap.align_host_rows(cfg, opts)
    with monkeypatch.context() as m:
        m.setattr(regional_speed, "_adjoint_attached", lambda: True)
        assert not ap.align_host_rows(cfg, opts)
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: False)
    assert not ap.align_host_rows(cfg, opts)
