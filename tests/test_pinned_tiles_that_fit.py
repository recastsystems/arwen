"""``[tiles] tile_nx``/``tile_ny`` with no room for the cells a step reads past a tile's edges give way before the start.

THE BREAKAGE: the review of a nest of 210 x 210 cells with ``tile_nx = 210`` promised three tiles, and the run stopped
after its first history file with "tile+2*halo = 246 exceeds nx = 210".  A tile as wide as the domain has no neighbour
there and runs as it is.
"""
import re
from dataclasses import replace

import pytest

from gpuwm.config import RunConfig
from gpuwm.core import streaming as st
from tilestream import spec


def _domain(nx=210, ny=210, **changes):
    return replace(RunConfig(nx=nx, ny=ny, nz=49, dx=1000., dy=1000., ztop=20000., dt=5., run_seconds=60.,
                             time_step_sound=4, specified=True, spec_bdy_width=7, relax_zone=6), **changes)


def _pin(tile_nx, tile_ny, **changes):
    return st.StreamingOptions(mode="on", tile_nx=tile_nx, tile_ny=tile_ny, **changes)


@pytest.fixture(autouse=True)
def fresh_notes(monkeypatch):
    monkeypatch.setattr(st, "_PINS_SAID", set())


def _runs(cfg, options, halo):
    """The windows of pinned tiles, each held to the check the run makes at its first step."""
    from types import SimpleNamespace
    wx, wy = spec.is_periodic_x(cfg), spec.is_periodic_y(cfg)
    windows = spec.plan_tiles(cfg.nx, cfg.ny, options.tile_nx, options.tile_ny, halo, periodic_x=wx, periodic_y=wy,
                              balance_edges=bool(st._pinned_strip(cfg, options, halo)))
    spec.validate_plan(windows, cfg.ny, cfg.nx)
    for window in windows:
        assert window.cnx <= cfg.nx and window.cny <= cfg.ny
        st.tile_seam_sides(SimpleNamespace(spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone), window)
    return windows


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("pin, runs, tiles", [
    ((180, 70), (105, 70), 6), ((512, 70), (210, 70), 3), ((512, 512), (210, 210), 1), ((180, 210), (105, 210), 2)])
def test_a_pin_without_room_for_its_edges_runs_the_fewest_tiles(pin, runs, tiles, nested, capsys):
    cfg = _domain(nested=nested, grid_id=2 if nested else 1)
    decision = st.decide(cfg, _pin(*pin))
    assert (decision.tile_nx, decision.tile_ny, decision.ntiles) == (*runs, tiles)
    windows = st.tile_specs(cfg, decision)
    spec.validate_plan(windows, cfg.ny, cfg.nx)
    assert len(windows) == tiles and all(w.cnx <= cfg.nx and w.cny <= cfg.ny for w in windows)
    said = capsys.readouterr().err
    assert said.count("note: ") == 1 and "The forecast is the same" in said and f"d0{cfg.grid_id}" in said
    st.decide(cfg, _pin(*pin))
    assert not capsys.readouterr().err          # once a run


@pytest.mark.parametrize("pin, tiles", [((210, 70), 3), ((105, 210), 2), ((210, 210), 1)])
def test_a_pin_as_wide_as_the_domain_stays_as_it_is(pin, tiles, capsys):
    cfg = _domain()
    decision = st.decide(cfg, _pin(*pin))
    assert (decision.tile_nx, decision.tile_ny, decision.ntiles) == (*pin, tiles) and not capsys.readouterr().err
    windows = st.tile_specs(cfg, decision)
    spec.validate_plan(windows, cfg.ny, cfg.nx)
    wide, high = (210 if tile == 210 else tile + 2 * decision.halo for tile in pin)
    assert {(w.cnx, w.cny) for w in windows} == {(wide, high)}
    assert decision.redundancy == pytest.approx(tiles * wide * high / 210 ** 2)


def test_a_tile_of_the_full_height_in_a_small_domain_runs(capsys):
    """64 cells high with 18 past each edge: a tile of 64 became three of 22, and the run refused the seam at cell 44."""
    cfg = _domain(72, 64, mp_physics=29)
    same = st.pins_that_fit(cfg, _pin(36, 64), 18)
    assert (same.tile_nx, same.tile_ny) == (36, 64) and len(_runs(cfg, same, 18)) == 2 and not capsys.readouterr().err
    lower = st.pins_that_fit(cfg, _pin(36, 60), 18)
    assert (lower.tile_nx, lower.tile_ny) == (36, 24) and len(_runs(cfg, lower, 18)) == 6
    assert "tile_ny = 60 leaves no room in the 64 cells" in capsys.readouterr().err


@pytest.mark.parametrize("route", ["plain", "whole rows", "a child's"])
def test_every_answer_is_one_the_run_takes(route, monkeypatch, capsys):
    """Small domains, halos and pins: what the helper gives passes the run's own check, and what it names in a refusal too."""
    if route == "a child's":
        from tilestream import device_window
        monkeypatch.setattr(device_window, "eligible", lambda cfg, options: True)
    more = {"resident_snapshot_bytes": 1} if route == "a child's" else {}
    kept = changed = refused = 0
    for halo in range(14, 27):
        for n in range(60, 201, 10):
            pins = sorted({8, 22, 36, n // 3, n // 2, n // 2 + 1, n - 2 * halo, n - halo, n - 1, n, n + 40})
            for tile in pins:
                for nx, ny, tile_nx, tile_ny in ((n, 64, tile, 64), (72, n, 36, tile), (n, n, tile, pins[halo % len(pins)])):
                    cfg = _domain(nx, ny, cu_physics=6 if route == "whole rows" else 0)
                    try:
                        found = st.pins_that_fit(cfg, _pin(tile_nx, tile_ny, **more), halo)
                    except st.StreamingRefused as stop:
                        refused += 1
                        named = re.search(r"Write (tile_n[xy]) = (\d+), all its cells there", str(stop))
                        if named is None:
                            whole = "holds the whole child" if route == "a child's" and tile_nx >= nx and tile_ny >= ny else "Run d01 whole"
                            assert whole in str(stop)
                            continue
                        found = st.pins_that_fit(cfg, _pin(**{"tile_nx": tile_nx, "tile_ny": tile_ny,
                                                              named[1]: int(named[2])}, **more), halo)
                    else:
                        moved = (found.tile_nx, found.tile_ny) != (tile_nx, tile_ny)
                        kept, changed = kept + (not moved), changed + moved
                    _runs(cfg, found, halo)
    capsys.readouterr()
    assert kept > 1000 and changed > 500 and refused


def test_a_pin_that_fits_is_left_alone(capsys):
    decision = st.decide(_domain(), _pin(174, 70))
    assert (decision.tile_nx, decision.tile_ny) == (174, 70) and not capsys.readouterr().err


def test_an_axis_that_wraps_around_keeps_its_pin(capsys):
    cfg = _domain(specified=False)
    decision = st.decide(cfg, _pin(210, 70))
    assert (decision.tile_nx, decision.tile_ny) == (210, 70) and not capsys.readouterr().err
    spec.validate_plan(st.tile_specs(cfg, decision), cfg.ny, cfg.nx)


def test_a_domain_no_tile_fits_is_refused_by_name_before_the_start():
    with pytest.raises(st.StreamingRefused, match=r"tile_nx = 16 leaves no room in the 32 cells of d01.*Write tile_nx = 32, all"):
        st.decide(_domain(nx=32, ny=120), _pin(16, 60))
    assert st.decide(_domain(nx=32, ny=120), _pin(32, 60)).ntiles == 2
