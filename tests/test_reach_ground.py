"""Ground built around a nest that opens inside one placed during the run
(gpuwm.static.reach_ground): it is the whole corridor's ground, bit for bit."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import gpuwm.static.reach_ground as reach_ground
from gpuwm.experiment import load_experiment
from gpuwm.static import terrain_autosmooth
from gpuwm.static.corridor import (
    ChildStaticsCorridor, CorridorRefusal, build_child_statics_corridor,
    emit_statics_corridor_set, geometry_window, planned_corridor)
from gpuwm.static.lambert import grids_from_projection_config
from gpuwm.static.reach_ground import ReachGround, ground_by_window
from test_run_statics_corridor import _TREE, geog  # noqa: F401 (a fixture)

_PLACED = ('\n[domain.spawn]\ntrigger = "reflectivity"\nthreshold = 35.0\n'
           "earliest_s = 3600.0\nlatest_s = 7200.0\ncadence_s = 3600.0\n")
_TIMED = '\n[domain.spawn]\ntrigger = "time"\nat_s = 3600.0\n'
_INNER = """
[[domain]]
grid_id = 3
parent_id = 2
i_parent_start = 12
j_parent_start = 12
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 30
ny = 24
history_interval_s = 3600.0
"""


def _tree(tmp_path, outer):
    path = tmp_path / "tree.toml"
    text = _TREE.replace("nx = 24\nny = 21", "nx = 60\nny = 54")
    path.write_text(text.format(relocation="", nest=outer + _INNER,
                                seconds=14400.0), encoding="utf-8")
    exp = load_experiment(path)
    return SimpleNamespace(path=path, exp=exp, inner=exp.domain(3),
                           grids=grids_from_projection_config(exp))


@pytest.fixture
def geography(tmp_path, geog):  # noqa: F811
    from gpuwm.hrrr_native_static import verified_static_catalog

    namelist = tmp_path / "namelist.wps"
    namelist.write_text("&share\n max_dom = 3,\n/\n&geogrid\n/\n",
                        encoding="utf-8")
    catalog, receipt = verified_static_catalog(namelist, geog, [1, 2, 3])
    return SimpleNamespace(catalog=catalog, receipt=receipt)


@pytest.fixture
def small_limit(monkeypatch):
    monkeypatch.setattr(reach_ground, "WHOLE_REACH_CELLS", 1000)


def _whole(tree, geography):
    plan = planned_corridor(tree.exp, tree.inner)
    build = build_child_statics_corridor(
        child_dc=tree.inner, parent_run=tree.exp.domain(2).run,
        reference_grid=tree.grids[2], static_catalog=geography.catalog,
        frame_kwargs=plan.frame_kwargs, window=plan.window, reach=plan.reach)
    return ChildStaticsCorridor(geometry=build.entry, fields=build.fields,
                                cache_sha256="whole"), build.entry


def _ground(tree, geography, said=None):
    return ReachGround(exp=tree.exp, child_dc=tree.inner,
                       reference_grid=tree.grids[2], geography=geography,
                       announce=([] if said is None else said).append)


def _same(one, other):
    return one.keys() == other.keys() and all(
        one[name].dtype == other[name].dtype
        and np.array_equal(one[name], other[name]) for name in one)


def test_only_a_large_reach_inside_a_placed_nest(tmp_path, monkeypatch):
    placed = _tree(tmp_path, _PLACED).exp
    assert not ground_by_window(placed, placed.domain(3))   # small: sealed
    monkeypatch.setattr(reach_ground, "WHOLE_REACH_CELLS", 1000)
    assert ground_by_window(placed, placed.domain(3))
    assert not ground_by_window(placed, placed.domain(2))   # sealed as ever
    # The default overlay of fine grids does not reach it, a table does.
    from gpuwm.static.highres_production import default_static_highres
    default = default_static_highres([5000.0, 555.6])
    assert default.enabled and ground_by_window(
        placed, placed.domain(3), default)
    assert not ground_by_window(placed, placed.domain(3), replace(
        default, terrain_source="usgs-3dep-13as"))
    timed = _tree(tmp_path, _TIMED).exp                     # a known place
    assert not ground_by_window(timed, timed.domain(3))


@pytest.mark.parametrize("smoothed", [False, True])
def test_every_window_is_the_whole_corridors_ground(
        tmp_path, geography, monkeypatch, smoothed):
    tree = _tree(tmp_path, _PLACED)
    limit = [1.0e9]
    monkeypatch.setattr(terrain_autosmooth, "measured_slope_limit",
                        lambda grid, run=None: (limit[0], ("test",)))
    if smoothed:
        raw, _ = _whole(tree, geography)
        slope = terrain_autosmooth.steepest_slope(
            np.asarray(raw.fields["HGT_M"]), tree.inner.run.dx,
            tree.inner.run.dy, label="d03").slope
        limit[0] = 0.8 * slope
    whole, entry = _whole(tree, geography)
    assert ("terrain_autosmooth" in entry) is smoothed
    ground = _ground(tree, geography)
    assert np.array_equal(ground.fields["HGT_M"], whole.fields["HGT_M"])
    x0, y0, nx, ny = geometry_window(ground.geometry)
    last = (x0 + nx - 30, y0 + ny - 24)
    rng = np.random.default_rng(6)
    spots = [(x0, y0), last, (x0, last[1]), (last[0], y0)] + [
        tuple(int(v) for v in rng.integers((x0, y0), last)) for _ in range(6)]
    for spot in spots:
        assert _same(ground.crop_at(*spot), whole.crop_at(*spot)), spot
    # The comparison sees a last digit.
    changed = dict(ground.crop_at(*spots[-1]))
    changed["HGT_M"] = np.nextafter(changed["HGT_M"], 9.0e9)
    assert not _same(changed, whole.crop_at(*spots[-1]))


def test_a_new_window_only_when_the_nest_has_left_the_last(
        tmp_path, geography):
    said = []
    tree = _tree(tmp_path, _PLACED)
    ground = _ground(tree, geography, said)
    built = lambda: sum("built in" in line for line in said)
    assert built() == 0 and "can open anywhere" in said[0]
    ground.crop_at(100, 100)
    small = ground.host_bytes
    ground.crop_at(110, 95)                     # inside the margin
    assert built() == 1
    first = ground.crop_at(140, 100)            # outside of it
    assert built() == 2 and ground.host_bytes < 2 * small
    again = _ground(tree, geography)            # a run carried on from there
    assert _same(again.crop_at(140, 100), first)
    assert again.cache_sha256 == ground.cache_sha256


def test_a_place_outside_the_grid_is_refused(tmp_path, geography):
    ground = _ground(_tree(tmp_path, _PLACED), geography)
    with pytest.raises(CorridorRefusal, match="outside its reach"):
        ground.crop_at(-1, 0)


def test_the_preparation_seals_the_others_and_says_so(
        tmp_path, geography, small_limit, capsys):
    tree = _tree(tmp_path, _PLACED)
    receipt = emit_statics_corridor_set(
        exp=tree.exp, grids=tree.grids, static_catalog=geography.catalog,
        directory=tmp_path / "corridor", statics_corridor=(2, 3))
    assert sorted(receipt["domains"]) == ["d02"]
    assert "d03 can open anywhere" in capsys.readouterr().out
    assert emit_statics_corridor_set(
        exp=tree.exp, grids=tree.grids, static_catalog=geography.catalog,
        directory=tmp_path / "none", statics_corridor=(3,)) is None


def test_the_run_knows_which_grids_it_builds_ground_for(
        tmp_path, small_limit):
    from gpuwm.prepared_domain_tree_forecast import (
        _grids_with_ground_by_window)

    placed = _tree(tmp_path, _PLACED)
    assert _grids_with_ground_by_window(
        placed.exp, (2, 3), placed.path) == (3,)
    timed = _tree(tmp_path, _TIMED)
    assert _grids_with_ground_by_window(timed.exp, (2, 3), timed.path) == ()
