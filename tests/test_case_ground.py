"""The ground of moving nests in a run from forcing files, where it has to be smoothed (gpuwm.static.run_corridor.CaseGround).

Every place such a nest moves to was smoothed for itself, so two places differed on the ground they share: the run was
refused at its start or stopped at a move.  It now takes one corridor that is smoothed once.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

import gpuwm.ingest.relocation_init as relocation_init
import gpuwm.static.terrain_autosmooth as autosmooth
from gpuwm.ingest.nest_init import _child_grid_from_parent
from gpuwm.static import run_corridor
from gpuwm.static.corridor import emit_statics_corridor_set, planned_corridor
from gpuwm.static.run_corridor import CASE_GROUND_HEADER, CaseGround
from test_run_statics_corridor import _MOVES, _experiment, _moves, geog, prepared  # noqa: F401


def _placed(child, i, j):
    from dataclasses import replace
    return replace(child, i_parent_start=i, j_parent_start=j)


@pytest.fixture
def case(tmp_path, prepared, monkeypatch):  # noqa: F811
    """A run from forcing files over the synthetic ground."""
    from gpuwm import runtime

    monkeypatch.setattr(runtime, "_runtime_input_catalog", lambda _data: prepared.catalog)
    monkeypatch.setattr(run_corridor, "case_geography", lambda exp, catalog, *, geog_root: run_corridor.RunGeography(
        prepared.catalog, prepared.document["static_catalog"]))
    said = []
    build = run_corridor.corridors_at_start
    monkeypatch.setattr(run_corridor, "corridors_at_start",
                        lambda **kwargs: build(**kwargs, announce=said.append))

    def start(tree, name="run", header=None, *, limit=None, refused=False, levels=True):
        from dataclasses import replace

        if limit is not None:
            # The bound is put where a few passes reach it on this ground.
            monkeypatch.setattr(autosmooth, "measured_slope_limit", lambda grid, run=None: (limit, ("test",)))
        monkeypatch.setattr(autosmooth, "is_refused", lambda *_a, **_k: refused)
        exp = tree.exp if levels else replace(tree.exp, vertical=replace(tree.exp.vertical, eta_levels=()))
        ground = CaseGround(SimpleNamespace(geog_root=None), tmp_path / name, header)
        child, grid = exp.domains[1], tree.grids[1]
        fields = relocation_init._build_footprint_statics(grid, prepared.catalog, child)[0]
        terrain, reach = {1: None, 2: fields["HGT_M"]}, {2: fields["HGT_M"]}
        read = ground.settle(exp, tree.grids, terrain, reach, {})
        node = SimpleNamespace(cfg=child, _started=True)
        ground.model = SimpleNamespace(_input_catalog=prepared.catalog, walk_parent_first=lambda: (node,),
                                       node=lambda gid: node)

        def move(i, j):
            placed = _placed(child, i, j)
            # As the relocation shifts it: the same cells as from the parent, and the same last digits as before.
            where = grid.translated((i - child.i_parent_start) * 3, (j - child.j_parent_start) * 3)
            built = ground.footprint(placed, lambda: relocation_init._build_footprint_statics(
                where, prepared.catalog, placed))
            node.cfg = placed
            return ground.crop(placed) if built is None else built[0]

        return SimpleNamespace(ground=ground, read=read, terrain=terrain, reach=reach, move=move, child=child,
                               grid=grid, node=node, fields=fields)
    start.said = said
    return start


def _limit(tree, prepared, part=0.9):  # noqa: F811
    """A bound a little under the steepest face of the nest's own ground."""
    from gpuwm.acoustic_adaptation import steepest_slope

    grid = tree.grids[1]
    ground = relocation_init._build_footprint_statics(grid, prepared.catalog, tree.exp.domains[1])[0]["HGT_M"]
    return part * steepest_slope(np.asarray(ground), grid.dx, grid.dy, msfu=grid.mapfac_u(), msfv=grid.mapfac_v(),
                                 label="d02").slope


def _same(one, other):
    return all(np.array_equal(one[name], other[name]) for name in one)


def test_ground_that_needs_nothing_is_built_as_before(tmp_path, prepared, case):  # noqa: F811
    tree = _experiment(tmp_path, relocation=_MOVES)
    run = case(tree)
    assert run.read == () and run.ground.record == {} and not run.ground.corridors
    given = object()
    assert run.ground.footprint(_placed(run.child, 15, 13), lambda: ({"HGT_M": given}, 1, 2, False))[0]["HGT_M"] is given
    assert run.ground.catalog(prepared.catalog) is prepared.catalog
    assert not (tmp_path / "run").exists() and not case.said


def test_where_it_was_refused_the_nest_starts_on_the_corridor_a_preparation_seals(tmp_path, prepared, case):  # noqa: F811
    tree = _experiment(tmp_path, relocation=_MOVES)
    run = case(tree, limit=_limit(tree, prepared))
    assert run.read == (2,)
    receipt = emit_statics_corridor_set(exp=tree.exp, grids=tree.grids, static_catalog=prepared.catalog,
                                        directory=tmp_path / "sealed", statics_corridor="all")
    with np.load(tmp_path / "sealed" / receipt["domains"]["d02"]["cache"]["path"]) as sealed:
        corridor = run.ground.corridors[2]
        assert _same({name: sealed[name] for name in sealed.files}, corridor.fields)
    birth = run.ground.catalog(prepared.catalog).statics_corridor_births[2]
    assert np.array_equal(birth.fields["HGT_M"], run.terrain[2])
    assert birth.terrain_autosmooth["smooth_passes"] >= 1
    assert not np.array_equal(run.terrain[2], run.fields["HGT_M"])
    # Every place it moves to has the same heights on the ground both share.
    here, there = run.move(13, 12), run.move(15, 13)
    assert np.array_equal(here["HGT_M"][3:, 6:], there["HGT_M"][:-3, :-6])
    assert run.ground.record == {"d02": {"starts_on": "corridor", "run_seconds": [3600.0]}}
    assert len(case.said) == 1 and "smoothed once for all" in case.said[0]


def test_a_nest_that_started_keeps_its_ground_and_moves_on_from_it(tmp_path, prepared, case):  # noqa: F811
    """Without given levels such a run started and stopped at its first move."""
    tree = _experiment(tmp_path, relocation=_MOVES)
    limit = _limit(tree, prepared)
    run = case(tree, limit=limit, levels=False)
    assert run.read == () and not run.ground.corridors and not case.said
    own = autosmooth.prepare_fields(run.fields, run.grid, domain_id=2, run=run.child.run, announce=None)["HGT_M"]
    assert not np.array_equal(own, run.fields["HGT_M"])
    pending = json.loads(json.dumps(run.ground.record))
    assert pending["d02"]["run_seconds"] == [] and pending["d02"]["held"]["at"] == [36, 33]
    # Rebuilt where it stands (a parent that slides under it) it has the ground it started on.
    assert np.array_equal(run.move(13, 12)["HGT_M"], own) and not run.ground.corridors
    first = run.move(15, 13)["HGT_M"]
    assert np.array_equal(first[:-3, :-6], own[3:, 6:])
    second = run.move(17, 15)["HGT_M"]
    assert np.array_equal(second[:-6, :-6], first[6:, 6:])

    # Carried on from before the move and from after it, in another folder.
    for name, kept, places in (("early", pending, ((15, 13), (17, 15))),
                               ("late", json.loads(json.dumps(run.ground.record)), ((17, 15),))):
        again = case(tree, name, {CASE_GROUND_HEADER: kept, "config": {"run_seconds": 3600.0}}, limit=limit,
                     levels=False)
        assert again.read == ()
        if name == "late":
            again.node.cfg = _placed(again.child, 15, 13)
        for place in places:
            ground = again.move(*place)["HGT_M"]
        assert np.array_equal(ground, second)
        assert again.ground.record == run.ground.record


def test_a_move_onto_ground_that_needs_smoothing_begins_the_corridor(tmp_path, prepared, case, monkeypatch):  # noqa: F811
    """The high-resolution overlay smooths each place by itself: its receipt says so."""
    tree = _experiment(tmp_path, relocation=_moves((600.0, 1, 0), (1200.0, 2, 1), (1800.0, 2, 1)))
    run = case(tree)
    build = relocation_init._build_footprint_statics
    first = run.move(14, 12)["HGT_M"]
    assert run.ground.record == {}

    def smoothed(grid, catalog, child, **options):
        fields, *rest = build(grid, catalog, child, **options)
        return (autosmooth.SmoothedFields(fields, {"smooth_passes": 1}), *rest)

    monkeypatch.setattr(relocation_init, "_build_footprint_statics", smoothed)
    monkeypatch.setattr(run.ground, "_as_built", lambda gid, held, catalog=None: build(
        run.ground._grid_of(gid, held), prepared.catalog, run.child))
    second = run.move(16, 13)["HGT_M"]
    assert np.array_equal(second[:-3, :-6], first[3:, 6:])
    row = run.ground.record["d02"]
    assert row["starts_on"] == "footprint" and row["held"]["at"] == [39, 33] and row["held"]["built"] == "move"


def test_a_nest_born_on_ground_smoothed_for_its_birthplace_moves_on_from_it(tmp_path, prepared, case, monkeypatch):  # noqa: F811
    """A nest that starts where its storm forms: the overlay smoothed its first ground, and the first move stopped the run."""
    tree = _experiment(tmp_path, relocation=_MOVES)
    run = case(tree)
    build = relocation_init._build_footprint_statics
    born = _placed(run.child, 14, 12)
    where = _child_grid_from_parent(born, 1, tree.grids[0])

    def smoothed(grid, catalog, child, **options):
        fields, *rest = build(grid, catalog, child)
        return (autosmooth.SmoothedFields({**fields, "HGT_M": fields["HGT_M"] + 1.0}, {"smooth_passes": 1}), *rest)

    monkeypatch.setattr(relocation_init, "_build_footprint_statics", smoothed)
    first = smoothed(where, prepared.catalog, born)[0]
    run.ground.born(born, first, built="birth")
    run.node.cfg = born
    held = run.ground.record["d02"]["held"]
    assert held["at"] == [39, 33] and held["born"] == {"d02": [14, 12]} and held["built"] == "birth"
    second = run.move(16, 13)["HGT_M"]
    assert np.array_equal(second[:-3, :-6], first["HGT_M"][3:, 6:])
    # A checkpoint that puts it back where it was born changes nothing.
    again = case(tree, "again", {CASE_GROUND_HEADER: {"d02": {"starts_on": "footprint", "held": held, "run_seconds": []}},
                                 "config": {"run_seconds": 3600.0}})
    again.ground.born(born, first, built="birth")
    assert again.ground.record["d02"]["held"] == held


def test_a_step_that_shares_no_ground_and_a_restart_build_as_before(tmp_path, prepared, case):  # noqa: F811
    tree = _experiment(tmp_path, relocation=_MOVES)
    run = case(tree, limit=_limit(tree, prepared), levels=False)
    far = _placed(run.child, 25, 12)
    given = ({"HGT_M": np.zeros((21, 24))}, 1, 2, False)
    assert run.ground.footprint(far, lambda: given) is given
    assert run.ground.record == {} and not run.ground.corridors
    with run_corridor.put_back(SimpleNamespace(_case_ground=run.ground)):
        assert run.ground.footprint(_placed(run.child, 24, 12), lambda: given) is given
    assert not run.ground.restoring


def test_a_longer_run_onto_refused_ground_keeps_what_the_first_one_could_reach(tmp_path, prepared, case):  # noqa: F811
    from gpuwm.static.corridor import corridor_grid, geometry_window

    short = _experiment(tmp_path, relocation=_moves((600.0, 2, 1)), name="short")
    long = _experiment(tmp_path, relocation=_moves((600.0, 2, 1), (5400.0, 4, 3)), seconds=7200.0, name="long")
    limit = _limit(short, prepared, 0.6)
    before = planned_corridor(short.exp, short.exp.domains[1]).geometry
    raw = relocation_init._build_footprint_statics(
        corridor_grid(short.grids[1], before), prepared.catalog, short.exp.domains[1])[0]["HGT_M"]
    run = case(long, "long", {"config": {"run_seconds": 3600.0}}, limit=limit, refused=True)
    row = run.ground.record["d02"]
    assert row == {"starts_on": "reach", "reach_seconds": 3600.0, "run_seconds": [7200.0]}
    corridor, (x0, y0, nx, ny) = run.ground.corridors[2], geometry_window(before)
    wx, wy, _, _ = geometry_window(corridor.geometry)
    assert np.array_equal(corridor.fields["HGT_M"][y0 - wy:y0 - wy + ny, x0 - wx:x0 - wx + nx], raw)
    assert run.ground.catalog(prepared.catalog) is prepared.catalog


def test_the_receipt_of_a_checkpoint_has_the_record_only_where_there_is_one():
    from gpuwm.io.restart import _case_ground_header

    assert _case_ground_header(SimpleNamespace()) == {}
    assert _case_ground_header(SimpleNamespace(_case_ground=SimpleNamespace(record={}))) == {}
    row = {"d02": {"starts_on": "corridor", "run_seconds": [60.0]}}
    assert _case_ground_header(SimpleNamespace(_case_ground=SimpleNamespace(record=row))) == {CASE_GROUND_HEADER: row}
