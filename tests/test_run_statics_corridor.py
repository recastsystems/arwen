"""Statics corridors a run builds at its start (gpuwm.static.run_corridor).

A tree that was prepared before a nest was told to move or to start during the
run holds no corridor for it.  The run builds one, and what it builds is the
corridor the preparation would have sealed, on the ground that is in use.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

import gpuwm.static.corridor as corridor_module
from gpuwm.experiment import load_experiment
from gpuwm.static import run_corridor
from gpuwm.static.corridor import (
    CorridorDoesNotServe, CorridorRefusal, HeldGround,
    completed_corridor_selection, corridor_grid, emit_statics_corridor_set,
    geometry_window, load_child_statics_corridor, planned_corridor,
    required_corridor_ids)
from gpuwm.static.lambert import grids_from_projection_config
from test_statics_corridor import _synthetic_wps_geog

_TREE = """
[experiment]
name = "late-corridor"
start_time = 2026-07-23T00:00:00
run_seconds = {seconds}
restart_interval_s = 0.0

[projection]
map_proj = "lambert"
ref_lat = 35.0
ref_lon = -97.0
truelat1 = 30.0
truelat2 = 60.0
stand_lon = -97.0

[shared]
nz = 8
ztop = 12000.0
p_top = 10000.0
eta_levels = [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0]
hybrid_opt = 2
etac = 0.2
map_proj = 1
moist = true
mp_physics = 6
{relocation}
[[domain]]
grid_id = 1
parent_id = 0
i_parent_start = 1
j_parent_start = 1
parent_grid_ratio = 1
parent_time_step_ratio = 1
nx = 42
ny = 40
dx = 5000.0
time_step = 30
history_interval_s = 3600.0

[[domain]]
grid_id = 2
parent_id = 1
i_parent_start = 13
j_parent_start = 12
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 24
ny = 21
history_interval_s = 3600.0
{nest}"""
_SPAWN = '\n[domain.spawn]\ntrigger = "time"\nat_s = 600.0\n'


def _moves(*rows):
    return "\n[relocation]\nenabled = true\ngrid_id = 2\n" + "".join(
        f"\n[[relocation.move]]\nat_seconds = {at}\ndi_parent_cells = {di}\n"
        f"dj_parent_cells = {dj}\n" for at, di, dj in rows)


_MOVES = _moves((600.0, 2, 1), (1200.0, 2, 2))


def _experiment(tmp_path, *, relocation="", nest="", seconds=3600.0,
                name="tree"):
    path = tmp_path / f"{name}.toml"
    path.write_text(_TREE.format(relocation=relocation, nest=nest,
                                 seconds=seconds), encoding="utf-8")
    exp = load_experiment(path)
    return SimpleNamespace(path=path, exp=exp,
                           grids=grids_from_projection_config(exp))


@pytest.fixture(scope="module")
def geog(tmp_path_factory):
    return _synthetic_wps_geog(tmp_path_factory.mktemp("geography"))


@pytest.fixture
def prepared(tmp_path, geog, monkeypatch):
    """A prepared root and the geography its document names."""
    import gpuwm.geog_assets as assets
    from gpuwm.hrrr_native_static import verified_static_catalog

    monkeypatch.setattr(assets, "default_geog_root", lambda: tmp_path / "none")
    root = tmp_path / "prepared"
    root.mkdir()
    namelist = root / "namelist.wps"
    namelist.write_text("&share\n max_dom = 2,\n/\n&geogrid\n/\n",
                        encoding="utf-8")
    catalog, receipt = verified_static_catalog(namelist, geog, [1, 2])
    return SimpleNamespace(root=root, namelist=namelist, catalog=catalog,
                           document={"static_catalog": receipt})


def _find(prepared, tree):
    return run_corridor.find_geography(
        tree.exp, preparation=prepared.document, prepared_root=prepared.root,
        experiment_config=tree.path, wanted=(2,))


def _start(prepared, tree, *, held=None, said=None):
    lines = [] if said is None else said
    found = run_corridor.corridors_at_start(
        exp=tree.exp, grids=tree.grids, grid_ids=(2,),
        geography=_find(prepared, tree), prepared_root=prepared.root,
        held=held, announce=lines.append)
    return found[2][0]


def _sealed(prepared, tree, directory):
    receipt = emit_statics_corridor_set(
        exp=tree.exp, grids=tree.grids, static_catalog=prepared.catalog,
        directory=directory, statics_corridor="all")
    return _load(tree, directory, receipt), receipt


def _load(tree, directory, receipt):
    child = tree.exp.domains[1]
    plan = planned_corridor(tree.exp, child)
    return load_child_statics_corridor(
        directory, expected_set_receipt=receipt, grid_id=2, child_dc=child,
        parent_run=tree.exp.domains[0].run, reference_grid=tree.grids[1],
        frame_kwargs=plan.frame_kwargs, required_window=plan.window,
        reach=plan.reach)


def _own_ground(corridor, tree, *, raised=0.0):
    child = tree.exp.domains[1]
    fields = {name: np.array(value) for name, value in corridor.crop(
        child.i_parent_start, child.j_parent_start).items()}
    fields["HGT_M"] = fields["HGT_M"] + raised
    return HeldGround.of_child(
        fields, planned_corridor(tree.exp, child).geometry)


@pytest.mark.parametrize("nest", ["moves", "spawns"])
def test_the_run_builds_the_corridor_the_preparation_would_have_sealed(
        tmp_path, prepared, monkeypatch, nest):
    tree = _experiment(tmp_path, relocation=_MOVES if nest == "moves" else "",
                       nest=_SPAWN if nest == "spawns" else "")
    sealed, _ = _sealed(prepared, tree, tmp_path / "sealed")
    held = {2: _own_ground(sealed, tree)} if nest == "moves" else None
    said = []
    built = _start(prepared, tree, held=held, said=said)
    assert built.cache_sha256 == sealed.cache_sha256
    assert len(said) == 1 and "d02 moves or starts" in said[0]
    assert str(prepared.catalog.geog_root) in said[0]
    assert sorted(p.name for p in prepared.root.iterdir()) == ["namelist.wps"]

    # The next start, a restart among them, reads the same bytes back.
    monkeypatch.setattr(corridor_module, "build_child_statics_corridor", None)
    again = _start(prepared, tree, held=held, said=said)
    assert again.cache_sha256 == sealed.cache_sha256
    assert len(said) == 2 and "an earlier start" in said[1]


def test_a_child_keeps_the_ground_it_stands_on(tmp_path, prepared):
    """What the first move compares is equal, and there is no wall around it."""
    from gpuwm.acoustic_adaptation import steepest_slope
    from gpuwm.core.nest_relocation import Placement, plan_relocation
    from gpuwm.ingest.relocation_init import overlap_statics_mismatches

    tree = _experiment(tmp_path, relocation=_MOVES)
    sealed, _ = _sealed(prepared, tree, tmp_path / "sealed")
    held = _own_ground(sealed, tree, raised=40.0)
    built = _start(prepared, tree, held={2: held})
    child = tree.exp.domains[1]
    i0, j0 = child.i_parent_start, child.j_parent_start
    for name, value in built.crop(i0, j0).items():
        assert value.tobytes() == np.asarray(
            held.fields[name], dtype=np.float64).tobytes(), name

    def placed(i, j):
        return Placement(grid_id=2, i_parent_start=i, j_parent_start=j)

    move = plan_relocation(
        placement_from=placed(i0, j0), placement_to=placed(i0 + 2, j0 + 1),
        parent_grid_ratio=3, child_nx=24, child_ny=21)
    # The sealed corridor's ground would have failed this very comparison.
    assert overlap_statics_mismatches(
        held.fields, built.crop(i0 + 2, j0 + 1), move)["pass"]
    assert not overlap_statics_mismatches(
        held.fields, sealed.crop(i0 + 2, j0 + 1), move)["pass"]

    grid = corridor_grid(tree.grids[1], built.geometry)

    def slope(corridor):
        return steepest_slope(corridor.fields["HGT_M"], grid.dx, grid.dy,
                              msfu=grid.mapfac_u(), msfv=grid.mapfac_v()).slope

    assert slope(built) <= slope(sealed) * (1 + 1e-12)
    # One cell beside the held ground the corridor is still near it; at the
    # far end it is the source's own ground again.
    step = built.fields["HGT_M"] - sealed.fields["HGT_M"]
    assert step[0, 24] > 25.0 and abs(step[0, -1]) < 10.0


def test_the_joined_ground_is_named_in_the_receipt(tmp_path, prepared):
    tree = _experiment(tmp_path, relocation=_MOVES)
    sealed, _ = _sealed(prepared, tree, tmp_path / "sealed")
    _start(prepared, tree, held={2: _own_ground(sealed, tree, raised=40.0)})
    receipt, = (tmp_path / "prepared.statics-corridor").glob("*/receipt.json")
    entry = json.loads(receipt.read_text(encoding="utf-8"))["domains"]["d02"]
    held = entry["held_ground"]
    assert held["window_child_cells"][2:] == [24, 21]
    assert held["cells_that_differed"]["HGT_M"] == 24 * 21
    assert held["terrain"]["largest_step_m"] == pytest.approx(40.0)
    assert held["terrain"]["slope_after"] <= held["terrain"]["slope_before"]


@pytest.mark.parametrize("sealed_first", [True, False])
def test_a_longer_run_goes_on_with_the_ground_of_the_first(
        tmp_path, prepared, monkeypatch, sealed_first):
    """The terrain bound smooths over the whole corridor, so a larger one is
    other ground; a run that is carried on stands on the first."""
    import gpuwm.static.terrain_autosmooth as autosmooth

    measured = autosmooth.measured_slope_limit
    monkeypatch.setattr(autosmooth, "measured_slope_limit",
                        lambda grid, run=None: (0.2, measured(grid, run)[1]))
    short = _experiment(tmp_path, relocation=_moves((600.0, 2, 1)),
                        name="short")
    tree = _experiment(tmp_path, relocation=_moves(
        (600.0, 2, 1), (1200.0, 3, 3), (1800.0, 3, 2)), name="long")
    if sealed_first:
        first, receipt = _sealed(prepared, short, tmp_path / "sealed")
        with pytest.raises(CorridorDoesNotServe, match="can reach") as caught:
            _load(tree, tmp_path / "sealed", receipt)
        held = {2: HeldGround.of_corridor(caught.value.corridor)}
    else:
        base = _own_ground(_sealed(prepared, short, tmp_path / "s")[0], short)
        first, held = _start(prepared, short, held={2: base}), {2: base}
    alone, _ = _sealed(prepared, tree, tmp_path / "alone")
    built = _start(prepared, tree, held=held)
    x0, y0, nx, ny = geometry_window(first.geometry)
    bx, by, _, _ = geometry_window(built.geometry)
    part = np.s_[..., y0 - by:y0 - by + ny, x0 - bx:x0 - bx + nx]
    for name, value in first.fields.items():
        assert built.fields[name][part].tobytes() == value.tobytes(), name
    assert alone.fields["HGT_M"][part].tobytes() != first.fields["HGT_M"].tobytes()


def test_the_geography_is_known_by_its_datasets_not_by_its_place(
        tmp_path, prepared, geog, monkeypatch):
    import shutil

    import gpuwm.geog_assets as assets

    tree = _experiment(tmp_path, relocation=_MOVES)
    named = _find(prepared, tree)
    assert named.note is None and named.root == str(geog)
    # The tree came from another machine: its root is not here, a copy is.
    copy = tmp_path / "copy"
    shutil.copytree(geog, copy)
    monkeypatch.setattr(assets, "default_geog_root", lambda: copy)
    moved = {key: json.loads(json.dumps(value).replace(
        json.dumps(str(geog))[1:-1], json.dumps(str(tmp_path / "gone"))[1:-1]))
        for key, value in prepared.document.items()}
    elsewhere = SimpleNamespace(root=prepared.root, document=moved)
    found = _find(elsewhere, tree)
    assert found.note is None and found.root == str(copy)
    # Other datasets are used and said, not passed off as the tree's own.
    index = copy / "topo_gmted2010_30s" / "index"
    index.write_text(index.read_text(encoding="utf-8") + "\n",
                     encoding="utf-8")
    assert "other datasets" in _find(elsewhere, tree).note


def test_no_geography_at_all_names_the_ways_out(tmp_path, prepared):
    tree = _experiment(tmp_path, nest=_SPAWN)
    gone = {"static_catalog": {"geog_root": str(tmp_path / "gone")}}
    with pytest.raises(CorridorRefusal, match="fetch-geog"):
        _find(SimpleNamespace(root=prepared.root, document=gone), tree)


def test_a_corridor_on_a_parent_that_moves_now_is_built_again(
        tmp_path, prepared):
    tree = _experiment(tmp_path, relocation=_MOVES)
    _, receipt = _sealed(prepared, tree, tmp_path / "sealed")
    child = tree.exp.domains[1]
    plan = planned_corridor(tree.exp, child)
    with pytest.raises(CorridorDoesNotServe, match="addressed on d01"):
        load_child_statics_corridor(
            tmp_path / "sealed", expected_set_receipt=receipt, grid_id=2,
            child_dc=child, parent_run=tree.exp.domains[0].run,
            reference_grid=tree.grids[1], required_window=plan.window,
            frame_kwargs={"frame_run": tree.exp.domains[0].run,
                          "frame_grid_id": 7, "ratio_to_frame": 3})


def test_a_preparation_seals_what_its_nests_need(tmp_path, capsys):
    still = _experiment(tmp_path, name="still").exp
    mover = _experiment(tmp_path, relocation=_MOVES, name="mover").exp
    late = _experiment(tmp_path, nest=_SPAWN, name="late").exp
    assert [required_corridor_ids(e) for e in (still, mover, late)] == [
        (), (2,), (2,)]
    for asked in (None, "all", (2,)):
        assert completed_corridor_selection(still, asked) == asked
        assert capsys.readouterr().err == ""
    for exp in (mover, late):
        for asked in ("all", (2,)):
            assert completed_corridor_selection(exp, asked) == asked
            assert capsys.readouterr().err == ""
    assert completed_corridor_selection(mover, None) == "all"
    assert "every nest" in capsys.readouterr().err
    assert completed_corridor_selection(late, None) == (2,)
    assert "d02" in capsys.readouterr().err


def test_every_preparation_road_completes_its_selection():
    """Each road takes the option and hands it on; each one alone wrote a tree
    without the corridor in silence when it was started without it."""
    import inspect

    from gpuwm import era5_direct, gfs_direct, hrrr_hierarchy_direct
    from gpuwm import mapped_direct
    for road in (era5_direct, gfs_direct, hrrr_hierarchy_direct,
                 mapped_direct):
        assert "= completed_corridor_selection(" in inspect.getsource(road), road


def test_a_tree_serves_a_nest_that_is_asked_for_later(tmp_path):
    """Preparation makes the same bundle for a dormant nest as for a child
    there from the start; what else it prepared still has to agree."""
    from gpuwm.ingest.prepared_cache import (
        compare_prepared_domain_config, effective_prepared_domain_config,
        prepared_domain_config_identity)

    def identity(tree):
        return effective_prepared_domain_config(
            prepared_domain_config_identity(tree.exp.domains[1]))

    plain = identity(_experiment(tmp_path, name="plain"))
    late = identity(_experiment(tmp_path, nest=_SPAWN, name="late"))
    assert compare_prepared_domain_config(plain, late) == ([], [])
    assert compare_prepared_domain_config(late, plain) == ([], [])
    other = {**late, "i_parent_start": 11}
    assert compare_prepared_domain_config(plain, other)[1] == ["i_parent_start"]
