"""A nest born during the run inside a nest that moves: it stands on the ground under it, and both can move on.

It read its ground as if its parent began at the outermost grid's first cell, and in a parent that had already moved the next
move of either of them stopped the forecast with a TypeError.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from gpuwm.experiment import load_experiment
from gpuwm.static.corridor import (ChildStaticsCorridor, corridor_frame_kwargs, crop_where_the_parent_stands,
                                   planned_corridor)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "moving_nest_20110427_static_2km.toml"
MOVES = "moves = [ { at_seconds = 1800.0, di_parent_cells = 2, dj_parent_cells = 1 } ]"
BORN = 'spawn = { trigger = "time", at_s = 3600.0 }'
INNER = """
[[domain]]
grid_id = 3
parent_id = 2
i_parent_start = 20
j_parent_start = 20
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 60
ny = 60
specified = false
nested = true
history_interval_s = 3600.0
cu_physics = 0
"""


def _tree(tmp_path, spawn=BORN):
    text = CONFIG.read_text(encoding="utf-8")
    text = text[:text.index("[case_data]")].replace("grid_id = 2\n", f"grid_id = 2\n{MOVES}\n")
    path = tmp_path / "born.toml"
    path.write_text(text + INNER + spawn + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("spawn", ['{ trigger = "time", at_s = 3600.0 }',
                                   '{ trigger = "uh", threshold = 50.0, earliest_s = 0.0, latest_s = 7200.0 }'])
def test_the_ground_is_that_of_the_place_the_parent_has_reached(tmp_path, spawn):
    exp = load_experiment(_tree(tmp_path, f"spawn = {spawn}"))
    child = exp.domains[2]
    plan = planned_corridor(exp, child)
    x0, y0, nx, ny = plan.window
    assert corridor_frame_kwargs(exp, child) and plan.geometry["frame_grid_id"] == 1
    x, y = np.meshgrid(np.arange(x0, x0 + nx), np.arange(y0, y0 + ny))
    corridor = ChildStaticsCorridor(plan.geometry, {"HGT_M": x * 10000.0 + y}, "0" * 64)
    outer = exp.domains[1]
    for step in ((0, 0), (2, 1)):                                        # before the move and after it
        import dataclasses
        moved = dataclasses.replace(outer, i_parent_start=outer.i_parent_start + step[0],
                                    j_parent_start=outer.j_parent_start + step[1])
        got = crop_where_the_parent_stands(corridor, child, {1: exp.domains[0], 2: moved})["HGT_M"]
        corner = [(placed - 1) * outer.parent_grid_ratio * child.parent_grid_ratio + 19 * child.parent_grid_ratio
                  for placed in (moved.i_parent_start, moved.j_parent_start)]
        assert got.shape == (child.run.ny, child.run.nx) and got[0, 0] == corner[0] * 10000.0 + corner[1]


def test_the_run_hands_a_newborn_that_ground(tmp_path, monkeypatch):
    """The runner's own provider: it reads where the parent stands off the tree, at the birth."""
    import dataclasses

    from gpuwm import native_wrf_contract, runtime
    exp = load_experiment(_tree(tmp_path))
    child, outer = exp.domains[2], exp.domains[1]
    plan = planned_corridor(exp, child)
    x0, y0, nx, ny = plan.window
    x, y = np.meshgrid(np.arange(x0, x0 + nx), np.arange(y0, y0 + ny))
    corridor = ChildStaticsCorridor(plan.geometry, {"HGT_M": x * 10000.0 + y}, "0" * 64)
    monkeypatch.setattr(native_wrf_contract, "native_landuse_identity", lambda _fields: {})
    moved = dataclasses.replace(outer, i_parent_start=outer.i_parent_start + 2, j_parent_start=outer.j_parent_start + 1)
    nodes = [NS(cfg=exp.domains[0]), NS(cfg=moved)]
    runner = runtime.build_prepared_tree_spawn_runner(
        exp, statics_corridor={3: corridor}, model=NS(walk_parent_first=lambda: iter(nodes)), outdir=tmp_path)
    ground = runner.statics_provider(child, nodes[1])["static_fields"]["HGT_M"]
    corner = [(place - 1) * 9 + 57 for place in (moved.i_parent_start, moved.j_parent_start)]
    assert outer.parent_grid_ratio == child.parent_grid_ratio == 3
    assert ground[0, 0] == corner[0] * 10000.0 + corner[1]


def test_a_nest_born_in_a_parent_that_had_moved_can_be_shifted_itself():
    """THE BREAKAGE: it had its parent's class of moved grids, and its own first shift stopped the forecast."""
    from gpuwm.static.lambert import LambertGrid

    parent = LambertGrid(35.0, -92.0, 38.5, 38.5, -97.5, 1000.0, 1000.0, 91, 91).translated(6, 3)
    born = parent.nest(20, 25, 3, 73, 73)
    once = born.translated(3, -6)
    x, y = np.meshgrid(np.arange(1.0, 73.0), np.arange(1.0, 73.0))
    for moved, (di, dj) in ((once, (3, -6)), (once.translated(-9, 12), (-6, 6))):
        assert isinstance(moved, LambertGrid) and moved._translation_reference is born
        for got, want in zip(moved.ij_to_latlon(x, y), born.ij_to_latlon(x + di, y + dj)):
            assert np.asarray(got).tobytes() == np.asarray(want).tobytes()
        for got, want in zip(moved.ij_to_latlon(1.0, 1.0), parent.nest(20 + di // 3, 25 + dj // 3, 3, 73, 73).ij_to_latlon(1.0, 1.0)):
            assert abs(float(got) - float(want)) < 1e-9
