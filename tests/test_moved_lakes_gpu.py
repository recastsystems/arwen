"""The lakes of a nest that moves or is born mid-run (gpuwm.ingest.moved_lakes).

Up to 3.1.3 such a nest ran without the lake model its file asked for.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]

RATIO, PARENT, NEST = 3, (20, 24), (24, 30)
WARM = 285.0


def _driver(lakes, depth, tsk, *, on=True):
    """A driver's surface fields and its lake model over ``lakes`` (bool)."""
    import cupy as cp
    from gpuwm.core.lake import initialize_lake

    put = lambda value: cp.asarray(np.broadcast_to(value, lakes.shape), dtype=cp.float32).copy()
    fields = {"tsk": put(tsk), "snow": put(0.0), "xice": put(0.0), "isltyp": put(14.0),
              "lakemask": put(lakes.astype(np.float32)), "xland": put(np.where(lakes, 2.0, 1.0)),
              "ivgtyp": put(np.where(lakes, 21.0, 5.0))}
    lake = initialize_lake(fields, latitude=put(43.0), lake_depth=put(depth), iswater=17) if on else None
    return NS(fields=fields, lake=lake)


def _parent(on=True):
    """A lake that differs from cell to cell, with ice, as hours of a run leave it."""
    from gpuwm.core.lake import _layout_offsets
    from gpuwm.core.lake_schema import LAKE_STATE_LAYOUT
    import cupy as cp

    lakes = np.zeros(PARENT, bool)
    lakes[5:13, 6:16] = True
    j, i = np.indices(PARENT)
    driver = _driver(lakes, 20.0, WARM, on=on)
    if on:
        at = _layout_offsets(LAKE_STATE_LAYOUT)
        columns, mark = driver.fields["lake_columns"], cp.asarray((j * 0.1 + i * 0.01).astype(np.float32))
        water = cp.asarray(lakes)
        for layer in range(10):
            row = at["t_lake3d"][0] + layer
            columns[row] = cp.where(water, 276.0 + mark - 0.1 * layer, 0)
        columns[at["lake_icefrac3d"][0]] = cp.where(water, 0.5 + 0.1 * mark, 0)
        driver.fields["tsk"][...] = cp.where(water, 274.0 + mark, driver.fields["tsk"])
    return NS(state=NS(physics=driver), cfg=NS(grid_id=1)), lakes


def _domain(j_start, i_start):
    return NS(parent_grid_ratio=RATIO, j_parent_start=j_start, i_parent_start=i_start,
              run=NS(ny=NEST[0], nx=NEST[1]))


def _nest_lakes(parent_lakes, domain):
    """The parent's lakes on the nest's grid."""
    j = domain.j_parent_start - 1 + np.arange(NEST[0]) // RATIO
    i = domain.i_parent_start - 1 + np.arange(NEST[1]) // RATIO
    return parent_lakes[np.ix_(j, i)]


def _words(value):
    return value.get().view(np.uint32)


@pytest.mark.parametrize("whole", [True, False])
def test_a_move_keeps_its_own_lakes_and_takes_the_parents_on_new_ground(whole):
    import cupy as cp
    from gpuwm.core.nest_relocation import Placement, plan_relocation
    from gpuwm.ingest.moved_ground import MovedColumns, capture_columns
    from gpuwm.ingest.moved_lakes import carry_lakes

    parent, parent_lakes = _parent()
    before, after = _domain(4, 5), _domain(6, 7)
    old = _driver(_nest_lakes(parent_lakes, before), 20.0, 277.0)
    marks = cp.random.RandomState(3).uniform(275, 290, old.fields["lake_columns"].shape, dtype=cp.float32)
    old.fields["lake_columns"][...] = cp.where(old.fields["lakemask"] == 1, marks, 0)
    old.fields["tsk"][...] = cp.random.RandomState(4).uniform(275, 290, NEST, dtype=cp.float32)
    plan = plan_relocation(
        placement_from=Placement(grid_id=2, i_parent_start=5, j_parent_start=4),
        placement_to=Placement(grid_id=2, i_parent_start=7, j_parent_start=6, generation=1),
        parent_grid_ratio=RATIO, child_nx=NEST[1], child_ny=NEST[0])
    (to_j, from_j), (to_i, from_i) = plan.window(NEST)
    new = np.ones(NEST, bool)
    new[to_j, to_i] = False
    held = capture_columns(old, NEST, skip={"tsk", "xice", "snow"})
    land = {name: np.zeros(NEST, np.float32) for name in ("tsk", "xice")}
    land["tsk"][to_j, to_i] = old.fields["tsk"].get()[from_j, from_i]
    columns = MovedColumns(held, plan, None, None, new)
    lakes = _nest_lakes(parent_lakes, after)

    # The rebuild starts every lake anew, from an analysis: neither the nest's water nor the parent's.
    result = np.zeros((131, *NEST), np.float32), np.zeros(NEST, np.float32)
    rows = [slice(0, NEST[0])] if whole else [slice(0, 11), slice(11, NEST[0])]
    for part in rows:
        window = part, slice(0, NEST[1])
        driver = _driver(lakes[part], 20.0, WARM)
        columns.install(driver, window)
        counts = carry_lakes(driver, parent, after, {name: value[part] for name, value in land.items()},
                             new=columns.new, window=None if whole else window)
        assert counts["on_new_ground"] == counts["from_parent"] == int((lakes & new)[part].sum())
        driver.lake.refresh_columns(driver.fields)
        assert (_words(driver.lake.columns) == _words(
            driver.fields["lake_columns"].reshape(131, -1)[:, driver.lake.indices])).all()
        result[0][:, part], result[1][part] = driver.fields["lake_columns"].get(), driver.fields["tsk"].get()
    got, skin = result
    kept = lakes & ~new
    assert kept.any() and (lakes & new).any()
    was = np.zeros_like(got)
    was[:, to_j, to_i] = old.fields["lake_columns"].get()[:, from_j, from_i]
    assert (got[:, kept].view(np.uint32) == was[:, kept].view(np.uint32)).all()
    assert (skin[kept].view(np.uint32) == land["tsk"][kept].view(np.uint32)).all()
    # Every new lake cell has one lake column of the parent, word for word: the depths agree.
    theirs = parent.state.physics.fields["lake_columns"].get()[:, parent_lakes].T
    ours = got[:, lakes & new].T
    known = {row.tobytes() for row in theirs}
    assert all(row.tobytes() in known for row in ours)
    # The nearest one: the parent cell this cell lies in is a lake.
    j, i = (part[0] for part in np.nonzero(lakes & new))
    pj, pi = after.j_parent_start - 1 + j // RATIO, after.i_parent_start - 1 + i // RATIO
    assert (got[:, j, i] == parent.state.physics.fields["lake_columns"].get()[:, pj, pi]).all()


def test_a_newborn_takes_the_parents_lakes_and_a_parent_without_them_leaves_the_start():
    from gpuwm.ingest.moved_lakes import carry_lakes

    parent, parent_lakes = _parent()
    where = _domain(4, 5)
    lakes = _nest_lakes(parent_lakes, where)
    newborn = _driver(lakes, 20.0, WARM)
    counts = carry_lakes(newborn, parent, where, {})
    assert counts == {"lake_cells": int(lakes.sum()), "from_parent": int(lakes.sum()), "on_new_ground": int(lakes.sum())}
    assert float(newborn.fields["tsk"].get()[lakes].max()) < 277.0

    without, _ = _parent(on=False)
    cold, started = _driver(lakes, 20.0, WARM), _driver(lakes, 20.0, WARM)
    counts = carry_lakes(cold, without, where, {})
    assert counts["from_parent"] == 0 and "without the lake model" in counts["reason"]
    for name in ("lake_columns", "tsk"):
        assert (_words(cold.fields[name]) == _words(started.fields[name])).all()
    # A nest without the lake model is left alone.
    assert carry_lakes(_driver(lakes, 20.0, WARM, on=False), parent, where, {}) is None


@pytest.mark.parametrize("depth", [8.0, 20.0, 60.0])
def test_a_nests_own_depth_keeps_the_parents_heat_and_ice(depth):
    import cupy as cp
    from gpuwm.core.lake import _layout_offsets
    from gpuwm.core.lake_schema import LAKE_STATE_LAYOUT, LAKE_STATIC_LAYOUT
    from gpuwm.ingest.moved_lakes import on_own_layers

    one = np.ones((1, 4), bool)
    theirs, ours = _driver(one, 20.0, 278.0), _driver(one, depth, 278.0)
    state, (dz, layers) = _layout_offsets(LAKE_STATE_LAYOUT), _layout_offsets(LAKE_STATIC_LAYOUT)["dz_lake3d"]
    water, ice = state["t_lake3d"][0], state["lake_icefrac3d"][0]
    columns = theirs.fields["lake_columns"].reshape(131, -1)
    columns[water:water + 10] = cp.linspace(274, 284, 10, dtype=cp.float32)[:, None]
    columns[ice] = 1.0
    old, own = (part.fields["lake_static"].reshape(71, -1) for part in (theirs, ours))
    got = on_own_layers(columns, old, own, cp)
    others = [row for row in range(131) if not (water <= row < water + 10 or ice <= row < ice + 10)]
    assert (_words(got[others]) == _words(columns[others])).all()
    if depth == 20.0:
        assert (_words(got) == _words(columns)).all()
        return
    thick = lambda cells, part: (cells[ice:ice + 10].astype(cp.float64) * part[dz:dz + layers]).sum(axis=0).get()
    np.testing.assert_allclose(thick(got, own), thick(columns, old), rtol=1e-5)
    # The heat of the water both have, down to the shallower bottom.  WRF keeps the first of its ten layers of 0.1 m and
    # scales the other nine with the lake's depth, so the layers of a lake of 8 m end at 7.3 m.
    bottom = min(float(part[dz:dz + layers].astype(cp.float64).sum(axis=0)[0]) for part in (own, old))

    def heat(cells, part):
        low = np.cumsum(part[dz:dz + layers].astype(cp.float64).get()[:, 0])
        high = low - np.diff(low, prepend=0.0)
        inside = np.clip(np.minimum(low, bottom) - high, 0, None)
        return float((cells[water:water + 10].get()[:, 0].astype(np.float64) * inside).sum())
    np.testing.assert_allclose(heat(got, own), heat(columns, old), rtol=1e-6)
    if depth > 20.0:
        # Below the parent's bottom the water has the temperature of the parent's lowest layer.
        assert float(got[water + 9, 0]) == float(columns[water + 9, 0])
