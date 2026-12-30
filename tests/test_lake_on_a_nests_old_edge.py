"""The lakes on the old outermost cells of a nest that moves keep the skin and the ice that stand over their own column.

After a move the ground there is the parent's (gpuwm.ingest.relocation_continuation), but a lake's column is the nest's
own.  The radiation call and the surface layer of the first step saw the parent's lake skin over it, and where the parent
runs without the lake model its lake ice stayed on the cell until the next move, over a column of open water.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from conftest import requires_gpu
from test_moving_nest_new_ground import ATTRS, FROM, GRASS, LAKE, NX, NY, PNX, PNY, RATIO, TO, nest, same_statics, statics  # noqa: F401

from gpuwm.ingest.relocation_continuation import stage_relocation_continuation

ICY, COLD, SURFACE = 1.0, 255.0, ("tsk", "xice")


def _maps():
    """A lake over the south and west of the ground the nest keeps and over ground it reaches; the parent has it too."""
    j, i = np.indices((PNY, PNX))
    lake = (j >= 8) & (j < 26) & (i >= 14) & (i < 38)
    theirs = np.where(lake, LAKE, GRASS)

    def ours(place):
        rows, columns = (place[1] - 1 + np.arange(NY) // RATIO, place[0] - 1 + np.arange(NX) // RATIO)
        return theirs[np.ix_(rows, columns)]
    return theirs, ours(FROM), ours(TO)


def _run(lake=1):
    return dict(nested=True, spec_zone=1, sf_lake_physics=lake, sf_surface_physics=2)


def _ground(new, parent, ours, theirs):
    from gpuwm.ingest.moved_ground import ParentGround
    return lambda cells: ParentGround(new, parent, ours, theirs, ATTRS, new=cells)


def _parent_without_the_lake_model(theirs, put):
    frozen = theirs == LAKE
    fields = {"tsk": np.where(frozen, COLD, 290.0), "xice": np.where(frozen, ICY, 0.0), "lakemask": frozen}
    return NS(cfg=NS(grid_id=1), state=NS(ht=put(np.zeros(theirs.shape, np.float32)), physics=NS(
        lake=None, fields={name: put(value.astype(np.float32)) for name, value in fields.items()})))


def _places(plan):
    """The cells the nest kept, and those of them that were its outermost."""
    (dst_j, src_j), (dst_i, src_i) = plan.window((NY, NX))
    kept, edge, ring = (np.zeros((NY, NX), bool) for _ in range(3))
    ring[[0, -1]] = ring[:, [0, -1]] = True
    kept[dst_j, dst_i] = True
    edge[dst_j, dst_i] = ring[src_j, src_i]

    def moved(value):
        out = np.zeros(value.shape, value.dtype)
        out[..., dst_j, dst_i] = value[..., src_j, src_i]
        return out
    return kept, edge, moved


@pytest.mark.parametrize("lake", [1, 0])
def test_the_move_hands_the_lakes_the_nests_own_skin_and_ice(lake):
    theirs, _before, after = _maps()
    rng, new = np.random.default_rng(5), nest(TO, **_run(lake))
    own = {"tsk": rng.uniform(275, 285, (NY, NX)).astype(np.float32), "xice": np.zeros((NY, NX), np.float32)}
    parent, ours, ground = _parent_without_the_lake_model(theirs, np.asarray), statics((NY, NX), after), statics((PNY, PNX), theirs)
    out = stage_relocation_continuation(
        {"grid_id": 2, "i_parent_start": FROM[0], "j_parent_start": FROM[1], "columns": {}, "static_fields": {},
         "fields": own}, new, ours, parent_node=parent, parent_ground=_ground(new, parent, ours, ground))
    kept, edge, moved = _places(out.plan)
    lakes = after == LAKE
    assert (edge & lakes).sum() > 20
    # The ground the driver is rebuilt over is the parent's on the edge, as before.
    assert (out.land["xice"][edge & lakes] == ICY).all() and (out.land["tsk"][edge & lakes] == COLD).all()
    if not lake:
        assert out.lake_surface == {}
        return
    assert set(out.lake_surface) == set(SURFACE)
    for name in SURFACE:
        assert np.array_equal(out.lake_surface[name][kept], moved(own[name])[kept]), name
        assert np.array_equal(out.lake_surface[name][kept & ~edge], out.land[name][kept & ~edge]), name


class _Lakes:
    """A rebuilt nest whose lake model starts anew over the ground it is given, as the engine's does."""

    def __init__(self, use):
        self.lakes = use == LAKE

    def driver(self, land, window=(slice(None), slice(None)), *, depth=20.0):
        import cupy as cp
        from gpuwm.core.lake import initialize_lake
        lakes = self.lakes[window]
        put = lambda value: cp.asarray(np.broadcast_to(value, lakes.shape), dtype=cp.float32).copy()     # noqa: E731
        fields = {**{name: cp.asarray(land[name], cp.float32).copy() for name in SURFACE}, "snow": put(0.0),
                  "isltyp": put(14.0), "lakemask": put(lakes), "xland": put(np.where(lakes, 2.0, 1.0)),
                  "ivgtyp": put(np.where(lakes, LAKE, GRASS))}
        lake = initialize_lake(fields, latitude=put(43.0), lake_depth=put(depth), iswater=17)
        return NS(fields=fields, lake=lake, radiation_callable=None)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("slabs", [False, True])
def test_the_rebuilt_nest_has_its_own_skin_and_ice_over_its_own_lake_column(monkeypatch, slabs):
    import cupy as cp

    import gpuwm.ingest.relocation_init as init
    import gpuwm.tc.receipt
    from gpuwm.core import nest_accumulation, physics_continuation
    from gpuwm.core.lake import _layout_offsets
    from gpuwm.core.lake_schema import LAKE_STATE_LAYOUT
    from gpuwm.ingest.moved_ground import capture_columns
    from gpuwm.runtime import RealRelocationChildPreparer
    from tilestream import physics_inventory

    theirs, before, after = _maps()
    top = _layout_offsets(LAKE_STATE_LAYOUT)["t_grnd2d"][0]
    rng = np.random.default_rng(7)
    skin = rng.uniform(275, 285, (NY, NX)).astype(np.float32)
    old = _Lakes(before).driver({"tsk": skin, "xice": np.zeros((NY, NX), np.float32)})
    columns = old.fields["lake_columns"]
    columns[...] = cp.where(cp.asarray(before == LAKE), cp.asarray(rng.uniform(275, 285, columns.shape), cp.float32), 0)
    columns[top] = cp.where(cp.asarray(before == LAKE), cp.asarray(skin), columns[top])     # as each lake step leaves them
    # What a nest inside it fed back: a skin that is not its own column's, away from its edge.
    inner = np.zeros((NY, NX), bool)
    inner[30:45, 20:40] = True
    assert (inner & (before == LAKE)).sum() > 100
    skin = np.where(inner, 299.0, skin).astype(np.float32)
    old.fields["tsk"][...] = cp.asarray(skin)
    held = {name: old.fields[name].copy() for name in SURFACE}
    ours, ground = statics((NY, NX), after), statics((PNY, PNX), theirs)
    parent = _parent_without_the_lake_model(theirs, cp.asarray)

    verdict = {"pass": True, "mismatched_fields": {}, "compared_cells": 0}
    monkeypatch.setattr(init, "overlap_statics_mismatches", lambda *_: verdict)
    monkeypatch.setattr(nest_accumulation, "relocate", lambda *_a: ({}, {}, {}))
    monkeypatch.setattr(nest_accumulation, "install", lambda *_a: None)
    for name in ("shift_continuation", "restore_continuation", "shift_carriers", "restore_carriers"):
        monkeypatch.setattr(physics_continuation, name, lambda *_a, **_k: {})
    monkeypatch.setattr(physics_continuation, "prime_coordinate_reference", lambda *_a: None)
    monkeypatch.setattr(gpuwm.tc.receipt, "restore_cost", lambda *_a: None)
    monkeypatch.setattr(physics_inventory, "set_carrier_scalars", lambda *_a: None)
    given = []

    class Preparer(RealRelocationChildPreparer):
        def __init__(self):
            self._captured = {
                "grid_id": 2, "i_parent_start": FROM[0], "j_parent_start": FROM[1], "static_fields": {}, "fields": held,
                "columns": capture_columns(old, (NY, NX), skip={*SURFACE, "snow"}), "scalar_carriers": {}}
            self._plan_override, self._restoring_checkpoint = None, False

        def _parent_ground(self, new_dc, parent_node, static, _terrain=None):
            return _ground(new_dc, parent_node, static, ground)

        def _landuse_attrs(self, *_args):
            return ATTRS

        def _rebuild_driver(self, initialized, _domain, _parent, land, *, center_lat=None):
            window = given[-1] if given else (slice(None), slice(None))
            initialized.state.physics = _Lakes(after).driver(land, window)
            return 0.0

    lat = np.full((NY, NX), 43.0)
    grid = NS(latlon_mass=lambda: (lat, lat), cen_lat=43.0)
    domain = nest(TO, **_run())
    got = {name: np.zeros((NY, NX), np.float32) for name in SURFACE}
    under = np.zeros((NY, NX), np.float32)
    if slabs:
        prepare = Preparer().prepare_windows(domain, parent, NS(static_fields=ours, terrain=lambda: None, grid=grid))
        for row in range(0, NY, 20):
            given.append((slice(row, row + 20), slice(0, NX)))
            slab = NS(state=NS(physics=None))
            prepare(slab, domain, given[-1])
            for name in SURFACE:
                got[name][given[-1]] = slab.state.physics.fields[name].get()
            under[given[-1]] = slab.state.physics.fields["lake_columns"][top].get()
    else:
        whole = NS(state=NS(physics=None, ht=None), static_fields=ours, grid=grid)
        Preparer()(whole, domain, parent)
        got = {name: whole.state.physics.fields[name].get() for name in SURFACE}
        under = whole.state.physics.fields["lake_columns"][top].get()

    from gpuwm.core.nest_relocation import Placement, plan_relocation
    kept, edge, moved = _places(plan_relocation(
        placement_from=Placement(grid_id=2, i_parent_start=FROM[0], j_parent_start=FROM[1]),
        placement_to=Placement(grid_id=2, i_parent_start=TO[0], j_parent_start=TO[1], generation=1),
        parent_grid_ratio=RATIO, child_nx=NX, child_ny=NY))
    lakes = after == LAKE
    at = edge & lakes
    assert at.sum() > 20
    assert (got["xice"][at] == 0).all()
    assert np.array_equal(got["tsk"][at], under[at])
    # Away from the edge nothing depends on where the skin comes from, also under what an inner nest fed back.
    inside = kept & lakes & ~edge
    assert np.array_equal(got["tsk"][inside], moved(skin)[inside]) and (moved(skin)[inside] == 299.0).any()
    land = kept & ~lakes
    assert (got["tsk"][land & edge] == 290.0).all() and np.array_equal(got["tsk"][land & ~edge], moved(skin)[land & ~edge])
