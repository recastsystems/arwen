"""A moving nest's Noah-MP snow layers hold the snow its ground says it has, on kept and on new ground.

THE BREAKAGE THIS PREVENTS: on new ground SNOW came from the parent and the layers from the nest's nearest old column. A
winter nest with Noah-MP stopped at the first step after its first move: "Water budget problem in NOAHMP LSM: the model
is gaining water, ERRWAT = 0.238", the difference of the two in that cell. Less than 0.1 mm of it went on unsaid.
"""
from types import SimpleNamespace

import numpy as np

from test_deep_soil_of_nests import ground
from test_moving_nest_new_ground import ATTRS, FROM, NX, NY, PNX, PNY, TO, nest, same_statics  # noqa: F401

LAND = ("snow", "snowh", "tsk")


def column(snow):
    """The snow column NOAHMP_INIT gives ground with ``snow`` mm: two layers of ice and the last snow water."""
    ice = np.stack([np.zeros_like(snow), 0.25 * snow, 0.75 * snow]).astype(np.float32)
    return {"snicexy": ice, "snliqxy": np.zeros_like(ice), "sneqvoxy": snow.copy(), "tsnoxy": np.full_like(ice, 268.0),
            "zsnsoxy": np.stack([-snow * 0.005 * k for k in range(7)]).astype(np.float32),
            "isnowxy": np.full(snow.shape, -2, np.int32), "xsaixy": np.full_like(snow, 0.4)}


def fields(snow, tsk, canopy):
    snow = snow.astype(np.float32)
    return {"snow": snow, "snowh": snow * 0.005, "tsk": np.full_like(snow, tsk), "tvxy": np.full_like(snow, canopy),
            "canliqxy": np.full_like(snow, canopy / 1000), **column(snow)}


def test_the_layers_of_every_cell_hold_its_snow():
    from gpuwm.core.physics_continuation import capture_carriers, restore_carriers, shift_carriers
    from gpuwm.ingest.moved_ground import ParentGround, capture_columns
    from gpuwm.ingest.relocation_continuation import stage_relocation_continuation

    ours, _, _ = ground((NY, NX))
    theirs, _, _ = ground((PNY, PNX))
    rows, columns = np.mgrid[0:NY, 0:NX]
    mine = SimpleNamespace(fields=fields(20.0 + rows + 0.5 * columns, 268.0, 266.0), carriers=None)
    parent = SimpleNamespace(state=SimpleNamespace(physics=SimpleNamespace(fields=fields(
        np.full((PNY, PNX), 80.0), 264.0, 262.0)), ht=theirs["HGT_M"]))
    carriers = capture_carriers(mine)
    old = {name: value.copy() for name, value in mine.fields.items()}
    captured = {"grid_id": 2, "i_parent_start": FROM[0], "j_parent_start": FROM[1], "static_fields": {},
                "fields": {name: old[name] for name in LAND},
                "columns": capture_columns(mine, (NY, NX), skip={*LAND, *carriers["fields"]})}
    to = nest(TO, sf_surface_physics=4, nested=True, spec_zone=1)     # the old edge takes the parent's snow too
    out = stage_relocation_continuation(
        captured, to, ours, parent_node=parent,
        parent_ground=lambda cells: ParentGround(to, parent, ours, theirs, ATTRS, new=cells))
    # The rebuilt driver: NOAHMP_INIT has made its columns from the snow the move gave it.
    new = SimpleNamespace(fields=fields(np.asarray(out.land["snow"]), 270.0, 290.0), carriers=None)
    out.columns.install(new)
    restore_carriers(new, shift_carriers(carriers["fields"], out.plan, out.fill, ground=out.ground), None)

    got = new.fields
    snow = np.asarray(out.land["snow"])
    assert np.abs((got["snicexy"] + got["snliqxy"]).sum(0) - snow).max() < 1e-4
    assert np.abs(got["sneqvoxy"] - snow).max() < 1e-4 and np.abs(got["zsnsoxy"][1] + got["snowh"]).max() < 1e-4
    (dst_j, src_j), (dst_i, src_i) = out.plan.window((NY, NX))
    kept = np.zeros((NY, NX), bool)
    kept[dst_j, dst_i] = True
    overlap = kept.sum()
    kept[out.ground.new] = False
    source = np.zeros((NY, NX), int)
    source[dst_j, dst_i] = np.arange(NY * NX).reshape(NY, NX)[src_j, src_i]
    assert 0 < kept.sum() < overlap < kept.size     # some of what was the nest's is its old edge
    for name in ("snicexy", "zsnsoxy", "isnowxy", "sneqvoxy", "tsnoxy", "xsaixy", "tvxy", "canliqxy"):
        own = old[name].reshape(*old[name].shape[:-2], -1)[..., source[kept]]
        assert (got[name][..., kept] == own).all(), name
    # New land takes the canopy of its parent's land, at its own height; not the nest's old edge.
    solid = (ours["LANDMASK"] > 0.5) & ~kept
    assert np.abs(got["tvxy"][solid] - 262.0).max() < 3.0
    assert np.abs(got["canliqxy"][solid] - 0.262).max() < 1e-6
