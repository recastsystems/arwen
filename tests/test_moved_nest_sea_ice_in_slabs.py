"""A nest in tiles that moves over sea ice has the ice model in all of its slabs, as the same nest held whole has it.

THE BREAKAGE THIS PREVENTS: the ice model goes on where a domain has ocean ice, and the slabs of a moved nest are built
one by one. With ice in some of them the move stopped the run: "reconstruction carrier manifest changed between slabs".
"""
from types import SimpleNamespace

import numpy as np
import pytest

LAKE, SEA = 21, 17


@pytest.mark.parametrize("kind, expected", [(SEA, True), (LAKE, False), (None, False)])
def test_every_slab_of_a_moved_nest_knows_the_ice_of_the_whole(monkeypatch, kind, expected):
    import gpuwm.tc.receipt
    from gpuwm.core import nest_accumulation, physics_continuation
    from gpuwm.ingest import relocation_continuation
    from gpuwm.ocean.seaice import DOMAIN_OCEAN_ICE
    from gpuwm.runtime import RealRelocationChildPreparer
    from tilestream import physics_inventory

    ny, nx = 12, 6
    use, ice = np.full((ny, nx), 5), np.zeros((ny, nx), np.float32)
    if kind is not None:
        use[9, 2], ice[9, 2] = kind, 0.7  # in the last of three slabs only
    static = {"LU_INDEX": use}
    staged = SimpleNamespace(
        land={"xice": ice}, plan=None, fill=None, ground=None, new_placement=True, statics_verdict="equal",
        parent_land_receipt={}, lake_surface={},
        columns=SimpleNamespace(values={}, new=None, install=lambda *_args: None))
    monkeypatch.setattr(relocation_continuation, "stage_relocation_continuation", lambda *_a, **_k: staged)
    monkeypatch.setattr(nest_accumulation, "relocate", lambda *_a: ({}, {}, {}))
    monkeypatch.setattr(physics_continuation, "prime_coordinate_reference", lambda *_a: None)
    monkeypatch.setattr(physics_continuation, "shift_continuation", lambda *_a, **_k: {})
    monkeypatch.setattr(physics_continuation, "new_placement_continuation", lambda values: values)
    monkeypatch.setattr(physics_continuation, "restore_continuation", lambda *_a: {})
    monkeypatch.setattr(gpuwm.tc.receipt, "restore_cost", lambda *_a: None)
    monkeypatch.setattr(physics_inventory, "set_carrier_scalars", lambda *_a: None)
    monkeypatch.setattr("gpuwm.runtime._donor_fill_counts", lambda *_a: {})
    slabs = []

    class Preparer(RealRelocationChildPreparer):
        def __init__(self):
            self._captured, self._plan_override = {"scalar_carriers": {}}, None
            self._restoring_checkpoint = False

        def _parent_ground(self, *_args):
            return None

        def _landuse_attrs(self, *_args):
            return {"ISLAKE": LAKE}

        def _rebuild_driver(self, _initialized, domain, _parent, land, *, center_lat):
            slabs.append((land["xice"].shape, DOMAIN_OCEAN_ICE.get()))
            return 0.0

    lat = np.full((ny, nx), 47.0)
    footprint = SimpleNamespace(static_fields=static, terrain=lambda: None,
                                grid=SimpleNamespace(latlon_mass=lambda: (lat, lat), cen_lat=47.0))
    domain = SimpleNamespace(grid_id=2, run=SimpleNamespace(ny=ny, nx=nx))
    prepare = Preparer().prepare_windows(domain, None, footprint)
    slab = SimpleNamespace(state=SimpleNamespace(physics=SimpleNamespace(fields={})))
    for row in range(0, ny, 4):
        prepare(slab, domain, (slice(row, row + 4), slice(0, nx)))
    assert slabs == [((4, nx), expected)] * 3
    assert DOMAIN_OCEAN_ICE.get() is False
