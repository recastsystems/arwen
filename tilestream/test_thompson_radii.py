"""The old 3-D radii are required before RRTMGP and on publication."""
from types import SimpleNamespace

import pytest

from tilestream import physics_inventory as inv


@pytest.mark.parametrize("version", ["wrf_461", "wrf_44", "wrf_39_noaa"])
@pytest.mark.parametrize("step,publish,force,read,write", [
    (1, False, False, True, False),
    (2, False, False, False, False),
    (34, False, False, False, False),
    (35, False, False, True, True),
    (36, True, False, True, True),
    (36, False, False, True, False),
    (37, True, False, True, True),
    (37, False, True, True, True),
])
def test_radii_phase(monkeypatch, version, step, publish, force, read, write):
    from gpuwm.core import physics_inventory

    monkeypatch.setattr(inv, "_standalone_mynn", lambda cfg: True)
    monkeypatch.setattr(physics_inventory, "physics_reuses_pbl_composition", lambda cfg: False)
    cfg = SimpleNamespace(mp_physics=8, thompson_version=version, dt=15, ra_call_offset=-1, hailcast_opt=0)
    stage = SimpleNamespace(eclipse=None, radt_minutes=9., force_radiation_next_step=force)
    run = SimpleNamespace(pre_step_hook=None, store={}, tiles=[SimpleNamespace(physics=stage)])
    plan = inv.StepInventory(dict)
    clock = {"elapsed_seconds": 75 + 15*(step-1), "domain_start_offset": 75}
    with plan.sweep(run, cfg, None, clock, publish_ephemeral=publish):
        for field in ("state/effc", "state/effi", "state/effs"):
            assert (field not in plan.inputs) == (version != "wrf_461" or read)
            assert (field not in plan.outputs) == (version != "wrf_461" or write)
    assert not plan.inputs and not plan.outputs
