"""The history rows a run in tiles writes as zeros, because no scheme of the run makes them.

THE BREAKAGE: mp_physics = 96 has no rain at the ground.  The run held whole wrote SR as zeros; the run in tiles did not
know the row and refused its first frame."""
import numpy as np
import pytest


def _plan(monkeypatch, fields):
    from types import SimpleNamespace

    from gpuwm.io import wrfout
    from tilestream import output
    monkeypatch.setattr(wrfout, "_device_state_frame", lambda state, **_: fields)
    monkeypatch.setattr(output.physinv, "carrier_manifest", lambda state: {})
    return output, output._frame_plan_on_device(SimpleNamespace(physics=None), include_diagnostic_pressure=True, extra_available=())


def test_a_frozen_part_no_scheme_makes_is_a_row_of_zeros(monkeypatch):
    output, plan = _plan(monkeypatch, {name: np.zeros((4, 6), np.float32) for name in ("SR", "RAINNC")})
    assert plan.source == {"SR": output.SOURCE_ZERO, "RAINNC": output.SOURCE_ZERO} and not plan.unavailable


def test_a_frozen_part_that_somebody_makes_is_never_written_as_zeros(monkeypatch):
    with pytest.raises(ValueError, match="SR is nonzero"):
        _plan(monkeypatch, {"SR": np.full((4, 6), 0.5, np.float32)})


def test_every_scheme_with_rain_at_the_ground_carries_its_frozen_part():
    """So the row of zeros is left to the schemes that have none."""
    from gpuwm.core.physics_inventory import microphysics_scratch_slots
    from gpuwm.io.restart import SERIALIZED_SCRATCH_SLOTS
    from gpuwm.physics_registry import physics_registry
    options = physics_registry()["components"]["microphysics"]["options"]
    without = []
    for scheme in sorted({int(row["selectors"]["mp_physics"]) for row in options.values()
                          if "mp_physics" in row.get("selectors", {})}):
        slots = dict(microphysics_scratch_slots(scheme))
        if slots:
            assert slots["sr"] in SERIALIZED_SCRATCH_SLOTS, scheme
        else:
            without.append(scheme)
    assert 96 in without and set(without) <= {0, 96}, without
