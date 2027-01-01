"""Output fields that only the ordinary step makes keep an ensemble out of the packed step, by name.

THE BREAKAGE THIS PREVENTS: an ensemble of one domain with enable_severe_diagnostics took the packed step, which makes none
of the severe fields: they stayed 0 in every member, and neither the plan nor the log said so.
"""
from dataclasses import fields, replace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.ensemble.batch_state import _ORDINARY_STEP_DIAGNOSTICS, ordinary_step_diagnostics
from gpuwm.ensemble.prepared_batch import native_prepared_eligibility, prepare_native_member_batch
from test_ensemble_prepared_batch import _source


@pytest.mark.parametrize("name", _ORDINARY_STEP_DIAGNOSTICS)
def test_a_diagnostic_set_keeps_the_ordinary_step_and_is_named(name):
    inputs, node = _source()
    plain = native_prepared_eligibility(inputs, node, members=2)
    assert plain.eligible and not plain.reasons
    on = type(RunConfig.__dataclass_fields__[name].default)(1)
    node.cfg.run = replace(node.cfg.run, **{name: on})
    decision = native_prepared_eligibility(inputs, node, members=2)
    assert not decision.eligible and any(reason.startswith(name + ":") for reason in decision.reasons), decision.reasons
    assert prepare_native_member_batch(inputs, node, members=2, available_bytes=0, array_module=np) is None


@pytest.mark.parametrize("dx, option, packed", [(3000.0, -1, False), (3000.0, 1, False), (3000.0, 0, True),
                                                (5000.0, -1, True), (5000.0, 1, False)])
def test_hail_size_keeps_the_ordinary_step(dx, option, packed):
    """Hail size is on by itself at 4 km and finer, the packed step has no stone model, and it stayed 0 there."""
    inputs, node = _source()
    node.cfg.run = replace(node.cfg.run, dx=dx, dy=dx, hailcast_opt=option)
    decision = native_prepared_eligibility(inputs, node, members=2)
    assert decision.eligible is packed, decision.reasons
    assert packed or any(reason.startswith("hailcast_opt:") for reason in decision.reasons)


def test_every_option_that_owns_diagnostic_planes_is_on_the_list():
    """A new set of output planes has to say here that the packed step does not make it."""
    from gpuwm.core.output_diagnostics import scratch_shapes
    _, node = _source()
    cfg, owners = node.cfg.run, set()
    assert not scratch_shapes(cfg) and not ordinary_step_diagnostics(cfg)
    for field in fields(RunConfig):
        value = getattr(cfg, field.name)
        if type(value) not in (bool, int, float):
            continue
        try:
            changed = replace(cfg, **{field.name: type(value)(1)})
        except ValueError:
            continue
        if scratch_shapes(changed):
            owners.add(field.name)
            assert changed.nwp_diagnostics or ordinary_step_diagnostics(changed), field.name
    assert {"enable_severe_diagnostics", "nwp_diagnostics", "uh_layers", "prec_acc_dt", "mean_diag"} <= owners


def test_the_packed_executors_refuse_it_themselves():
    from types import SimpleNamespace
    from gpuwm.ensemble.batch_dycore import prepare_dry_step
    from gpuwm.ensemble.batch_moist_dycore import prepare_moist_step
    from gpuwm.ensemble.batch_state import BatchedDomainState, BatchStateUnsupported
    _, node = _source()
    moist = replace(node.cfg.run, specified=False)
    dry = replace(moist, moist=False, mp_physics=0, sf_sfclay_physics=0, sf_surface_physics=0, bl_pbl_physics=0,
                  ra_physics=0, ra_lw_physics=0, ra_sw_physics=0, w_damping=0)
    for prepare, cfg, how in ((prepare_dry_step, dry, {}), (prepare_moist_step, moist, {"physics_adapter": SimpleNamespace()})):
        state = BatchedDomainState.__new__(BatchedDomainState)
        state.members, state.lateral_boundaries, state.physics = 2, None, None
        for on in (False, True):
            state.cfg = replace(cfg, enable_severe_diagnostics=on)
            with pytest.raises(Exception) as caught:            # a state without arrays goes no further than the options
                prepare(state, **how)
            assert (caught.type is BatchStateUnsupported and "optional" in str(caught.value)) is on, caught.value


def test_strict_numerics_packs_no_nest_edge(monkeypatch):
    """THE BREAKAGE THIS PREVENTS: with packed nest edges a member had other words in strict numerics than its run alone."""
    from gpuwm.ensemble import prepared_nested_batch as nested
    from gpuwm.ensemble.batch_state import BatchStateUnsupported
    from gpuwm.ensemble.prepared_component_reservation import plan_prepared_component_reservation
    from types import SimpleNamespace
    monkeypatch.setattr("gpuwm.wrf_exact.ENABLED", True)
    for factory in (nested.ResidentNestedEdgeFactory, nested.ProductionNestedPackFactory):
        with pytest.raises(BatchStateUnsupported, match="strict numerics"):
            factory(qualification_receipt={"scope": "strict numerics"}).memory_plans((), {})
    members = {member: SimpleNamespace(experiment=SimpleNamespace(domains=())) for member in range(2)}
    decision = plan_prepared_component_reservation(members, ordinary_forecast_bytes=dict.fromkeys(members, 1),
                                                   fixed_bytes={}, evidence={}, available_bytes=1)
    assert not decision.eligible and decision.ordinary_reason == nested.STRICT_MEMBERS
