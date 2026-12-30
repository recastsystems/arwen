"""A nest on the CCPP TKE-EDMF boundary layer (bl_pbl_physics = 901) beside a parent on the same or another scheme."""
from dataclasses import replace
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


def _pair(schemes, feedback):
    from test_feedback import _feedback_experiment
    from test_physics_driver import _full_state

    from gpuwm.core.clock import build_schedule, resolve_clock
    from gpuwm.core.model import DomainNode, ExperimentState, ModelRuntimeStatus
    from gpuwm.core.nest import NestCoupler
    from gpuwm.experiment import VerticalConfig
    from gpuwm.ingest.lateral_bc import (
        attach_lateral_boundaries, bind_lateral_boundary_clock, build_lateral_boundaries,
        domain_boundary_snapshot)
    exp = _feedback_experiment(6., feedback=feedback)
    domains, states = [], []
    for domain, pbl in zip(exp.domains, schemes):
        root = domain.grid_id == 1
        state, cfg, _ = _full_state(
            nx=domain.run.nx, ny=domain.run.ny, nz=24, dt=6. if root else 2.,
            dx=3000. if root else 1000., dy=3000. if root else 1000., run_seconds=6., mp_physics=8,
            bl_pbl_physics=pbl, sf_sfclay_physics=1, grid_id=domain.grid_id, specified=root,
            nested=not root, spec_bdy_width=5, spec_zone=1, relax_zone=4, radt=0., bldt=0.)
        if not root:
            state._nest_restart_classification = "REBUILT"
        domains.append(replace(domain, run=cfg, time_step=6 if root else None, history_interval_s=6.))
        states.append(state)
    exp = replace(exp, domains=tuple(domains), restart_interval_s=0.,
                  vertical=VerticalConfig(tuple(np.linspace(1., 0., 25)), 10000., 1, .2))
    clock = resolve_clock(exp, lbc_interval_s=6.)
    clocks = clock.clocks()
    root = DomainNode(cfg=domains[0], grid=SimpleNamespace(), state=states[0], clock=clocks[1],
                      parent=None, children=[], coupler=None)
    child = DomainNode(cfg=domains[1], grid=SimpleNamespace(), state=states[1], clock=clocks[2],
                       parent=root, children=[], coupler=None)
    root.children.append(child)
    child.coupler = NestCoupler(child, feedback=feedback)
    first = domain_boundary_snapshot(root.state)
    later = {name: value.copy() for name, value in first.items()}
    attach_lateral_boundaries(root.state, build_lateral_boundaries(
        [first, later], [0., 6.], spec_bdy_width=5, spec_zone=1, relax_zone=4))
    bind_lateral_boundary_clock(root.state, root.clock)
    model = ExperimentState(root=root, nodes_by_grid_id=MappingProxyType({1: root, 2: child}),
                            schedule=build_schedule(exp, clock), memory_ledger=None,
                            experiment_fingerprint="tke-edmf-pair")
    model._scratch_arena = model._dycore_state_workspace = None
    model._runtime_status, model._resumed = ModelRuntimeStatus(), False
    model._resume_committed_history_grid_ids = frozenset()
    model._io_manager = model._last_checkpoint = None
    return model, root, child


@pytest.mark.parametrize("feedback", (0, 1))
@pytest.mark.parametrize("schemes", ((1, 901), (901, 1), (901, 901)))
def test_the_pair_steps_and_its_tke_crosses_between_two_such_domains(schemes, feedback):
    """A 901 nest under another scheme was refused, and without the refusal
    stopped at its first boundary: state has no active nest field."""
    import cupy as cp

    from gpuwm.core.model import FeedbackScratch, execute_experiment
    model, root, child = _pair(schemes, feedback)
    if feedback:
        child.coupler.feedback_prepare(child, FeedbackScratch())
        child.coupler.feedback_commit(child)
        child.coupler.feedback_finalize(child)
    execute_experiment(model, validate_state=False, pool_trim_per_period=False)
    assert ("tke_edmf" in child.coupler._last_tables) == (schemes == (901, 901))
    for node, scheme in zip((root, child), schemes):
        energy = getattr(node.state, "tke_edmf", None)
        assert (energy is not None) == (scheme == 901)
        for values in (node.state.thp, node.state.qv, *(() if energy is None else (energy,))):
            assert bool(cp.isfinite(values).all())
        if energy is not None:
            assert float(cp.ptp(energy)) > 0.
