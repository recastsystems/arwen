"""Two-way feedback across a mixed microphysics edge from a nest in windows, on the card."""
from __future__ import annotations

import warnings
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pytest

from gpuwm.core.microphysics_transition import transition_handles_field, transition_target_fields
from gpuwm.core.nest import _AEROSOL_RESERVOIRS, NestCoupler
from gpuwm.core.nest_fields import nest_field_kinds
from test_nest_coupler import _DeviceState
from test_nest_feedback_reverse_edge import _State, _bounded, _clock, _domain, _prepared

pytestmark = pytest.mark.gpu


def _device_pair(parent_mp, child_mp, seed=11):
    """Both ends of a mixed edge on the card, with weather in every species."""
    parent_cfg = _domain(1, 0, nx=24, ny=22, nz=6, moist=True, moist_cq=True, mp_physics=parent_mp)
    child_cfg = _domain(2, 1, nx=45, ny=39, ratio=3, nz=6, moist=True, moist_cq=True, mp_physics=child_mp)
    rng = np.random.default_rng(seed)
    nodes = []
    for cfg in (parent_cfg, child_cfg):
        run = cfg.run
        own = [kind for kind in nest_field_kinds(run) if kind not in ("u", "v", "w", "t", "ph", "mu")]
        state = _State(run, own)
        state.thb = np.linspace(290., 380., run.nz, dtype=np.float32)
        state.alt *= rng.uniform(.8, 2.5, state.alt.shape).astype(np.float32)
        state.p *= rng.uniform(.3, 1.1, state.p.shape).astype(np.float32)
        for name in ("mup", "u", "v", "w", "thp", "php"):
            value = getattr(state, name)
            value += rng.normal(size=value.shape).astype(np.float32)
        for name in own:
            # Masses of up to a few g/kg with bare cells, numbers and volumes to fit.
            scale = {"q": 3.e-3}.get(name[0], 1.e4) if len(name) == 2 else (
                1.e-6 if name.startswith(("qvol", "qib")) else 1.e-3 if name == "qir" else 1.e4)
            value = rng.uniform(0., scale, state.p.shape) * (rng.random(state.p.shape) > .3)
            setattr(state, name, value.astype(np.float32))
        nodes.append((cfg, _DeviceState(state, cp)))
    parent = SimpleNamespace(cfg=nodes[0][0], state=nodes[0][1], clock=_clock(1, 0, step_ticks=3, dt=30.0))
    child = SimpleNamespace(cfg=nodes[1][0], state=nodes[1][1], parent=parent,
                            clock=_clock(2, 1, step_ticks=1, dt=10.0))
    return parent, child


@pytest.mark.parametrize("smooth_option", [0, 2])
@pytest.mark.parametrize("both_streamed", [False, True])
@pytest.mark.parametrize("parent_mp,child_mp", [
    (8, 18), (18, 8), (10, 6), (6, 10), (6, 8), (8, 28), (28, 10), (8, 9), (9, 8), (8, 50), (50, 8), (10, 18), (1, 8)])
def test_gpu_a_child_in_windows_gives_the_parent_the_words_of_a_whole_one(
        parent_mp, child_mp, both_streamed, smooth_option):
    """The real edge kernel and restriction, every species of the parent's scheme."""
    results = {}
    for road in ("whole", "windows"):
        parent, child = _device_pair(parent_mp, child_mp)
        start = {name: cp.asnumpy(value) for name, value in vars(parent.state).items()
                 if isinstance(value, cp.ndarray)}
        if road == "windows":
            for node in (parent, child) if both_streamed else (child,):
                host = SimpleNamespace(**{
                    name: cp.asnumpy(value) if isinstance(value, cp.ndarray) else value
                    for name, value in vars(node.state).items() if name not in ("_cp", "_scratch")})
                slots = {}

                def scratch(shape, slot, dtype=None, slots=slots):
                    if slot not in slots:
                        slots[slot] = cp.zeros(shape, dtype=dtype or np.float32)
                    return slots[slot]
                _bounded(host, tile=(13, 17)).scratch = scratch
                host.existing_scratch = slots.get
                node.state = host
        coupler = NestCoupler(child, feedback=1, smooth_option=smooth_option)
        coupler._bind_geometry = lambda: None
        coupler._feedback_surface = lambda plan: None
        # Aerosol or CCN the child's scheme does not predict stays the parent's own, and one warning names it.
        kept = {kind for kind in _AEROSOL_RESERVOIRS & set(nest_field_kinds(parent.cfg.run))
                if getattr(child.state, kind, None) is None}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore" if kept else "error", RuntimeWarning)
            payload = _prepared(coupler, child)
        assert set(payload["dropped_kinds"]) == kept
        coupler.feedback_commit(child)
        species = [kind for kind in payload["kinds"] if transition_handles_field(
            coupler.microphysics_reverse_transition, kind)]
        assert set(species) == set(transition_target_fields(coupler.microphysics_reverse_transition)) & set(
            nest_field_kinds(parent.cfg.run)) - kept
        for name in kept:
            np.testing.assert_array_equal(cp.asnumpy(cp.asarray(getattr(parent.state, name))), start[name], err_msg=name)
        results[road] = {name: cp.asnumpy(getattr(parent.state, name))
                         for name in ("mup", "u", "v", "w", "thp", "php", "qv", *species)}
    for name, value in results["whole"].items():
        np.testing.assert_array_equal(value.view(np.uint32), results["windows"][name].view(np.uint32), err_msg=name)
        assert not np.array_equal(value, start[name]), name
