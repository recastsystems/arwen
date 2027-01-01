"""The 157 scalars of mp_physics = 30 in joined launches (gpuwm/core/scalar_pack.py) write the words of a launch each.

THE BREAKAGE THIS PREVENTS: a bin that takes its neighbour's values, limiter or boundary flow in a joined launch, or a
stage that reads a buffer another stage has written.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]

THIRD = dict(v_sca_adv_order=3, v_mom_adv_order=3)
FIFTH = dict(v_sca_adv_order=5, v_mom_adv_order=5)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    from gpuwm import numerics
    from gpuwm.core import dycore
    if dycore.WRF_EXACT:
        pytest.skip("strict numerics keeps the ordinary launches")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("ARWEN_PLUS", "1")
    # The scheme itself would hide which launch wrote a word.
    monkeypatch.setattr(dycore, "apply_microphysics", _no_clouds)


def _no_clouds(state, *a, **k):
    import cupy as cp
    held = state.physics.microphysics
    return type(held)(**{f.name: None if getattr(held, f.name) is None else cp.zeros_like(getattr(held, f.name))
                         for f in dataclasses.fields(held)})


def _bins(state, cfg):
    """Every bin holds something in six cells of ten, so that its limiter has work."""
    import cupy as cp
    from gpuwm.core.fast_sbm_contract import BIN_SPECIES
    rng = np.random.default_rng(5)
    for name in BIN_SPECIES:
        getattr(state, name)[...] = cp.asarray(1e-3 * rng.random(state.p.shape) * (rng.random(state.p.shape) < .6), dtype=cp.float32)


def _through_layers(monkeypatch, courant):
    """Every stage's vertical flux scaled until each face has this Courant number somewhere: above 1 the fluxes sum whole layers.
    The bins moved in groups behind the stages take the fluxes of the stage they are kept from."""
    import cupy as cp
    from gpuwm.core import dycore, fast_sbm_transport
    stage, reached = dycore.advance_scalars_stage, []

    def fast_air(state, cfg, ru, rv, ww, dt, **k):
        thickness = 2.0 / (state.rdnw[1:] + state.rdnw[:-1])
        mass = state.c1h[1:, None, None] * (state.mub2d + state.mup)[None] + state.c2h[1:, None, None]
        number = cp.abs(ww[1:cfg.nz] * dt / thickness[:, None, None] / mass)
        fastest = number[1:cfg.nz - 2].max(axis=(1, 2))         # the faces 2 to nz-2 take whole layers
        reached.append(bool((fastest > 0).all()))
        ww = ww.copy()
        ww[2:cfg.nz - 1] *= (courant / fastest).astype(cp.float32)[:, None, None]
        scaled.append(ww)
        return stage(state, cfg, ru, rv, ww, dt, **k)
    scaled, keep = [], fast_sbm_transport.Step.keep
    monkeypatch.setattr(dycore, "advance_scalars_stage", fast_air)
    monkeypatch.setattr(fast_sbm_transport.Step, "keep", lambda step, ru, rv, ww, dt, **k: keep(step, ru, rv, scaled[-1], dt, **k))
    return reached


@pytest.mark.parametrize("changes, wind, courant", [
    (dict(THIRD, diff_opt=2), 8.0, None), (dict(THIRD, diff_opt=1), 60.0, None), (dict(FIFTH, diff_opt=2), 8.0, None),
    (dict(FIFTH, diff_opt=1), 60.0, None), (dict(FIFTH, diff_opt=2, zadvect_implicit=1), 8.0, None),
    (dict(THIRD, diff_opt=2, use_theta_m=1), 8.0, None), (dict(FIFTH, diff_opt=2, use_theta_m=1), 8.0, None),
    (dict(FIFTH, diff_opt=2), 8.0, 4.0), (dict(THIRD, diff_opt=2), 8.0, 4.0)])
def test_a_step_ends_in_the_words_of_a_launch_for_each_scalar(monkeypatch, changes, wind, courant):
    from gpuwm.core import dycore, scalar_pack, streaming
    from gpuwm.core.fast_sbm_contract import BIN_SPECIES
    from gpuwm.ingest.lateral_bc import bind_lateral_boundary_clock
    from tilestream.ranks_gate import _clock, config, fixture
    cfg = dataclasses.replace(config(nx=45, ny=37, nz=12), **{**dict(
        mp_physics=30, use_theta_m=0, h_sca_adv_order=5, h_mom_adv_order=5, moist_adv_opt=1, scalar_adv_opt=1, ra_physics=0,
        ra_lw_physics=0, ra_sw_physics=0), **changes})
    joined, launch, words = [], scalar_pack.advance, {}
    reached = _through_layers(monkeypatch, courant) if courant else [1]
    monkeypatch.setattr(scalar_pack, "advance", lambda *a, **k: joined.append(k["ordered"]) or launch(*a, **k))
    for part in ("0", "1"):
        monkeypatch.setenv("ARWEN_PLUS_SCALARS", part)
        state, _ = fixture(cfg, wind=wind, prepare=_bins)
        clock = _clock(cfg)
        bind_lateral_boundary_clock(state, clock)
        clock.step_ticks = int(round(cfg.dt * clock.tick_den))
        clock.dt_fp32 = np.float32(cfg.dt)
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        dycore.step(state, cfg)
        assert bool(joined) == (part == "1") and all(joined), "the scalars were not joined, or were when each has its launch"
        words[part] = {name: value.get() for name, value in streaming.streamed_store_inventory()(state).items() if hasattr(value, "get")}
    assert all(reached), "a face without vertical flow"
    old, new = words["0"], words["1"]
    assert all(np.isfinite(a).all() for name, a in old.items() if name.split("/")[-1] in BIN_SPECIES)
    assert old.keys() == new.keys() and {name.split("/")[-1] for name in old} >= set(BIN_SPECIES)
    assert all(old[name].any() for name in old if name.split("/")[-1] in BIN_SPECIES)
    assert not [name for name in old if old[name].tobytes() != new[name].tobytes()]
