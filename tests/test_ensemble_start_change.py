"""The start change of branched and filler members, off the card: its lengths, its weights and what it refuses."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.ensemble import batch_perturbation as B

SEEDS = tuple(range(40, 52))


def start_state(cfg, xp=np):
    """A flat moist column repeated over the domain, 60 percent humid near the ground."""
    from gpuwm.core.grid import make_base_state, make_vertical_coord
    from gpuwm.core.state import DomainState
    coord = make_vertical_coord(cfg.nz)
    base = make_base_state(coord, lambda z: 300.0 + 0.004 * np.asarray(z, float), cfg.p_surf, cfg.ztop)
    state = DomainState(cfg, array_module=xp)
    state.load_base(coord, base)
    state.u[...], state.v[...] = 7.0, -3.0
    state.qv[...] = xp.asarray(np.linspace(0.012, 1e-4, cfg.nz, dtype=np.float32)[:, None, None])
    state.p[...] = xp.asarray(np.broadcast_to(np.asarray(base.pb, np.float32).reshape(cfg.nz, 1, 1), state.p.shape))
    return state


def run_config(**changed):
    return RunConfig(**{**dict(nx=60, ny=50, nz=12, dx=3000.0, dy=3000.0, ztop=16000.0, dt=12.0, run_seconds=0.0,
                               moist=True, mp_physics=6, hypsometric_opt=2), **changed})


def test_the_lengths_are_the_stated_ones_or_the_longest_wave_a_domain_holds():
    assert B.start_change_lengths(run_config(nx=400, ny=400)) == (140.0, 60.0)
    wind, scalar = B.start_change_lengths(run_config())
    assert wind == scalar == pytest.approx(0.99 * 150.0 / (2 * np.pi))                    # the longest wave of 150 km


@pytest.mark.parametrize("length, spacing", [(23.6, 3.0), (242.0, 3.0), (3.0, 1.0)])
def test_the_smoothing_weights_give_unit_variance_and_the_stated_correlation(length, spacing):
    w = B._weights(length, spacing)
    line = np.concatenate([w[:0:-1], w])
    assert (line ** 2).sum() == pytest.approx(1.0) and w[-1] < 1e-6 * w[0]
    lag = round(length / spacing)
    assert (line[lag:] * line[:-lag]).sum() == pytest.approx(np.exp(-0.5 * (lag * spacing / length) ** 2), abs=1e-3)
    assert B._difference_size(w) == pytest.approx(spacing / length, rel=0.03)


def test_every_member_field_and_domain_has_numbers_of_its_own():
    keys = {B._draw_key(seed, name, cfg) for seed in SEEDS for name in ("psi", "theta", "qv")
            for cfg in (run_config(), run_config(nx=61), run_config(dx=1000.0, dy=1000.0))}
    assert len(keys) == 9 * len(SEEDS)


@pytest.mark.parametrize("change, words", [
    (dict(phase="after_restore_before_physics"), "initialized physics before stepping"),
    (dict(amplitude=0.0), "positive finite"), (dict(seeds=(1, 2)), "one unique member index and seed"),
    (dict(state=SimpleNamespace(qv=None)), "needs a moist state"),
    (dict(cfg=run_config(nx=12, ny=12)), "too small for a start change")])
def test_what_cannot_be_given_a_start_change_is_refused(change, words):
    with pytest.raises(ValueError, match=words):
        B.initialize_member_winds(**{**dict(state=SimpleNamespace(qv=1), cfg=run_config(), member_indices=(0,), seeds=(1,),
                                            phase="after_physics_before_step"), **change})
