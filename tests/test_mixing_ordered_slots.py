"""Run the actual ordered launchers against preflight's priced slots."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig


class HostField(np.ndarray):
    """CPU-only stand-in for CuPy's address spelling."""

    @property
    def data(self):
        return SimpleNamespace(ptr=self.ctypes.data)


@pytest.mark.parametrize("mp,km,theta", [(28, 4, 0)] + [
    (m, k, t) for m in (18, 28) for k in (2, 3) for t in (0, 1)])
def test_ordered_mixing_priced_slots(monkeypatch, mp, km, theta):
    from gpuwm.core import dycore, mixing_ordered, preflight, state as state_mod

    monkeypatch.setattr(state_mod, "cp", np)
    cfg = RunConfig(nx=67, ny=53, nz=8, dx=300., dy=300., ztop=12000.,
                    dt=1.5, run_seconds=60., specified=True, moist=True,
                    diff_opt=2, km_opt=km, mp_physics=mp, use_theta_m=theta,
                    mix_isotropic=int(km != 4), bl_pbl_physics=5 if km == 4 else 0,
                    sf_sfclay_physics=5, sf_surface_physics=3, diff_6th_opt=2)
    state = state_mod.DomainState(cfg)
    mass = state.p.shape
    kh = np.ones(mass, dtype=np.float32)
    rows = dycore._smag2d_specs(state, kh, kh, time_t=True)
    scalars = [(row[0].view(HostField), *row[1:]) for row in rows[3:]]
    assert len(scalars) == (12 if mp == 28 else 17)
    want = (["diff6_x", "diff6_y", "smag_rw"] if km == 4 else []) + [
        row[5] for row in scalars]
    registry = preflight.scratch_slot_registry(cfg)
    original = state.scratch
    allocated = {slot: original(registry[slot], slot) for slot in want}
    calls, launched = [], []

    def tracked(dims, slot):
        result = original(dims, slot)
        assert allocated[slot] is result
        assert registry[slot] == dims == result.shape
        assert result.dtype == np.float32 and result.nbytes == 4 * np.prod(dims)
        calls.append(slot)
        return result.view(HostField)

    monkeypatch.setattr(state, "scratch", tracked)
    monkeypatch.setattr(mixing_ordered, "_args", lambda *a: ((), ()))
    monkeypatch.setattr(mixing_ordered, "_kernel",
                        lambda name: lambda g, b, args: launched.append((name, args)))
    if km == 4:
        assert mixing_ordered.launch_uv(state, cfg, rows, (kh, kh, kh))
        assert mixing_ordered.launch_w(state, cfg, rows[2])
    assert mixing_ordered.launch_scalars(state, cfg, scalars)
    assert calls == want
    assert [n for n, _ in launched] == (
        ["mix_uv", "mix_w", "mix_scalars"] if km == 4 else ["mix_scalars"])
    desc = launched[-1][1][2].view(np.uint64).reshape(2, 32)
    for j, row in enumerate(scalars):
        assert desc[0, j] == row[0].ctypes.data
        assert desc[1, j] == allocated[row[5]].ctypes.data
