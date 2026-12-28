"""Explicit selection, independent proof gate and off-switch precedence."""
import pytest
from gpuwm.core import les_fast


@pytest.mark.parametrize("part", ["SCALAR_STRESS", "MOMENTUM", "THERMAL",
                                  "ROUTES", "SCALAR_TILE", "WENO_PACK"])
def test_les_flags_are_independent(monkeypatch, part):
    flag = f"GPUWM_LES_{part}"
    monkeypatch.delenv("GPUWM_LES_FAST", raising=False)
    monkeypatch.delenv(flag, raising=False)
    assert not les_fast.selected(part, None)
    monkeypatch.setenv(flag, "1")
    assert les_fast.selected(part, None)
    monkeypatch.setenv("GPUWM_LES_FAST", "1")
    monkeypatch.setenv(flag, "0")
    assert not les_fast.selected(part, None)
    monkeypatch.delenv(flag)
    assert les_fast.selected(part, None) == (part in les_fast.QUALIFIED)


def test_les_qualified_closure(monkeypatch):
    from types import SimpleNamespace
    from gpuwm.core import les_mixing

    args = dict(km_opt=3, nx=450, ny=450, nz=49, diff_opt=2, bl_pbl_physics=0,
                dx=100., dy=100., dt=.4, enable_severe_diagnostics=False,
                nwp_diagnostics=0, gsd_diagnostics=0, uh_layers=0,
                mp_physics=18, moist_adv_opt=1, scalar_adv_opt=1,
                momentum_adv_opt=1, tke_adv_opt=1, time_step_sound=4, zadvect_implicit=0)
    monkeypatch.setenv("GPUWM_LES_FAST", "1")
    for key in ("SCALAR_STRESS", "MOMENTUM", "ROUTES", "SCALAR_TILE", "THERMAL"):
        monkeypatch.delenv("GPUWM_LES_" + key, raising=False)
        assert les_fast.selected(key, SimpleNamespace(**args))
        for delta in (dict(km_opt=2), dict(nz=80), dict(nx=243), dict(moist_adv_opt=4),
                      dict(bl_pbl_physics=5), dict(zadvect_implicit=1),
                      dict(dx=111.), dict(dt=.5), dict(enable_severe_diagnostics=True),
                      dict(nwp_diagnostics=1), dict(gsd_diagnostics=1), dict(uh_layers=1)):
            if key != "SCALAR_STRESS":
                with monkeypatch.context() as direct:
                    direct.setenv("GPUWM_LES_" + key, "1")
                    assert not les_fast.selected(key, SimpleNamespace(**(args | delta)))
            assert not les_fast.selected(key, SimpleNamespace(**(args | delta)))
    # Rejected even for an explicit request and before touching any arrays.
    monkeypatch.setenv("GPUWM_LES_THERMAL", "1")
    assert not les_mixing.mix_thermal(None, SimpleNamespace(km_opt=2), None, None, None)


def test_explicit_compact_flag_cannot_reenter_the_km2_caller(monkeypatch):
    from types import SimpleNamespace
    from gpuwm.core import les_mixing, dycore
    import numpy as np

    monkeypatch.setenv("GPUWM_LES_SCALAR_TILE", "1")
    monkeypatch.setenv("GPUWM_LES_FAST", "1")
    cfg = SimpleNamespace(km_opt=2)
    field = SimpleNamespace(dtype=np.float32, shape=(49, 3, 3),
                            flags=SimpleNamespace(c_contiguous=True),
                            data=SimpleNamespace(ptr=1024))
    state = SimpleNamespace(phb=SimpleNamespace(ndim=3), scratch=lambda *_: field)
    blocks = []
    module = SimpleNamespace(get_function=lambda _: lambda grid, block, args: blocks.append(block))
    monkeypatch.setattr(les_mixing, "_module", lambda: module)
    monkeypatch.setattr(dycore, "_wrf_smag_grid_args", lambda *a, **kw: ())
    row = (field, None, field, None, None, "smag_rqv", "")
    assert les_mixing.mix_moisture(state, cfg, field, [row]) == {"smag_rqv"}
    assert blocks == [(16, 4, 8)]
