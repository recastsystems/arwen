"""The slope taper and species selection reaching the fused kernel on a 300 m child."""
from types import SimpleNamespace

import numpy as np

from gpuwm.config import RunConfig
from gpuwm.core import arwen_plus_mixing as mixing
from gpuwm.core import dycore


def test_ordered_mixing_noaa_parameters(monkeypatch):
    """Record the live scalar launch. The threshold matters even when the slope is below it."""
    nz, ny, nx = 49, 630, 700
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=300., dy=300., dt=1.5, ztop=20000., run_seconds=0.,
                    specified=True, mp_physics=28, moist=True, use_theta_m=0, km_opt=4, diff_opt=2,
                    bl_pbl_physics=5, bl_mynn_version="gsd_41", sf_sfclay_physics=5, sf_surface_physics=3,
                    ra_rrtmg_variant="rrtmg_legacy", v_sca_adv_order=5, v_mom_adv_order=5,
                    h_sca_adv_order=5, h_mom_adv_order=5, zadvect_implicit=1, damp_opt=3, diff_6th_opt=2, diff_6th_form="noaa_wrf39",
                    diff_6th_factor=0.12, diff_6th_factor2=0.04, diff_6th_slopeopt=1, diff_6th_thresh=0.1)

    class Array(SimpleNamespace):
        def __setitem__(self, key, value):
            pass

    def field(shape):
        data = SimpleNamespace()
        data.ptr = id(data)
        return Array(data=data, shape=shape, ndim=len(shape))

    mass = (nz, ny, nx)
    state = SimpleNamespace(u0=field((nz, ny, nx + 1)), v0=field((nz, ny + 1, nx)), w0=field((nz + 1, ny, nx)),
                            cf1=1.75, cf2=-1., cf3=0.25, scratch=lambda shape, name: field(shape))
    for name in "qv qv0 p php0 phb alt msft msfu msfv fnm fnp dn dnw thb c1h c2h".split():
        setattr(state, name, field(mass))
    km, kh = field(mass), field(mass)
    rows = [(f, None, km, None, None, "smag_r" + n, stag)
            for f, n, stag in zip((state.u0, state.v0, state.w0), "uvw", "xyz")]
    species = "qv qc qr qi qs qg nr ni nc nwfa nifa".split()
    rows += [(field(mass), None, kh, state.c1h, state.c2h, "smag_r" + n, "") for n in ["th", *species]]
    launches = {}
    module = SimpleNamespace(get_function=lambda name: lambda grid, block, args: launches.setdefault(name, []).append(args))
    from gpuwm.core import arwen_plus
    monkeypatch.setattr(arwen_plus, "on", lambda part, cfg=None: part == mixing.PART)
    monkeypatch.setattr(arwen_plus, "_CHILD_PARTS", arwen_plus._CHILD_SETS[0][0])   # as settle_child leaves it
    monkeypatch.setattr(mixing, "_smag_module", lambda index32: module)
    monkeypatch.setattr(mixing, "_diff6_module", lambda: module)
    monkeypatch.setattr(dycore, "_zero_open_strips", lambda *a: None)
    monkeypatch.setattr(dycore, "launch_wrf_smag2d_hd", lambda *a, **k: None)
    slots = mixing.compute_smag_hd_fast(
        state, cfg, km, kh, rows, (field(mass),) * 3, time_t=True, mix2_exempt=set(),
        diff6_fuse_ctx=dict(exempt=dycore.diff6_exempt_slots(cfg), mu_t=field((ny, nx)),
                            to_edge=dycore.diff6_to_edge(cfg)))
    assert slots == {"smag_r" + n for n in species}
    expected = np.float32(.1) * np.float32(9.81) * (np.float32(1.) / np.float32(1. / 300.))
    if "arwen_plus_smag_s_fused_all_v4" in launches:
        args = launches["arwen_plus_smag_s_fused_all_v4"][0]
        assert args[-18] == args[-17] == expected
    batches = launches["arwen_plus_diff6_mass_batch4"]
    assert [args[-1] for args in batches] == [4, 4, 3]
    for args in batches:
        assert args[-11] == args[-10] == expected
        assert tuple(args[-6:-1]) == (0, nx - 1, 0, ny - 1, 1)
        assert args[15] == np.float32(.04) * np.float32(.015625) / np.float32(3.)
    from dataclasses import replace
    for alternative in (dict(mp_physics=18, use_theta_m=1, v_mom_adv_order=3, v_sca_adv_order=3),
                        dict(mp_physics=18, use_theta_m=1, bl_pbl_physics=11, sf_surface_physics=2),
                        dict(mp_physics=8), dict(v_sca_adv_order=3), dict(zadvect_implicit=0),
                        dict(specified=False), dict(use_theta_m=1), dict(diff_opt=1)):
        assert not mixing._ordered_child(replace(cfg, **alternative))
    # A forecast of its own with the default suite has the same settings and keeps its own, quicker kernels.
    assert mixing._ordered_child(cfg)
    monkeypatch.setattr(arwen_plus, "_CHILD_PARTS", None)
    assert not mixing._ordered_child(cfg)
