"""Wind dispatch and ownership checks without a device."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from gpuwm.core import arwen_plus, dycore, les_fast, les_mixing, les_momentum, les_wind


@pytest.fixture
def case(monkeypatch):
    for part in ("WIND", "MOMENTUM", "ROUTES"):
        monkeypatch.delenv("GPUWM_LES_" + part, raising=False)
    monkeypatch.setenv("GPUWM_LES_FAST", "1")
    monkeypatch.delenv("GPUWM_SMAG_W_STRESS_CACHE", raising=False)
    monkeypatch.setattr(les_fast, "_qualified", lambda cfg: {"MOMENTUM", "ROUTES", "SCALAR_STRESS"})
    monkeypatch.setattr(les_fast, "_storm_nest", lambda cfg: cfg.km_opt == 2)
    monkeypatch.setattr(arwen_plus, "les_child", lambda cfg: True)
    monkeypatch.setattr(les_mixing, "_eligible", lambda cfg: True)
    monkeypatch.setattr(dycore, "WRF_EXACT", False)
    monkeypatch.setattr(dycore, "is_strict", lambda: False)
    monkeypatch.setattr(dycore._ad_seams, "HANDLER", None)
    monkeypatch.setattr(dycore._launch_observer, "OBSERVER", None)

    shape = nz, ny, nx = (4, 8, 9)
    slots = {}

    def scratch(dims, name):
        if name not in slots:
            slots[name] = np.zeros(dims, np.float32)
        assert slots[name].shape == dims
        return slots[name]

    cfg = SimpleNamespace(km_opt=2, diff_opt=2, mp_physics=18, bl_pbl_physics=0,
                          nx=nx, ny=ny, nz=nz, specified=True, nested=False,
                          open_x=False, open_y=False, tracer_mix2_off=False, use_theta_m=1,
                          sf_sfclay_physics=5, isfflx=1)
    state = SimpleNamespace(scratch=scratch, phb=np.empty(nz+1, np.float32),
                            thp0=np.zeros(shape, np.float32), thb=np.full(nz, 300., np.float32),
                            mup0=np.zeros((ny, nx), np.float32), physics=None)
    km, kh = np.empty(shape, np.float32), np.empty(shape, np.float32)
    kmv = scratch(shape, "smag_kmv")
    shapes = [(nz, ny, nx+1), (nz, ny+1, nx), (nz+1, ny, nx), shape, shape, shape]
    specs = [(np.zeros(dims, np.float32), None, coeff, None, None, "smag_r" + name, stag)
             for dims, name, coeff, stag in zip(shapes, ("u", "v", "w", "th", "qv", "qc"),
                                                (km, km, kmv, kh, kh, kh), ("x", "y", "z", "", "", ""))]
    common = [s[0] for s in specs[:3]]
    monkeypatch.setattr(dycore, "_wrf_smag_grid_args", lambda *a, **kw: list(common))
    monkeypatch.setattr(dycore, "launch_wrf_tke_km", lambda *a, **kw: kw["deformation"])
    monkeypatch.setattr(dycore, "launch_wrf_smag2d_hd", Mock())
    monkeypatch.setattr(les_mixing, "mix_all", lambda *args: True)
    wind = Mock()
    previous = Mock()
    monkeypatch.setattr(les_wind, "_launch", wind)
    monkeypatch.setattr(les_momentum, "_launch", previous)
    calls = {}

    def kernel(*args):
        return calls.setdefault(args[1], Mock())

    monkeypatch.setattr(dycore, "get_kernel", kernel)
    monkeypatch.setattr(dycore, "_thermal_diffusion_kernel", kernel)
    return (state, cfg, km, kh, specs), slots, wind, previous, calls


@pytest.mark.parametrize("moving", (False, True))
@pytest.mark.parametrize("veto", (None, "WIND", "ROUTES", "MOMENTUM"))
def test_wind_dispatch(case, monkeypatch, moving, veto):
    args, slots, wind, previous, calls = case
    state, cfg, km, kh, specs = args
    if moving:
        state._moving_frame_velocity = (2., -1.)
    if veto:
        monkeypatch.setenv("GPUWM_LES_" + veto, "0")
    dycore._compute_wrf_smag_tendencies(*args, time_t=True)
    assert wind.call_count == int(veto is None)
    assert previous.call_count == int(veto in ("WIND", "ROUTES"))
    assert ("wrf_smag_vd_w" in calls) == bool(veto)
    assert ("wrf_smag_vd_u" in calls) == (veto == "MOMENTUM")
    assert ("wrf_smag_vd_v" in calls) == (veto == "MOMENTUM")
    for name in ("u", "v", "scalars"):
        calls["wrf_smag_surface_" + name].assert_called_once()
    if not veto:
        common, spatial, h, v, tensors, out = wind.call_args.args
        assert not spatial and h is km and v is slots["smag_kmv"]
        assert all(a is row[0] for a, row in zip(common, specs))
        assert all(a is slots[row[5]] for a, row in zip(tensors, specs[3:]))
        assert all(a is slots[row[5]] for a, row in zip(out, specs[:3]))
    else:
        assert calls["wrf_smag_vd_w"].call_args.args[2][3] is slots["smag_kmv"]


def test_wind_requires_loan_and_vertical_pair(case, monkeypatch):
    args, slots, wind, previous, calls = case
    state, cfg, km, kh, specs = args
    state._scratch_arena = object()
    monkeypatch.setattr(les_momentum, "_apart", lambda blocks: False)
    dycore._compute_wrf_smag_tendencies(*args, time_t=True)
    previous.assert_not_called()
    calls["wrf_smag_vd_w"].assert_called_once()
    state._scratch_arena = None
    tensors = les_momentum.borrow_deformation(state, cfg, specs, km)
    assert tensors is not None
    with monkeypatch.context() as m:
        m.setattr(dycore, "_horizontal_closure_mixes_vertically", lambda cfg: False)
        assert not les_wind.mix_wind(state, cfg, specs, tensors)
    slots["smag_kmv"] = np.empty_like(km)
    assert not les_wind.mix_wind(state, cfg, specs, tensors)
    wind.assert_not_called()


@pytest.mark.parametrize("sx,sy", les_wind._TILES)
def test_wind_tiles(sx, sy):
    sizes = (*range(7, 71), 324, 360, 405, 450, 460)
    # W uses both mass axes. U and V each substitute one staggered axis.
    for length in sizes:
        bx, by, bz = les_wind._grid((4, length, length), sx, sy)
        assert bz == 1
        for blocks, width in ((bx, sx), (by, sy)):
            mass = [0] * length
            staggered = [0] * (length + 1)
            for block in range(blocks):
                origin = block * (width - 2) - 1
                plane = [min(max(origin + t, 0), length - 1) for t in range(width)]
                for t in range(1, width - 1):
                    i = origin + t
                    if i >= length:
                        continue
                    assert plane[t-1:t+2] == [max(0, i-1), i, min(i+1, length-1)]
                    mass[i] += 1
                    staggered[i+1] += 1
                    if i == 0:
                        staggered[0] += 1
            assert mass == [1] * length
            assert staggered == [1] * (length + 1)
    for nx in sizes:
        for ny in sizes:
            assert les_wind._grid((128, ny, nx), sx, sy) == (
                (nx - 1) // (sx - 2) + 1, (ny - 1) // (sy - 2) + 1, 1)
    for nz in range(4, 129):
        uv, w = [], []
        for k in range(1, nz + 1):
            uv.append(k-1)
            w.append(k-1)
            if k == nz:
                w.append(k)
        assert uv == list(range(nz))
        assert w == list(range(nz + 1))
