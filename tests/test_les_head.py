"""Processor checks for LES closure admission, storage and ownership."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from gpuwm.core import arwen_plus, dycore, kernels, les_fast, les_head, les_mixing, moist_n2_mutation


@pytest.fixture(params=(0, 1), ids=("dry-theta", "moist-theta"))
def case(monkeypatch, request):
    for part in ("HEAD", "ROUTES", "SCALAR_STRESS"):
        monkeypatch.delenv("GPUWM_LES_" + part, raising=False)
    monkeypatch.setenv("GPUWM_LES_FAST", "1")
    monkeypatch.setattr(les_fast, "_qualified", lambda cfg: {"ROUTES", "SCALAR_STRESS"})
    monkeypatch.setattr(les_fast, "_storm_nest", lambda cfg: True)
    monkeypatch.setattr(arwen_plus, "les_child", lambda cfg: True)
    monkeypatch.setattr(les_mixing, "_eligible", lambda cfg: True)
    monkeypatch.setattr(dycore, "is_strict", lambda: False)
    monkeypatch.setattr(dycore, "WRF_EXACT", False)
    monkeypatch.setattr(dycore._ad_seams, "HANDLER", None)
    monkeypatch.setattr(dycore._launch_observer, "OBSERVER", None)
    launch = Mock()
    monkeypatch.setattr(les_head, "_launch", launch)
    shape = (4, 7, 9)
    slots = {}

    def scratch(dims, name):
        if name not in slots:
            slots[name] = np.empty(dims, np.float32)
        assert slots[name].shape == dims
        return slots[name]

    cfg = SimpleNamespace(km_opt=2, diff_opt=2, mix_isotropic=1, use_theta_m=request.param,
                          bl_pbl_physics=0, damp_opt=3, tke_budget=0, mp_physics=18,
                          chem_mix2_off=False, tracer_mix2_off=False)
    state = SimpleNamespace(scratch=scratch, qv=np.empty(shape, np.float32),
                            phb=np.empty(5, np.float32), thb=np.empty(4, np.float32))
    return (state, cfg, np.empty(shape, np.float32), np.empty(shape, np.float32)), slots, launch


@pytest.mark.parametrize("borrow", (False, True))
def test_head_buffers(case, borrow):
    args, slots, launch = case
    state, cfg, km, kh = args
    tensors = tuple(np.empty_like(km) for _ in range(3)) if borrow else None
    got = dycore.launch_wrf_tke_km(*args, time_t=True, les_path=True, deformation=tensors)
    launch.assert_called_once()
    outputs = launch.call_args.args[2]
    assert all(a is b for a, b in zip(got, outputs[:3]))
    assert all(a.shape == km.shape for a in outputs)
    assert outputs[3:] == (km, kh, slots["smag_kmv"], slots["smag_khv"], slots["smag_rtke"])
    assert "diff6_x" not in slots and "smag_mut" not in slots
    if borrow:
        assert got is tensors
        assert len(slots) == 3
    else:
        for tensor, slot in zip(got, ("smag_rw", "smag_ru", "smag_rv")):
            assert tensor.ctypes.data == slots[slot].ctypes.data
            assert tensor.size < slots[slot].size


@pytest.mark.parametrize("part", ("HEAD", "ROUTES", "SCALAR_STRESS", "FAST"))
def test_head_veto(case, monkeypatch, part):
    args, slots, launch = case
    monkeypatch.setenv("GPUWM_LES_" + part, "0")
    assert les_head.closure(*args) is None
    launch.assert_not_called()
    assert not slots


def test_head_exclusions(case, monkeypatch):
    args, slots, launch = case
    state, cfg, km, kh = args
    for key, value in (("km_opt", 3), ("diff_opt", 1), ("mix_isotropic", 0), ("damp_opt", 1),
                       ("mp_physics", 28), ("use_theta_m", 2), ("tke_budget", 1),
                       ("bl_pbl_physics", 1)):
        with monkeypatch.context() as m:
            m.setattr(cfg, key, value)
            assert les_head.closure(*args) is None
    with moist_n2_mutation.forced_dry_branch():
        assert les_head.closure(*args) is None
    with monkeypatch.context() as m:
        m.setattr(les_mixing, "_eligible", lambda cfg: False)
        assert les_head.closure(*args) is None
    for key, value in (("_moving_frame_velocity", (2., -1.)), ("qv", None),
                       ("thb", km[0]), ("phb", kh[0])):
        with monkeypatch.context() as m:
            m.setattr(state, key, value, raising=False)
            assert les_head.closure(*args) is None
    assert not slots
    for bad in (km[:, :, ::-1], km[1:], km.astype("f8")):
        assert les_head.closure(*args, deformation=(bad, km, kh)) is None
    launch.assert_not_called()


@pytest.mark.parametrize("sx,sy", les_head._TILES)
def test_head_theta_modules(monkeypatch, sx, sy):
    monkeypatch.setattr("cupy.cuda.Device", lambda *_: SimpleNamespace(id=0))     # holds without a card too
    compile_source = Mock(side_effect=[Mock(), Mock()])
    monkeypatch.setattr(kernels, "compile_diffusion_source", compile_source)
    monkeypatch.setattr(dycore, "_wrf_smag_grid_args", lambda *args, **kwargs: ())
    monkeypatch.setattr(dycore, "_tke_surface", lambda *args: ())
    field = np.empty((4, 7, 9), np.float32)
    state = SimpleNamespace(thp0=field, thb=field, phb=field, alt=field, p=field, tke0=field,
                            mub2d=field[0], mup0=field[0], c1h=field[:, 0, 0], c2h=field[:, 0, 0])
    cfg = SimpleNamespace(isfflx=1, c_k=.13, dt=.55, mix_upper_bound=.1,
                          tke_drag_coefficient=0., tke_heat_flux=0.)
    les_head._module.cache_clear()
    try:
        for mode in (1, 0, 1, 0):
            cfg.use_theta_m = mode
            les_head._launch(state, cfg, (field,) * 8, sx, sy)
        assert compile_source.call_count == 2
        moist, dry = (call.args for call in compile_source.call_args_list)
        assert moist[1] == f"gpuwm.core.les_head_{sx}_{sy}"
        assert dry[1] == moist[1] + "_dry"
        assert dry[2] == moist[2] == kernels.DIFFUSION_OPTIONS
        assert moist[0] == (les_mixing._grid_source()
                            + f"\nconstexpr int sx = {sx}, sy = {sy};\n" + les_head._CUDA)
        assert "real th = ADD(base,perturbation);" in dry[0]
        assert dry[0] == moist[0].replace("DIV(ADD(base,perturbation),FMA(RVOVRD,vapor,1.f))",
                                          "ADD(base,perturbation)")
    finally:
        les_head._module.cache_clear()


def test_head_dispatch(case, monkeypatch):
    args, _, launch = case

    class Ordinary(Exception):
        pass

    monkeypatch.setattr(dycore, "_tke_deformation", Mock(side_effect=Ordinary))
    attempt = Mock(return_value=None)
    monkeypatch.setattr(les_head, "closure", attempt)
    for opts in (dict(time_t=False, les_path=True), dict(time_t=True)):
        with pytest.raises(Ordinary):
            dycore.launch_wrf_tke_km(*args, **opts)
    for module, name, value in ((dycore._ad_seams, "HANDLER", object()),
                                (dycore._launch_observer, "OBSERVER", object()),
                                (dycore, "WRF_EXACT", True), (dycore, "is_strict", lambda: True)):
        with monkeypatch.context() as m, pytest.raises(Ordinary):
            m.setattr(module, name, value)
            dycore.launch_wrf_tke_km(*args, time_t=True, les_path=True)
    attempt.assert_not_called()
    with pytest.raises(Ordinary):
        dycore.launch_wrf_tke_km(*args, time_t=True, les_path=True)
    attempt.assert_called_once_with(*args, deformation=None)
    launch.assert_not_called()


@pytest.mark.parametrize("sx,sy", les_head._TILES)
def test_head_tiles(sx, sy):
    sizes = (*range(7, 71), 324, 405, 450, 460)
    # The ownership mask and the four corners are products of the two axes.
    for extent in sizes:
        bx, by, bz = les_head._grid((4, extent, extent), sx, sy)
        assert bz == 1
        for blocks, width in ((bx, sx), (by, sy)):
            hits = [0] * extent
            for block in range(blocks):
                origin = block * (width - 2) - 1
                faces = [max(0, min(origin + t, extent - 1)) for t in range(width)]
                winds = [max(0, min(origin + t, extent)) for t in range(width)]
                for t in range(1, width - 1):
                    cell = origin + t
                    if cell < extent:
                        hits[cell] += 1
                        assert faces[t] == cell
                        assert faces[t + (cell == 0)] == max(cell, 1)
                        assert winds[t:t+2] == [cell, cell+1]
                        if 0 < cell < extent - 1:
                            assert faces[t+1] == cell + 1
            assert hits == [1] * extent
    for nx in sizes:
        for ny in sizes:
            grid = les_head._grid((128, ny, nx), sx, sy)
            assert grid == ((nx - 1) // (sx - 2) + 1, (ny - 1) // (sy - 2) + 1, 1)
