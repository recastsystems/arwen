"""Both unfused RUC callers must use the selected snowtemp kernel's argument list."""

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_cupy
from gpuwm.core import ruc_tier


@requires_cupy
@pytest.mark.parametrize("soil", [False, True], ids=["snowtemp", "snowsoil"])
@pytest.mark.parametrize("mode", ["plain", "books", "mosaic", "closure", "hail"])
def test_unfused_snow_temperature_arguments(monkeypatch, soil, mode):
    """Inspect real launch tuples before a missing argument can crash a process."""
    from gpuwm.core import regional_speed, ruc_gpu as gpu

    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.setenv(ruc_tier.SNOW_BOOKS_ENV, "0" if mode == "plain" else "1")

    # Run the two launchers on host arrays. Stop at snowtemp, without
    # invoking the CUDA runtime or reading a result from any earlier stage.
    class Arrays:
        cuda = SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0))

        def __getattr__(self, name):
            return getattr(np, name)

    monkeypatch.setattr(gpu, "cp", Arrays())
    monkeypatch.setattr(gpu, "_VALIDATION_ARRAYS", np)
    monkeypatch.setattr(gpu, "_device_tbq", lambda device: None)
    monkeypatch.setattr(gpu, "get_kernel", lambda *args: lambda *args: None)
    monkeypatch.setattr(gpu, "ruc_soil_properties_cuda",
                        lambda *a, **kw: SimpleNamespace(cap=None, thdif=None))
    monkeypatch.setattr(gpu, "ruc_transpiration_cuda",
                        lambda *a, **kw: SimpleNamespace(tranf=None, transum=None))

    calls = []

    class Captured(Exception):
        pass

    def kernel(name, nzs, **kwargs):
        def launch(grid, block, args):
            if name == "ruc_snow_temperature_step":
                calls.append(args)
                raise Captured
        return launch

    monkeypatch.setattr(gpu, "_ruc_kernel", kernel)
    profiles = gpu.RUC_SNOW_SOIL_PROFILE_INPUTS if soil else gpu.RUC_SNOW_TEMPERATURE_PROFILE_INPUTS
    columns = gpu.RUC_SNOW_SOIL_COLUMN_INPUTS if soil else gpu.RUC_SNOW_TEMPERATURE_COLUMN_INPUTS
    values = {k: np.ones((9, 3), np.float32) for k in profiles}
    values.update({k: np.ones(3, np.float32) for k in columns})
    values.update(psis=-1., cst=5., tsnav=6.)
    values["snowfrac"] = np.array([1., 1., .9], np.float32)
    if mode == "mosaic":
        values["_snow_cover"] = np.array([.2, .6, .9], np.float32)
        values["_snow_mosaic"] = np.array([True, True, False])

    if mode == "hail":
        monkeypatch.setenv(ruc_tier.GROUND_COVER_ENV, "0")
        values["_hail_columns"] = np.array([0., .125, 0.], np.float32)
    with (ruc_tier.ruc_snow_closure_scope(mode == "closure"),
          ruc_tier.ruc_hail_melt_scope(mode == "hail"), pytest.raises(Captured)):
        if soil:
            gpu.ruc_snow_soil_step_cuda(values, np.full(3, 10), nroot=4, delt=12., conflx=40.)
        else:
            gpu.ruc_snow_temperature_step_cuda(values, delt=12.)

    args, = calls
    assert isinstance(args[-1], np.int32) and args[-1] == 3
    assert len(args) == {"plain": 62, "books": 64, "mosaic": 64, "closure": 66, "hail": 68}[mode]
    if mode == "hail":
        np.testing.assert_array_equal(args[-4], values["_hail_columns"])
    if mode in ("books", "mosaic", "hail"):
        cover, mosaic = args[-3:-1]
        assert cover.dtype == np.float32 and cover.flags.c_contiguous
        assert mosaic.dtype == np.bool_ and mosaic.flags.c_contiguous
        np.testing.assert_array_equal(cover, values.get("_snow_cover", values["snowfrac"]))
        np.testing.assert_array_equal(mosaic, values.get("_snow_mosaic", np.zeros(3, bool)))
    if mode == "closure":
        np.testing.assert_array_equal(args[-5], np.full(3, 5.))
        np.testing.assert_array_equal(args[-4], np.full(3, 6.))
