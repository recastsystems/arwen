"""Validate first-window source predictions without a device or a compiler."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

if __name__ != "__main__":
    from conftest import requires_cupy
else:                                   # test_first_window_without_device starts this file as a program
    def requires_cupy(test):
        return test


def _cfg():
    return SimpleNamespace(nz=49, moist=True, specified=True, spec_zone=1,
                           open_x=False, open_y=False, nested=False, rk_ord=3,
                           mp_physics=8, use_theta_m=1, diff_opt=1, km_opt=4,
                           diff_6th_opt=2, moist_adv_opt=1, scalar_adv_opt=1,
                           h_sca_adv_order=5, v_sca_adv_order=3)


def test_protected_dynamics_make_no_requests(monkeypatch):
    from gpuwm.early_dynamics import requests
    for key, value in (("GPUWM_WRF_EXACT", "1"), ("GPUWM_NUMERICS", "strict"),
                       ("GPUWM_FAST_DEFAULTS", "0")):
        with monkeypatch.context() as m:
            m.setenv("GPUWM_FAST_DEFAULTS", "1")
            m.setenv("GPUWM_NUMERICS", "fast")
            m.delenv("GPUWM_WRF_EXACT", raising=False)
            m.setenv(key, value)
            assert not list(requests(None, _cfg(), (49, 274, 199)))


def _check_sources():
    from gpuwm.early_dynamics import requests
    from gpuwm.early_physics import final_request
    from gpuwm.core import kernels, rk_stage_fused
    from gpuwm import kernel_plan

    cfg = _cfg()
    def collect(shape):
        rows = list(requests(None, cfg, shape))
        values = {label: (source, options, filename, route)
                  for label, source, options, filename, route in rows}
        assert len(rows) == len(values)
        return values

    early = collect(None)
    shape = (49, 274, 199)
    window = collect(shape)
    changed = collect((49, 274, 221))
    assert len(window) == 24
    assert len(early) == 19
    assert all(window[name] == value == changed[name] for name, value in early.items())
    # The boundary ring, the wind launch and the relaxation take the grid as
    # arguments: their texts are asked for before the window is known.
    assert early["acoustic"] == final_request(
        "acoustic", kernels.module_source("acoustic"), kernels.module_options("acoustic"), None, "cupy")[1:]
    assert "constexpr int nz" not in early["acoustic_uv_substep"][0]
    assert "lbc_state" not in window and "advance_w_phi_msf" not in window
    assert not collect((48, 274, 199))
    label = "rk_stage_r3_wide_49_274_199_stage_a"
    assert window[label] == final_request(
        label, rk_stage_fused.source(shape, True, True),
        rk_stage_fused._ORDERED, label + ".cu", "direct")[1:]
    assert "--fmad=false" in window[label][1]
    coordinate = [entry for entry in window if entry.startswith("coordinate_filter_dry[1,0]")]
    assert len(coordinate) == 1 and "--ftz=false" in window[coordinate[0]][1], coordinate
    keys = []
    for unit in ("4,note0", "4,band1", "1,rolling", "4,rolling", "3,rolling"):
        src, opts, filename, route = window[f"scalar_pack[{unit}]"]
        assert route == "direct" and f"-DPACK_N={unit[0]}" in opts
        assert filename == f"scalar_pack[{unit}].cu"
        keys.append(kernel_plan._key(dict(
            source=src, options=opts, filename=filename, arch="device",
            name_expressions=None, cache_in_memory=False, method=None)))
    assert len(set(keys)) == 5
    cfg.nested = True
    assert not collect(shape)


@requires_cupy
def test_first_window_without_device():
    # The numerics mode and driver visibility must be fixed before imports.
    import gpuwm
    path = Path(__file__).resolve()
    env = dict(os.environ)
    for key in tuple(env):
        if key.startswith(("GPUWM_", "ARWEN_PLUS", "CUPY_")):
            del env[key]
    env.update(PYTHONPATH=str(Path(gpuwm.__file__).resolve().parents[1]), CUDA_VISIBLE_DEVICES="-1",
               GPUWM_NO_LOCAL_GPU="1", GPUWM_KERNEL_IMAGES_FETCH="0",
               GPUWM_OFFLINE="1", GPUWM_FETCH_STORE="off", ARWEN_PLUS="1",
               GPUWM_FAST_DEFAULTS="1", GPUWM_FWD_SPEED_ALL="1", GPUWM_NUMERICS="fast")
    subprocess.run([sys.executable, "-P", str(path)], env=env, check=True)


if __name__ == "__main__":
    _check_sources()
