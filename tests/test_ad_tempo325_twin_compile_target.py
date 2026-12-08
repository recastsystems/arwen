"""Which compiler build the binary32 TEMPO v3.2.5 twin (GPUWM_GFS_V17_ANALYTICAL_AD=1) gets on which card.

Breakage these tests prevent (8 Dec 2026, RTX 5090, compute capability 12.0, NVRTC 12.9.86 from cupy-cuda12x): NVRTC
12.9 builds the twin's reverse wrong for compute capability 12.x.  Its stage-A pointwise reverse
(tempo_f32_stage_a_ad_p0_df3) parts from the same kernel built by NVRTC 13.5 by 4.6e-4 in one call on the same
inputs, and the reverse misses the twin's own tangent by up to 4.0e-3 (dot test on the 30,120 columns of a 3 km
start; gpuwm-hex tests/test_ad_compiled_tempo_fast_gpu.py failed 9 of 24 there).  NVRTC 12.9 for compute capability
8.9 and NVRTC 13.5 for 12.0 pass.  Built as compute_89 PTX through the driver, NVRTC 12.9 on the 12.0 card passes
24 of 24.  The card check is that test file under cupy-cuda12x on a compute capability 12.x card.
"""
from __future__ import annotations

import inspect

import pytest

PTX = b".version 8.8\n.target sm_89\n" + bytes(1)


@pytest.mark.parametrize("cc", ["120", "121", 120])
@pytest.mark.parametrize("ver", [(12, 9), (12, 8), (12, 0)])
def test_nvrtc_12_on_a_cc_12_card_builds_the_twin_as_compute_89_ptx(ver, cc):
    from gpuwm.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    assert TF.twin_compile_target(ver, cc) == "compute_89" == TF.TWIN_PTX_ARCH


@pytest.mark.parametrize("ver,cc", [((12, 9), "89"), ((12, 9), "90"), ((12, 9), "86"), ((12, 9), "100"),
                                    ((13, 5), "120"), ((13, 0), "121"), ((13, 5), "89"), ((14, 0), "120")])
def test_every_other_pair_keeps_cupys_own_build(ver, cc):
    from gpuwm.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    assert TF.twin_compile_target(ver, cc) is None


def test_the_twin_builds_its_module_through_the_rule():
    from gpuwm.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    src = inspect.getsource(TF.Tempo325AnalyticalF32Twin.__init__)
    assert "twin_compile_target(cp.cuda.nvrtc.getVersion(), cp.cuda.Device().compute_capability)" in src
    assert "load_twin_module(self.source, opts, self.compile_target)" in src
    assert "cp.RawModule(" not in src


class _FakeModule:
    def __init__(self, error=None, **kw):
        self.kw, self.error, self.asked = kw, error, []

    def get_function(self, name):
        self.asked.append(name)
        if self.error is not None:
            raise self.error
        return name


def _fake_nvrtc(monkeypatch, tmp_path, seen):
    from cupy.cuda import nvrtc
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(nvrtc, "getVersion", lambda: (12, 9))
    monkeypatch.setattr(nvrtc, "createProgram", lambda src, name, a, b: ("prog", src))
    monkeypatch.setattr(nvrtc, "compileProgram", lambda prog, opts: seen.setdefault("opts", list(opts)))
    monkeypatch.setattr(nvrtc, "getPTX", lambda prog: PTX)
    monkeypatch.setattr(nvrtc, "destroyProgram", lambda prog: None)


def test_the_ptx_route_compiles_for_the_virtual_architecture(monkeypatch, tmp_path):
    """The PTX route asks NVRTC for -arch=compute_89, writes the PTX without its terminator and loads it by path; the
    card route is CuPy's own build as before (no card needed: NVRTC and the loader are stood in for)."""
    cupy = pytest.importorskip("cupy")
    from gpuwm.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    seen = {}
    _fake_nvrtc(monkeypatch, tmp_path, seen)
    monkeypatch.setattr(cupy, "RawModule", lambda **kw: _FakeModule(**kw))
    out = TF.load_twin_module('extern "C" __global__ void k() {}', ("-std=c++17",), "compute_89")
    assert seen["opts"] == ["-std=c++17", "-arch=compute_89"]
    assert out.kw["path"].endswith(".ptx") and out.asked == ["tempo_f32_stage_a_fwd"]
    text = open(out.kw["path"]).read()
    assert text.startswith(".version") and chr(0) not in text
    out = TF.load_twin_module("src", ("-std=c++17",), None)
    assert out.kw == {"code": "src", "options": ("-std=c++17",)} and out.asked == []


def test_a_driver_that_cannot_read_the_ptx_is_refused_by_name(monkeypatch, tmp_path):
    cupy = pytest.importorskip("cupy")
    from gpuwm.ad.gfs_v17.analytical import tempo325_ad_fast as TF
    _fake_nvrtc(monkeypatch, tmp_path, {})

    class Err(Exception):
        pass

    monkeypatch.setattr(cupy.cuda.driver, "CUDADriverError", Err)
    monkeypatch.setattr(cupy, "RawModule", lambda **kw: _FakeModule(
        error=Err("CUDA_ERROR_UNSUPPORTED_PTX_VERSION: the provided PTX was compiled with an unsupported toolchain."),
        **kw))
    with pytest.raises(RuntimeError, match="cannot read PTX of NVRTC 12.9"):
        TF.load_twin_module("src", ("-std=c++17",), "compute_89")
