"""GPUWM_KERNEL_RECORD: what a run asks the compiler for, recorded on every door, also when a pack or a cache answers."""
import json
import os

import pytest

pytest.importorskip("cupy")


@pytest.fixture
def compiler(monkeypatch, tmp_path):
    from cupy.cuda import compiler
    from gpuwm import kernel_prebuild, nvrtc_ptx_cache
    asked = []

    def _compile_with_cache_cuda(source, options=(), arch=None, cache_dir=None, extra_source=None, backend="nvrtc"):
        asked.append(source)
        return "module of " + source
    monkeypatch.setattr(compiler, "_compile_with_cache_cuda", _compile_with_cache_cuda)
    monkeypatch.setattr(nvrtc_ptx_cache, "compile_using_nvrtc", nvrtc_ptx_cache.compile_using_nvrtc)
    monkeypatch.setattr(kernel_prebuild, "_SEEN", set())
    monkeypatch.setenv("GPUWM_KERNEL_RECORD", str(tmp_path / "ask-{pid}.jsonl"))
    compiler_asked = asked
    return compiler, compiler_asked, tmp_path / f"ask-{os.getpid()}.jsonl"


def sources(path):
    return [json.loads(line)["source"] for line in path.read_text().splitlines()]


def test_a_kernel_that_a_pack_answers_is_recorded_too(compiler):
    """THE BREAKAGE: the recorder stood below the packs' bridge on the one door that had it, so the record of a run with
    ready kernels lacked exactly those; a list of kernels nobody asks for, made from it, would have named them."""
    from gpuwm.kernel_prebuild import install_recorder
    compiler, asked, path = compiler
    assert install_recorder()
    below = compiler._compile_with_cache_cuda

    def bridge(source, options=(), **rest):
        return "ready " + source if source == "in a pack" else below(source, options, **rest)
    compiler._compile_with_cache_cuda = bridge
    assert install_recorder()
    outside = compiler._compile_with_cache_cuda
    assert install_recorder() and compiler._compile_with_cache_cuda is outside
    assert outside("in a pack", ("-O3",)) == "ready in a pack"
    assert outside("not in a pack", ("-O3",)) == "module of not in a pack"
    assert outside("not in a pack", ("-O3",)) == "module of not in a pack"
    assert asked == ["not in a pack"] * 2
    assert sources(path) == ["in a pack", "not in a pack"]


def test_setting_up_the_ready_kernels_starts_the_record(compiler, monkeypatch):
    """Every door sets up its ready kernels in ``kernel_aot.install``; two doors of six recorded before."""
    from gpuwm import hip_backend, kernel_aot
    compiler, _asked, path = compiler
    monkeypatch.setattr(hip_backend, "active", lambda: False)
    monkeypatch.setattr(kernel_aot, "_bridge", lambda cp, pack: None)
    monkeypatch.setattr(kernel_aot, "_raw_bridge", lambda cp, pack: None)
    monkeypatch.delenv("GPUWM_AOT_RECORD", raising=False)
    kernel_aot.install(object(), pack=object())
    compiler._compile_with_cache_cuda("a kernel", ())
    assert sources(path) == ["a kernel"]


def test_a_run_that_sets_nothing_records_nothing(compiler, monkeypatch):
    from gpuwm.kernel_prebuild import install_recorder
    compiler, _asked, _path = compiler
    monkeypatch.delenv("GPUWM_KERNEL_RECORD")
    before = compiler._compile_with_cache_cuda
    assert install_recorder() is False and compiler._compile_with_cache_cuda is before
