"""The cache must reproduce the ordinary converter on the engine's complete inputs."""

import numpy as np
import pytest


@pytest.mark.parametrize("unit", ["acoustic", "nssl2_driver_support", "advection", "sfclay", "dycore"])
def test_cached_kernel_source_is_the_ordinary_source(unit, tmp_path, monkeypatch):
    from gpuwm import fp32_source, fp32_source_cache
    from gpuwm.core.kernels import module_source, module_options

    text = module_source(unit)
    options = module_options(unit)
    expected, report = fp32_source.rewrite_report(text, options)
    monkeypatch.delenv("CUPY_CACHE_IN_MEMORY", raising=False)
    monkeypatch.setenv("GPUWM_SOURCE_CACHE_DIR", str(tmp_path))
    cold, cold_report = fp32_source_cache.rewrite(text, options)
    if fp32_source.needs_rewrite(text):
        assert expected != text
        assert len(list(tmp_path.glob("*.source"))) == 1
    else:
        assert not list(tmp_path.iterdir())

    def no_second_pass(*args):
        pytest.fail("the identical request did not reuse the cached transformation")

    monkeypatch.setattr(fp32_source, "rewrite_report", no_second_pass)
    warm, warm_report = fp32_source_cache.rewrite(text, options)
    for source, details in ((cold, cold_report), (warm, warm_report)):
        assert np.array_equal(np.frombuffer(source.encode(), np.uint8),
                              np.frombuffer(expected.encode(), np.uint8))
        assert details == report
    print(unit, len(expected.encode()), "bytes", sorted(report))


def _compare_conversion(source, options=()):
    from gpuwm import fp32_source, fp32_source_cache

    ordinary, metadata = fp32_source.rewrite_report(source, options)
    actual, report = fp32_source_cache.rewrite(source, options)
    np.testing.assert_array_equal(np.frombuffer(actual.encode(), np.uint8),
                                  np.frombuffer(ordinary.encode(), np.uint8))
    assert report == metadata
    return actual, report


def test_cache_fallbacks_and_header_identity(tmp_path, monkeypatch):
    """A miss, an invalid entry or a failed publish must preserve the whole conversion."""
    import sys
    from gpuwm import fp32_source, fp32_source_cache as cache
    from gpuwm.core.kernels import module_source

    unit = module_source("nssl2_driver_support")
    directory = tmp_path / "sources"
    monkeypatch.delenv("CUPY_CACHE_IN_MEMORY", raising=False)
    monkeypatch.delenv("GPUWM_SOURCE_CACHE_DIR", raising=False)
    with monkeypatch.context() as no_compiler:
        no_compiler.delitem(sys.modules, "cupy.cuda.compiler", raising=False)
        assert cache._directory() is None
        _compare_conversion(unit)
    monkeypatch.setenv("GPUWM_SOURCE_CACHE_DIR", "")
    assert cache._directory() is None
    _compare_conversion(unit)
    monkeypatch.setenv("GPUWM_SOURCE_CACHE_DIR", str(directory))
    with monkeypatch.context() as memory:
        memory.setenv("CUPY_CACHE_IN_MEMORY", "1")
        assert cache._directory() is None
        _compare_conversion(unit)
    assert not directory.exists()

    options = ("-I", str(tmp_path))
    (tmp_path / "outer.h").write_text('#include "inner.h"\n')
    inner = tmp_path / "inner.h"
    source = '#include "outer.h"\n' + unit
    inner.write_text("const double sample = 1.25;\n")
    first = _compare_conversion(source, options)
    entry, = directory.glob("*.source")
    original = entry.read_bytes()
    for damaged in (b"", original[:-1], original[:-1] + bytes([original[-1] ^ 1])):
        entry.write_bytes(damaged)
        assert _compare_conversion(source, options) == first
        assert entry.read_bytes() == original

    # The outer file checksum alone cannot validate the inner JSON schema.
    identity = cache._identity(fp32_source.expand_includes(source, options))
    for payload in ("not JSON", '["missing rewrite prelude", {}]', '["x", []]'):
        assert cache.storage._write_entry(entry, identity, payload, None)
        assert _compare_conversion(source, options) == first
        assert entry.read_bytes() == original

    inner.write_text("const double sample = 2.5;\n")
    assert _compare_conversion(source, options) != first
    assert len(list(directory.glob("*.source"))) == 2
    # Even a privileged test process cannot use a regular file as a directory.
    blocked = tmp_path / "blocked"
    blocked.write_bytes(b"unchanged")
    monkeypatch.setenv("GPUWM_SOURCE_CACHE_DIR", str(blocked))
    _compare_conversion(unit)
    assert blocked.read_bytes() == b"unchanged"


def test_cache_preserves_process_specific_struct_report(tmp_path, monkeypatch):
    monkeypatch.delenv("CUPY_CACHE_IN_MEMORY", raising=False)
    monkeypatch.setenv("GPUWM_SOURCE_CACHE_DIR", str(tmp_path))
    source = """
    struct Left { double x; };
    struct Right { double x; };
    extern "C" __global__ void accumulate(Left l, Right r, double *out) {
        out[0] = l.x + r.x;
    }
    """
    for _ in range(2):
        _, report = _compare_conversion(source)
        assert set(report["w64_structs"]) == {"Left", "Right"}
        assert not list(tmp_path.iterdir())


def test_default_cache_and_exception_paths(tmp_path, monkeypatch):
    """Exercise directory selection and failure recovery without initializing CUDA."""
    import sys
    from types import SimpleNamespace
    from gpuwm import fp32_source, fp32_source_cache as cache
    from gpuwm.core.kernels import module_source

    source = module_source("sfclay")
    monkeypatch.delenv("GPUWM_SOURCE_CACHE_DIR", raising=False)
    monkeypatch.delenv("CUPY_CACHE_IN_MEMORY", raising=False)
    monkeypatch.setitem(sys.modules, "cupy.cuda.compiler", SimpleNamespace())
    assert cache._directory() is None
    _compare_conversion(source)
    compiler = SimpleNamespace(get_cache_dir=lambda: str(tmp_path))
    monkeypatch.setitem(sys.modules, "cupy.cuda.compiler", compiler)
    path = tmp_path / "gpuwm-source"
    assert cache._directory() == path

    with monkeypatch.context() as failed_identity:
        failed_identity.setattr(fp32_source, "__file__", str(tmp_path / "missing.py"))
        _compare_conversion(source)
        assert not path.exists()

    def no_storage(*args):
        raise MemoryError

    with monkeypatch.context() as failed_io:
        failed_io.setattr(cache.storage, "_read_entry", no_storage)
        failed_io.setattr(cache.storage, "_write_entry", no_storage)
        _compare_conversion(source)
        assert not path.exists()
    _compare_conversion(source)
    assert len(list(path.glob("*.source"))) == 1
