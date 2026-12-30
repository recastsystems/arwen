"""The automatic toolkit directory must agree at lookup, disk key and compile."""
from importlib import metadata
from types import SimpleNamespace

import pytest

from gpuwm import kernel_aot as aot
from gpuwm.kernel_dependencies import include_tree_dependencies


@pytest.mark.parametrize("major,package,relative", [
    (12, "nvidia-cuda-runtime-cu12", "nvidia/cuda_runtime/include"),
    (13, "nvidia-cuda-runtime", "nvidia/cu13/include"),
])
@pytest.mark.parametrize("discovery", ["CUDA_HOME", "CUDA_PATH", "PATH", "none", "older"])
def test_runtime_headers(tmp_path, monkeypatch, major, package, relative, discovery):
    site, toolkit = tmp_path / "wheel", tmp_path / discovery
    wheel = site / relative
    wheel.mkdir(parents=True)
    (wheel / "cuda_runtime.h").write_text("runtime")
    (wheel / "cuda_fp16.h").write_text("fp16")

    def dist(name):
        assert name == package
        return SimpleNamespace(version=f"{major}.1", locate_file=site.joinpath)

    monkeypatch.setattr(metadata, "distribution", dist)
    automatic = wheel if discovery == "none" else toolkit
    core = SimpleNamespace(add_runtime_include_dirs=lambda opts: opts + ("-I" + str(automatic),))
    compiler = SimpleNamespace(_core=core, _get_nvrtc_version=lambda: (major, 1))
    explicit = ("-DKEEP", "-I" + str(tmp_path / "explicit"))
    aot._install_runtime_headers(compiler)
    aot._install_runtime_headers(compiler)
    assert core.add_runtime_include_dirs(explicit) == explicit + ("-I" + str(wheel),)
    opts = core.add_runtime_include_dirs(())
    assert aot.portable_options(opts, roots=(str(site),)) == ["-I@SITE@/" + relative]
    before = include_tree_dependencies(opts, {})
    (wheel / "cuda_runtime.h").write_text("changed")
    assert include_tree_dependencies(opts, {}) != before


def test_no_runtime_wheel_keeps_discovery(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(aot, "_WARNED", set())

    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "distribution", missing)
    original = lambda opts: opts + ("-I" + str(tmp_path),)
    core = SimpleNamespace(add_runtime_include_dirs=original)
    compiler = SimpleNamespace(_core=core, _get_nvrtc_version=lambda: (13, 4))
    for _ in range(2):
        aot._install_runtime_headers(compiler)
    assert core.add_runtime_include_dirs is original
    assert capsys.readouterr().err.count("runtime wheel headers unavailable") == 1


def test_wrong_or_incomplete_runtime(tmp_path, monkeypatch):
    fake = SimpleNamespace(version="12.9", locate_file=tmp_path.joinpath)
    monkeypatch.setattr(metadata, "distribution", lambda name: fake)
    assert aot._runtime_headers(13) is None
    fake.version = "13.4"
    assert aot._runtime_headers(13) is None


def _toolkit(root, version):
    folder = root / "include"
    folder.mkdir(parents=True)
    (folder / "cuda_fp16.h").write_text("fp16")
    (folder / "cuda_runtime_api.h").write_text(f"/** text */\n#define CUDART_VERSION  {version}\n")
    return folder


@pytest.fixture
def mixed(tmp_path, monkeypatch):
    """``mixed(compiler, headers, beside)``: no runtime wheel, CuPy finds a toolkit of version ``headers`` (None: no
    toolkit), and the compiler's library lies in a toolkit of version ``beside`` (None: in a folder without headers)."""
    from gpuwm.certify import compile_platform

    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "distribution", missing)
    monkeypatch.setattr(aot, "_WARNED", set())
    monkeypatch.setattr(aot, "_OTHER_HEADERS", None)

    def make(major, headers, beside=None):
        found = _toolkit(tmp_path / "found", headers) if headers else None
        home = tmp_path / "compiler"
        own = _toolkit(home, beside) if beside else None
        (home / "lib64").mkdir(parents=True, exist_ok=True)
        library = home / "lib64" / f"libnvrtc.so.{major}"
        library.write_bytes(b"")
        monkeypatch.setattr(compile_platform, "_loaded_library_path", lambda: str(library))

        def discover(options):
            if found is None:
                raise RuntimeError("Failed to find CUDA headers.")
            return tuple(options) + ("-I" + str(found),)

        core = SimpleNamespace(add_runtime_include_dirs=discover)
        aot._install_runtime_headers(SimpleNamespace(_core=core, _get_nvrtc_version=lambda: (major, 9)))
        return core.add_runtime_include_dirs, found, own
    return make


@pytest.mark.parametrize("major,headers,other", [(12, 13040, 13), (13, 12090, 12)])
def test_headers_of_another_cuda_are_named_with_the_command(mixed, major, headers, other):
    taken, found, _own = mixed(major, headers)
    assert taken(()) == ("-I" + str(found),)
    said = aot.other_headers()
    assert f"version {major}.9" in said and f"version {other} ({found})" in said
    assert said.endswith(f'pip install "cupy-cuda{major}x[ctk]"') and "\n" not in said


@pytest.mark.parametrize("major,headers", [(12, 13040), (13, 12090), (12, None)])
def test_the_compilers_own_toolkit_gives_the_headers(mixed, major, headers):
    taken, _found, own = mixed(major, headers, beside=major * 1000 + 40)
    assert taken(("-DKEEP",)) == ("-DKEEP", "-I" + str(own)) and aot.other_headers() is None


@pytest.mark.parametrize("headers", [12080, 12090])
def test_a_toolkit_of_the_same_cuda_stays_as_cupy_found_it(mixed, headers):
    taken, found, _own = mixed(12, headers, beside=12090)
    assert taken(()) == ("-I" + str(found),) and aot.other_headers() is None


@pytest.mark.parametrize("said", [None, 'other headers. pip install "cupy-cuda12x[ctk]"'])
def test_the_first_compile_error_names_the_other_headers(monkeypatch, said):
    class CompileException(Exception):
        def __init__(self, text):
            super().__init__()
            self._msg = text

        def __str__(self):
            return self._msg

    def fails(source, *args):
        raise CompileException("cuda_fp8.hpp(2063): error")

    monkeypatch.setattr(aot, "_OTHER_HEADERS", said)
    compiler = SimpleNamespace(_compile_using_nvrtc_no_warning=fails)
    aot._install_compile_counter(compiler)
    with pytest.raises(CompileException) as caught:
        compiler._compile_using_nvrtc_no_warning("text")
    assert str(caught.value) == (f"{said}\n" if said else "") + "cuda_fp8.hpp(2063): error"


@pytest.mark.parametrize("own", [False, True])
def test_an_install_without_ready_kernels_gets_the_headers_too(monkeypatch, own):
    """No pack was built with the compiler of a system toolkit, and that is where the versions meet."""
    compiler = pytest.importorskip("cupy.cuda.compiler")
    said, asked = "other headers. pip install it", []
    monkeypatch.setattr(aot, "cache_compiler_banner", lambda pack: None)
    monkeypatch.setattr(aot, "cupy_header_route", lambda *route: True)
    monkeypatch.setattr(aot, "_OTHER_HEADERS", None if own else said)
    monkeypatch.setattr(aot, "_install_runtime_headers", lambda c, packs=True: asked.append((c, packs)))
    monkeypatch.setattr(aot, "_install_compile_counter", lambda c: asked.append(c))
    before = compiler._compile_with_cache_cuda
    aot._bridge(None, SimpleNamespace(rows=(), awaits=False))
    assert asked == [(compiler, False)] + ([] if own else [compiler])
    assert compiler._compile_with_cache_cuda is before
