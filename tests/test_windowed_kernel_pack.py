"""CPU checks for the engine wheel's compiler-bound pack and first-use notices."""
import base64
import hashlib
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

from gpuwm import kernel_aot as aot, numerics
from gpuwm.kernel_pack import binding_digest, write


IDENTITY = {"nvrtc": [13, 4], "nvrtc_package": "nvidia-cuda-nvrtc==13.4.92"}
SOURCE = 'extern "C" __global__ void window_test() {}'
OPTIONS = ("--std=c++17", *numerics.STRICT_CONTROLS)
IMAGE = b"\x7fELFtest-window"


def _image(source=SOURCE):
    row = aot.recipe(dict(route=aot.RAW_ROUTE, source=source, options=list(OPTIONS),
                          filename="window.cu", name_expressions=None))
    row.update(arch="sm_120", cubin_base64=base64.b64encode(IMAGE).decode(),
               cubin_sha256=hashlib.sha256(IMAGE).hexdigest(), name_mapping=None)
    return row


@pytest.fixture
def locations(monkeypatch, tmp_path):
    primary = tmp_path / "base" / "kernel-pack.json"
    startup = tmp_path / "startup"
    engine = tmp_path / "gpuwm" / "kernel-packs"
    monkeypatch.setattr(aot, "DEFAULT_PACK", primary)
    monkeypatch.setattr(aot, "_default_pack_path", lambda: primary)
    monkeypatch.setattr(aot, "_WINDOWED_DIR", engine)
    monkeypatch.setattr(aot, "_WARNED", set())
    monkeypatch.setattr(aot, "_COUNTS", threading.local())
    monkeypatch.setattr(aot, "_EVENTS", [])
    monkeypatch.setattr(numerics, "_mode", "strict")
    monkeypatch.setitem(sys.modules, "gpuwm_kernels_startup", SimpleNamespace(data_path=lambda: startup))
    for name in ("GPUWM_AOT", "GPUWM_AOT_PACK", "GPUWM_AOT_RECORD", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(name, raising=False)
    name = "windowed-" + binding_digest(IDENTITY) + ".json.xz"
    return engine / name, primary.parent / "kernel-packs" / name, startup / "kernel-packs" / name


def _compiler(monkeypatch):
    compiler = ModuleType("cupy.cuda.compiler")
    compiler._get_arch = lambda: "120"
    compiler._get_arch_for_options_for_nvrtc = lambda arch: ("-arch=sm_" + arch, "cubin")
    compiler._compile_using_nvrtc_no_warning = lambda *args, **kwargs: (b"compiled", None)
    compiler._compile_with_cache_cuda = compiler._compile_using_nvrtc_no_warning
    # The outer direct route misses and falls through to the raw selector.
    compiler.compile_using_nvrtc = lambda *a, **kw: compiler._compile_using_nvrtc_no_warning(*a, **kw)
    cp = ModuleType("cupy")
    cp.__file__ = "/engine/site-packages/cupy/__init__.py"
    cp.cuda = ModuleType("cupy.cuda")
    cp.cuda.compiler = compiler
    for mod in (cp, cp.cuda, compiler):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    aot.install(cp, pack=aot.Pack(identity=IDENTITY))
    return compiler


@pytest.mark.parametrize("index", [0, 1, 2], ids=["engine", "base", "startup"])
def test_windowed_exact_raw_hit_is_quiet(monkeypatch, locations, capsys, index):
    for path in locations[index:]:
        write(path, IDENTITY, [_image() if path == locations[index] else _image("other")])
    assert aot.unit_pack_path("windowed", IDENTITY) == locations[index]
    compiler = _compiler(monkeypatch)
    assert compiler.compile_using_nvrtc(SOURCE, OPTIONS, filename="window.cu") == (IMAGE, None)
    assert aot.bridge_counts() == {"aot": 1, "jit": 0}
    assert not capsys.readouterr().err


@pytest.mark.parametrize("change", ["text", "flags"])
def test_uncovered_kernel_compiles_and_names_source_once(monkeypatch, locations, capsys, change):
    write(locations[0], IDENTITY, [_image()])
    compiler = _compiler(monkeypatch)
    source = SOURCE + " " if change == "text" else SOURCE
    options = OPTIONS if change == "text" else (*OPTIONS, "-DFLAG=1")
    for _ in range(2):
        assert compiler.compile_using_nvrtc(source, options, filename="window.cu") == (b"compiled", None)
    assert aot.bridge_counts() == {"aot": 0, "jit": 2}
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1 and "window.cu" in lines[0] and aot.source_hash(source)[:16] in lines[0]
    assert "compile through NVRTC on first use" in lines[0]


@pytest.mark.parametrize("sdist", [True, False])
def test_no_matching_windowed_pack_keeps_other_images(monkeypatch, locations, capsys, sdist):
    write(aot.DEFAULT_PACK, IDENTITY, [_image("other")])
    if not sdist:
        other = {"nvrtc": [13, 2]}
        path = locations[0].with_name("windowed-" + binding_digest(other) + ".json.xz")
        write(path, other, [_image()])
    compiler = _compiler(monkeypatch)
    assert compiler.compile_using_nvrtc("other", OPTIONS, filename="window.cu") == (IMAGE, None)
    assert compiler.compile_using_nvrtc(SOURCE, OPTIONS, filename="window.cu") == (b"compiled", None)
    assert aot.bridge_counts() == {"aot": 1, "jit": 1}
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1 and IDENTITY["nvrtc_package"] in lines[0] and locations[0].name in lines[0]
    assert "compile through NVRTC on first use" in lines[0]


def test_engine_only_supplies_windowed_and_never_overrides_custom(monkeypatch, locations, tmp_path):
    engine = locations[0]
    write(engine, IDENTITY, [_image()])
    for family in ("gfdleta", "mskf", "firstrun"):
        engine.with_name(engine.name.replace("windowed", family)).touch()
        assert aot.unit_pack_path(family, IDENTITY).parent != engine.parent
    custom = tmp_path / "custom" / "kernel-pack.json"
    write(custom, IDENTITY, [_image("custom")])
    assert len(aot.Pack(custom, identity=IDENTITY).rows) == 1
    monkeypatch.setenv("GPUWM_AOT_PACK", str(custom))
    assert len(aot.Pack(identity=IDENTITY).rows) == 1
    monkeypatch.delenv("GPUWM_AOT_PACK")
    monkeypatch.setattr(aot, "DEFAULT_PACK", custom)
    assert len(aot.Pack(identity=IDENTITY).rows) == 1
    monkeypatch.setenv("GPUWM_AOT", "off")
    assert aot.Pack(identity=IDENTITY).reason == "aot_disabled"


@pytest.mark.parametrize("kind", ["missing", "wrong_binding"])
def test_no_usable_images_report_once_even_with_worker_credit(locations, capsys, kind):
    if kind == "wrong_binding":
        write(locations[0], {"nvrtc": [13, 2]}, [_image()])
        write(aot.DEFAULT_PACK, IDENTITY, [_image("other")])
    aot.Pack(identity=IDENTITY)
    aot.count_compile(SOURCE, "window.cu")
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1 and IDENTITY["nvrtc_package"] in lines[0] and locations[0].name in lines[0]
    assert "compile through NVRTC on first use" in lines[0]
