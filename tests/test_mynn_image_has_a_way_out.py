"""A MYNN kernel image that the driver refuses is not the end of the run.  No card.

THE BREAKAGE THIS PREVENTS: the shipped images of MYNN 4.7.1 and 4.8.0 come from the CUDA 13 compiler.  As soon as they
matched the text of a plain run they were loaded without a way out, and a driver that does not take them would have stopped
the run at its first MYNN call, where the version before compiled the text and ran."""
import hashlib
import importlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

MODULES = {"wrf_471": "gpuwm.core.mynn471_gpu", "wrf_480": "gpuwm.core.mynn480_gpu"}
OWN = b"compiled on this machine"


class Refused(RuntimeError):
    def __init__(self, status):
        super().__init__(f"status {status}")
        self.status = status


@pytest.fixture(params=sorted(MODULES))
def route(request, monkeypatch, tmp_path):
    """The image route with a stand-in for the card: ``refuses`` is the status with which it turns away every image but OWN."""
    from gpuwm import fp32, numerics, nvrtc_ptx_cache
    from gpuwm.core import device_cache, mynn_image
    module = importlib.import_module(MODULES[request.param])
    card = SimpleNamespace(refuses=None, loaded=[], compiled=[], module=module, version=request.param)

    class Module:
        def load(self, raw):
            if card.refuses is not None and raw != OWN:
                raise Refused(card.refuses)
            self.raw = raw
            card.loaded.append(raw)

        def get_function(self, name):
            return self.raw, name

    class Device:
        compute_capability = "120"
        id = 0

        def __init__(self, *_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    cuda = SimpleNamespace(Device=Device, function=SimpleNamespace(Module=Module), driver=SimpleNamespace(CUDADriverError=Refused))
    monkeypatch.setattr(device_cache, "_install_prebuilt_images", lambda: None)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(nvrtc_ptx_cache, "compile_using_nvrtc", lambda text, *a, **k: (card.compiled.append(text) or OWN, None))
    monkeypatch.setattr(mynn_image, "_SAID", set())

    def strict(on):
        monkeypatch.setattr(numerics, "is_strict", lambda *a, **k: on)
        monkeypatch.setattr(fp32, "_plain", lambda *a, **k: not on)
        module.image.cache_clear()
    card.strict = strict
    strict(False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    module.image.cache_clear()
    yield card
    module.image.cache_clear()


def _raw(got):
    functions = got[1]
    return (functions if isinstance(functions[0], bytes) else functions[0])[0]


def _held(module, nz=49):
    """The checksums of the texts the shipped images of this level count were built from."""
    return {json.loads(p.read_text())["source_sha256"] for p in (module.DATA / "images").glob(f"sm_120-nz{nz}-*.json")}


@pytest.mark.parametrize("exact", (False, True))
def test_a_shipped_image_the_driver_takes_is_used(route, exact):
    route.strict(exact)
    raw = _raw(route.module.image(49, 0, exact))
    assert raw in {p.read_bytes() for p in (route.module.DATA / "images").glob("sm_120-nz49-*.cubin")}
    assert not route.compiled


@pytest.mark.parametrize("status", (200, 209, 300))
def test_a_shipped_image_the_driver_refuses_is_named_once_and_compiled(route, status, capfd):
    route.refuses = status
    for device in (0, 1):
        assert _raw(route.module.image(49, device, False)) == OWN
    assert len(route.compiled) == 2
    assert {hashlib.sha256(text.encode()).hexdigest() for text in route.compiled} <= _held(route.module), "another text was compiled"
    said = [line for line in capfd.readouterr().err.splitlines() if "does not take" in line]
    assert len(said) == 1 and "shipped kernel image sm_120-nz49-fast-" in said[0] and f"status {status}" in said[0]


def _with_nvcc(route, monkeypatch, run):
    monkeypatch.setattr(route.module.shutil, "which", lambda name: sys.executable)
    monkeypatch.setattr(route.module, "subprocess", SimpleNamespace(run=run, CalledProcessError=subprocess.CalledProcessError))


def test_an_image_of_the_own_cache_has_the_same_way_out(route, monkeypatch, capfd):
    def nvcc(command, check):
        with open(command[command.index("-o") + 1], "wb") as out:
            out.write(b"an image this driver does not know")
    _with_nvcc(route, monkeypatch, nvcc)
    route.refuses = 200
    assert _raw(route.module.image(47, 0, False)) == OWN and len(route.compiled) == 1
    assert "does not take the cached kernel image sm_120-nz47-fast-" in capfd.readouterr().err


def test_a_compiler_that_does_not_know_the_card_is_not_the_end(route, monkeypatch, capfd):
    def nvcc(command, check):
        raise subprocess.CalledProcessError(1, command)
    _with_nvcc(route, monkeypatch, nvcc)
    assert _raw(route.module.image(47, 0, False)) == OWN and len(route.compiled) == 1
    assert "does not build the kernels for sm_120" in capfd.readouterr().err


def test_a_full_card_is_said_as_it_is(route):
    route.refuses = 2
    with pytest.raises(Refused):
        route.module.image(49, 0, False)
    assert not route.compiled
