"""What a hand-over of a following child reads once: the parent's header and the compiler library."""

import json
import os
import sys
from types import SimpleNamespace

import numpy as np

from gpuwm import moving_downscale


def write(path, nx):
    np.savez(path, __gpuwm_restart_header__=np.frombuffer(
        json.dumps({"config": {"nx": nx, "ny": 4}, "array_manifest": {}}).encode(), dtype=np.uint8))


def test_the_parents_header_is_read_once_and_again_when_the_file_changed(tmp_path, monkeypatch):
    from gpuwm.io import restart

    monkeypatch.setattr(moving_downscale, "_parent_header", None)
    path, reads, real = tmp_path / "parent.npz", [], restart.read_restart_header
    monkeypatch.setattr(restart, "read_restart_header", lambda p: (reads.append(p), real(p))[1])
    write(path, 90)
    for n in (1, 2):
        out = moving_downscale.window_physics_evidence(path, tmp_path / f"w{n}.npz", nx=30 + n, ny=20)
        header = real(out)
        assert header["config"] == {"nx": 30 + n, "ny": 20} and header["moving_window_of"] == str(path)
    assert reads == [path]
    write(path, 91)
    os.utime(path, ns=(1, 1))
    assert moving_downscale._header_of_parent(path)["config"]["nx"] == 91
    assert reads == [path, path]


def test_the_probe_in_this_process_uses_the_loaded_compiler_reader(monkeypatch):
    from gpuwm.core import device_probe

    source = device_probe._DEVICE_MEMORY_PROBE_SOURCE
    own = SimpleNamespace(nvrtc_library=lambda: {"status": "resolved", "sha256": "own"})
    asked = []
    nvrtc = SimpleNamespace(getVersion=lambda: (13, 4))
    monkeypatch.setitem(sys.modules, "gpuwm.certify.compile_platform", own)
    monkeypatch.setitem(sys.modules, "cupy_backends", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "cupy_backends.cuda", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "cupy_backends.cuda.libs", SimpleNamespace(nvrtc=nvrtc))

    import runpy
    real = runpy.run_path

    def run_path(path, *args, **kwargs):
        asked.append(os.path.basename(path))
        if asked[-1] == "compiler_metadata.py":
            return {"nvrtc_banner": lambda _, library: (
                "Cuda compilation tools, release 13.4, V13.4.92" if library["sha256"] in ("own", "file") else "")}
        if asked[-1] == "compile_platform.py":
            return {"nvrtc_library": lambda: {"status": "resolved", "sha256": "file"}}
        return real(path, *args, **kwargs)

    monkeypatch.setattr(runpy, "run_path", run_path)
    runtime = SimpleNamespace(is_hip=False, setDevice=lambda d: None, memGetInfo=lambda: (3 << 30, 4 << 30),
                              deviceGetLimit=lambda n: 1024, deviceGetPCIBusId=lambda d: "0000:01:00.0",
                              getDeviceProperties=lambda d: {"name": b"card", "multiProcessorCount": 2,
                                                             "maxThreadsPerMultiProcessor": 8})
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(
        runtime=runtime, Device=lambda d: SimpleNamespace(compute_capability="120"))))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    for inside in (True, False):
        asked.clear()
        space = {"__name__": "probe_under_test", "_GPUWM_PROBE_IN_PROCESS": inside or None}
        if not inside:
            space["_GPUWM_PROBE_IN_PROCESS"] = True     # do not run the script's own exit
        exec(compile(source, "<probe>", "exec"), space)
        space["_GPUWM_PROBE_IN_PROCESS"] = inside
        lines = []
        assert space["_probe"](["0", os.path.dirname(os.path.dirname(os.path.abspath(device_probe.__file__)))],
                               lambda stream, text: lines.append(text)) == 0
        assert json.loads(lines[-1])["profile"]["compile_platform"] == ["120", "13.4.92"]
        assert ("compile_platform.py" in asked) is (not inside)


def test_the_size_of_a_card_is_asked_once_and_its_use_every_time(monkeypatch):
    from gpuwm import supervisor
    from gpuwm.core import preflight

    asked, used = [], iter((1000, 5000))

    def smi(arguments):
        asked.append(arguments[0])
        return "16384\n" if "total" in arguments[0] else f"{next(used)}\n"

    monkeypatch.setattr(supervisor, "_run_nvidia_smi", smi)
    mib = 1024 ** 2
    assert preflight.cap_free_to_device_wide(16384 * mib, device_id="card") == (15384 * mib, True)
    assert preflight.cap_free_to_device_wide(16384 * mib, device_id="card") == (11384 * mib, True)
    assert asked == ["--query-gpu=memory.total", "--query-gpu=memory.used", "--query-gpu=memory.used"]


def test_the_size_of_a_card_that_cannot_be_read_is_asked_again(monkeypatch):
    from gpuwm import supervisor
    from gpuwm.core import preflight

    answers = iter(("[N/A]\n", "0\n", "16384\n", "384\n"))
    monkeypatch.setattr(supervisor, "_run_nvidia_smi", lambda arguments: next(answers))
    mib = 1024 ** 2
    assert preflight.cap_free_to_device_wide(16384 * mib, device_id="card") == (16384 * mib, False)
    assert preflight.cap_free_to_device_wide(16384 * mib, device_id="card") == (16000 * mib, True)


def test_the_loaded_cupy_is_named_once(monkeypatch):
    import sys
    import types

    from gpuwm.certify import compile_platform, pins

    asked = []
    monkeypatch.setattr(compile_platform, "_cupy_known", None)
    monkeypatch.setattr(pins, "_installed_cupy_version", lambda: asked.append(True) or f"1.{len(asked)}")
    monkeypatch.setitem(sys.modules, "cupy", types.ModuleType("cupy"))
    assert [compile_platform._cupy_version() for _ in range(3)] == ["1.1"] * 3
    monkeypatch.setitem(sys.modules, "cupy", types.ModuleType("cupy"))      # another one loaded
    assert compile_platform._cupy_version() == "1.2"
    monkeypatch.delitem(sys.modules, "cupy")        # none loaded: nothing is kept
    assert [compile_platform._cupy_version() for _ in range(2)] == ["1.3", "1.4"]
