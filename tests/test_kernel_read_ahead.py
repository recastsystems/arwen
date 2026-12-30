"""The kernel packs read beside the start of a chain are the ones the build would have read."""
import sys
import threading
import types
from pathlib import Path

import pytest

from gpuwm import cards, kernel_aot, kernel_images, kernel_pack, moving_compile     # noqa: F401
from gpuwm.certify import compile_platform      # noqa: F401


@pytest.fixture
def packs(monkeypatch):
    made = []

    class Fake:
        def __init__(self):
            self.thread = threading.current_thread().name
            made.append(self)

    monkeypatch.setattr(kernel_aot, "Pack", Fake)
    monkeypatch.setattr(kernel_aot, "_ahead", None)
    for name in ("_bridge", "_raw_bridge"):
        monkeypatch.setattr(kernel_aot, name, lambda cp, pack: None)
    monkeypatch.setattr(kernel_aot, "_install_recorder", lambda: None)
    monkeypatch.setattr("gpuwm.hip_backend.active", lambda: False)
    monkeypatch.setitem(sys.modules, "cupy", types.ModuleType("cupy"))
    return made


def test_install_takes_the_packs_read_ahead_once(packs):
    kernel_aot.read_ahead()
    kernel_aot.read_ahead()             # asked twice, read once
    first = kernel_aot.install(None)
    assert packs == [first] and first.thread == "kernel-packs"
    second = kernel_aot.install(None)   # a later install reads what is there then
    assert second is not first and second.thread != "kernel-packs"


def test_a_pack_missing_beside_a_waiting_install_does_not_stop_the_run(packs, monkeypatch, capsys):
    """The reading thread names a missing pack while install waits for it: a following nest once stood still there."""
    waiting = threading.Event()

    class Missing(kernel_aot.Pack):     # the fixture's stand-in, on an install without the windowed pack
        def __init__(self):
            assert waiting.wait(10)
            kernel_aot._fallback("no matching windowed kernel pack for a test compiler (missing x.json.xz)")
            super().__init__()

    read = kernel_aot._read_already
    monkeypatch.setattr(kernel_aot, "Pack", Missing)
    monkeypatch.setattr(kernel_aot, "_WARNED", set())
    monkeypatch.setattr(kernel_aot, "_read_already", lambda: (waiting.set(), read())[1])
    kernel_aot.read_ahead()
    got = []
    run = threading.Thread(target=lambda: got.append(kernel_aot.install(None)), daemon=True)
    run.start()
    run.join(20)
    assert not run.is_alive(), "install and the reading thread wait for each other"
    assert got == packs and got[0].thread == "kernel-packs"
    assert "no matching windowed kernel pack" in capsys.readouterr().err


def test_without_it_the_packs_are_read_as_before(packs):
    assert kernel_aot.install(None).thread == threading.current_thread().name


def test_a_pack_given_is_the_one_used(packs):
    given = object()
    kernel_aot.read_ahead()
    assert kernel_aot.install(None, given) is given


def test_packs_chosen_under_other_settings_are_not_used(packs, monkeypatch):
    monkeypatch.delenv("GPUWM_AOT_PACK", raising=False)
    kernel_aot.read_ahead()
    monkeypatch.setenv("GPUWM_AOT_PACK", "another")
    assert kernel_aot.install(None).thread != "kernel-packs"


def test_a_failure_is_met_again_by_the_install_itself(packs, monkeypatch):
    calls = []

    def broken():
        calls.append(threading.current_thread().name)
        raise OSError("unreadable")

    monkeypatch.setattr(kernel_aot, "Pack", broken)
    kernel_aot.read_ahead()
    with pytest.raises(OSError, match="unreadable"):
        kernel_aot.install(None)
    assert calls == ["kernel-packs", threading.current_thread().name]


@pytest.mark.parametrize("name, value", [("GPUWM_KERNEL_PREWARM", "off"), ("GPUWM_AOT", "0"),
                                         ("CUPY_CACHE_IN_MEMORY", "1")])
def test_the_switches_of_the_kernel_preparation_hold_here_too(monkeypatch, name, value):
    asked = []
    monkeypatch.setattr(kernel_aot, "read_ahead", lambda: asked.append(True))
    monkeypatch.setenv(name, value)
    with moving_compile.compile_scope(True):
        moving_compile.read_packs_ahead()
    assert not asked


def test_only_a_chain_reads_ahead(monkeypatch):
    asked = []
    monkeypatch.setattr(kernel_aot, "read_ahead", lambda: asked.append(True))
    monkeypatch.setattr(moving_compile, "_wanted", lambda: True)
    moving_compile.read_packs_ahead()
    assert not asked
    with moving_compile.compile_scope(True):
        moving_compile.read_packs_ahead()
    assert asked == [True]


def test_the_frames_of_a_chain_are_listed_in_order(monkeypatch):
    from gpuwm import moving_downscale

    monkeypatch.setattr(moving_downscale, "_corner", lambda path: (int(path.name), 1.0, 4, 5, 333.0))
    rows = moving_downscale._child_frame_footprints(Path(str(i)) for i in range(40))
    assert rows == [{"frame": str(i), "first_mass_point": [i, 1.0], "shape": [4, 5]} for i in range(40)]
    assert moving_downscale._child_frame_footprints([]) == []
