"""A moving handover may consume a read only on the same checkpoint."""

import os
from threading import Event
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from gpuwm import child_inputs, moving_restart as handover, offline_child_warm
from gpuwm.io import restart


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("condition", ["same", "replaced", "failure", "room", "off"])
def test_moving_read_is_private_once_and_checked(tmp_path, monkeypatch, whole, condition):
    path = tmp_path / "state.npz"
    path.write_bytes(b"first")
    read = Event()
    calls = []

    def load(file, **options):
        calls.append((file, options))
        content = file.read_bytes()
        read.set()
        if condition == "failure" and len(calls) == 1:
            raise OSError("read did not finish")
        return content

    monkeypatch.setattr(offline_child_warm, "_load", load)
    monkeypatch.setattr(restart, "_load_restart", load)
    monkeypatch.setattr(handover, "_has_room", lambda *args: condition != "room")
    warm = {"checkpoint": path, "shift": (3, 0), "whole": whole}
    options = {"with_arrays": True} if whole else {}
    with handover.checkpoint_scope(condition != "off"), child_inputs.input_reads():
        handover.start_read(warm, SimpleNamespace(nx=12, ny=12))
        if condition in ("off", "room"):
            assert not calls
        else:
            assert read.wait(5)
        if condition == "replaced":
            before = path.stat()
            other = tmp_path / "other"
            other.write_bytes(b"other")
            os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
            other.replace(path)
        assert handover.load_at_seam(load, path, **options) == path.read_bytes()
        assert len(calls) == (2 if condition in ("failure", "replaced") else 1)
        path.write_bytes(b"again")
        assert handover.load_at_seam(load, path, **options) == b"again"
        assert all(opts == options for _, opts in calls)


def test_whole_state_does_not_read_an_unused_checkpoint(monkeypatch):
    monkeypatch.setattr(handover, "_has_room", lambda *a: pytest.fail("unneeded"))
    with handover.checkpoint_scope(True):
        handover.start_read({"whole": True, "shift": (0, -12)}, SimpleNamespace(nx=12, ny=12))


def test_handover_reserves_host_room_for_both_inputs(tmp_path, monkeypatch):
    from gpuwm.core import build_spill
    from gpuwm import downscale_pricing

    path = tmp_path / "previous"
    with ZipFile(path, "w") as z:
        z.writestr("payload", b"0" * 1000)
    monkeypatch.setattr(downscale_pricing, "analysis_host_bytes", lambda cfg: 3000)
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 4000)
    assert not handover._has_room(path, None)
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 4000 + path.stat().st_size + 1)
    assert handover._has_room(path, None)


@pytest.mark.parametrize("replace_input", [False, True])
def test_whole_carry_consumes_the_checked_read_before_validation(tmp_path, monkeypatch, replace_input):
    from datetime import datetime
    from gpuwm import offline_child_resume, offline_child_carry

    path = tmp_path / "handover.npz"
    path.write_bytes(b"old")
    cfg = SimpleNamespace(grid_id=2, nx=24, ny=21)
    calls, checked = [], []
    complete = Event()

    def load(source, *, with_arrays):
        assert with_arrays
        current = source.read_bytes()
        calls.append(current)
        complete.set()
        return {"content": current}, {}

    def checked_at_seam(source, header):
        assert source == path
        checked.append(header["content"])
        return "refusal after read"

    monkeypatch.setattr(restart, "_load_restart", load)
    monkeypatch.setattr(offline_child_resume, "wrong_strict_child", checked_at_seam)
    monkeypatch.setattr(handover, "_has_room", lambda *args: 100)
    carry = offline_child_carry.Carry(path, (3, 0), None, 6, 60., datetime(2001, 1, 1), None)
    with handover.checkpoint_scope(True), child_inputs.input_reads():
        assert handover.start_read({"checkpoint": path, "whole": True, "shift": carry.shift}, cfg)
        assert complete.wait(5)
        if replace_input:
            new = tmp_path / "other"
            new.write_bytes(b"new")
            new.replace(path)
        with pytest.raises(offline_child_warm.WarmStartRefusal, match="refusal after read"):
            carry.apply(None, cfg, None)
    assert calls == ([b"old", b"new"] if replace_input else [b"old"])
    assert checked == ([b"new"] if replace_input else [b"old"])
