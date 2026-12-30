"""The finished parent strip is written along with the growing one (gpuwm/parent_strip.py, _Finished)."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import hashlib
import os
import shutil
import sys

import numpy as np
import pytest

from gpuwm import parent_strip as ps
from test_offline_child import _mp28_child_config
from gpuwm.offline_child import OfflineChildPlacement

pytestmark = pytest.mark.skipif(ps._library() is None, reason="the project's library is not built here")
START = datetime(2023, 3, 31, 19)


def _writer(folder, **kwds):
    cfg = replace(_mp28_child_config(mp=8), nx=48, ny=44, dt=4.)
    return ps._Writer(folder, cfg, OfflineChildPlacement(48, 44, 30, 24, 3, 15, 13), 5, START, 0, 1, **kwds)


def _record(writer, step):
    n = writer.layout[-1][-1].stop
    return np.sin(np.arange(n, dtype="f4") * (step + 1) / 977).astype("f4")


def _write(writer, steps):
    for step in steps:
        writer.submit(_record(writer, step), step)


def _names(writer):
    return sorted(name for name in os.listdir(writer.path.parent) if name.startswith("perimeter-"))


@pytest.fixture
def old(monkeypatch):
    """What an install without the library writes: the words that count."""
    def make(folder, steps, **kwds):
        with monkeypatch.context() as patch:
            patch.setattr(ps, "_RUST", False)
            writer = _writer(folder, **kwds)
            _write(writer, steps)
            writer.close(True)
        return writer.path.read_bytes()
    return make


def _no_second_copy(monkeypatch):
    def second(*args, **kwds):
        raise AssertionError("the strip was written a second time after the last step")
    monkeypatch.setattr(ps, "_convert", second)


def test_the_end_writes_no_record_again(tmp_path, monkeypatch, old):
    expected = old(tmp_path / "old", range(9))
    _no_second_copy(monkeypatch)
    writer = _writer(tmp_path / "new")
    _write(writer, range(9))
    writer.flush()
    growing = ps._header(writer.path)
    assert growing["live"] and len(growing["index"]) == 9
    writer.close(True)
    assert writer.path.read_bytes() == expected
    assert _names(writer) == [writer.path.name]
    for i, row in enumerate(ps._header(writer.path)["index"]):
        with writer.path.open("rb") as stream:
            data = ps._decode(ps._payload(stream, row), writer.layout[-1][-1].stop)
        assert np.array_equal(data, _record(writer, i))


def test_the_growing_file_is_the_same_word_for_word(tmp_path, monkeypatch):
    def grown(folder):
        writer = _writer(folder)
        _write(writer, range(5))
        writer.close(False)
        assert _names(writer) == [writer.path.name]
        return writer.path.read_bytes()
    new = grown(tmp_path / "new")
    monkeypatch.setattr(ps, "_RUST", False)
    assert grown(tmp_path / "old") == new


@pytest.mark.parametrize("sealed", [False, True])
def test_a_resumed_strip_brings_its_first_records_over(tmp_path, monkeypatch, old, sealed):
    expected = old(tmp_path / "old", range(9))
    writer = _writer(tmp_path / "new")
    _write(writer, range(6))
    writer.close(sealed)
    resumed = _writer(tmp_path / "new", resume_step=3)
    _write(resumed, range(4, 9))
    resumed.flush()
    assert resumed.finished is not None and len(resumed.finished.index) == 9
    _no_second_copy(monkeypatch)
    resumed.close(True)
    assert resumed.path.read_bytes() == expected


@pytest.mark.parametrize("when", ["full", "short", "nameless", "unlinkable"])
def test_a_disk_that_does_not_take_it_twice(tmp_path, monkeypatch, old, when):
    """The finished file steps aside and the end makes it of the growing one."""
    expected = old(tmp_path / "old", range(9))
    writer = _writer(tmp_path / "new")
    if when == "nameless":
        monkeypatch.setattr(os, "O_TMPFILE", os.O_CREAT | os.O_EXCL, raising=False)   # a folder: refused
    _write(writer, range(4))
    writer.flush()
    if when == "full":
        real = writer.finished.stream
        writer.finished.stream = open(writer.path, "rb")     # takes no writing
        real.close()
    elif when == "short":
        usage = shutil.disk_usage(tmp_path)
        monkeypatch.setattr(ps.shutil, "disk_usage", lambda path: usage._replace(free=writer.finished.at))
    elif when == "unlinkable":
        monkeypatch.setattr(os, "link", lambda *a, **k: (_ for _ in ()).throw(OSError(18, "cross-device link")))
        writer.finished.named = False
    _write(writer, range(4, 9))
    writer.flush()
    assert (writer.finished is None) == (when in ("full", "short"))
    writer.close(True)
    assert writer.path.read_bytes() == expected
    assert _names(writer) == [writer.path.name]


@pytest.mark.skipif(sys.platform != "linux", reason="an unnamed file is Linux's")
def test_a_killed_run_leaves_only_the_growing_file(tmp_path):
    writer = _writer(tmp_path / "new")
    _write(writer, range(4))
    writer.flush()
    assert writer.finished.at > 0
    assert _names(writer) == [writer.path.name]
    writer.close(False)


def test_a_damaged_record_is_named_and_the_first_one(tmp_path):
    writer = _writer(tmp_path / "new")
    _write(writer, range(9))
    writer.close(False)
    index = ps._header(writer.path)["index"]
    with writer.path.open("r+b") as stream:
        for step in (7, 2):
            stream.seek(index[step][1] + 11)
            byte = stream.read(1)[0]
            stream.seek(index[step][1] + 11)
            stream.write(bytes([byte ^ 1]))
    before = hashlib.sha256(writer.path.read_bytes()).digest()
    with pytest.raises(ValueError, match="corrupt parent strip record at step 2"):
        _writer(tmp_path / "new", resume_step=8)
    assert hashlib.sha256(writer.path.read_bytes()).digest() == before
