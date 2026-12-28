import hashlib
import os
from threading import Event

import pytest

from gpuwm import child_inputs as io


@pytest.mark.parametrize("joined", [True, False])
def test_cli_digest_handoff_and_replacement(tmp_path, monkeypatch, joined):
    strip = tmp_path / "data.gstrip"
    strip.write_bytes(b"old")
    monkeypatch.setattr(io, "_settled", lambda st: True)
    words = ["--parent-strip=" + str(strip)] if joined else ["--parent-strip", str(strip)]
    finished = Event()
    calls = []
    original = io._digest

    def observe(*args):
        calls.append(args[0])
        result = original(*args)
        finished.set()
        return result

    monkeypatch.setattr(io, "_digest", observe)
    with io.strip_lookahead(["downscale", *words]):
        assert finished.wait(5)
        with io.input_reads(reuse=True):
            io.start_digest(strip)
            assert io.take_digest(strip) == hashlib.sha256(b"old").hexdigest()
            assert calls == [strip]
    finished.clear()
    with io.strip_lookahead(["downscale", *words]):
        assert finished.wait(5)
        new = tmp_path / "replacement"
        new.write_bytes(b"new")
        stamp = strip.stat()
        os.utime(new, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        new.replace(strip)
        with io.input_reads(reuse=True):
            assert io.take_digest(strip) is None
            io.start_digest(strip)
            assert io.take_digest(strip) == hashlib.sha256(b"new").hexdigest()
    assert io._reads.get() is None


def test_review_and_help_never_hash_a_strip(monkeypatch):
    monkeypatch.setattr(io, "start_digest", lambda *a: pytest.fail("unexpected read"))
    for words in (["--dry-run"], ["--help"], ["-h"], ["--follow", "storm"], ["--"]):
        with io.strip_lookahead(["downscale", *words, "--parent-strip", "strip"]):
            assert io._reads.get() is None
