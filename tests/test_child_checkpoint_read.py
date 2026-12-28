import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pytest

from gpuwm.io import child_checkpoint_read as cc
from gpuwm.io import npfiles
from gpuwm.child_inputs import input_reads
from gpuwm.io.restart import _load_restart
from gpuwm.supervisor import CheckpointValidationError, validate_manifest_checkpoint


def write(path, value=2, *, shape=(40, 40)):
    header = {"array_manifest": {"state/u": {"shape": list(shape), "dtype": "float32"}}}
    np.savez_compressed(path, __gpuwm_restart_header__=np.frombuffer(
        json.dumps(header).encode(), dtype=np.uint8),
        **{"state/u": np.full((40, 40), value, dtype=np.float32)})


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.npz"
    write(path)
    monkeypatch.setattr(cc, "_settled", lambda st: True)
    return path


def test_only_one_decode_and_discard_after_restore(candidate, monkeypatch):
    with input_reads():
        read = cc.ChildCheckpointRead()
        assert read.validate(candidate) == candidate
        assert read.digest(candidate) == hashlib.sha256(candidate.read_bytes()).hexdigest()
        with read.restoring(candidate), monkeypatch.context() as m:
            m.setattr(npfiles, "load", lambda *a, **kw: pytest.fail("second archive read"))
            _, fields = _load_restart(candidate, with_arrays=True)
            assert np.all(fields["state/u"] == 2)
        assert read._read is None


@pytest.mark.parametrize("damage", ["shape", "short", "crc", "header"])
def test_manifest_error_identical(candidate, damage):
    if damage == "shape":
        write(candidate, shape=(4, 40))
    elif damage == "short":
        candidate.write_bytes(candidate.read_bytes()[:-10])
    elif damage == "crc":
        data = bytearray(candidate.read_bytes())
        data[data.index(b"state/u.npy") + 40] ^= 1
        candidate.write_bytes(data)
    else:
        np.savez(candidate, extra=np.ones(2))
    with input_reads():
        with pytest.raises(CheckpointValidationError) as normal:
            validate_manifest_checkpoint(candidate)
        with pytest.raises(CheckpointValidationError) as reuse:
            cc.ChildCheckpointRead().validate(candidate)
    assert str(normal.value) == str(reuse.value)


@pytest.mark.parametrize("replace", [True, False])
def test_change_before_restore_reads_fresh_archive(candidate, replace):
    with input_reads():
        read = cc.ChildCheckpointRead()
        read.validate(candidate)
        old = candidate.stat()
        time.sleep(0.02)
        if replace:
            new = candidate.with_name("next.npz")
            write(new, value=3)
            new.replace(candidate)
        else:
            write(candidate, value=3)
        if os.name == "posix":
            os.utime(candidate, ns=(old.st_atime_ns, old.st_mtime_ns))
        with read.restoring(candidate):
            _, fields = _load_restart(candidate, with_arrays=True)
        assert np.all(fields["state/u"] == 3)
