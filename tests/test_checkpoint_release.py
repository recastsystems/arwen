"""The store a deferred checkpoint borrowed is free again before the written file is read back."""
from pathlib import Path

import pytest

import gpuwm.supervisor as supervisor
from gpuwm.io.restart import PendingTreeCheckpoint


class _Lender:
    def add_store_guard(self, wait):
        self.wait = wait


class _Model:
    _last_checkpoint = None


def _pending(tmp_path, write):
    lender = _Lender()
    return lender, PendingTreeCheckpoint(directory=tmp_path, model=_Model(), root_id=1, members=[(1, write)],
                                         lenders=(lender,))


def test_store_is_free_during_the_read_back_and_held_during_the_write(tmp_path, monkeypatch):
    seen = {}

    def write():
        seen["write"] = lender.wait(0)
        path = tmp_path / "set.npz"
        path.write_bytes(b"x")
        return path

    lender, pending = _pending(tmp_path, write)
    monkeypatch.setattr(supervisor, "validate_manifest_checkpoint", lambda p: seen.setdefault("check", lender.wait(0)))
    assert pending.publish(retire=False) == tmp_path / "set.npz"
    assert seen == {"write": False, "check": True}


def test_a_file_that_fails_the_read_back_is_removed_and_not_named(tmp_path, monkeypatch):
    def write():
        path = tmp_path / "set.npz"
        path.write_bytes(b"x")
        return path

    lender, pending = _pending(tmp_path, write)

    def bad(path):
        raise ValueError("bad file")

    monkeypatch.setattr(supervisor, "validate_manifest_checkpoint", bad)
    with pytest.raises(ValueError):
        pending.publish(retire=False)
    assert lender.wait(0) and not Path(tmp_path / "set.npz").exists() and pending._model._last_checkpoint is None
