import hashlib
import os

import pytest

from gpuwm import child_inputs as ci, offline_child_run as runner


def test_shared_receipts_are_revalidated_and_final_checks_are_fresh(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.write_bytes(b"initial")
    monkeypatch.setattr(ci, "_settled", lambda _: True)
    reads = []
    original = ci._digest

    def trace(*args):
        reads.append(args[0])
        return original(*args)

    monkeypatch.setattr(ci, "_digest", trace)
    with ci.input_reads():
        ci.start_digest(parent)
        first = runner._file_receipt(parent, initial=True)
        assert first["sha256"] == hashlib.sha256(b"initial").hexdigest()
        with monkeypatch.context() as patch:
            patch.setattr(runner, "_sha256", lambda path: pytest.fail("duplicate SHA-256"))
            second = runner._file_receipt(parent, initial=True)
            assert first == second
            runner._start_final_receipts([first], [second], [])
            runner._verify_file_receipts([first], label="parent history input")
            runner._verify_file_receipts([second], label="child surface source")
        assert len(reads) == 2
        old = parent.stat()
        new = tmp_path / "replacement"
        new.write_bytes(b"changed")
        os.utime(new, ns=(old.st_atime_ns, old.st_mtime_ns))
        new.replace(parent)
        with pytest.raises(runner.OfflineChildContractError, match="child surface source changed"):
            runner._verify_file_receipts([second], label="child surface source")
    with ci.input_reads():
        ci.start_digest(parent)
        assert runner._file_receipt(parent, initial=True)["sha256"] == hashlib.sha256(b"changed").hexdigest()
