"""Low memory may disable speculation but never admission or verification."""
import errno
import hashlib

import pytest

from gpuwm import child_inputs, offline_child, offline_child_run


def no_memory(*args, **kwargs):
    raise MemoryError("injected memory refusal")


@pytest.mark.parametrize("where", ["pool", "launch", "read"])
def test_unavailable_prefetch_reads_in_the_foreground(tmp_path, monkeypatch, where):
    file = tmp_path / "parent"
    file.write_bytes(b"same words")
    monkeypatch.setattr(child_inputs, "_settled", lambda info: True)
    if where == "pool":
        monkeypatch.setattr(child_inputs, "ThreadPoolExecutor", no_memory)
    elif where == "launch":
        def unavailable(*a, **k):
            raise RuntimeError("can't start new thread")
        monkeypatch.setattr(child_inputs.ThreadPoolExecutor, "submit", unavailable)
    else:
        monkeypatch.setattr(child_inputs, "_digest", no_memory)
    with child_inputs.input_reads():
        child_inputs.start_digest(file)
        receipt = offline_child_run._file_receipt(file, initial=True)
        assert receipt["sha256"] == hashlib.sha256(b"same words").hexdigest()
    assert child_inputs._reads.get() is None


def test_parallel_receipts_retry_without_changing_validation(tmp_path, monkeypatch):
    import concurrent.futures
    paths = [tmp_path / str(i) for i in range(3)]
    for i, path in enumerate(paths):
        path.write_bytes(bytes([i]))
    original = [offline_child_run._file_receipt(p) for p in paths]
    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", no_memory)
    assert offline_child_run._file_receipts(paths, final=True) == original
    paths[0].write_bytes(b"bad")
    paths[1].unlink()
    with pytest.raises(offline_child_run.OfflineChildContractError, match='changed.*0'):
        offline_child_run._verify_file_receipts(original, label="parent")


def test_batch_reader_failure_leaves_regular_reads_available():
    class Dataset:
        variables = {"T": object()}
        prefetch = no_memory

    offline_child._prefetch_records(Dataset(), ["T"])
    assert not child_inputs.resource_refusal(OSError(errno.EIO, "read failed"))
    assert not child_inputs.resource_refusal(RuntimeError("damaged record"))


def test_failed_parallel_archive_still_requires_manifest(tmp_path, monkeypatch):
    from gpuwm import supervisor
    from gpuwm.io import child_checkpoint_read as cc
    monkeypatch.setattr(cc, "_read", no_memory)
    def refuse(path):
        raise ValueError("original manifest error")
    monkeypatch.setattr(supervisor, "validate_manifest_checkpoint", refuse)
    with pytest.raises(ValueError, match='original manifest error'):
        cc.ChildCheckpointRead().validate(tmp_path / "bad.npz")


def test_failed_optional_decode_returns_to_synchronous_parent(tmp_path, monkeypatch):
    path = tmp_path / "parent"
    path.touch()
    monkeypatch.setattr(child_inputs, "_settled", lambda info: True)
    monkeypatch.setattr(child_inputs.ThreadPoolExecutor, "submit", no_memory)
    with child_inputs.input_reads():
        reader = offline_child.InitialDonors(path)
        reader.start(path, 8, 1)
        assert reader.ready(path) is None
        assert child_inputs._reads.get()[1].is_set()


def test_speculative_parent_released_on_host_pressure(tmp_path, monkeypatch):
    path = tmp_path / "parent"
    path.touch()
    monkeypatch.setattr(child_inputs, "_settled", lambda info: True)
    monkeypatch.setattr(offline_child, "_initial_parent_fields", no_memory)
    with child_inputs.input_reads():
        reader = offline_child.InitialDonors(path)
        reader.start(path, 8, 1)
        assert reader.discard_read()
        assert reader.ready(path) is None
        assert not reader.discard_read()


def test_serial_retry_fences_queued_but_untracked_writes():
    from contextlib import nullcontext

    class Refused:
        def map(self, fn, index):
            self.late = lambda: fn(1)
            raise RuntimeError("can't start new thread")

    pool = Refused()
    writes = []
    def write(group):
        writes.append(group)
        return group
    assert child_inputs.parallel_groups(lambda n: nullcontext(pool), write, [4, 3, 2]) == 2
    pool.late()
    assert writes == [4, 3, 2]
