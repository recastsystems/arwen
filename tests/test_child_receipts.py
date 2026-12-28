import pytest

from gpuwm import offline_child_run as child


def test_input_order_and_digests(tmp_path):
    files = [tmp_path / name for name in ("later", "earlier", "middle")]
    for n, path in enumerate(files):
        path.write_bytes(bytes([n]) * (1100003 + n))
    paths = files + [files[0]]
    receipts = child._file_receipts(paths)
    assert receipts == [child._file_receipt(p) for p in paths]
    child._verify_file_receipts(receipts, label="history")
    files[0].write_bytes(b"x" * 1100003)
    files[1].unlink()
    with pytest.raises(child.OfflineChildContractError, match="history changed.*later"):
        child._verify_file_receipts(receipts, label="history")


def test_empty_or_single_receipt_needs_no_executor(tmp_path, monkeypatch):
    import concurrent.futures

    def forbidden(**kwargs):
        pytest.fail("started a worker for fewer than two files")

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", forbidden)
    assert child._file_receipts([]) == []
    p = tmp_path / "frame"
    p.write_bytes(b"one")
    assert child._file_receipts([p]) == [child._file_receipt(p)]
