
import pytest

from gpuwm import child_inputs, offline_child_run as child


def test_fresh_reads_change_and_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(child_inputs, "_settled", lambda info: True)
    parent, strip, surface, kept, checkpoint = [
        tmp_path / name for name in ("parent", "strip", "surface", "kept", "checkpoint")]
    for path in (parent, strip, surface, kept):
        path.write_bytes(path.name.encode())
    reads = []
    real = child_inputs._digest

    def observe(path, *args):
        reads.append(path)
        return real(path, *args)

    monkeypatch.setattr(child_inputs, "_digest", observe)
    with child_inputs.input_reads():
        for path in (parent, strip):
            child_inputs.start_digest(path)
        parents = child._file_receipts([parent, strip], initial=True)
        surfaces = child._file_receipts([surface])
        child._start_final_receipts(parents, surfaces, [kept])
        checkpoint.write_bytes(b"new")
        child._verify_file_receipts(parents, label="history")
        child._verify_file_receipts(surfaces, label="surface")
        assert child._file_receipts([kept, checkpoint], final=True) == [
            child._file_receipt(kept), child._file_receipt(checkpoint)]
    assert reads.count(parent) == reads.count(strip) == 2
    assert reads.count(kept) == reads.count(surface) == 1
    assert checkpoint not in reads


@pytest.mark.parametrize("name", ["parent", "strip", "surface"])
def test_damage_after_lookahead_is_refused(tmp_path, monkeypatch, name):
    monkeypatch.setattr(child_inputs, "_settled", lambda info: True)
    path = tmp_path / name
    path.write_bytes(b"original")
    receipts = [child._file_receipt(path)]
    with child_inputs.input_reads():
        child._start_final_receipts(receipts, [], [])
        other = tmp_path / "replacement"
        other.write_bytes(b"replaced")
        other.replace(path)
        with pytest.raises(child.OfflineChildContractError) as error:
            child._verify_file_receipts(receipts, label=name)
        assert str(error.value) == f"{name} changed while the offline child was running: {path}"
