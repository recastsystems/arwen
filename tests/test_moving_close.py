"""The files of one segment finished beside the start of the next (gpuwm.moving_close)."""

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import moving_close
from gpuwm.moving_close import Closing, SegmentFilesError
from gpuwm.supervisor import CheckpointValidationError, validate_manifest_checkpoint

HEADER = {"array_manifest": {"state/u": {"shape": [4, 5], "dtype": "float32"},
                             "driver/rain": {"shape": [5], "dtype": "float64"}},
          "elapsed_seconds": 300.0}


def payload():
    return {"__gpuwm_restart_header__": np.frombuffer(json.dumps(HEADER).encode(), dtype=np.uint8),
            "driver/rain": np.arange(5, dtype=np.float64),
            "state/u": np.arange(20, dtype=np.float32).reshape(4, 5)}


def finished(tmp_path, work, records):
    one = Closing()
    arrays = payload()
    one.hold(arrays, ("state/u",))
    one.take(work, report={"result": "PASS"}, checkpoint=tmp_path / "rst.npz")
    one.record = lambda: records.append("recorded")
    return one, arrays


def test_the_successor_gets_what_the_file_will_hold(tmp_path):
    one, arrays = finished(tmp_path, lambda: None, [])
    header, stored = one.state(tmp_path / "rst.npz")
    np.savez(tmp_path / "rst.npz", **arrays)
    with np.load(tmp_path / "rst.npz") as file:
        assert header == one.header(tmp_path / "rst.npz") == json.loads(bytes(file["__gpuwm_restart_header__"]))
        assert list(stored) == [name for name in file.files if name != "__gpuwm_restart_header__"]
        for name, value in stored.items():
            assert value.dtype == file[name].dtype and value.tobytes() == file[name].tobytes()
    # Card arrays are lent to a copy and cannot be written; a host array is the successor's own.
    assert np.shares_memory(stored["state/u"], arrays["state/u"]) and not stored["state/u"].flags.writeable
    assert arrays["state/u"].flags.writeable
    stored["driver/rain"][:] = -1
    assert arrays["driver/rain"][1] == 1
    assert one.state(tmp_path / "other.npz") is None and one.header(tmp_path / "other.npz") is None


def test_settle_waits_for_the_files_then_records_once(tmp_path):
    release, records, ends = threading.Event(), [], []
    one, _ = finished(tmp_path, lambda: (release.wait(5), records.append("files")), records)
    one.at_end(lambda: ends.append(list(records)))
    one.start()
    assert records == [] and one.holds
    threading.Timer(0.05, release.set).start()
    one.settle()
    one.settle()
    one.leave()
    assert records == ["files", "recorded"] and ends == [["files"]] and not one.holds


@pytest.mark.parametrize("first", ["files", "successor"])
def test_the_page_locked_storage_is_unlocked_by_its_last_reader(tmp_path, first):
    closed, release = [], threading.Event()
    one = Closing()
    one.hold(payload(), ("state/u",), SimpleNamespace(close=lambda: closed.append(threading.current_thread())))
    one.take(lambda: release.wait(5), report={}, checkpoint=tmp_path / "rst.npz")
    one.record = lambda: None
    one.start()
    files = one._thread
    if first == "files":
        release.set()
        files.join()
        assert closed == [] and one.holds
        one.restored()
        assert closed == [threading.current_thread()]
    else:
        one.restored()
        assert closed == [] and not one.holds
        release.set()
        files.join()
        assert closed == [files]
    one.settle()
    assert len(closed) == 1


def test_files_that_failed_are_never_recorded(tmp_path):
    def work():
        raise OSError(28, "No space left on device")

    for end in ("settle", "leave"):
        records = []
        one, _ = finished(tmp_path, work, records)
        one.start()
        if end == "settle":
            with pytest.raises(SegmentFilesError) as failure:
                one.settle()
            assert failure.value.__cause__ is one.error
        one.leave()
        assert records == [] and isinstance(one.error, OSError)


def test_without_a_thread_the_files_are_finished_in_the_old_order(tmp_path, monkeypatch):
    seen, records = [], []
    one, _ = finished(tmp_path, lambda: seen.append(threading.current_thread()), records)

    def refused(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refused)
    one.start()
    assert seen == [threading.current_thread()]
    one.settle()
    assert records == ["recorded"]


@pytest.mark.parametrize("value, beside", [(None, True), ("off", False), ("0", False), ("1", True)])
def test_the_switch(monkeypatch, value, beside):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    monkeypatch.setattr("gpuwm.moving_inputs.prepares_ahead", lambda: True)
    (monkeypatch.delenv("GPUWM_FOLLOW_CLOSE", raising=False) if value is None
     else monkeypatch.setenv("GPUWM_FOLLOW_CLOSE", value))
    assert moving_close.finishes_beside() is beside


def test_little_host_memory_keeps_the_old_order(monkeypatch):
    cfg = SimpleNamespace(nx=360, ny=360, nz=64)
    from gpuwm.downscale_pricing import analysis_host_bytes
    need = 2 * analysis_host_bytes(cfg) + (2 << 30)
    monkeypatch.setattr(moving_close, "finishes_beside", lambda: True)
    for room, beside in ((need, False), (need + 1, True)):
        monkeypatch.setattr("gpuwm.core.build_spill.available_host_bytes", lambda: room)
        assert Closing().admits(cfg) is beside


def test_the_read_back_finds_a_damaged_member(tmp_path):
    path = tmp_path / "rst.npz"
    np.savez(path, **payload())
    assert validate_manifest_checkpoint(path) == path.resolve()
    data = bytearray(path.read_bytes())
    data[data.index(np.float32(7).tobytes() + np.float32(8).tobytes())] ^= 1
    path.write_bytes(data)
    with pytest.raises(CheckpointValidationError):
        validate_manifest_checkpoint(path)


def _files_beside(chain, monkeypatch, broken=None, full=None):
    """The stand-in segments of the chain leave their checkpoint and report to the thread."""
    whole = chain.piece

    def piece(args):
        if args.dry_run:
            return whole(args)
        out, seam = Path(args.out), args._seam
        if seam.before is not None:
            assert seam.before.checkpoint == Path(args.warm_from) and seam.before.holds is False
            seam.before.settle()
        code = whole(args)
        if seam.after is None:
            return code
        report = json.loads((out / "report.json").read_text())
        last = Path(report["final_restart"])
        late = {path: path.read_bytes() for path in (last, out / "report.json")}
        for path in late:
            path.unlink()

        def files():
            time.sleep(0.05)
            if int(out.name[1:]) == broken:
                if full is not None:
                    raise RuntimeError(f"the checkpoint writer failed: {full}") from full
                raise OSError("no space left")
            for path, data in late.items():
                path.write_bytes(data)

        seam.after.take(files, report=report, checkpoint=last)
        seam.after.start()
        return code

    monkeypatch.setattr("gpuwm.downscale.downscale_main", piece)


@pytest.fixture
def both(tmp_path, monkeypatch):
    """The chain as it was, and one whose segments leave their files to a thread."""
    from test_downscale_carry_on import Chain

    def run(call, broken=None):
        out = []
        for name in ("before", "beside"):
            root = tmp_path / name
            root.mkdir()
            chain = Chain(root, monkeypatch).frames()
            if name == "beside":
                _files_beside(chain, monkeypatch, broken)
            out.append((chain, call(chain, root / "out"), root / "out"))
        return out
    return run


def _same(one, other):
    from test_downscale_carry_on import _words

    def plain(root):
        text = {name: json.loads(json.dumps(value).replace(str(root.parent)[1:], "ROOT"))
                if name.endswith(".json") else value for name, value in _words(root).items()}
        return text

    a, b = plain(one), plain(other)
    assert list(a) == list(b)
    for name in a:
        assert a[name] == b[name], name


def test_a_chain_with_its_files_beside_is_the_same_chain(both):
    (one, code, a), (other, code_b, b) = both(lambda chain, out: chain.call(out))
    assert code == code_b == 0 and one.ran == other.ran == [0, 1, 2, 3]
    _same(a, b)


def test_a_segment_that_failed_its_check_ends_the_chain_with_its_files(both):
    def call(chain, out):
        chain.fail = 1
        return chain.call(out)

    (one, code, a), (other, code_b, b) = both(call)
    assert code == code_b == 1 and one.ran == other.ran == [0, 1]
    _same(a, b)


def test_a_stop_in_the_successor_leaves_the_segment_before_in_the_record(both):
    (one, _, a), (other, _, b) = both(lambda chain, out: chain.stopped(out, 2, 0))
    _same(a, b)
    assert [row["result"] for row in json.loads((b / "moving-child.json").read_text())["segments"]] == ["PASS"] * 2
    assert one.call(a, "--carry-on") == other.call(b, "--carry-on") == 0
    assert other.ran == [2, 3]


def test_files_that_failed_end_the_chain_as_their_own_error(tmp_path, monkeypatch):
    from test_downscale_carry_on import Chain

    chain, out = Chain(tmp_path, monkeypatch).frames(), tmp_path / "out"
    _files_beside(chain, monkeypatch, broken=1)
    with pytest.raises(OSError, match="no space left"):
        chain.call(out)
    assert [row["folder"][-3:] for row in json.loads((out / "moving-child.json").read_text())["segments"]] == ["s00"]
    assert not (out / "segments" / "s02").exists() and not (out / "segments" / "s02-parent").exists()


def test_a_checkpoint_that_finds_the_disk_full_beside_the_next_segment_says_so(tmp_path, monkeypatch):
    """It ended in the traceback of the writer's thread: the chain dropped what the writer had met."""
    import errno

    from gpuwm.moving_downscale import MovingDownscaleRefusal
    from test_downscale_carry_on import Chain

    chain, out = Chain(tmp_path, monkeypatch).frames(), tmp_path / "out"
    _files_beside(chain, monkeypatch, broken=1, full=OSError(errno.ENOSPC, "No space left on device"))
    with pytest.raises(MovingDownscaleRefusal, match="so a file of segment 2 could not be written.  Segment 1 is finished"):
        chain.call(out)
    _files_beside(chain, monkeypatch)
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [1, 2, 3]


def test_files_that_failed_behind_a_segment_that_failed_too(tmp_path, monkeypatch):
    from test_downscale_carry_on import Chain

    chain, out = Chain(tmp_path, monkeypatch).frames(), tmp_path / "out"
    chain.fail = 1
    _files_beside(chain, monkeypatch, broken=1)
    with pytest.raises(OSError, match="no space left"):
        chain.call(out)
    assert not (out / "report.json").exists()


@pytest.mark.parametrize("end", ["settle", "leave"])
def test_a_column_store_still_written_is_settled_by_the_successor(monkeypatch, end):
    from gpuwm import moving_window, offline_child_run

    order = []
    monkeypatch.setattr(offline_child_run, "_finish_child_receipts",
                        lambda progress, report: order.append(("columns", progress, threading.current_thread())))
    progress = SimpleNamespace(render_plan=None, _columns=object())
    closing = Closing()
    closing.work = lambda: offline_child_run._after_forecast(
        SimpleNamespace(moving_child=True), progress, {"result": "PASS"}, closing)
    closing.record = lambda: order.append("record")
    with moving_window.window_scope(True):
        closing.start()
        getattr(closing, end)()
        assert order == ["record"]          # the store may still be written
        moving_window.finish_columns()      # before the successor's first frame, or at its end
        assert order == ["record", ("columns", progress, threading.current_thread())]
        moving_window.finish_columns()
        assert len(order) == 2


def test_a_column_store_without_a_chain_is_settled_at_once(monkeypatch):
    from gpuwm import offline_child_run

    order = []
    monkeypatch.setattr(offline_child_run, "_finish_child_receipts", lambda *given: order.append("columns"))
    closing = Closing()
    closing.columns = object(), {"result": "PASS"}
    closing.record = lambda: order.append("record")
    closing.settle()
    closing.settle()
    assert order == ["record", "columns"]


@pytest.mark.parametrize("error", [None, OSError("full")])
def test_a_segment_says_when_its_files_wait_to_be_settled(error):
    go = threading.Event()

    def work():
        go.wait(10)
        if error is not None:
            raise error

    closing = Closing()
    closing.work, closing.record = work, lambda: None
    closing.start()
    assert not closing.finished
    go.set()
    closing._thread.join(10)
    assert closing.finished
    if error is None:
        closing.settle()
        assert not closing.finished
    else:
        with pytest.raises(SegmentFilesError):
            closing.settle()
