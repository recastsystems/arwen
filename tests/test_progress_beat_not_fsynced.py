"""The per-step RUNNING progress beat never makes the stepping thread wait on the disk.

Breakage (HEX-ARWEN-CHAIN-2026-12-18, finding 10): the prepared domain-tree runner wrote ``evidence/progress.json``
from the stepping thread at every root step (482 times in the chain's 12 h 12 km + 3 km West run, RTX 5090), on the
disk the run's own history frames and restart sets keep busy.  py-spy put 104.5 s of a 337.5 s forecast loop in that
write's fsync on gpuwm 3.0.17, and with the fsync dropped, 52.6 s in the rename that replaces the file: the card
idled while the model thread waited.  Every runner now hands the beat to the writer beside its thread
(``supervisor.NewestRecord``: the project's library, or a thread of the process without it), newest wins.  A status change
(restoring, compiling, PASS, failure) is still fsynced, and no beat lands after it.
"""

from __future__ import annotations

import ast
import errno
import json
import os
import time
from pathlib import Path

import pytest

import gpuwm.prepared_domain_tree_forecast as tree
import gpuwm.prepared_single_domain_forecast as single
import gpuwm.supervisor as supervisor
from gpuwm.io import beside

ROUTES = (tree, single)


@pytest.fixture(autouse=True, params=["library", "thread"])
def way(request, monkeypatch):
    """Every test here runs with the writer of the project's library and with the one of an install without it."""
    if request.param == "thread":
        monkeypatch.setattr(beside, "_library", lambda: None)
    elif beside._library() is None:
        pytest.skip("the project's library is not built here")
    return request.param


def _held(monkeypatch):
    """Every record writer from now on stands still after its first record, as on a disk that does not answer; the
    returned list takes the writers."""
    writers, native, plain = [], beside.record, supervisor._RecordThread

    def held(writer):
        if writer is not None:
            put = writer.put

            def first(data, wait):
                put(data, wait)
                writer.settle()
                writer.put = put
                writer.counts(hold=True)
            writer.put = first
            writers.append(writer)
        return writer

    monkeypatch.setattr(beside, "record", lambda path: held(native(path)))
    monkeypatch.setattr(supervisor, "_RecordThread", lambda path: held(plain(path)))
    return writers


def _count_fsyncs(monkeypatch):
    calls = []
    real = os.fsync

    def counting(fd):
        calls.append(fd)
        return real(fd)

    monkeypatch.setattr(os, "fsync", counting)
    monkeypatch.setattr(supervisor.os, "fsync", counting)
    return calls


@pytest.mark.parametrize("route", ROUTES, ids=lambda module: module.__name__.rsplit(".", 1)[-1])
def test_a_running_beat_is_replaced_without_fsync(tmp_path, monkeypatch, route):
    calls = _count_fsyncs(monkeypatch)
    path = tmp_path / "progress.json"
    route._atomic_json(path, {"status": "RUNNING", "outer_step": 1}, heartbeat=True, durable=False)
    assert json.loads(path.read_text()) == {"outer_step": 1, "status": "RUNNING"}
    assert calls == []
    route._atomic_json(path, {"status": "RUNNING", "outer_step": 2}, heartbeat=True, durable=False)
    assert json.loads(path.read_text())["outer_step"] == 2
    assert not [p for p in tmp_path.iterdir() if p.name != "progress.json"], "a temporary was left behind"


@pytest.mark.parametrize("route", ROUTES, ids=lambda module: module.__name__.rsplit(".", 1)[-1])
def test_a_status_change_is_still_fsynced(tmp_path, monkeypatch, route):
    calls = _count_fsyncs(monkeypatch)
    route._atomic_json(tmp_path / "progress.json", {"status": "PASS"}, heartbeat=True)
    assert calls, "a durable publication must reach the disk"


def test_the_record_of_a_write_between_two_steps_is_not_fsynced(tmp_path, monkeypatch):
    """It waited behind the frame or checkpoint it announces, up to 1.5 s a frame; what ends a run still reaches the disk."""
    calls = _count_fsyncs(monkeypatch)
    beat = supervisor.RuntimeHeartbeat(tmp_path / "beat.json", run_id="r", config_sha256="0" * 64, started_at_utc="t")
    beat(model_elapsed_seconds=15., outer_step=1, last_durable_wrfout=None, last_checkpoint=None)
    with supervisor.writing_progress(beat, "history-d01", work_bytes=1024):
        record = supervisor.read_heartbeat(tmp_path / "beat.json")
        assert (record.status, record.work_bytes) == ("writing:history-d01", 1024)
    assert supervisor.read_heartbeat(tmp_path / "beat.json").status == "integrating"
    assert calls == []
    beat._write("complete")
    assert calls


def test_a_beat_never_waits_for_the_disk(tmp_path, monkeypatch):
    """The stepping thread's beat returns at once while the write is stuck; the newest payload lands after."""
    writers = _held(monkeypatch)
    beats = tree._ProgressBeats(tmp_path / "progress.json")
    started = time.perf_counter()
    for step in range(1, 201):
        beats.beat({"status": "RUNNING", "outer_step": step})
    assert time.perf_counter() - started < 0.5, "a beat waited for the disk"
    assert json.loads((tmp_path / "progress.json").read_text())["outer_step"] == 1
    writers[0].counts(hold=False)
    beats.close()
    assert json.loads((tmp_path / "progress.json").read_text())["outer_step"] == 200
    assert writers[0].counts() == (2, 198) and beats.failed == 0


def test_a_step_never_waits_for_its_record_on_a_busy_disk(tmp_path, monkeypatch):
    """3 km domain in tiles, 29 Dec 2026: replacing the record beside a frame's bytes held the stepping thread 5.2 s."""
    monkeypatch.setattr(supervisor.NewestRecord, "WAIT_SECONDS", 0.002)
    writers = _held(monkeypatch)
    beat = supervisor.RuntimeHeartbeat(tmp_path / "beat.json", run_id="r", config_sha256="0" * 64, started_at_utc="t")
    started = time.perf_counter()
    for step in range(1, 201):
        beat(model_elapsed_seconds=15. * step, outer_step=step, last_durable_wrfout=None, last_checkpoint=None)
    assert time.perf_counter() - started < 0.5, "a step waited for the disk"
    assert supervisor.read_heartbeat(tmp_path / "beat.json").outer_step == 1
    writers[0].counts(hold=False)
    beat.complete(3000.)
    record = supervisor.read_heartbeat(tmp_path / "beat.json")
    assert (record.status, record.outer_step) == ("complete", 200)
    assert writers[0].counts() == (2, 198), "the first and the newest; the end came after both"


def test_the_last_record_is_in_its_file_when_settle_returns(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor.NewestRecord, "WAIT_SECONDS", 0.0)
    records = supervisor.NewestRecord(tmp_path / "new" / "record.json")
    records.settle()                                # nothing was handed over
    for step in range(300):
        records.put({"step": step})
        if step % 50 == 49:
            records.settle()
            assert json.loads(records.path.read_text()) == {"step": step}
    written, passed = records.counts()
    assert written + passed == 300 and written >= 6
    assert [entry.name for entry in records.path.parent.iterdir()] == ["record.json"], "a temporary was left behind"


def test_a_record_that_cannot_be_written_is_raised_on_the_stepping_thread(tmp_path):
    (tmp_path / "beat.json").mkdir()            # no file can take the place of a folder
    beat = supervisor.RuntimeHeartbeat(tmp_path / "beat.json", run_id="r", config_sha256="0" * 64, started_at_utc="t")
    with pytest.raises(OSError, match="beat.json") as said:
        beat(model_elapsed_seconds=15., outer_step=1, last_durable_wrfout=None, last_checkpoint=None)
    assert said.value.errno == errno.EISDIR and "directory" in str(said.value)
    assert [entry.name for entry in tmp_path.iterdir()] == ["beat.json"], "a temporary was left behind"


def test_a_status_of_the_single_domain_runner_comes_after_its_beats(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor.NewestRecord, "WAIT_SECONDS", 0.0)
    path = tmp_path / "progress.json"
    for step in range(50):
        single._atomic_json(path, {"status": "RUNNING", "outer_step": step}, heartbeat=True, durable=False)
    single._atomic_json(path, {"status": "PASS"})
    time.sleep(0.05)
    assert json.loads(path.read_text()) == {"status": "PASS"} and path not in single._BEATS


def test_no_beat_lands_after_close_and_a_failed_write_is_said_once(tmp_path, capsys):
    beats = tree._ProgressBeats(tmp_path / "progress.json")
    beats.beat({"status": "RUNNING", "outer_step": 1})
    beats.close()
    tree._atomic_json(tmp_path / "progress.json", {"status": "PASS"}, heartbeat=True)
    beats.beat({"status": "RUNNING", "outer_step": 2})
    time.sleep(0.05)
    assert json.loads((tmp_path / "progress.json").read_text()) == {"status": "PASS"}

    (tmp_path / "other.json").mkdir()           # no file can take the place of a folder
    failing = tree._ProgressBeats(tmp_path / "other.json")
    for step in range(3):
        failing.beat({"status": "RUNNING", "outer_step": step})
        time.sleep(0.02)
    failing.close()
    assert failing.failed >= 1
    assert capsys.readouterr().err.count("progress beat not written") == 1


def _calls(module, name):
    source = Path(module.__file__).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            func = node.func
            spelled = (func.id if isinstance(func, ast.Name)
                       else f"{getattr(func.value, 'id', '?')}.{func.attr}" if isinstance(func, ast.Attribute)
                       else None)
            if spelled == name:
                yield node


def _status(call) -> str | None:
    for arg in call.args[1:2]:
        if isinstance(arg, ast.Dict):
            for key, value in zip(arg.keys, arg.values):
                if isinstance(key, ast.Constant) and key.value == "status" and isinstance(value, ast.Constant):
                    return value.value
        if isinstance(arg, ast.Name):
            return "payload:" + arg.id
    return None


def _durable(call) -> bool:
    for keyword in call.keywords:
        if keyword.arg == "durable":
            return not (isinstance(keyword.value, ast.Constant) and keyword.value.value is False)
    return True


def test_the_tree_runner_writes_no_beat_from_the_stepping_thread():
    direct = [call.lineno for call in _calls(tree, "_atomic_json") if _status(call) in ("RUNNING", "payload:payload")]
    assert not direct, f"RUNNING beats written in place at lines {direct}"
    assert len(list(_calls(tree, "beats.beat"))) >= 2  # the root-step beat and the seam-wait beat
    closes = [call.lineno for call in _calls(tree, "beats.close")]
    passes = [call.lineno for call in _calls(tree, "_atomic_json") if _status(call) == "PASS"]
    assert closes and passes and max(closes) < min(passes), (closes, passes)


def test_the_single_domain_beat_skips_the_fsync_and_no_status_change_does():
    calls = list(_calls(single, "_atomic_json"))
    running = [call for call in calls if _status(call) in ("RUNNING", "payload:payload")]
    assert running, "the per-step RUNNING beat was not found"
    assert all(not _durable(call) for call in running), [call.lineno for call in running if _durable(call)]
    others = [call for call in calls if call not in running and not _durable(call)]
    assert not others, [(call.lineno, _status(call)) for call in others]
