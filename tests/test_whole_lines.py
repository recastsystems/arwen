"""Lines of the solver's thread and of the thread that finishes a segment's files (gpuwm.whole_lines)."""

import io
import json
import re
import sys
import threading
import time

import pytest

from gpuwm.whole_lines import whole_lines
from test_moving_close import _files_beside


class Slow(io.StringIO):
    """A stream on which another thread always gets its turn between two writes."""

    def write(self, text):
        time.sleep(0.0002)
        return super().write(text)


def _talk(stream, monkeypatch, inside, folder):
    from gpuwm.offline_child_run import _log
    from gpuwm.runplan import EventStream

    monkeypatch.setattr(sys, "stdout", stream)
    count, go = 60, threading.Barrier(3, timeout=30)

    def events():
        with EventStream(folder / "events.jsonl") as out:       # its mirror is standard output
            go.wait()
            for k in range(count):
                out.emit("warning", code="k", message=str(k))

    def log():
        go.wait()
        for k in range(count):
            _log("child_output", k=k)

    def talk():
        threads = [threading.Thread(target=work) for work in (events, log)]
        for thread in threads:
            thread.start()
        go.wait()
        for k in range(count):
            print(json.dumps({"plain": k}), flush=True)
            print("and", k, "without a flush")
        for thread in threads:
            thread.join()

    if inside:
        with whole_lines():
            talk()
    else:
        talk()
    return stream.getvalue().split("\n"), count


def test_every_line_of_three_talkers_reads_back(tmp_path, monkeypatch):
    lines, count = _talk(Slow(), monkeypatch, True, tmp_path)
    assert lines.pop() == "" and len(lines) == 4 * count
    rows = [json.loads(line) for line in lines if not line.startswith("and ")]
    assert [row["plain"] for row in rows if "plain" in row] == list(range(count))
    assert [row["k"] for row in rows if row.get("event") == "child_output"] == list(range(count))
    assert [row["message"] for row in rows if row.get("event") == "warning"] == [str(k) for k in range(count)]
    assert [line for line in lines if line.startswith("and ")] == [f"and {k} without a flush" for k in range(count)]


def test_without_it_they_run_into_each_other(tmp_path, monkeypatch):
    """The stream of this test does show the breakage."""
    lines, count = _talk(Slow(), monkeypatch, False, tmp_path)
    assert "" in lines[:-1] or any(line.count("{") > 1 for line in lines)


def test_the_streams_from_before_stand_again(monkeypatch):
    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    with pytest.raises(KeyboardInterrupt), whole_lines():
        print("asked: ", end="", flush=True)
        assert out.getvalue() == "asked: "
        print("begun", end="")
        assert out.getvalue() == "asked: "
        print("a warning", file=sys.stderr)
        assert err.getvalue() == "a warning\n" and sys.stdout.getvalue() == "asked: "
        raise KeyboardInterrupt
    assert sys.stdout is out and sys.stderr is err and out.getvalue() == "asked: begun"


class Reader(io.StringIO):
    """What a program finds on the disk at each line ``segment N of M``."""

    def __init__(self, out):
        super().__init__()
        self.out, self.seen = out, []

    def write(self, text):
        for number in re.findall(r"segment (\d+) of", text):
            record = self.out / "moving-child.json"
            rows = json.loads(record.read_text())["segments"] if record.is_file() else []
            whole = all((self.out / "segments" / f"s{row['index']:02d}" / "report.json").is_file()
                        and list((self.out / "segments" / f"s{row['index']:02d}").glob("gpuwmrst_*")) for row in rows)
            self.seen.append((int(number), len(rows), whole))
        return super().write(text)


def _said(tmp_path, monkeypatch, beside, call, broken=None):
    from test_downscale_carry_on import Chain

    tmp_path.mkdir()
    out = tmp_path / "out"
    chain, reader = Chain(tmp_path, monkeypatch).frames(), Reader(out)
    if beside:
        _files_beside(chain, monkeypatch, broken)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", reader)
        try:
            call(chain, out)
        except (OSError, KeyboardInterrupt, SystemExit):
            pass
    lines = [line.replace(str(tmp_path), "") for line in reader.getvalue().splitlines()
             if line.startswith("gpuwm downscale --follow")]
    return reader.seen, [re.sub(r"[0-9.]+ s$", "", line) for line in lines]


def test_a_segment_is_announced_when_the_one_before_is_whole_and_recorded(tmp_path, monkeypatch):
    """Each segment here is shorter than the writing of the files of the one before it."""
    seen, lines = _said(tmp_path / "beside", monkeypatch, True, lambda chain, out: chain.call(out))
    assert seen == [(1, 0, True), (2, 1, True), (3, 2, True), (4, 3, True)]
    assert lines[-1].startswith("gpuwm downscale --follow: PASS, 4 of 4 segments")
    assert (seen, lines) == _said(tmp_path / "before", monkeypatch, False, lambda chain, out: chain.call(out))


@pytest.mark.parametrize("call, broken", [
    (lambda chain, out: chain.stopped(out, 2, 0), None),
    (lambda chain, out: chain.call(out), 1)])
def test_a_chain_that_ends_early_says_what_it_said_before(tmp_path, monkeypatch, call, broken):
    seen, _ = _said(tmp_path / "beside", monkeypatch, True, call, broken)
    # A stop in the third segment: it had begun. Files of the second that failed: the third never counted.
    assert seen == [(1, 0, True), (2, 1, True), (3, 2, True)][:3 if broken is None else 2]
