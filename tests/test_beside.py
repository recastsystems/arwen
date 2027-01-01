"""The logs a step adds a line to are written beside it, in order, and are whole when the process ends."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import time

import pytest

from gpuwm.io import beside


@pytest.fixture
def held_log(tmp_path):
    if beside._library() is None:
        pytest.skip("the project's library is not built here")
    log = beside.log(tmp_path / "progress.jsonl")
    log._file.counts(hold=True)
    return log


def test_a_line_never_waits_for_a_disk_that_stands_still_and_none_is_lost(held_log, tmp_path):
    started = time.perf_counter()
    for step in range(200):
        held_log.write(json.dumps({"step": step}) + "\n")
        held_log.flush()
    assert time.perf_counter() - started < 0.5, "a step waited for the disk"
    assert (tmp_path / "progress.jsonl").read_text() == ""
    held_log._file.counts(hold=False)
    held_log.close()
    lines = (tmp_path / "progress.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in lines] == list(range(200))
    with pytest.raises(ValueError, match="closed"):
        held_log.write("more")
    held_log.close()


@pytest.mark.parametrize("without_library", [False, True])
def test_a_log_is_lengthened_not_begun_again(tmp_path, monkeypatch, without_library):
    if without_library:
        monkeypatch.setattr(beside, "_library", lambda: None)
    path = tmp_path / "events.jsonl"
    path.write_text("first\n", encoding="utf-8")
    log = beside.log(path)
    log.write("Zürich\n")
    log.flush()
    log.close()
    assert path.read_bytes().replace(b"\r\n", b"\n") == "first\nZürich\n".encode() and log.closed


PRINTS = """
import os, sys
from gpuwm.io import beside
print("before")
taken = beside.standard_output()
if taken:
    beside._OPEN and next(iter(beside._OPEN)).counts(hold=True)
for step in range(300):
    print(f"step {step}", flush=step % 3 == 0 or step % 50 == 0)
    if step % 50 == 0:
        print(f"note {step}", file=sys.stderr, flush=True)
if taken:
    next(iter(beside._OPEN)).counts(hold=False)
print("taken" if taken else "left")
END
"""
WANTED = ["before", *(line for step in range(300) for line in (
    [f"step {step}", f"note {step}"] if step % 50 == 0 else [f"step {step}"]))]


@pytest.mark.parametrize("end, code, last", [
    ("", 0, []), ("sys.exit(3)", 3, []), ("raise RuntimeError('stop here')", 1, ["RuntimeError: stop here"]),
    ("import atexit; atexit._run_exitfuncs(); print('late')", 0, ["late"])])
def test_what_a_run_prints_into_a_file_is_whole_and_in_order(tmp_path, end, code, last):
    path = tmp_path / "run.log"
    with path.open("w") as out:
        out.write("shell\n")
        out.flush()
        done = subprocess.run([sys.executable, "-c", PRINTS.replace("END", end)], stdout=out, stderr=out, timeout=120)
        out.write("shell again\n")
    lines = path.read_text().splitlines()
    assert done.returncode == code
    assert [line for line in lines if line.split(" ")[0] in ("before", "step", "note")] == WANTED
    assert lines[0] == "shell" and lines[-1] == "shell again"
    assert ("taken" in lines) == (beside._library() is not None)
    assert not last or last[0] in lines   # a -c program shows its failure before its buffered output, here as without this


def test_a_pipe_is_left_alone():
    done = subprocess.run([sys.executable, "-c", PRINTS.replace("END", "")], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.splitlines()[-1] == "left"


def test_a_log_whose_folder_is_missing_says_so_at_once(tmp_path):
    with pytest.raises(OSError, match="events.jsonl") as said:
        beside.log(tmp_path / "none" / "events.jsonl")
    assert said.value.errno == errno.ENOENT


@pytest.mark.parametrize("ending", ["pass", "raise SystemExit(3)", "raise RuntimeError('the run failed')"])
def test_what_a_process_handed_over_is_in_the_file_when_it_has_ended(tmp_path, ending):
    program = f"""
import sys
from gpuwm.io import beside
log = beside.log(sys.argv[1])
for line in range(5000):
    log.write(f"{{line}}\\n"); beside.WAIT_SECONDS = 0.0; log.flush()
{ending}
"""
    subprocess.run([sys.executable, "-c", program, str(tmp_path / "log")], capture_output=True, timeout=120)
    assert (tmp_path / "log").read_text().split() == [str(line) for line in range(5000)]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork on this system")
def test_a_forked_process_begins_its_own_writer(held_log, tmp_path):
    held_log.write("parent\n")
    held_log.flush()                                # the lock and the thread of the parent mean nothing in the child
    child = os.fork()
    if child == 0:
        try:
            held_log.write("child\n")
            held_log.flush()
            beside.settle_all(5.0)
        finally:
            os._exit(0)
    limit = time.monotonic() + 30.0
    while os.waitpid(child, os.WNOHANG)[0] == 0:
        assert time.monotonic() < limit, "the forked process stands still"
        time.sleep(0.01)
    assert (tmp_path / "progress.jsonl").read_text() == "child\n"
    held_log._file.counts(hold=False)
    held_log.close()
    assert (tmp_path / "progress.jsonl").read_text() == "child\nparent\n"
