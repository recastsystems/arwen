"""The numbers in the lines of a following child: every segment counts from its own start."""

from datetime import datetime, timedelta
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import downscale, offline_child_run as child_run
from gpuwm.moving_close import Closing, Seam, settled_on_the_way_out
from gpuwm.offline_child_carry import Carry
from gpuwm.offline_child_resume import seek_child_clock
from gpuwm.offline_child_run import _child_boundary_clock, _log, _SegmentCounts
from test_downscale_carry_on import Chain, chain  # noqa: F401
from test_moving_close import _files_beside

START = datetime(2024, 5, 21, 20)
SECONDS = 300           # of one segment
FRAME = 60


def lines(index, dt, *, whole, follows=True):
    """What the lines of segment ``index`` say at every frame, off the clock that segment runs on."""
    steps, every = round(SECONDS / dt), round(FRAME / dt)
    began = START + timedelta(seconds=SECONDS * index)
    carry = (Carry(Path("before.npz"), (0, 0), None, steps * index, float(SECONDS * index), START, None)
             if whole and index else None)
    done = 0 if carry is None else carry.steps
    clock = _child_boundary_clock(SimpleNamespace(dt=dt, grid_id=2), lbc_interval_seconds=float(SECONDS),
                                  steps=done + steps, output_steps=every)
    seek_child_clock(clock, done)
    args = SimpleNamespace(simulation_start=START if follows else None,
                           warm_start={"whole": whole} if index else None)
    told = _SegmentCounts.of(args, carry, clock, began)
    rows = []
    for step in range(done + 1, done + steps + 1):
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        clock.advance()
        if (step - done) % every == 0:
            rows.append((told.step(step), told.step(done + steps), told.seconds(clock), told.nest(clock)))
    return rows, clock


@pytest.mark.parametrize("whole", [True, False])
@pytest.mark.parametrize("dt", [5 / 3, 1 / 3, 0.75])
def test_three_segments_say_what_they_said_before_the_carry(dt, whole):
    """Step 36 of 180 at 60 s in every segment, as gpuwm 3.1.2 printed them; the nest's own time beside it."""
    every, steps = round(FRAME / dt), round(SECONDS / dt)
    for index in range(3):
        rows, clock = lines(index, dt, whole=whole)
        assert [row[:3] for row in rows] == [
            (every * n, steps, float(FRAME * n)) for n in range(1, SECONDS // FRAME + 1)]
        assert [row[3] for row in rows] == [
            {"nest_seconds": float(SECONDS * index + FRAME * n)} for n in range(1, SECONDS // FRAME + 1)]
        # The clock itself still stands where the carry put it.
        assert clock.elapsed_seconds == SECONDS * (index + 1 if whole else 1)


def test_seconds_between_whole_ones_are_those_of_a_clock_of_its_own():
    """A step of a third of a second: no digit differs from a segment that began at zero."""
    carried, own = lines(2, 1 / 3, whole=True)[1], lines(0, 1 / 3, whole=True)[1]
    counts = _SegmentCounts(1800, 1800 * carried.spec.step_ticks, carried.tick_den, 0.0)
    for back in (1, 7, 100):
        carried.ticks -= back * carried.spec.step_ticks
        own.ticks -= back * own.spec.step_ticks
        assert counts.seconds(carried) == own.elapsed_seconds


def test_a_child_of_its_own_has_no_nest_seconds():
    rows, clock = lines(0, 1.5, whole=False, follows=False)
    assert rows[0] == (40, 200, 60.0, {}) and clock.elapsed_seconds == SECONDS


def test_progress_is_said_after_the_line_that_names_the_segment(capsys):
    """The model may be some steps on when the files of the segment before are done."""
    before = Closing()
    before.record, before.next_line = before.say_next, "segment 2 of 3"
    before.say(_log, "child_step", elapsed_seconds=60.0)
    before.say(_log, "child_step", elapsed_seconds=120.0)
    assert capsys.readouterr().out == ""
    before.settle()
    before.say(_log, "child_step", elapsed_seconds=180.0)
    first, *rows = capsys.readouterr().out.splitlines()
    assert first == "segment 2 of 3" and [json.loads(row)["elapsed_seconds"] for row in rows] == [60.0, 120.0, 180.0]


def test_a_segment_whose_files_failed_names_no_successor(capsys):
    before = Closing()
    before.record, before.next_line, before.error = before.say_next, "segment 2 of 3", OSError("no space left")
    before.say(_log, "child_step", elapsed_seconds=60.0)
    before.leave()
    assert before.settled and capsys.readouterr().out == ""


@pytest.mark.parametrize("error", [ValueError("the wind went"), KeyboardInterrupt()])
@pytest.mark.parametrize("files", ["written", "failed"])
def test_a_segment_that_ends_early_says_its_progress_before_its_error(tmp_path, monkeypatch, capsys, error, files):
    """Its error comes while the files of the segment before are still being written."""
    before, writing = Closing(), threading.Event()

    def write():
        writing.wait(5)
        if files == "failed":
            raise OSError("no space left")

    before.take(write, report={}, checkpoint=tmp_path / "rst.npz")
    before.record, before.next_line = before.say_next, "segment 2 of 3"
    before.start()

    def run(args, progress):
        progress.outdir = tmp_path
        progress.events = SimpleNamespace(emit=lambda event, **row: print(event, row.get("model_seconds", row.get("interrupted", ""))),
                                          close=lambda: None)
        args._seam.before.say(progress.emit, "model_progress", model_seconds=60.0, outer_step=36)
        writing.set()
        raise error

    monkeypatch.setattr(child_run, "_run", run)
    with pytest.raises(type(error)):
        child_run._run_with_receipts(SimpleNamespace(_seam=Seam(before=before, after=None)))
    said = capsys.readouterr().out.splitlines()
    lines = [line.strip() for line in said if line.startswith(("segment", "model_progress", "failed"))]
    last = "failed True" if isinstance(error, KeyboardInterrupt) else "failed"      # interrupted: true is a stop
    assert lines[-1] == last
    assert lines[:-1] == (["segment 2 of 3", "model_progress 60.0"] if files == "written" else [])
    assert before.settled and (before.error is None) == (files == "written")


@pytest.mark.parametrize("broken,record,why", [
    (None, False, "the wind went"), (1, False, "no space left"), (None, True, "the record is full")])
def test_a_chain_whose_segment_ends_early_names_every_error(tmp_path, monkeypatch, capsys, broken, record, why):
    """Segment 3 of 4 ends while the files of segment 2 are written: these go well, fail, or their record does."""
    chain, out = Chain(tmp_path, monkeypatch).frames(), tmp_path / "out"
    _files_beside(chain, monkeypatch, broken=broken)
    piece = downscale.downscale_main

    def ends(args):
        if args.dry_run or Path(args.out).name != "s02":
            return piece(args)
        before = args._seam.before
        if record:
            def full():
                raise OSError("the record is full")
            before.record = full

        def work():
            Path(args.out).mkdir()
            before.say(_log, "child_step", elapsed_seconds=60.0)
            raise ValueError("the wind went")
        return settled_on_the_way_out(before, work)

    monkeypatch.setattr(downscale, "downscale_main", ends)
    with pytest.raises((ValueError, OSError), match=why):
        chain.call(out)
    told = capsys.readouterr()
    rows = [row["folder"][-3:] for row in json.loads((out / "moving-child.json").read_text())["segments"]]
    if why == "the wind went":
        line, step = [text for text in told.out.splitlines() if "segment 3 of 4" in text or "child_step" in text]
        assert "segment 3 of 4" in line and json.loads(step)["elapsed_seconds"] == 60.0
        assert rows == ["s00", "s01"] and "as well" not in told.err
    else:
        assert "segment 3 of 4 had ended as well: the wind went" in told.err
        assert rows == ["s00"] and "segment 3 of 4" not in told.out and not (out / "segments" / "s02").exists()


def test_the_chain_tells_every_segment_when_the_nest_began(chain, tmp_path):  # noqa: F811
    assert chain.call(tmp_path / "through") == 0
    assert chain.ran == [0, 1, 2, 3]
    began = {args.simulation_start for args in chain.asked}
    assert len(began) == 1 and None not in began
