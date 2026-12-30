"""``gpuwm downscale --follow ... --carry-on``: a following child goes on after a stop, or to a later end.

The chain runs here with a stand-in for the model: a segment's frames and checkpoint are digests of the checkpoint it
took over, its shift and its cut of the parent, so a chain that went on wrongly differs in every later word.  Each case
that goes on is compared with the chain that ran through, file for file.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from gpuwm import downscale
from gpuwm import moving_downscale as moving
from gpuwm.offline_child import OfflineChildContractError

START = datetime(2024, 10, 9, 13)
FRAME, PIECE = 300, 900                 # the parent's frame interval and --follow-every, seconds
THROUGH = 3600
RUN = downscale.downscale_main          # the real door


def _digest(*words) -> str:
    return hashlib.sha256("|".join(map(str, words)).encode()).hexdigest()


def _name(domain, seconds, stem="wrfout"):
    return f"{stem}_d{domain:02d}_{START + timedelta(seconds=seconds):%Y-%m-%d_%H_%M_%S}"


class _Grid:
    def latlon_to_ij(self, lat, lon):
        return float(lon) + 1.0, float(lat) + 1.0


class Stop(BaseException):
    """The process ends here."""


class Chain:
    """One parent folder and the calls on it."""

    def __init__(self, root: Path, patch, wait: Path | None = None):
        self.root, self.wait = root, wait
        self.ran: list[int] = []        # the segments the stand-in ran, by index
        self.asked = []                 # what the door was asked for, segment by segment
        self.stop = None                # (segment, frame) at which the process ends
        self.fail = None                # a segment whose report says FAIL
        self.seen = []                  # the run folder's files when a segment began
        self.disk = None                # why the disk is too small
        self.reviewed, self.asked = [], []      # what the review priced, and the call of each segment
        self.moved = 0
        self.parent = root / "parent"
        self.path = root / "path.csv"
        self.parent.mkdir(exist_ok=True)
        if not self.path.exists():
            self.track()
        patch.setattr(downscale, "_discover_parent_series",
                      lambda paths, domain: sorted(Path(paths[0]).glob("wrfout_d02_*")))
        patch.setattr(downscale, "_frame_spacing_m", lambda path: 1000.0)
        patch.setattr(downscale, "downscale_main", self.piece)
        patch.setattr("gpuwm.io.restart.read_restart_header", lambda path: {"config": {"spec_bdy_width": 5}})
        patch.setattr("gpuwm.resume.discover_checkpoint_sets", lambda folder: list(Path(folder).glob("gpuwmrst*")))
        patch.setattr(downscale, "_resolve_parent_restart", lambda spec, frames, domain: (
            sorted(self.parent.glob("gpuwmrst_d02_*"))[-1] if spec == "latest" else Path(spec)))
        patch.setattr(moving, "frame_footprints", self.footprints)
        patch.setattr(moving, "path_ground", lambda segments, grid, ratio: [])
        patch.setattr(moving, "crop_segment", self.cut)
        patch.setattr(moving, "window_physics_evidence", lambda restart, target, nx, ny: Path(target))
        patch.setattr(moving, "strip_accumulations", lambda segment, first, ratio, target: None)
        patch.setattr(moving, "derived_child", lambda folder, ratio: moving.OwnChild(folder / "child.toml", None, ratio))
        # The stand-in's checkpoints hold no settings (tests/test_a_run_keeps_its_settings.py).
        patch.setattr(moving, "_settings_it_began_with", lambda checkpoint, own: {})
        patch.setattr(moving, "_corner", lambda path: (0.0, 0.0, 90, 90, 333.0))
        patch.setattr(moving, "read_window_fields",
                      lambda path, names, **window: {"PSFC": np.frombuffer(Path(path).read_bytes(), "u1")})

    def frames(self, until=THROUGH, since=0, words="first"):
        for seconds in range(since, until + 1, FRAME):
            (self.parent / _name(2, seconds)).write_text(_digest(words, seconds))
        self.checkpoint(until)
        return self

    def checkpoint(self, seconds):
        (self.parent / f"{_name(2, seconds, 'gpuwmrst')}.npz").write_text("parent")

    def track(self, shift=0.0):
        rows = [f"{START + timedelta(seconds=s):%Y-%m-%d_%H:%M:%S},{100 + s / 300 + shift},{90 + s / 150}"
                for s in range(0, 4 * THROUGH, FRAME)]
        self.path.write_text("\n".join(["valid_time,lat,lon", *rows]) + "\n")

    def footprints(self, frames):
        return [moving.Footprint(Path(f), moving._frame_time(Path(f)), self.moved, 0, 200, 200) for f in frames], _Grid()

    def cut(self, segment, folder, grid, *, one_ground=False):
        folder.mkdir(parents=True, exist_ok=True)
        for frame in segment.frames:
            (folder / frame.path.name).write_bytes(frame.path.read_bytes())
        shape = segment.window_ny, segment.window_nx
        cuts = [{"source": str(f.path), "target": str(folder / f.path.name)} for f in segment.frames]
        return {"frames": cuts, "geometry_disagreement": {}, "centre_latlon": [0.0, 0.0], "seconds": 0.0, "workers": 1,
                "reference": {"XLAT": np.zeros(shape), "XLONG": np.zeros(shape)}}

    def piece(self, args):
        """One segment: create-only, as the door is."""
        out, cut = Path(args.out), Path(args.parent[0])
        if args.dry_run:                # the review of what is left, before anything is taken away
            self.reviewed.append(args.chain_disk)
            downscale.derived_child_config_path(out, dry_run=True).write_text("[run]\nnx = 90\n", "utf-8")
            downscale._write_downscale_plan(downscale.downscale_plan_path(out, dry_run=True), {
                "disk": {**args.chain_disk, "refusal": self.disk}})
            return 0
        index = int(out.name[1:])
        self.ran.append(index)
        self.seen.append({path.name for path in out.parent.parent.iterdir()})
        assert args.follow is None and args.carry_on is False
        self.asked.append(args)
        out.mkdir()
        state = _digest(None if args.warm_from is None else Path(args.warm_from).read_text(), args.warm_shift)
        frames = sorted(cut.glob("wrfout_d02_*"))
        for k, frame in enumerate(frames):
            if self.wait is not None and index == 2:
                while not self.wait.exists():
                    time.sleep(0.02)
            if self.stop == (index, k):
                raise Stop
            state = _digest(state, frame.read_text())
            (out / frame.name.replace("_d02_", "_d03_")).write_text(state)
            picture = out / "png" / "refl" / f"{frame.name[-8:]}.png"
            picture.parent.mkdir(parents=True, exist_ok=True)
            picture.write_text(state)
        last = out / f"{frames[-1].name.replace('wrfout_d02_', 'gpuwmrst_d03_')}.npz"
        last.write_text(state)
        (out / "child.toml").write_text("[run]\nspec_zone = 1\n")
        (out / "report.json").write_text(json.dumps({
            "result": "FAIL" if self.fail == index else "PASS", "final_restart": str(last),
            "warm_start": {"physics_epoch_seconds": 60.0} if index else None,
            "placement": {"i_parent_start": 7, "j_parent_start": 7}}))
        self.asked.append(args)
        return 0

    def call(self, out, *words, seconds=THROUGH, restart=None):
        parser = argparse.ArgumentParser()
        downscale.register_cli(parser.add_subparsers())
        hours = [] if seconds is None else ["--hours", repr(seconds / 3600)]
        args = parser.parse_args([
            "downscale", str(self.parent), "--parent-restart", restart or str(self.parent / "fixed.npz"),
            "--follow", "target", "--follow-target", "path", "--follow-path", str(self.path), "--child-size", "90",
            "--follow-every", str(PIECE), *hours, "--out", str(out), *words])
        self.ran, self.seen, self.reviewed, self.asked = [], [], [], []
        return moving.moving_downscale_main(args)

    def stopped(self, out, segment, frame, words=(), **kw):
        self.stop = (segment, frame)
        with pytest.raises(Stop):
            self.call(out, *words, **kw)
        self.stop = None
        return out

    def refused(self, out, match, *words, **kw):
        """The call is refused with ``match`` and not one word of the folder is another afterwards."""
        before = _tree(out)
        with pytest.raises((moving.MovingDownscaleRefusal, OfflineChildContractError), match=match) as caught:
            self.call(out, *words, **kw)
        assert _tree(out) == before and self.ran == []
        return str(caught.value)


def _tree(root: Path) -> dict:
    return {str(path.relative_to(root)): os.readlink(path) if path.is_symlink() else path.read_bytes()
            for path in sorted(Path(root).rglob("*")) if path.is_symlink() or path.is_file()}


def _words(out: Path) -> dict:
    """Every file of a run folder; of the two records everything but the clock and the folder's own name."""
    def plain(value):
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items() if k not in ("wall_seconds", "seconds")}
        return [plain(v) for v in value] if isinstance(value, list) else value

    return {name: plain(json.loads(data.decode().replace(json.dumps(str(out))[1:-1], "OUT")))
            if name.endswith(".json") else data for name, data in _tree(out).items()}


@pytest.fixture
def chain(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUWM_FETCH_LOCK_ROOT", str(tmp_path / "locks"))
    chain = Chain(tmp_path, monkeypatch)
    (chain.parent / "fixed.npz").write_text("parent")
    return chain.frames()


@pytest.fixture
def through(chain, tmp_path):
    """The chain that ran through, four segments."""
    assert chain.call(tmp_path / "through") == 0 and chain.ran == [0, 1, 2, 3]
    return _words(tmp_path / "through")


# --- the five cases of the list ------------------------------------------------------------------

def test_without_the_switch_a_used_folder_is_refused_as_before(chain, tmp_path):
    chain.call(tmp_path / "a")
    assert chain.refused(tmp_path / "a", "already holds files") == f"--out {tmp_path / 'a'} already holds files"


def test_a_chain_that_is_whole_runs_nothing(chain, through, tmp_path, capsys):
    assert chain.call(tmp_path / "through", "--carry-on") == 0 and chain.ran == []
    assert "4 of 4 segment(s) are done already" in capsys.readouterr().out
    assert _words(tmp_path / "through") == through


@pytest.mark.parametrize("segment,frame", [(1, 0), (1, 2), (3, 1), (3, 3)])
def test_a_stopped_chain_goes_on_as_if_it_had_not_stopped(chain, through, tmp_path, segment, frame):
    out = chain.stopped(tmp_path / "a", segment, frame)
    assert chain.call(out, "--carry-on") == 0
    assert chain.ran == list(range(segment, 4)) and _words(out) == through


def test_ground_that_does_not_come_later_says_what_is_finished_and_how_to_go_on(chain, through, tmp_path, monkeypatch):
    """The refusal named the files that were missing, not that the forecast so far stays."""
    from gpuwm.static import highres_fetch as hf

    begun, broken, piece = [], [True], downscale.downscale_main

    def door(args):
        if not args.dry_run:
            begun.append(hf.forecast_begun())
            if broken and Path(args.out).name == "s02":
                raise hf.HighresFetchRefusal("0.1 MB did not come.", remedy="remedy: look at the line.")
        return piece(args)

    monkeypatch.setattr(downscale, "downscale_main", door)
    monkeypatch.setattr(sys, "argv", ["/any/gpuwm", "downscale", "my frames", "--follow", "target"])
    out = tmp_path / "a"
    with pytest.raises(hf.HighresFetchRefusal) as stop:
        chain.call(out)
    assert str(stop.value) == ("0.1 MB did not come.  Of 4 segments, segments 1 to 2 are finished and kept in "
                               f"{out}")
    quote = '"' if os.name == "nt" else "'"
    assert stop.value.remedy == ("remedy: look at the line.  Then go on with segment 3: gpuwm downscale "
                                 f"{quote}my frames{quote} --follow target --carry-on")
    monkeypatch.setattr(sys, "argv", ["a-program"])
    assert moving._line_to_go_on() == "the same call with --carry-on"
    broken.clear()
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [2, 3] and _words(out) == through
    # Before the first segment of a call nothing waits: there the whole file may come.
    assert begun == [False, True, True, False, True]


@pytest.mark.parametrize("words,named", [
    (["--child-levels", "80,1.75"], "--child-levels"), (["--les-closure", "tke"], "--les-closure"),
    (["--render-products", "none"], "--render-products"), (["--output-interval-seconds", "150"], "output_interval"),
    (["--child-size", "96"], "child nx"), (["--ratio", "5"], "child ratio")])
def test_another_setting_is_refused_by_name(chain, tmp_path, words, named):
    out = chain.stopped(tmp_path / "a", 2, 1)
    chain.refused(out, named, "--carry-on", *words)


def test_a_chain_goes_on_with_its_first_segments_child_and_clock(chain, tmp_path):
    """The next segment is the child ``s00`` wrote, whole, its physics counting from where the chain's did."""
    out = chain.stopped(tmp_path / "a", 2, 1)
    chain.asked.clear()
    assert chain.call(out, "--carry-on") == 0
    first = chain.asked[0]
    assert (Path(first.out).name, first.child_config) == ("s02", out / "child.toml")
    assert first.carry_whole and first.carry_epoch == 60.0 and first.child_config_sha256


@pytest.mark.parametrize("gone", ("s00", "child.toml"))
def test_the_childs_settings_are_read_before_anything_is_taken_away(chain, tmp_path, gone):
    """They were read from the first segment's folder after the unfinished one had been removed."""
    import shutil

    out = chain.stopped(tmp_path / "a", 2, 1)
    chain.asked.clear()
    if gone == "s00":
        shutil.rmtree(out / "segments" / "s00")
        assert chain.call(out, "--carry-on") == 0
        assert chain.asked[0].child_config == out / "child.toml"
    else:
        (out / "child.toml").unlink()
        chain.refused(out, "child.toml is missing", "--carry-on")


@pytest.mark.parametrize("option", ["--output-config", "--lake-state-path"])
def test_a_file_that_changed_under_its_name_is_refused(chain, tmp_path, option):
    """Also where the parser hands the name on as text."""
    named = tmp_path / "named.file"
    named.write_text("one")
    out = chain.stopped(tmp_path / "a", 2, 1, words=(option, str(named)))
    named.write_text("two")
    said = chain.refused(out, option, "--carry-on", option, str(named))
    assert said.count("sha256") == 2
    named.write_text("one")
    assert chain.call(out, "--carry-on", option, str(named)) == 0


def test_another_path_is_refused_and_a_longer_one_is_not(chain, tmp_path):
    out = chain.stopped(tmp_path / "a", 2, 1)
    chain.track(shift=2.0)
    chain.refused(out, "segment 1 of .* is not the one planned now .child_lattice_start", "--carry-on")
    chain.track()
    chain.path.write_text(chain.path.read_text() + "2024-10-10_13:00:00,150,150\n")
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [2, 3]
    chain.call(tmp_path / "through")
    assert _words(out) == _words(tmp_path / "through")


# --- a later end ---------------------------------------------------------------------------------

@pytest.mark.parametrize("seconds,ran", [
    (2 * PIECE, [2, 3]), (3 * PIECE, [3]),
    (2 * PIECE + FRAME, [2, 3]),                          # the earlier end cut the third segment short
    (PIECE - FRAME, [0, 1, 2, 3])])                       # shorter than one --follow-every
def test_a_later_end_gives_the_chain_that_ran_through(chain, through, tmp_path, seconds, ran):
    out = tmp_path / "a"
    assert chain.call(out, seconds=seconds) == 0
    assert chain.call(out, "--carry-on") == 0
    assert chain.ran == ran and _words(out) == through
    # While it goes on, the folder does not say that it is finished.
    assert "report.json" not in chain.seen[0] and not any(name.startswith("gpuwmrst") for name in chain.seen[0])


def test_a_later_end_after_a_stop_and_twice(chain, through, tmp_path):
    out = chain.stopped(tmp_path / "a", 1, 1, seconds=2 * PIECE)
    assert chain.call(out, "--carry-on", seconds=2 * PIECE + 2 * FRAME) == 0 and chain.ran == [1, 2]
    chain.stop = (2, 3)
    with pytest.raises(Stop):
        chain.call(out, "--carry-on")
    chain.stop = None
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [2, 3] and _words(out) == through


@pytest.mark.parametrize("seconds", [2 * PIECE, 3 * PIECE + FRAME])
def test_an_earlier_end_takes_nothing_away(chain, through, tmp_path, seconds):
    chain.refused(tmp_path / "through", "already reaches 2024-10-09T14:00:00Z", "--carry-on", seconds=seconds)


# --- checkpoints, the parent ---------------------------------------------------------------------

def _checkpoint(out, index):
    return next((out / "segments" / f"s{index:02d}").glob("gpuwmrst*"))


def test_a_missing_checkpoint_goes_back_to_the_newest_there_is(chain, through, tmp_path):
    out = chain.stopped(tmp_path / "a", 3, 1)
    for index in (0, 2):
        _checkpoint(out, index).unlink()
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [2, 3]
    name = f"segments/s00/{_name(3, PIECE, 'gpuwmrst')}.npz"
    assert _words(out) == {key: value for key, value in through.items() if Path(key) != Path(name)}


def test_a_disk_too_small_for_what_is_left_is_said_before_anything_goes(chain, through, tmp_path):
    out = chain.stopped(tmp_path / "a", 2, 1)
    s02 = out / "segments" / "s02"
    alone = sum(path.stat().st_size for path in s02.rglob("*") if path.is_file())
    cut = sum(path.stat().st_size for path in (out / "segments" / "s02-parent").iterdir())
    os.link(next(s02.glob("wrfout_d03*")), tmp_path / "kept elsewhere")
    kept = (tmp_path / "kept elsewhere").stat().st_size
    chain.disk = "this following child would write about 9.0 GiB"
    chain.refused(out, "would write about 9.0 GiB", "--carry-on")
    asked, = chain.reviewed
    assert asked["segment_seconds"] == [900.0, 900.0]                       # s02 and s03
    # What the unfinished segment gives back, a file with two names in the run folder once, one named elsewhere not.
    # The review's own cut lies on that disk too and goes again.  (A stopped chain has no report.json.)
    own = 4 * asked["parent_window_bytes"] // 8
    assert asked["freed_bytes"] == alone - kept + cut + own
    assert asked["outdir"] == str(out) and asked["carry_on"] is True
    chain.disk = None
    assert chain.call(out, "--carry-on") == 0 and _words(out) == through
    assert chain.ran == [2, 3] and all(getattr(call, "chain_disk", None) is None for call in chain.asked)


def test_the_check_of_what_is_left_is_on_the_disk_of_the_run(chain, through, tmp_path, monkeypatch, capsys):
    """THE BREAKAGE: it cut its segment into the temporary folder and asked that disk, main memory on many machines."""
    out = chain.stopped(tmp_path / "a", 2, 1)
    (tmp_path / "memory").mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "memory"))
    asked, stand_in = [], downscale.downscale_main

    def door(args):
        if args.dry_run:
            asked.append(Path(args.out).parent)
            print("warning: said again by the run", file=sys.stderr)
        return stand_in(args)

    monkeypatch.setattr(downscale, "downscale_main", door)
    killed = out / f"{moving.REVIEW_FOLDER}killed"
    killed.mkdir()
    assert chain.call(out, "--carry-on") == 0 and _words(out) == through and not killed.exists()
    assert [folder.parent for folder in asked] == [out] and "said again" not in capsys.readouterr().err


def test_a_disk_too_full_for_the_check_is_named(chain, tmp_path, monkeypatch):
    out = chain.stopped(tmp_path / "a", 2, 1)

    def full(*args, **options):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(moving, "crop_segment", full)
    chain.refused(out, "disk that holds .* is full.*Nothing was changed", "--carry-on")


def test_a_run_length_in_rounded_hours_is_the_whole_seconds_it_means(chain, tmp_path):
    """THE BREAKAGE: --hours 0.4167 is 1500.12 s, and the chain was refused as no whole number of the parent's 300 s."""
    assert chain.call(tmp_path / "a", "--hours", "0.4167", seconds=None) == 0 and chain.ran == [0, 1]
    record = json.loads((tmp_path / "a" / "moving-child.json").read_text())
    assert record["child"]["hours"] * 3600.0 == 1500.0


def test_without_any_checkpoint_nothing_is_taken_away(chain, tmp_path):
    out = chain.stopped(tmp_path / "a", 2, 1)
    for index in (0, 1):
        _checkpoint(out, index).unlink()
    chain.refused(out, "no finished segment of .* has its checkpoint", "--carry-on")


def test_a_whole_chain_needs_no_checkpoint(chain, through, tmp_path):
    for index in range(4):
        _checkpoint(tmp_path / "through", index).unlink()
    assert chain.call(tmp_path / "through", "--carry-on") == 0 and chain.ran == []


def test_a_parent_that_went_on_lengthens_the_chain(chain, through, tmp_path):
    """No --hours, and the parent's checkpoint is 'latest': the frames and the checkpoint that came since."""
    out = tmp_path / "a"
    for path in chain.parent.glob("*_d02_*"):
        path.unlink()
    chain.frames(until=2 * PIECE)
    assert chain.call(out, seconds=None, restart="latest") == 0 and chain.ran == [0, 1]
    chain.frames(since=2 * PIECE + FRAME)
    assert chain.call(out, "--carry-on", seconds=None, restart="latest") == 0 and chain.ran == [2, 3]
    first = f"{_name(2, 2 * PIECE, 'gpuwmrst')}.npz"
    record = json.loads((out / "moving-child.json").read_text())
    assert Path(record["parent"]["restart"]).name == first
    ours = {k: v for k, v in _words(out).items() if k != "moving-child.json"}
    assert ours == {k: v for k, v in through.items() if k != "moving-child.json"}
    (chain.parent / first).unlink()
    chain.refused(out, "the parent checkpoint .* is gone", "--carry-on", seconds=None, restart="latest")


def test_another_parent_is_refused(chain, tmp_path):
    out = chain.stopped(tmp_path / "a", 2, 1)
    chain.moved = 1
    chain.refused(out, "the parent's frames are not those", "--carry-on")
    chain.moved = 0
    chain.refused(out, "parent restart", "--carry-on", restart=str(chain.parent / "other.npz"))
    chain.frames(words="run again")
    chain.refused(out, "the parent was run again", "--carry-on")


# --- what is taken away --------------------------------------------------------------------------

def test_only_what_the_run_made_goes(chain, through, tmp_path):
    out = chain.stopped(tmp_path / "a", 2, 2)
    own = {"notes.txt": "mine", "segments/s02-old/wrfout_d03_x": "mine", "segments/s2/a": "mine", "png/mine.png": "mine",
           "segments/readme": "mine", _name(1, THROUGH): "mine", "segments/s01/notes.txt": "mine",
           "gpuwmrst_d03_2024-10-09_20_00_00.npz": "mine"}
    for name, text in own.items():
        (out / name).parent.mkdir(exist_ok=True)
        (out / name).write_text(text)
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [2, 3]
    words = _words(out)
    assert {name: words.pop(str(Path(name))).decode() for name in own} == own
    record = words["moving-child.json"]     # it lists every frame in the folder, whoever's
    record["frames"] = [row for row in record["frames"] if row["frame"] != _name(1, THROUGH)]
    assert words == through


def test_a_cut_made_ahead_and_never_used_goes_too(chain, through, tmp_path):
    out = chain.stopped(tmp_path / "a", 2, 1)
    ahead = out / "segments" / ".follow-x1y2" / "window"
    ahead.mkdir(parents=True)
    (ahead / "wrfout_d02_2024-10-09_13_45_00").write_text("ahead")
    assert chain.call(out, "--carry-on") == 0 and not ahead.parent.exists() and _words(out) == through


def test_a_later_frame_of_somebody_else_is_refused(chain, tmp_path):
    out = chain.stopped(tmp_path / "a", 2, 1)
    (out / _name(3, THROUGH)).write_text("mine")
    chain.refused(out, "later than the last finished segment", "--carry-on")


@pytest.mark.skipif(os.name == "nt", reason="links need a right there")
def test_links_lead_nowhere(chain, through, tmp_path):
    """A segment folder, the segments folder, or a frame that is a link: refused, and what it points at is whole."""
    def linked(name, inner):
        out = chain.stopped(tmp_path / name, 2, 1)
        shutil.move(out / inner, tmp_path / f"{name}-elsewhere")
        (out / inner).symlink_to(tmp_path / f"{name}-elsewhere")
        return out, _tree(tmp_path / f"{name}-elsewhere") if (tmp_path / f"{name}-elsewhere").is_dir() else None

    for name, inner in (("a", "segments/s02"), ("b", "segments"), ("c", _name(3, 2 * PIECE + FRAME))):
        if name == "c":
            out = chain.stopped(tmp_path / name, 2, 2)
            shutil.move(out / inner, tmp_path / "c-elsewhere")
            (out / inner).symlink_to(tmp_path / "c-elsewhere")
            chain.refused(out, "was not made by the unfinished one", "--carry-on")
            assert (tmp_path / "c-elsewhere").is_file()
            continue
        out, there = linked(name, inner)
        chain.refused(out, "is a link|is not a folder this run made", "--carry-on")
        assert _tree(tmp_path / f"{name}-elsewhere") == there
    # A link inside the unfinished segment's own folder goes, what it points at stays.
    out = chain.stopped(tmp_path / "d", 2, 1)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "x").write_text("mine")
    (out / "segments" / "s02" / "data").symlink_to(tmp_path / "data")
    assert chain.call(out, "--carry-on") == 0 and _words(out) == through
    assert (tmp_path / "data" / "x").read_text() == "mine"


def test_a_copy_made_of_hard_links_leaves_the_original_alone(chain, through, tmp_path):
    out = tmp_path / "a"
    chain.call(out, seconds=2 * PIECE + FRAME)
    before = _tree(out)
    shutil.copytree(out, tmp_path / "copy", symlinks=True, copy_function=os.link)
    assert chain.call(tmp_path / "copy", "--carry-on") == 0
    assert _tree(out) == before
    words = _words(tmp_path / "copy")
    for name in ("segments/s00/report.json", "segments/s01/report.json"):     # as they were written, with their place
        words[str(Path(name))]["final_restart"] = through[str(Path(name))]["final_restart"]
    assert words == through
    assert json.dumps(str(out))[1:-1] not in (tmp_path / "copy" / "moving-child.json").read_text()


def test_a_folder_that_is_no_chain_is_refused(chain, tmp_path):
    """The parent's own folder, a chain stopped in its first segment, a record of an older version or cut short."""
    chain.refused(chain.parent, "no moving-child.json", "--carry-on")
    out = chain.stopped(tmp_path / "a", 0, 2)
    chain.refused(out, "no segment was finished there", "--carry-on")
    out = chain.stopped(tmp_path / "b", 2, 1)
    record = json.loads((out / "moving-child.json").read_text())
    call = record.pop("call")
    (out / "moving-child.json").write_text(json.dumps(record))
    (out / "moving-child.json").write_text(json.dumps({**record, "call": call, "schema": "another"}))
    chain.refused(out, "is not a following child's record", "--carry-on")
    (out / "moving-child.json").write_text(json.dumps({**record, "call": call})[:-40])
    chain.refused(out, "cannot be read", "--carry-on")


def _by_3_1_2(chain, out, segment, frame, *words):
    """A chain stopped as 3.1.2 leaves it: a record without its call and without a kind of move, no unfinished words."""
    with pytest.MonkeyPatch.context() as older:
        older.setattr(moving, "goes_on_whole", lambda args: False)
        chain.stopped(out, segment, frame, words)
    record = json.loads((out / "moving-child.json").read_text())
    del record["call"], record["child"]["seam"]
    for row in record["segments"]:
        del row["parent_blended_rows"]
    (out / "moving-child.json").write_text(json.dumps(record))
    return out


def test_a_chain_of_3_1_2_goes_on_by_its_own_moves(chain, tmp_path, monkeypatch):
    """THE BREAKAGE: every storm nest begun with a public version was sent to begin again ("made by a version that did
    not note its settings"), though its child, its checkpoints and its places all stand in its folder."""
    from gpuwm.moving_downscale import MOVING_CHILD_RECORD

    begun = {"rk_order": 3}
    monkeypatch.setattr(moving, "_settings_it_began_with", lambda checkpoint, own: begun)
    out = _by_3_1_2(chain, tmp_path / "a", 2, 1)
    kept = {name: data for name, data in _tree(out).items() if "s00" in name or "s01" in name}
    # Stopped once more by this version, and carried on again.
    chain.stop = (3, 1)
    with pytest.raises(Stop):
        chain.call(out, "--carry-on")
    chain.stop = None
    asked = chain.asked[:1]
    assert json.loads((out / MOVING_CHILD_RECORD).read_text())["begun_by"] == "3.1.3 or older"
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [3]
    for args in [*asked, *chain.asked[:1]]:
        assert args.carry_whole is False and args.begun_with == begun and not args.parent_pressure
        assert Path(args.child_config) == out / "child.toml" and args.warm_strip is None
    assert {name: data for name, data in _tree(out).items() if name in kept} == kept
    record = json.loads((out / MOVING_CHILD_RECORD).read_text())
    assert record["child"]["seam"] == "restarted" and len(record["segments"]) == 4 and record["result"] == "PASS"
    # ... with the words of the same chain that nothing stopped.
    with monkeypatch.context() as older:
        older.setattr(moving, "goes_on_whole", lambda args: False)
        assert chain.call(tmp_path / "through") == 0
    frames = lambda folder: {path.name: path.read_bytes() for path in folder.glob("wrfout_d03_*")}
    assert frames(out) == frames(tmp_path / "through") and len(frames(out)) == 13


@pytest.mark.parametrize("words, named", [
    (("--parent-pressure",), "--parent-pressure False, this call has True"),
    (("--ratio", "2"), "child ratio = 3, this call has 2"),
    (("--moist-adv-opt", "2"), "moist_adv_opt = 1 there, 2 now"),
    (("--physics-profile", "parent"), "child physics 'the default' there, 'parent' now"),
    (("--child-levels", "3"), "other heights of the levels"),
])
def test_other_options_than_a_chain_of_3_1_2_began_with_are_refused_by_name(chain, tmp_path, monkeypatch, words, named):
    """Such a record holds no options: the child it derived is held against the one today's options derive."""
    out = _by_3_1_2(chain, tmp_path / "a", 2, 1)
    text = ("# child physics: {suite}; every other setting from the parent\n[grid]\nnx = 90\n[run]\nmoist_adv_opt = {moist}\n"
            "time_step_sound = {sound}\neta_levels = [1.0, {eta}, 0.0]\n")
    (out / "child.toml").write_text(text.format(suite="the default", moist=1, sound=6, eta=0.5))
    door = downscale.downscale_main

    def derives(args):
        rc = door(args)
        if args.dry_run and args.child_config is None:
            downscale.derived_child_config_path(Path(args.out), dry_run=True).write_text(text.format(
                suite=args.physics_profile or "the default", moist=args.moist_adv_opt or 1, sound=4,
                eta=0.4 if args.child_levels else 0.5))
        return rc

    monkeypatch.setattr(downscale, "downscale_main", derives)
    chain.refused(out, named.replace("(", "\\("), "--carry-on", *words)
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [2, 3]     # time_step_sound is the version's alone


@pytest.mark.parametrize("option, before, now", [
    ("--child-levels", "64,1.75", None), ("--child-transport", "steering", "linear"), ("--edge-hold", 6.0, 0.0),
    ("--child-surface-from", "/a/wrfinput_d03", None), ("--lake-state", "forcing", "auto")])
def test_an_option_forgotten_at_a_chain_of_3_1_2_is_asked_for_by_name(chain, tmp_path, monkeypatch, option, before, now):
    """None of these stands in the child's file; the plan of a finished segment holds them."""
    out = _by_3_1_2(chain, tmp_path / "a", 2, 1)

    def plan(value):
        told = value
        for key in reversed(moving._OPTIONS_IN_THE_PLAN[option]):
            told = {key: told}
        return told

    (out / "segments" / "s00" / "downscale-plan.json").write_text(json.dumps(plan(before)))
    door, asked = downscale.downscale_main, [now]

    def reviews(args):
        rc = door(args)
        if args.dry_run:
            path = downscale.downscale_plan_path(Path(args.out), dry_run=True)
            path.write_text(json.dumps({**json.loads(path.read_text()), **plan(asked[-1])}))
        return rc

    monkeypatch.setattr(downscale, "downscale_main", reviews)
    chain.refused(out, f"was made with {option} {before}, this call has {now}", "--carry-on")
    asked.append(before)
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [2, 3]


def test_a_chain_of_3_1_2_without_its_childs_file_names_it(chain, tmp_path):
    out = _by_3_1_2(chain, tmp_path / "a", 2, 1)
    (out / "child.toml").unlink()
    chain.refused(out, "child.toml is missing, which holds this child's settings", "--carry-on")


def test_a_new_folder_is_an_ordinary_start(chain, through, tmp_path):
    assert chain.call(tmp_path / "a", "--carry-on") == 0 and _words(tmp_path / "a") == through


def test_a_stop_while_it_takes_away_loses_nothing(chain, through, tmp_path, monkeypatch):
    out = tmp_path / "a"
    chain.call(out, seconds=2 * PIECE + FRAME)
    remove = shutil.rmtree

    def half(folder, *rest, **kw):
        if Path(folder).name.startswith(moving.REVIEW_FOLDER):      # the review's own
            return remove(folder, *rest, **kw)
        next(Path(folder).glob("wrfout*")).unlink()
        raise Stop

    monkeypatch.setattr(moving.shutil, "rmtree", half)
    with pytest.raises(Stop):
        chain.call(out, "--carry-on")
    monkeypatch.setattr(moving.shutil, "rmtree", remove)
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [2, 3] and _words(out) == through


def test_a_segment_that_failed_is_run_again(chain, through, tmp_path):
    chain.fail = 2
    assert chain.call(tmp_path / "a") == 1 and chain.ran == [0, 1, 2]
    chain.fail = None
    assert chain.call(tmp_path / "a", "--carry-on") == 0 and chain.ran == [2, 3]
    assert _words(tmp_path / "a") == through


# --- the call ------------------------------------------------------------------------------------

def test_the_card_and_the_tiles_may_change_and_a_newer_versions_option_left_alone_is_none(chain, through, tmp_path):
    """A chain stopped whole was refused ``--tiles on``, and one stopped in tiles was refused without them."""
    out = chain.stopped(tmp_path / "a", 2, 1)
    record = json.loads((out / "moving-child.json").read_text())
    assert record["call"].pop("until_strip_end") == "False" and record["call"].pop("child_levels") is None
    assert "tiles" not in record["call"]
    record["call"]["tiles"] = "on"      # versions up to 3.1.3 noted and compared it
    (out / "moving-child.json").write_text(json.dumps(record))
    assert chain.call(out, "--carry-on", "--tiles", "off", "--vram-gib", "12", "--no-memory-gate") == 0
    assert _words(out) == through
    record["call"]["les_closure"] = "tke"
    (out / "moving-child.json").write_text(json.dumps(record))
    chain.refused(out, "--les-closure tke, this call has smagorinsky", "--carry-on")


def test_maps_that_were_not_drawn_still_give_the_exit_code(chain, tmp_path):
    from gpuwm import products_missing
    out = chain.stopped(tmp_path / "a", 2, 1)
    products_missing.write(out / "segments" / "s01", [products_missing.missing_row("maps", "no renderer")])
    assert chain.call(out, "--carry-on") == products_missing.MAPS_NOT_DRAWN_EXIT


def test_every_segment_after_the_first_is_priced_on_a_freed_card(chain, tmp_path, monkeypatch):
    """The door measures the card's free memory; the pool of the segment before still held up to half of it."""
    events, door = [], downscale.downscale_main
    monkeypatch.setattr("gpuwm.card_release.free_between_runs", lambda: events.append("free"))
    monkeypatch.setattr(downscale, "downscale_main", lambda args: events.append(Path(args.out).name) or door(args))
    chain.call(tmp_path / "a")
    assert events == ["s00", "free", "s01", "free", "s02", "free", "s03"]


def test_a_chain_keeps_one_kind_of_start(chain, through, tmp_path, monkeypatch):
    """The pressure and the arithmetic decide what every segment starts from; a chain must not change over."""
    from gpuwm import wrf_exact

    out = chain.stopped(tmp_path / "a", 2, 1, words=("--parent-pressure",))
    chain.refused(out, "made with --parent-pressure True, this call has False", "--carry-on", "--no-parent-pressure")
    chain.refused(out, "made with --all-water-pressure False, this call has True", "--carry-on", "--all-water-pressure")
    with monkeypatch.context() as other:
        other.setattr(wrf_exact, "ENABLED", True)
        chain.refused(out, "made with GPUWM_WRF_EXACT False, this call has True", "--carry-on", "--parent-pressure")
    # A run folder of a version that noted neither knew the balanced start alone.
    record = json.loads((out / "moving-child.json").read_text())
    for key in ("parent_pressure", "all_water_pressure", "GPUWM_WRF_EXACT"):
        del record["call"][key]
    (out / "moving-child.json").write_text(json.dumps(record))
    chain.refused(out, "--parent-pressure", "--carry-on", "--parent-pressure")
    chain.refused(out, "--all-water-pressure", "--carry-on", "--all-water-pressure")
    assert chain.call(out, "--carry-on", "--no-parent-pressure") == 0 and chain.ran == [2, 3]


@pytest.mark.parametrize("option", ["--parent-pressure", "--no-parent-pressure", "--all-water-pressure", None])
def test_a_chain_keeps_the_pressure_it_began_with_when_the_command_names_none(chain, tmp_path, option):
    """The default moved after a version had begun chains with it: they were asked for --parent-pressure."""
    words = () if option is None else (option,)
    assert chain.call(tmp_path / "through", *words) == 0
    out = chain.stopped(tmp_path / "a", 2, 1, words=words)
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [2, 3]
    named = option in ("--parent-pressure", "--no-parent-pressure")
    assert {args.parent_pressure for args in chain.asked} <= {option == "--parent-pressure" if named else None} | {False}
    assert {args.all_water_pressure for args in chain.asked} == {option == "--all-water-pressure"}
    assert _words(out) == _words(tmp_path / "through")


def test_a_dry_run_takes_nothing_away(chain, tmp_path):
    out = chain.stopped(tmp_path / "a", 2, 1)
    chain.refused(out, "--dry-run runs nothing", "--carry-on", "--dry-run")


def test_the_switch_goes_with_follow_alone(tmp_path):
    parser = argparse.ArgumentParser()
    downscale.register_cli(parser.add_subparsers())
    words = ["downscale", str(tmp_path), "--parent-restart", "latest", "--point", "1,2", "--out", str(tmp_path / "o")]
    with pytest.raises(OfflineChildContractError, match="--carry-on goes on with a following child"):
        RUN(parser.parse_args([*words, "--carry-on"]))
    with pytest.raises(OfflineChildContractError, match="chain of segments, and --carry-on goes on"):
        RUN(parser.parse_args([*words, "--follow", "fixed", "--restart", "latest"]))


# --- two processes -------------------------------------------------------------------------------

def this_tree() -> dict:
    """The environment of a second process that imports THIS tree: a script finds the installed gpuwm otherwise, whose
    defaults may be others (a chain it made with the parent's pressure was refused here)."""
    paths = [str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))}


def test_two_processes_do_not_work_in_one_folder(chain, through, tmp_path):
    """While one call runs, --carry-on on its folder is refused; when it was killed, the lock is gone with it."""
    out = tmp_path / "a"
    first = subprocess.Popen([sys.executable, __file__, str(tmp_path), str(out)], stdout=subprocess.DEVNULL, env=this_tree())
    try:
        limit = time.monotonic() + 60
        while not (out / "segments" / "s02").is_dir():
            assert first.poll() is None and time.monotonic() < limit
            time.sleep(0.05)
        said = chain.refused(out, "another gpuwm downscale --follow is working in", "--carry-on")
        assert f"pid {first.pid}" in said
        chain.refused(out, "already holds files")
    finally:
        first.kill()
        first.wait()
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [2, 3] and _words(out) == through


def test_a_call_without_the_switch_runs_where_no_lock_can_be_kept(chain, tmp_path, monkeypatch):
    from gpuwm.fetch_guard import FetchLockRootRefused

    def refuse(*args, **kw):
        raise FetchLockRootRefused("no lock folder")

    monkeypatch.setattr("gpuwm.fetch_guard.ensure_lock_root", refuse)
    assert chain.call(tmp_path / "a", seconds=2 * PIECE) == 0
    with pytest.raises(FetchLockRootRefused):
        chain.call(tmp_path / "a", "--carry-on")


if __name__ == "__main__":              # the first of the two processes: it waits in its third segment
    with pytest.MonkeyPatch.context() as patch:
        Chain(Path(sys.argv[1]), patch, wait=Path(sys.argv[1]) / "go").call(Path(sys.argv[2]))


def test_default_chain_cannot_switch_to_carried_pressure(chain, through, tmp_path):
    out = chain.stopped(tmp_path / "balanced", 2, 1)
    chain.refused(out, "made with --parent-pressure False, this call has True",
                  "--carry-on", "--parent-pressure")
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [2, 3]


@pytest.mark.parametrize("behind", [False, True], ids=["frame", "checkpoint"])
def test_a_full_disk_says_what_is_finished_and_how_to_go_on(chain, through, tmp_path, monkeypatch, behind):
    """A full disk ended in a traceback of the checkpoint's writer, or in a sentence without the finished segments."""
    broken, piece = ["s02"], downscale.downscale_main

    def door(args):
        if not args.dry_run and Path(args.out).name in broken:
            full = OSError(errno.ENOSPC, "No space left on device")
            if behind:
                raise RuntimeError(f"the checkpoint writer failed: {full}") from full
            raise full
        return piece(args)

    monkeypatch.setattr(downscale, "downscale_main", door)
    monkeypatch.setattr(sys, "argv", ["/any/gpuwm", "downscale", "frames", "--follow", "target"])
    out = tmp_path / "a"
    with pytest.raises(moving.MovingDownscaleRefusal) as stop:
        chain.call(out)
    said = str(stop.value)
    assert said.startswith(f"the disk that holds {out} is full (") and "so a file of segment 3 could not be written" in said
    assert f"Segments 1 to 2 are finished and kept in {out}, with the checkpoint the run goes on from." in said
    assert said.endswith("free some space there, then go on: gpuwm downscale frames --follow target --carry-on")
    broken.clear()
    assert chain.call(out, "--carry-on") == 0 and chain.ran == [2, 3] and _words(out) == through


def test_a_disk_full_before_the_first_segment_ends_says_so(chain, tmp_path, monkeypatch):
    named = tmp_path / "a" / "segments" / "s00" / "wrfout_d02"

    def door(args):
        if not args.dry_run:
            raise OSError(errno.ENOSPC, "No space left on device", str(named))
        return piece(args)

    piece = downscale.downscale_main
    monkeypatch.setattr(downscale, "downscale_main", door)
    with pytest.raises(moving.MovingDownscaleRefusal, match=r"segment 1 could not be written.  No segment is finished yet") as stop:
        chain.call(tmp_path / "a")
    assert str(stop.value).endswith(f"then remove {tmp_path / 'a'} and start the same line again")


def test_another_failure_of_the_writer_keeps_its_own_words(chain, tmp_path, monkeypatch):
    def door(args):
        if not args.dry_run:
            raise RuntimeError("the checkpoint writer failed") from OSError(errno.EIO, "Input/output error")
        return piece(args)

    piece = downscale.downscale_main
    monkeypatch.setattr(downscale, "downscale_main", door)
    with pytest.raises(RuntimeError, match="the checkpoint writer failed"):
        chain.call(tmp_path / "a")
