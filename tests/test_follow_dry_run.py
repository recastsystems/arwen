"""What ``gpuwm downscale --follow`` does with every option of the command: used, or refused by name.

Breakage this prevents: options were read by nobody on this route.  A review
(``--dry-run``) started the forecast, ``--i-parent-start`` placed nothing, and
one place's surface file stopped the chain at its first move.
"""
import argparse
import hashlib
import json
from argparse import Namespace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import downscale
from gpuwm import moving_downscale as moving
from gpuwm.io import restart
from gpuwm.offline_child import OfflineChildContractError

START = datetime(2026, 5, 19, 21)


def _segment(index, minutes, i, j):
    frames = tuple(SimpleNamespace(path=Path(f"wrfout_d02_{n}")) for n in range(minutes + 1))
    return moving.Segment(
        index=index, start=START + timedelta(minutes=3 * index), end=START + timedelta(minutes=3 * index + minutes),
        child_i=i, child_j=j, window_i=i - 6, window_j=j - 6, window_nx=32, window_ny=32, span_i=20, span_j=20, frames=frames, clamped=False,
        target=(float(i), float(j)))


@pytest.fixture
def chain(tmp_path, monkeypatch):
    """A following child of three segments, with no model behind the ordinary door."""
    asked = []

    def door(args, refusal=None):
        asked.append(args)
        out = Path(args.out)
        assert args.dry_run and not out.exists()
        config = downscale.derived_child_config_path(out, dry_run=True)
        config.write_text("[run]\nnx = 60\n", "utf-8")
        downscale._write_downscale_plan(downscale.downscale_plan_path(out, dry_run=True), {
            "parent_frames": [str(p) for p in args.parent], "outdir": str(out), "child_config": str(config),
            "parent": {"run_dir": str(args.parent[0]), "restart": str(args.parent_restart), "frames": 2},
            "child_grid": {"nx": 60, "ny": 60, "nz": 30, "dt": 1.5, "output_interval_s": 60.0,
                           "i_parent_start": 7, "j_parent_start": 7},
            "physics_binding": {"evidence_path": str(Path(args.parent[0]) / "parent-physics.npz"), "evidence_sha256": "0"},
            "placement": {"ratio": 3, "i_parent_start": 7, "j_parent_start": 7}, "memory": {"needed_bytes": 5},
            "warnings": [], "disk": dict(args.chain_disk)})
        print("the review of one segment")
        if refusal is not None:
            raise refusal
        return 0

    def cut(segment, folder, grid, *, one_ground=False):
        folder.mkdir(parents=True)
        for frame in segment.frames:
            (folder / frame.path.name).write_bytes(b"x" * 700)
        plane = np.zeros((32, 32))
        return dict(reference={"XLAT": plane, "XLONG": plane}, frames=[{}, {}], seconds=0.0, workers=1,
                    geometry_disagreement={}, centre_latlon=[0.0, 0.0])

    feet = [SimpleNamespace(valid_time=START + timedelta(minutes=n), path=Path("p"), to_json=dict, origin_i=0, origin_j=0) for n in range(9)]
    for name, value in dict(
            _discover_parent_series=lambda paths, domain: [tmp_path / "wrfout_d02_2026-05-19_21_00_00"],
            _frame_spacing_m=lambda path: 900.0, _resolve_parent_restart=lambda *a: tmp_path / "parent.npz",
            downscale_main=door).items():
        monkeypatch.setattr(downscale, name, value)
    monkeypatch.setattr(restart, "read_restart_header", lambda path: {"config": {"spec_bdy_width": 5}})
    for name, value in dict(
            frame_footprints=lambda frames: (list(feet), None), child_targets=lambda *a, **k: ([], "a path"),
            plan_segments=lambda *a, **k: [_segment(0, 3, 20, 20), _segment(1, 3, 23, 22), _segment(2, 2, 26, 24)],
            parent_moves=lambda feet: False, crop_segment=cut, find_storm_track=lambda *a: None,
            window_physics_evidence=lambda restart, target, **k: target, path_ground=lambda *a, **k: [],
            child_places=lambda segments, grid, **k: [[35.0 + s.index, -98.0] for s in segments],
            history_names=lambda config: ["REFL_10CM", "W"]).items():
        monkeypatch.setattr(moving, name, value, raising=False)

    def call(**changes):
        return Namespace(**{**dict(
            follow="parent", child_config=None, parent=["p"], parent_domain=None, parent_restart="latest", ratio=3,
            child_size="60,60", hours=None, output_interval_seconds=None, follow_every=180.0, point=None,
            out=tmp_path / "out", dry_run=True, i_parent_start=None, j_parent_start=None, carry_on=False), **changes})
    return SimpleNamespace(call=call, asked=asked, door=door, path=tmp_path)


def test_a_review_writes_the_whole_plan_and_starts_nothing(chain, capsys):
    assert moving.moving_downscale_main(chain.call()) == 0
    assert [p.name for p in sorted(chain.path.iterdir())] == ["out.child.toml", "out.downscale-plan.json"]
    plan = json.loads((chain.path / "out.downscale-plan.json").read_text("utf-8"))
    printed = capsys.readouterr().out
    assert json.loads(printed[printed.index("{"):]) == {"event": "downscale_plan", **plan}
    assert len(chain.asked) == 1                                # one segment stands for all: they share grid and settings
    rows = plan["moving_child"]["segments"]
    assert [(r["start"][11:16], r["end"][11:16], r["moved_child_cells"]) for r in rows] == [
        ("21:00", "21:03", [0, 0]), ("21:03", "21:06", [9, 6]), ("21:06", "21:08", [9, 6])]
    assert [r["child_centre_latlon"] for r in rows] == [[35.0, -98.0], [36.0, -98.0], [37.0, -98.0]]
    assert plan["memory"] == {"needed_bytes": 5}
    assert plan["output_fields"] == ["REFL_10CM", "W"]


def test_the_plan_names_the_real_places_and_the_whole_disk(chain, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(chain.path / "no such folder"))     # its cut goes beside --out
    (chain.path / "parent.npz").write_bytes(b"physics")
    moving.moving_downscale_main(chain.call())
    text = (chain.path / "out.downscale-plan.json").read_text("utf-8")
    plan = json.loads(text)
    assert plan["outdir"] == str(chain.path / "out")
    assert plan["child_config"] == str(chain.path / "out.child.toml")
    assert plan["parent"]["restart"] == str(chain.path / "parent.npz")
    assert "gpuwm-follow-" not in text                          # the folder of the review is gone
    # Every segment's length and the cuts of its frames (4, 4 and 3), for the door to price together.
    # The review's own cut (4) lies on that disk and goes again.
    assert plan["disk"] == {"segment_seconds": [180.0, 180.0, 120.0], "parent_window_bytes": 11 * 700,
                            "freed_bytes": 4 * 700, "outdir": str(chain.path / "out"), "carry_on": False}
    # The door saw a window (7, 7) and the window's own checkpoint; the plan names the place and file on the parent.
    for part in ("placement", "child_grid"):
        assert (plan[part]["i_parent_start"], plan[part]["j_parent_start"]) == (21, 21)
    assert plan["physics_binding"] == {
        "evidence_path": str(chain.path / "parent.npz"), "evidence_sha256": hashlib.sha256(b"physics").hexdigest()}


def test_a_run_prices_the_disk_of_all_its_segments_before_the_first_and_leaves_nothing(chain, monkeypatch):
    """Each segment looked at its own files alone, so a chain could start and stop part way on a full disk."""
    asked = []

    def door(args):
        asked.append(args)
        raise OfflineChildContractError("the disk is too small")

    monkeypatch.setattr(downscale, "downscale_main", door)
    with pytest.raises(OfflineChildContractError, match="too small"):
        moving.moving_downscale_main(chain.call(dry_run=False))
    assert asked[0].chain_disk == {"segment_seconds": [180.0, 180.0, 120.0], "parent_window_bytes": 11 * 700,
                                   "freed_bytes": 4 * 700, "outdir": str(chain.path / "out"), "carry_on": False}
    assert not (chain.path / "out").exists()


def test_a_refused_first_segment_leaves_the_folder_as_it_was_and_the_next_call_may_use_it(chain, monkeypatch):
    out = chain.path / "out"
    out.mkdir()                             # an empty folder the user made stays, empty

    def door(args):
        (out / "target-track.csv").write_text("written by this call")
        raise OfflineChildContractError("no")

    monkeypatch.setattr(downscale, "downscale_main", door)
    for _ in range(2):
        with pytest.raises(OfflineChildContractError, match="no"):
            moving.moving_downscale_main(chain.call(dry_run=False))
        assert out.is_dir() and not list(out.iterdir())


@pytest.mark.parametrize("theirs", [False, True])
def test_a_file_put_in_while_the_first_segment_was_cut_outlives_its_refusal(chain, monkeypatch, theirs):
    """THE BREAKAGE: the whole folder went, with whatever a user had put there in those minutes."""
    out = chain.path / "out"
    if theirs:
        out.mkdir()

    def door(args):
        (out / "notes.txt").write_text("mine")
        raise OfflineChildContractError("no")

    monkeypatch.setattr(downscale, "downscale_main", door)
    with pytest.raises(OfflineChildContractError):
        moving.moving_downscale_main(chain.call(dry_run=False))
    assert [path.name for path in out.iterdir()] == ["notes.txt"]


def test_a_child_the_run_would_refuse_is_refused_after_its_plan(chain, monkeypatch):
    refusal = OfflineChildContractError("does not fit this card")
    monkeypatch.setattr(downscale, "downscale_main", lambda args: chain.door(args, refusal))
    with pytest.raises(OfflineChildContractError, match="does not fit"):
        moving.moving_downscale_main(chain.call())
    assert (chain.path / "out.downscale-plan.json").is_file() and not (chain.path / "out").exists()


@pytest.mark.parametrize("said, kept", [(None, False), (True, True), (False, False)])
def test_every_segment_of_a_chain_starts_with_the_pressure_asked_for(chain, said, kept):
    """The config each segment is derived with says so, from the first on."""
    moving.moving_downscale_main(chain.call(parent_pressure=said))
    call, = chain.asked
    assert call.moving_child and ('pressure = "parent"' in downscale._derived_static_table(call)) is kept


def test_a_review_leaves_a_used_folder_alone(chain):
    (chain.path / "out").mkdir()
    (chain.path / "out" / "mine").write_text("kept")
    with pytest.raises(moving.MovingDownscaleRefusal, match="already holds files"):
        moving.moving_downscale_main(chain.call())
    assert [p.name for p in (chain.path / "out").iterdir()] == ["mine"] and not chain.asked


@pytest.mark.parametrize("option, value, words", [
    ("i_parent_start", 5, "--point"), ("j_parent_start", 5, "--point"),
    ("child_config_sha256", "ab" * 32, "--child-config-sha256"),
    ("child_surface_from", Path("s.nc"), "one place"),
    ("warm_shift", "3,0", "joins its own segments"), ("warm_strip", Path("s.npz"), "joins its own segments"),
    ("until_strip_end", True, "strip"), ("parent_strip", "perimeter-1.gstrip", "strip"),
    ("follow_target", "low", "--follow target"), ("follow_path", Path("p.csv"), "--follow target"),
    ("follow_segment", "1,2,3,4", "--follow target"), ("follow_boundary_field", "dewpoint", "--follow target"),
    ("follow_field", "W", "--follow target"), ("follow_threshold", 3.0, "--follow target")])
def test_an_option_a_chain_cannot_use_is_refused_before_anything_is_read(chain, option, value, words):
    with pytest.raises(moving.MovingDownscaleRefusal, match=words) as said:
        moving.moving_downscale_main(chain.call(**{option: value}))
    assert "--" + option.replace("_", "-") in str(said.value)
    assert not chain.asked and not list(chain.path.iterdir())


@pytest.mark.parametrize("target, option, value", [
    ("low", "follow_path", Path("p.csv")), ("low", "follow_field", "W"), ("low", "follow_boundary_field", "dewpoint"),
    ("boundary", "follow_field", "W"), ("object", "follow_boundary_field", "dewpoint"),
    ("path", "follow_threshold", 3.0), ("path", "follow_segment", "1,2,3,4"), ("path", "follow_field", "W")])
def test_an_option_of_another_target_is_refused(chain, target, option, value):
    with pytest.raises(moving.MovingDownscaleRefusal, match="--follow-target"):
        moving.moving_downscale_main(chain.call(follow="target", follow_target=target, **{option: value}))


def test_a_child_that_stays_on_its_ground_takes_a_surface_file(chain):
    assert moving.moving_downscale_main(chain.call(follow="fixed", point="35,-98", child_surface_from=Path("s.nc"))) == 0
    assert chain.asked[0].child_surface_from == Path("s.nc")


def test_a_point_beside_a_path_is_said_to_be_unused(chain, monkeypatch, capsys):
    monkeypatch.setattr(moving, "_target_track", lambda *a: ([], {"basis": "the path", "target": "path", "hits": 0, "frames": 0}))
    moving.moving_downscale_main(chain.call(follow="target", follow_target="path", follow_path=Path("p"), point="35,-98"))
    assert "--point is not used" in capsys.readouterr().out


#: Used by the chain itself; every other option goes to each segment as it was given, or is refused.
CHAINS_OWN = {"help", "parent", "parent_domain", "parent_restart", "ratio", "child_size", "point", "hours", "out",
              "dry_run", "follow", "follow_every", "carry_on"}
REFUSED = {"child_config", "restart", "warm_from", "parent_namelist", "child_strip", "strip_point", "strip_steps",
           "strip_child_dt", "strip_start_seconds"}


def test_no_option_of_the_command_is_dropped_without_a_word(chain):
    """A new option of ``gpuwm downscale`` reaches the segments or is refused: there is no third way."""
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers()
    downscale.register_cli(commands)
    options = {action.dest for action in commands.choices["downscale"]._actions}
    named = set(moving.NOT_FOR_A_CHAIN) | set(moving.TARGET_OPTIONS) | {"follow_target"}
    assert named <= options
    passed = sorted(options - CHAINS_OWN - REFUSED - named)
    marks = {name: object() for name in passed}
    handed = moving._segment_args(chain.call(**marks))
    assert [name for name in passed if getattr(handed, name) is not marks[name]] == []
