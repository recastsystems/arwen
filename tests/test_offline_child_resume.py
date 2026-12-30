"""``gpuwm downscale --restart``: the parts of a child restart that need no card.

The GPU half -- a child stopped after a checkpoint and continued, frame for
frame against its unbroken run -- is measured on a card; these hold the
admission, location, clock and refusal logic it stands on
(:mod:`gpuwm.offline_child_resume`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import offline_child_resume as resume_child, offline_child_run
from gpuwm.offline_child import CHILD_REPORT_PIPELINE, OfflineChildContractError

START = datetime(2026, 3, 2, 12, 0, 0)


def _stopped_child(folder: Path, *, result="FAIL") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "downscale-plan.json").write_text("{}", encoding="utf-8")
    (folder / "child.toml").write_text("dt = 15.0\n", encoding="utf-8")
    report = {"result": result, "pipeline": CHILD_REPORT_PIPELINE}
    if result != "PASS":
        report["stop"] = {"summary": "stopped by request (SIGTERM)"}
    (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return folder


def _checkpoint(folder: Path, minutes: int, grid_id: int = 2) -> Path:
    from gpuwm.io.restart import restart_filename

    path = folder / restart_filename(START + timedelta(minutes=minutes),
                                     domain=f"d{grid_id:02d}")
    path.write_bytes(b"checkpoint-" + str(minutes).encode())
    return path


# -- the step a checkpoint is, and the clock carried to it -------------------

def test_checkpoint_step_is_a_whole_number_of_steps():
    assert resume_child.checkpoint_step(900.0, 15.0) == 60
    assert resume_child.checkpoint_step(10.0, 10.0 / 3.0) == 3
    assert resume_child.checkpoint_step(905.0, 15.0) is None


def _child_clock(steps: int, *, dt=15.0, lbc=900.0):
    from gpuwm.offline_child_run import _child_boundary_clock

    cfg = SimpleNamespace(dt=dt, grid_id=2)
    return _child_boundary_clock(cfg, lbc_interval_seconds=lbc, steps=steps,
                                 output_steps=60)


def _drive(clock, first: int, last: int) -> list[tuple[int, bytes]]:
    """The runner's own per-step recurrence, recording what a solve sees."""
    seen = []
    for _ in range(first, last + 1):
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        seen.append((clock.ticks, np.float32(clock.dtbc_launch_fp32).tobytes()))
        clock.advance()
    return seen


@pytest.mark.parametrize("dt,lbc,stop", [(15.0, 900.0, 60), (15.0, 900.0, 77),
                                         (10.0 / 3.0, 300.0, 271)])
def test_seek_child_clock_continues_the_unbroken_clock_bit_for_bit(dt, lbc, stop):
    steps = 4 * int(round(lbc / dt))
    unbroken = _child_clock(steps, dt=dt, lbc=lbc)
    whole = _drive(unbroken, 1, steps)
    resumed = _child_clock(steps, dt=dt, lbc=lbc)
    resume_child.seek_child_clock(resumed, stop)
    assert resumed.step_count == stop
    assert resumed.ticks == stop * resumed.spec.step_ticks
    assert _drive(resumed, stop + 1, steps) == whole[stop:]
    assert resumed.ticks == unbroken.ticks
    assert resumed.dtbc_fp32.tobytes() == unbroken.dtbc_fp32.tobytes()


def test_seek_child_clock_refuses_a_clock_already_moved():
    clock = _child_clock(240)
    _drive(clock, 1, 3)
    with pytest.raises(ValueError):
        resume_child.seek_child_clock(clock, 10)


# -- the frames a restart keeps ----------------------------------------------

def _frames(folder: Path, minutes) -> list[Path]:
    from gpuwm.io.wrfout import wrfout_filename

    paths = []
    for minute in minutes:
        path = folder / wrfout_filename(START + timedelta(minutes=minute),
                                        domain_id=2)
        path.write_bytes(b"frame")
        paths.append(path)
    return paths


def test_kept_frames_are_every_frame_up_to_the_checkpoint(tmp_path):
    written = _frames(tmp_path, (0, 15, 30, 45))
    kept = resume_child.kept_frames(tmp_path, start=START, grid_id=2,
                                    output_steps=60, dt=15.0, step=120)
    assert kept == written[:3]


def test_kept_frames_refuses_a_hole_before_the_checkpoint(tmp_path):
    _frames(tmp_path, (0, 30))
    with pytest.raises(OfflineChildContractError, match="1 of them are not"):
        resume_child.kept_frames(tmp_path, start=START, grid_id=2,
                                 output_steps=60, dt=15.0, step=120)


# -- the folder a restart continues -------------------------------------------

def test_restart_refuses_a_folder_that_is_not_there(tmp_path):
    with pytest.raises(OfflineChildContractError, match="no such directory"):
        resume_child.stopped_child_at(tmp_path / "absent")


def test_restart_refuses_a_folder_that_holds_no_child(tmp_path):
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(OfflineChildContractError,
                       match="does not hold a downscaled child"):
        resume_child.stopped_child_at(tmp_path)


def test_restart_refuses_a_child_that_finished(tmp_path):
    _stopped_child(tmp_path, result="PASS")
    with pytest.raises(OfflineChildContractError, match="reached its last frame"):
        resume_child.stopped_child_at(tmp_path)


def test_restart_takes_a_stopped_child_and_refuses_a_running_one(tmp_path):
    from gpuwm import ownership
    from gpuwm.offline_child import output_owner_path

    _stopped_child(tmp_path)
    assert resume_child.stopped_child_at(tmp_path).result == "FAIL"
    held = ownership.claim(output_owner_path(tmp_path), purpose="downscale output")
    try:
        with pytest.raises(OfflineChildContractError, match="is in use by"):
            resume_child.claim_stopped_child(tmp_path)
    finally:
        held.release()
    claim = resume_child.claim_stopped_child(tmp_path)
    claim.release()


# -- which checkpoint -----------------------------------------------------------

def _header(path):
    return {"elapsed_seconds": 0.0}


def test_latest_is_the_newest_checkpoint_that_reads_whole(tmp_path):
    _stopped_child(tmp_path)
    older = _checkpoint(tmp_path, 15)
    torn = _checkpoint(tmp_path, 30)

    def validate(path):
        if path == torn:
            raise ValueError("member 'state/u' disagrees with its manifest")

    path, skipped = resume_child.locate_child_checkpoint(
        tmp_path, "latest", grid_id=2, validate=validate, read_header=_header)
    assert path == older
    assert len(skipped) == 1 and "disagrees with its manifest" in skipped[0]


def test_latest_refuses_a_child_with_no_checkpoint(tmp_path):
    _stopped_child(tmp_path)
    with pytest.raises(OfflineChildContractError, match="no checkpoint of this child"):
        resume_child.locate_child_checkpoint(tmp_path, "latest", grid_id=2)


def test_latest_refuses_when_no_checkpoint_reads_whole(tmp_path):
    _stopped_child(tmp_path)
    _checkpoint(tmp_path, 15)

    def validate(path):
        raise ValueError("truncated")

    with pytest.raises(OfflineChildContractError, match="failed validation"):
        resume_child.locate_child_checkpoint(
            tmp_path, "latest", grid_id=2, validate=validate,
            read_header=_header)


def test_a_named_checkpoint_must_be_this_childs_own(tmp_path):
    child = _stopped_child(tmp_path / "child")
    elsewhere = tmp_path / "parent"
    elsewhere.mkdir()
    parent = _checkpoint(elsewhere, 15, grid_id=2)
    other_grid = _checkpoint(child, 15, grid_id=3)
    for path in (parent, other_grid):
        with pytest.raises(OfflineChildContractError,
                           match="not one of this child's own"):
            resume_child.locate_child_checkpoint(
                child, str(path), grid_id=2, validate=lambda p: None)


def test_a_named_half_written_checkpoint_is_refused(tmp_path):
    child = _stopped_child(tmp_path)
    path = _checkpoint(child, 15)
    # The engine's own validator, on bytes that are no archive at all.
    with pytest.raises(OfflineChildContractError, match="cannot be continued from"):
        resume_child.locate_child_checkpoint(child, str(path), grid_id=2)


# -- the checkpoint held to this child ------------------------------------------

def _admit(monkeypatch, tmp_path, header, *, mismatch=None, steps=240):
    from gpuwm.io import restart

    path = _checkpoint(_stopped_child(tmp_path), 30)
    monkeypatch.setattr(restart, "read_restart_header", lambda p: header)

    def config_match(stored, cfg, where, *, header):
        if mismatch is not None:
            raise restart.RestartMismatchError(mismatch)

    monkeypatch.setattr(restart, "_require_config_match", config_match)
    cfg = SimpleNamespace(dt=15.0, grid_id=2)
    return resume_child.admit_child_checkpoint(
        path, cfg, steps=steps, requested="latest")


def test_admission_reads_the_step_off_the_checkpoint(monkeypatch, tmp_path):
    admitted = _admit(monkeypatch, tmp_path,
                      {"config": {}, "elapsed_seconds": 1800.0})
    assert admitted.step == 120
    assert admitted.receipt()["checkpoint_sha256"] == admitted.sha256
    assert len(admitted.sha256) == 64


def test_admission_refuses_another_childs_configuration(monkeypatch, tmp_path):
    with pytest.raises(OfflineChildContractError,
                       match="does not belong to this child: .*nx differs"):
        _admit(monkeypatch, tmp_path, {"config": {}, "elapsed_seconds": 900.0},
               mismatch="restart config field nx differs")


@pytest.mark.parametrize("elapsed,words", [
    (905.0, "not a whole number"), (0.0, "the child's start"),
    (3600.0, "the child's last step")])
def test_admission_refuses_a_clock_this_child_cannot_continue(
        monkeypatch, tmp_path, elapsed, words):
    with pytest.raises(OfflineChildContractError, match=words):
        _admit(monkeypatch, tmp_path, {"config": {}, "elapsed_seconds": elapsed})


def test_admission_refuses_a_header_with_no_configuration(monkeypatch, tmp_path):
    with pytest.raises(OfflineChildContractError, match="no configuration echo"):
        _admit(monkeypatch, tmp_path, {"elapsed_seconds": 900.0})


# -- the doors ------------------------------------------------------------------

def test_downscale_refuses_restart_with_a_flag_that_moves_the_child(tmp_path):
    from gpuwm.downscale import _require_same_derived_child

    recorded = tmp_path / "child.toml"
    recorded.write_text("nx = 60\nny = 60\n", encoding="utf-8")
    _require_same_derived_child(recorded, "nx = 60\nny = 60\n")
    with pytest.raises(OfflineChildContractError,
                       match="ny = 60 there, 90 now"):
        _require_same_derived_child(recorded, "nx = 60\nny = 90\n")
    with pytest.raises(OfflineChildContractError, match="is missing"):
        _require_same_derived_child(tmp_path / "absent.toml", "nx = 60\n")


CHILD = ('# derived by `gpuwm downscale` centred on a point:\n#   --point 41.5,-94 --child-size 60,60 --ratio 3\n'
         '# parent start ({start}, 15). child physics: {suite}; every other setting from the\n# parent.\n\n'
         '[grid]\nnx = {nx}\n\n[run]\nrun_seconds = {seconds}\ntime_step_sound = {sound}\nmoist_adv_opt = {moist}\n\n'
         '[static]\nterrain = "{terrain}"\ngeog_root = "{root}"\n')
WAS = dict(start=21, suite="inherited from the parent", nx=60, seconds=3600.0, sound=6, moist=1, terrain="own", root="/a")


@pytest.mark.parametrize("now, named, changed", [
    (dict(sound=4), (), {}),                                                    # a derived value that moved since
    (dict(sound=4, root="/b"), ("moist_adv_opt",), {}),                         # an option that says the same again
    (dict(sound=4, moist=4), ("moist_adv_opt",), {"moist_adv_opt": 4}),         # an option that says something else
    (dict(sound=4, moist=4), (), {}),                                           # what no option names stays
    (dict(seconds=7200.0), ("run_seconds",), {"run_seconds": 7200.0})])
def test_a_stopped_child_goes_on_with_its_own_file(tmp_path, capsys, now, named, changed):
    """THE BREAKAGE: "'time_step_sound = 6' there, 'time_step_sound = 4' now" refused the very command that had begun it."""
    from gpuwm.downscale import _require_same_derived_child
    recorded = tmp_path / "child.toml"
    recorded.write_text(CHILD.format(**WAS), encoding="utf-8")
    assert _require_same_derived_child(recorded, CHILD.format(**{**WAS, **now}), named=named) == changed
    said = capsys.readouterr().out.splitlines()
    assert len(said) == len(changed) and all("from here on " + key in line for key, line in zip(changed, said))
    assert recorded.read_text("utf-8") == CHILD.format(**WAS)


@pytest.mark.parametrize("before, now", [(False, True), (True, False), (True, True)])
def test_a_child_stopped_whole_goes_on_in_tiles_and_the_reverse(tmp_path, before, now):
    from gpuwm.downscale import _require_same_derived_child

    def text(tiles, budget, **other):
        return CHILD.format(**{**WAS, **other}) + (f'\n[tiles]\nmode = "on"\nvram_budget_bytes = {budget}\n' if tiles else "")
    recorded = tmp_path / "child.toml"
    recorded.write_text(text(before, 4), encoding="utf-8")
    assert _require_same_derived_child(recorded, text(now, 5)) == {}
    assert recorded.read_text(encoding="utf-8") == text(before, 4)
    with pytest.raises(OfflineChildContractError, match="nx = 60 there, 90 now"):
        _require_same_derived_child(recorded, text(now, 5, nx=90))


@pytest.mark.parametrize("now, words", [
    (dict(nx=90), r"\[grid\] nx = 60 there, 90 now"), (dict(start=22), "parent start"),
    (dict(terrain="parent"), "terrain = 'own' there, 'parent' now"), (dict(suite="hrrr", sound=4), "child physics 'inherited")])
def test_another_grid_place_terrain_or_suite_is_another_child(tmp_path, now, words):
    from gpuwm.downscale import _require_same_derived_child
    recorded = tmp_path / "child.toml"
    recorded.write_text(CHILD.format(**WAS), encoding="utf-8")
    with pytest.raises(OfflineChildContractError, match=words):
        _require_same_derived_child(recorded, CHILD.format(**{**WAS, **now}), physics_named=True)


def _downscale_args(argv):
    from gpuwm.downscale import register_cli

    parser = argparse.ArgumentParser()
    register_cli(parser.add_subparsers())
    return parser.parse_args(["downscale", *argv])


def test_downscale_restart_is_parsed_and_absent_by_default(tmp_path):
    args = _downscale_args([str(tmp_path), "--point", "38,-97",
                            "--out", str(tmp_path / "c")])
    assert args.restart is None
    args = _downscale_args([str(tmp_path), "--point", "38,-97",
                            "--out", str(tmp_path / "c"), "--restart", "latest"])
    assert args.restart == "latest"


def test_downscale_refuses_restart_with_dry_run(tmp_path):
    from gpuwm.downscale import downscale_main

    args = _downscale_args([str(tmp_path), "--point", "38,-97",
                            "--out", str(tmp_path / "c"), "--restart",
                            "latest", "--dry-run", "--render-products", "none"])
    with pytest.raises(OfflineChildContractError, match="--dry-run plans a new one"):
        downscale_main(args)
    assert not (tmp_path / "c").exists()


def test_downscale_refuses_restart_of_a_following_child(tmp_path):
    from gpuwm.downscale import downscale_main

    args = _downscale_args([str(tmp_path), "--point", "38,-97", "--child-size",
                            "60,60", "--follow", "fixed", "--out",
                            str(tmp_path / "c"), "--restart", "latest",
                            "--render-products", "none"])
    with pytest.raises(OfflineChildContractError, match="chain of segments"):
        downscale_main(args)


def test_runner_door_takes_restart():
    from gpuwm.offline_child_run import _CAPABILITIES, _parser

    args = _parser().parse_args([
        "--parent-history", "a.nc", "b.nc", "--parent-restart", "r.npz",
        "--child-config", "c.toml", "--parent-grid-ratio", "3",
        "--i-parent-start", "10", "--j-parent-start", "10",
        "--max-boundary-interval-seconds", "900", "--outdir", "o",
        "--restart", "latest"])
    assert args.restart == "latest"
    assert _CAPABILITIES["restart"] == "own-checkpoint-continuation"


def test_gpuwm_resume_sends_a_stopped_child_to_downscale_restart(tmp_path):
    from gpuwm.resume import offline_child_resume_refusal, offline_child_run_at

    _stopped_child(tmp_path)
    _frames(tmp_path, (0, 15))
    without = offline_child_resume_refusal(offline_child_run_at(tmp_path))
    assert "fresh --out" in without and "--restart" in without
    _checkpoint(tmp_path, 15)
    with_checkpoint = offline_child_resume_refusal(offline_child_run_at(tmp_path))
    assert "--restart latest" in with_checkpoint
    assert "gpuwmrst_d02_2026-03-02_12_15_00.npz" in with_checkpoint


def test_a_carried_on_nest_in_tiles_writes_the_ozone_grid_it_was_given(monkeypatch):
    """No window carries the radiation's ozone grid, so the run takes it from the restored nest.

    Without this a 1 km nest carried on in tiles wrote checkpoints without
    ``radiation/o33d_grid`` until its next radiation call; in one piece it wrote them with it.
    """
    from types import SimpleNamespace

    from gpuwm.core.streaming import StreamedDomain
    from tilestream import driver

    monkeypatch.setattr(driver._gather, "pinned_empty", lambda shape, dtype: np.empty(shape, dtype))
    key, grid = "radiation/o33d_grid", np.arange(24, dtype=np.float32).reshape(2, 3, 4)

    def nest(ozone):
        run = SimpleNamespace(_retained_ozone=ozone, drain=lambda: None)
        for name in ("restart_only_slots", "restart_only_members", "install_restart_only_members"):
            setattr(run, name, getattr(driver.TiledRun, name).__get__(run))
        stepper = object.__new__(StreamedDomain)
        stepper._run = run
        return stepper

    held = nest(driver._RetainedOzone(grid.shape, nwindows=3))
    held.keep_restart_only({})                           # a nest that starts anew
    assert held._restart_only_members() == {}
    held.keep_restart_only({key: grid})
    np.testing.assert_array_equal(held._restart_only_members()[key], grid)

    without = nest(None)                                 # its radiation keeps no such grid
    without.keep_restart_only({key: grid})
    assert without._restart_only_members() == {}


def test_the_nest_hands_what_no_window_carries_to_every_kind_of_tiles():
    """Both places that cut a nest into windows or slabs hand it on."""
    source = Path(offline_child_run.__file__).read_text(encoding="utf-8")
    assert source.count("stepper = streaming.make_stepper(") == source.count("stepper.keep_restart_only(beside_the_store)") == 2


def test_a_moved_nest_hands_it_on_like_a_restored_one():
    """It is read off the driver after EVERY way a nest gets its state, not only after ``--restart``.

    A moved 111 m nest in tiles wrote checkpoints without ``radiation/o33d_grid`` until its next radiation call;
    in one piece it wrote them with it: the grid was taken over only from ``--restart``.
    """
    import ast

    tree = ast.parse(Path(offline_child_run.__file__).read_text(encoding="utf-8"))
    run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run")

    def line(name):
        return [n.lineno for n in ast.walk(run) if isinstance(n, ast.Call)
                and name == getattr(n.func, "attr", getattr(n.func, "id", None))]

    read, = line("restart_only_members")
    assert max(line("apply") + line("apply_warm_start") + line("restore_restart")) < read < min(line("make_stepper"))
    holder, = [n for n in ast.walk(run) if isinstance(n, ast.If) and n.lineno <= read <= n.end_lineno]
    asked = {n.id for n in ast.walk(holder.test) if isinstance(n, ast.Name)}
    assert not asked & {"child_restart", "carry", "warm", "continuing"}, "it must not depend on how the nest got its state"


def test_what_a_driver_holds_beside_the_store_follows_the_one_list(monkeypatch):
    """A field added to RESTART_ONLY_DRIVER_SLOTS is handed over without another line."""
    from gpuwm.io import restart

    grid, other = np.ones((2, 3, 4), np.float32), np.zeros(5, np.float32)
    monkeypatch.setattr(restart, "_driver_manifest", lambda driver: {
        "radiation/o33d_grid": grid, "driver/held": other, "fields/ust": other})
    assert list(restart.restart_only_members(object())) == ["radiation/o33d_grid"]
    monkeypatch.setattr(restart, "RESTART_ONLY_DRIVER_SLOTS", frozenset({"radiation/o33d_grid", "driver/held"}))
    assert sorted(restart.restart_only_members(object())) == ["driver/held", "radiation/o33d_grid"]
    assert restart.restart_only_members(None) == {}


def test_every_field_of_the_list_has_its_place_in_tiles_and_slabs():
    """One added to the list needs a holder in tilestream.driver (tiles) and tilestream.ranks (slabs) as well."""
    import inspect

    from gpuwm.io.restart import RESTART_ONLY_DRIVER_SLOTS
    from tilestream import driver, ranks

    assert RESTART_ONLY_DRIVER_SLOTS == {driver._RetainedOzone.KEY}
    for method in ("restart_only_members", "restart_only_slots", "install_restart_only_members"):
        source = inspect.getsource(getattr(ranks.RankedRun, method))
        assert all(f'"{key}"' in source for key in RESTART_ONLY_DRIVER_SLOTS), method
