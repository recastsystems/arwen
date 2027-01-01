"""A resumed forecast draws its first new hour's rainfall from the saved history.

Breakage prevented: a 120 hour GFS forecast resumed at hour 24 published 96
temperature pictures but 95 qpf_1h and 95 qpf_total, because the hour-24
frame saved beside the checkpoint was never given to the render as context
(and a context frame from another folder was not joined to the new series);
the first-products receipt still said complete.
"""
from datetime import timedelta
import json
from pathlib import Path

from gpuwm.first_products import FirstProducts
from gpuwm.io.restart import write_tree_restart
from gpuwm.live_products import LiveProducts, windowed_passes
from gpuwm.restart_render import history_before_restart
from test_live_products import _Recorder, _Renderer, _context
from test_restart import _sealed_tree_fixture
from test_first_products import _stand_in_renderer


def _saved(tmp_path, monkeypatch):
    model, start = _sealed_tree_fixture(monkeypatch, forcing_count=3,
                                       run_seconds=7200, payload_seed=91)
    checkpoint = write_tree_restart(tmp_path / "old", model, start + timedelta(hours=1))
    frames = {}
    for grid in (1, 2):
        for hour in (0, 1, 2):
            path = checkpoint.parent / "wrfout" / f"wrfout_d{grid:02d}_{start + timedelta(hours=hour):%Y-%m-%d_%H_%M_%S}"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(f"grid {grid}, hour {hour}".encode())
            frames[grid, hour] = path
    return checkpoint, start, frames


def _new(tmp_path, start, grid, hour):
    valid = start + timedelta(hours=hour)
    frame = tmp_path / "new" / "wrfout" / f"wrfout_d{grid:02d}_{valid:%Y-%m-%d_%H_%M_%S}"
    frame.parent.mkdir(parents=True, exist_ok=True)
    frame.write_bytes(b"new frame")
    return frame, valid


def test_restart_context_excludes_history_written_after_the_checkpoint(tmp_path, monkeypatch):
    checkpoint, _, old = _saved(tmp_path, monkeypatch)
    assert set(history_before_restart(checkpoint)) == {old[g, h] for g in (1, 2) for h in (0, 1)}
    # A renamed checkpoint still takes its clock from its real header.
    renamed = checkpoint.with_name("saved.npz")
    renamed.write_bytes(checkpoint.read_bytes())
    assert history_before_restart(renamed) == history_before_restart(checkpoint)


def test_a_nest_that_retires_brings_its_saved_hours_to_a_resumed_run(tmp_path, monkeypatch):
    """[[domain]] retire/rearm: the nest's frames lie in d02/episode-001/, and a resumed run did not look there,
    so the nest's first new hour had no 1 h rain."""
    from gpuwm.restart_render import hour_before
    checkpoint, start, old = _saved(tmp_path, monkeypatch)
    folder = checkpoint.parent / "wrfout" / "d02" / "episode-001"
    folder.mkdir(parents=True)
    moved = {hour: old[2, hour].rename(folder / old[2, hour].name) for hour in (0, 1, 2)}
    saved = history_before_restart(checkpoint)
    assert set(saved) == {old[1, 0], old[1, 1], moved[0], moved[1]}
    frame, _valid = _new(tmp_path, start, 2, 2)
    assert hour_before(frame, saved) == [moved[1]]


def test_first_resumed_frame_gets_saved_context_only_for_its_grid(tmp_path, monkeypatch):
    checkpoint, start, old = _saved(tmp_path, monkeypatch)
    frame, valid = _new(tmp_path, start, 1, 2)
    renderer, recorder = _Renderer(), _Recorder()
    trigger = FirstProducts({"run": tmp_path / "new", "render": tmp_path / "png",
        "restart": checkpoint, "render_products": "t2,qpf_1h,qpf_total"},
        report=recorder.report, warn=recorder.warn, runner=renderer)
    trigger.frame_committed(domain=1, valid_time=valid, path=frame)
    assert trigger.wait(10) is not None
    # The hour the frame closes, as the unbroken run's per-frame render
    # holds it; the longer windows are the end-of-run pass's.
    assert _context(renderer.calls[0]) == [old[1, 1]]


def _windows_listed(monkeypatch):
    """The renderer's listing of windowed slugs, the same on every box."""
    from gpuwm import live_products
    monkeypatch.setattr(live_products, "catalog_windowed_slugs",
                        lambda: frozenset({"qpf_1h", "qpf_total"}))


def test_first_resumed_frame_imports_no_saved_context_without_a_window(tmp_path, monkeypatch):
    """A baseline buys only windows.  A 12 km GFS run resumed from its
    hour-1 checkpoint and asked for composite reflectivity alone drew its
    first new hour with the saved hour-1 frame imported beside it (the
    renderer's receipt listed it as a context input)."""
    _windows_listed(monkeypatch)
    checkpoint, start, _old = _saved(tmp_path, monkeypatch)
    frame, valid = _new(tmp_path, start, 1, 2)
    renderer, recorder = _Renderer(), _Recorder()
    trigger = FirstProducts({"run": tmp_path / "new", "render": tmp_path / "png",
        "restart": checkpoint, "render_products": "composite_reflectivity"},
        report=recorder.report, warn=recorder.warn, runner=renderer)
    trigger.frame_committed(domain=1, valid_time=valid, path=frame)
    assert trigger.wait(10) is not None
    assert _context(renderer.calls[0]) == []


def test_first_resumed_frame_keeps_its_saved_hour_for_a_listed_window(tmp_path, monkeypatch):
    _windows_listed(monkeypatch)
    checkpoint, start, old = _saved(tmp_path, monkeypatch)
    frame, valid = _new(tmp_path, start, 1, 2)
    renderer, recorder = _Renderer(), _Recorder()
    trigger = FirstProducts({"run": tmp_path / "new", "render": tmp_path / "png",
        "restart": checkpoint, "render_products": "composite_reflectivity,qpf_1h"},
        report=recorder.report, warn=recorder.warn, runner=renderer)
    trigger.frame_committed(domain=1, valid_time=valid, path=frame)
    assert trigger.wait(10) is not None
    assert _context(renderer.calls[0]) == [old[1, 1]]


def test_resumed_live_frame_imports_no_saved_context_without_a_window(tmp_path, monkeypatch):
    """The live pass notes the saved history and still imports none of it
    for a request with no window: both halves of LiveProducts.__init__."""
    _windows_listed(monkeypatch)
    checkpoint, start, _old = _saved(tmp_path, monkeypatch)
    frame, valid = _new(tmp_path, start, 2, 2)
    renderer, recorder = _Renderer(), _Recorder()
    live = LiveProducts({"run": tmp_path / "new", "render": tmp_path / "png",
        "restart": checkpoint, "render_products": "composite_reflectivity"},
        report=recorder.report, warn=recorder.warn, runner=renderer)
    live.frame_committed(domain=2, valid_time=valid, path=frame)
    live.stop(10)
    assert len(renderer.calls) == 1
    assert _context(renderer.calls[0]) == []


def test_finalize_of_a_resumed_run_imports_saved_history_only_for_a_window(
        tmp_path, monkeypatch):
    """The end-of-run batch of a resumed run: the saved frames before the
    checkpoint are baselines of its grid for a request with a window, and
    nothing is imported for one without."""
    from gpuwm import go_cli
    from test_first_products import _a_box_that_can_draw
    _a_box_that_can_draw(monkeypatch)
    _windows_listed(monkeypatch)
    checkpoint, start, old = _saved(tmp_path, monkeypatch)
    current = [_new(tmp_path, start, 1, hour)[0] for hour in (2, 3)]
    for products, expected in (("qpf_1h", [old[1, 0], old[1, 1]]),
                               ("composite_reflectivity", [])):
        commands = []
        monkeypatch.setattr(go_cli, "_run_stage",
                            lambda label, command, **kw: commands.append(list(command)))
        plan = {"run": tmp_path / "new", "render": tmp_path / f"png-{products}",
                "restart": checkpoint, "render_products": products}
        assert go_cli._render_stage(plan, explain=False, observer=None)
        assert len(commands) == 1
        assert all(str(frame) in commands[0] for frame in current)
        assert _context(commands[0]) == expected, products


def test_first_resumed_child_gets_its_own_last_whole_hour(tmp_path, monkeypatch):
    checkpoint, start, old = _saved(tmp_path, monkeypatch)
    frame, valid = _new(tmp_path, start, 2, 2)
    renderer, recorder = _Renderer(), _Recorder()
    live = LiveProducts({"run": tmp_path / "new", "render": tmp_path / "png",
        "restart": checkpoint, "render_products": "t2,qpf_1h,qpf_total"},
        report=recorder.report, warn=recorder.warn, runner=renderer)
    live.frame_committed(domain=2, valid_time=valid, path=frame)
    live.stop(10)
    assert _context(renderer.calls[0]) == [old[2, 1]]


def test_long_restart_context_uses_the_existing_input_file_door(tmp_path, monkeypatch):
    from gpuwm import rustwx
    checkpoint, start, old = _saved(tmp_path, monkeypatch)
    frame, valid = _new(tmp_path, start, 1, 2)
    monkeypatch.setattr(rustwx, "COMMAND_LINE_BUDGET", 1)
    seen = []
    draw = _stand_in_renderer()
    def renderer(command):
        inputs = Path(command[command.index("--inputs-from") + 1])
        seen.append(json.loads(inputs.read_text()))
        return draw(command)
    recorder = _Recorder()
    trigger = FirstProducts({"run": tmp_path / "new", "render": tmp_path / "png",
        "restart": checkpoint, "render_products": "t2,qpf_1h,qpf_total"},
        report=recorder.report, warn=recorder.warn, runner=renderer)
    trigger.frame_committed(domain=1, valid_time=valid, path=frame)
    assert trigger.wait(10) is not None
    assert seen[0]["wrfout"] == [str(frame)]
    assert seen[0]["context_wrfout"] == [str(old[1, 1])]


def test_finalize_uses_prior_frames_as_context_without_drawing_them(tmp_path, monkeypatch):
    checkpoint, start, old = _saved(tmp_path, monkeypatch)
    current = [_new(tmp_path, start, 1, hour)[0] for hour in (2, 3)]
    passes = windowed_passes(current, current, "qpf_1h",
        windowed_slugs=lambda _: {"qpf_1h"}, prior_frames=history_before_restart(checkpoint))
    assert len(passes) == 1
    wanted, context, products = passes[0]
    assert wanted == current
    assert context == [old[1, 0], old[1, 1]]
    assert products == "qpf_1h"


def test_explicit_saved_context_joins_its_compatible_continuation(tmp_path):
    from gpuwm.render import group_history_series
    from test_render_rust import _write_wrfout
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    before = _write_wrfout(old / "before.nc", ("2026-09-27_00:00:00",))
    after = _write_wrfout(new / "after.nc", ("2026-09-27_01:00:00",))
    assert len(group_history_series([before, after])) == 2
    assert group_history_series([after, before], context_paths=[before]) == [[before, after]]


def test_saved_context_joins_a_run_resumed_with_a_newer_release(tmp_path):
    from gpuwm.io import ncdata as netCDF4
    from gpuwm.render import history_series_groups
    from test_render_rust import _write_wrfout
    paths = []
    for name, hour, version, defaults in (("old", 0, "3.1.2", "GPUWM_RRTMG_FAST"),
                                          ("new", 1, "3.1.3", "GPUWM_RRTMG_FAST GPUWM_THOMPSON_F32")):
        (tmp_path / name).mkdir()
        path = _write_wrfout(tmp_path / name / "frame.nc", (f"2026-09-27_{hour:02d}:00:00",))
        with netCDF4.Dataset(path, "a") as dataset:
            dataset.setncatts({"GPUWM_VERSION": version, "GPUWM_FAST_NUMERICS_DEFAULTS": defaults})
        paths.append(path)
    assert history_series_groups(paths, context_paths=paths[:1]) == [(paths, paths[:1])]


def test_the_light_frames_between_the_hours_belong_to_their_hour(tmp_path):
    """[output] full_history_interval_s: a whole-hour frame and the light ones before it are one series,
    or a 1 h maximum is drawn from the last interval of its hour."""
    from gpuwm.io import ncdata as netCDF4
    from gpuwm.io.history_selection import HistorySelection
    from gpuwm.render import history_series_groups
    from test_render_rust import _write_wrfout
    selection = HistorySelection.from_mapping({"full_history_interval_s": 3600.0})
    paths = []
    for minute in (0, 15, 30, 45, 60):
        stamp = f"2026-09-27_{minute // 60:02d}:{minute % 60:02d}:00"
        path = _write_wrfout(tmp_path / f"wrfout_d02_{stamp.replace(':', '_')}", (stamp,))
        with netCDF4.Dataset(path, "a") as dataset:
            dataset.setncatts(selection.for_lead(60.0 * minute).wrfout_attrs(
                ("T", "T2", "QVAPOR", "SNICE", "UP_HELI_MAX")))
            if minute % 60 == 0:
                dataset.createDimension("snow_layers_stag", 3)
        paths.append(path)
    assert history_series_groups(paths, context_paths=paths[:-1]) == [(paths, paths[:-1])]


def test_cross_directory_context_never_bridges_another_grid_or_overlapping_time(tmp_path):
    from gpuwm.render import group_history_series
    from test_render_rust import _write_wrfout
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    after = _write_wrfout(new / "after.nc", ("2026-09-27_01:00:00",))
    other_grid = _write_wrfout(old / "other.nc", ("2026-09-27_00:00:00",), grid_id=3)
    overlap = _write_wrfout(old / "overlap.nc", ("2026-09-27_01:00:00",))
    for context in (other_grid, overlap):
        assert len(group_history_series([after, context], context_paths=[context])) == 2


def test_cross_directory_context_refuses_ambiguous_independent_targets(tmp_path):
    import pytest
    from gpuwm.render import group_history_series
    from test_render_rust import _write_wrfout
    paths = []
    for name, stamp in (("old", "2026-09-27_00:00:00"),
                        ("new-a", "2026-09-27_01:00:00"),
                        ("new-b", "2026-09-27_01:00:00")):
        folder = tmp_path / name
        folder.mkdir()
        paths.append(_write_wrfout(folder / "frame.nc", (stamp,)))
    with pytest.raises(ValueError, match="cannot say which one it continues"):
        group_history_series(paths, context_paths=paths[:1])


def test_the_hour_before_a_frame_holds_the_saved_frames_between_hours(tmp_path):
    from gpuwm.restart_render import hour_before
    saved = [tmp_path / f"wrfout_d02_2026-09-27_{stamp}" for stamp in
             ("01_00_00", "02_00_00", "02_15_00", "02_30_00", "02_45_00")]
    other = tmp_path / "wrfout_d01_2026-09-27_02_00_00"
    history = [*saved, other]
    assert hour_before(tmp_path / "wrfout_d02_2026-09-27_03_00_00",
                       history) == saved[1:]
    # A frame between hours closes no window and is drawn alone.
    assert hour_before(tmp_path / "wrfout_d02_2026-09-27_03_15_00", history) == []
    # A grid with no saved whole hour has nothing to close.
    assert hour_before(tmp_path / "wrfout_d03_2026-09-27_03_00_00", history) == []


def test_second_resume_takes_context_from_every_earlier_segment(tmp_path, monkeypatch):
    """A run killed twice resumes from a checkpoint inside segment-001.

    Its first new hour needs the whole-hour frame the first attempt saved
    in the run folder: on the March 960 m parent resumed from 19:30, the
    19:45 and 20:00 qpf_1h and qpf_total pictures were not drawn
    ("windowed accumulations need more than one stored whole-hour frame").
    The first attempt also wrote 01:00 before it was killed; the resumed
    copy in segment-001 is the one used, and 01:30, past the checkpoint,
    is not.
    """
    model, start = _sealed_tree_fixture(monkeypatch, forcing_count=3,
                                       run_seconds=7200, payload_seed=91)
    root = tmp_path / "run"

    def frame(folder, minutes):
        valid = start + timedelta(minutes=minutes)
        path = folder / "wrfout" / f"wrfout_d01_{valid:%Y-%m-%d_%H_%M_%S}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"{folder.name} {minutes}".encode())
        return path

    first = [frame(root, minutes) for minutes in (0, 30, 60)]
    segment = root / "segment-001"
    resumed = [frame(segment, minutes) for minutes in (60, 90)]
    checkpoint = write_tree_restart(segment, model, start + timedelta(hours=1))
    assert checkpoint.parent == segment
    assert history_before_restart(checkpoint) == (first[0], first[1], resumed[0])


def _stopped_run(tmp_path, monkeypatch, *, new_frames, drawn=()):
    """A run stopped after its hour-1 checkpoint and carried on into segment-001; ``drawn`` frames have maps."""
    checkpoint, start, old = _saved(tmp_path, monkeypatch)
    root = checkpoint.parent
    segment = root / "segment-001"
    (segment / "wrfout").mkdir(parents=True)
    fresh = []
    for hour in new_frames:
        fresh.append(segment / "wrfout" / f"wrfout_d01_{start + timedelta(hours=hour):%Y-%m-%d_%H_%M_%S}")
        fresh[-1].write_bytes(b"new frame")
    if drawn:
        receipts = root / "png" / "run-20261229-120000Z" / ".render-receipts"
        receipts.mkdir(parents=True)
        (receipts / "a.json").write_text(json.dumps(
            {"inputs": [str(old[key]) for key in drawn], "rendered": [{"path": "x.png"}]}))
    plan = {"run": segment, "wrfout_dir": segment / "wrfout", "restart": checkpoint, "render_products": "t2",
            "render": segment / "png" / "run-20261229-130000Z"}
    return plan, old, fresh


def _drawn_by_the_stage(plan, monkeypatch):
    from gpuwm import go_cli
    asked = []
    monkeypatch.setattr(go_cli, "render_extra_missing", lambda: None)
    monkeypatch.setattr(go_cli, "run_render_pass",
                        lambda plan, frames, **options: asked.extend(Path(frame) for frame in frames))
    monkeypatch.setattr(go_cli, "_reference_compare_stage", lambda *a, **k: None)
    monkeypatch.setattr(go_cli, "_print_closing_notes", lambda *a, **k: None)
    return go_cli._render_stage(plan, explain=False, windows=False), asked


def test_frames_saved_before_a_stop_get_their_maps_when_the_run_is_carried_on(tmp_path, monkeypatch, capsys):
    plan, old, fresh = _stopped_run(tmp_path, monkeypatch, new_frames=(2,))
    done, asked = _drawn_by_the_stage(plan, monkeypatch)
    assert done and sorted(asked) == sorted([old[g, h] for g in (1, 2) for h in (0, 1)] + fresh)
    assert "4 frame(s) saved before the checkpoint have no maps yet" in capsys.readouterr().out


def test_frames_with_maps_are_not_drawn_again(tmp_path, monkeypatch):
    plan, old, fresh = _stopped_run(tmp_path, monkeypatch, new_frames=(2,), drawn=((1, 0), (2, 0), (2, 1)))
    done, asked = _drawn_by_the_stage(plan, monkeypatch)
    assert done and sorted(asked) == sorted([old[1, 1], *fresh])


def test_a_run_stopped_while_drawing_is_finished_from_its_last_checkpoint(tmp_path, monkeypatch, capsys):
    """Nothing is left to compute: the maps are drawn, and the printed command names frames that exist."""
    from gpuwm import go_cli
    plan, old, _ = _stopped_run(tmp_path, monkeypatch, new_frames=(), drawn=((1, 0), (2, 0), (2, 1)))
    line = go_cli._drawing_line(plan)
    assert old[1, 1].name in line and "segment-001/wrfout" not in line.replace("\\", "/")
    done, asked = _drawn_by_the_stage(plan, monkeypatch)
    assert done and asked == [old[1, 1]]


def test_a_finished_run_with_all_maps_has_nothing_left_to_draw(tmp_path, monkeypatch, capsys):
    plan, _, _ = _stopped_run(tmp_path, monkeypatch, new_frames=(),
                              drawn=[(g, h) for g in (1, 2) for h in (0, 1)])
    done, asked = _drawn_by_the_stage(plan, monkeypatch)
    assert done and not asked
    assert "maps of the frames before it are drawn" in capsys.readouterr().out


def test_a_checkpoint_of_another_run_brings_no_frames_to_draw(tmp_path, monkeypatch):
    from gpuwm.restart_render import undrawn_before_restart
    plan, _, _ = _stopped_run(tmp_path, monkeypatch, new_frames=(2,))
    plan["run"] = tmp_path / "other"
    assert undrawn_before_restart(plan) == []


def test_each_folder_is_a_pass_of_its_own_with_the_other_frames_as_context(tmp_path, monkeypatch):
    """In one batch the hour across the checkpoint lost its 1 h rain and its maximum wind (3 km run, 29 Dec 2026)."""
    from gpuwm import go_cli
    plan, old, fresh = _stopped_run(tmp_path, monkeypatch, new_frames=(2,), drawn=((1, 0), (2, 0), (2, 1)))
    plan["render_products"] = "t2,qpf_1h"
    passes = []
    monkeypatch.setattr(go_cli, "render_extra_missing", lambda: None)
    monkeypatch.setattr(go_cli, "_reference_compare_stage", lambda *a, **k: None)
    monkeypatch.setattr(go_cli, "_print_closing_notes", lambda *a, **k: None)
    monkeypatch.setattr("gpuwm.live_products.catalog_windowed_slugs", lambda *a, **k: {"qpf_1h"})
    monkeypatch.setattr("gpuwm.live_products.engine_windowed_slugs", lambda *a, **k: {"qpf_1h"})
    monkeypatch.setattr(go_cli, "run_render_pass", lambda plan, frames, *, context_frames=(), **options:
                        passes.append(([Path(f) for f in frames], [Path(f) for f in context_frames])))
    assert go_cli._render_stage(plan, explain=False)
    assert [frames for frames, _ in passes] == [[old[1, 1]], fresh]
    assert old[1, 0] in passes[0][1] and {old[1, 0], old[1, 1]} <= set(passes[1][1])


def test_history_coordinates_keep_the_existing_series_and_ground_hashes(tmp_path, monkeypatch):
    import hashlib
    from gpuwm import render
    from gpuwm.io import npfiles
    from test_render_rust import _write_wrfout

    frame = _write_wrfout(tmp_path / "frame.nc", ("2026-09-27_00:00:00",))
    native = render._history_series_identity(frame)
    monkeypatch.setattr(npfiles, "Sha256", hashlib.sha256)
    assert render._history_series_identity(frame) == native
