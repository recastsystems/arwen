"""Station, level and mean files of the loops that step one domain by themselves."""
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.io import side_files

START = datetime(2026, 9, 9, 0)


def config(**more):
    return RunConfig(**{**dict(nx=12, ny=9, nz=20, dx=1000.0, dy=1000.0, dt=6.0, ztop=12000.0, grid_id=1,
                               run_seconds=3600.0), **more})


LEVELS = dict(p_lev_diags=1, press_levels=(85000.0,), auxhist23_interval_s=600.0)


@pytest.mark.parametrize("asked,written", [
    ({}, False), (dict(tslist="tslist"), True), (dict(tslist="tslist", max_ts_locs=0), False), (LEVELS, True),
    (dict(mean_diag=1, mean_interval=1, mean_freq=3), True), (dict(output_diagnostics=1), False),
    (dict(output_diagnostics=1, auxhist3_interval=60), True)])
def test_a_domain_has_side_files_where_its_settings_ask_for_one(monkeypatch, asked, written):
    monkeypatch.setattr(side_files.SideFiles, "__init__", lambda self, *a, **k: None)
    assert (side_files.SideFiles.of(config(**asked), None, None, ".", START, attrs=dict, metadata=dict) is not None
            ) is written


def test_station_and_level_files_stand_on_both_sides_of_the_step(monkeypatch, tmp_path):
    from gpuwm.core import tslist
    from gpuwm.io import level_output

    calls = []
    station = SimpleNamespace(prepare=lambda clock: calls.append("prepare"), sample=lambda clock: calls.append("sample"),
                              close=lambda: calls.append("close stations"))
    writer = SimpleNamespace(submit=lambda node, ticks: calls.append(("levels", ticks)),
                             drain=lambda: calls.append("drain levels"), close=lambda: calls.append("close levels"))
    monkeypatch.setattr(tslist, "attach", lambda node, directory, start, streamed: station)
    monkeypatch.setattr(level_output, "LevelOutputWriters", lambda parent, restored_checkpoint: writer)
    state = SimpleNamespace(_tslist_output=None, _tslist_resume=None)
    clock = side_files.LoopClock(6.0, 5)
    files = side_files.SideFiles.of(config(tslist="tslist", **LEVELS), state, clock, tmp_path, START,
                                    grid=lambda: None, attrs={}, metadata={})
    files.bind(state, lambda *a, **k: None)
    files.begin_step(); files.end_step(); files.drain(); files.close(); files.close()
    assert calls == ["prepare", ("levels", 36), "sample", "drain levels", "close stations", "close levels"]
    clock.advance()
    assert (clock.ticks, clock.elapsed_seconds) == (36, 36.0)


def test_a_failed_step_keeps_its_own_error_when_a_file_cannot_be_closed(capsys):
    def close():
        raise OSError("no space left on device")
    files = object.__new__(side_files.SideFiles)
    files.close = close
    with pytest.raises(FloatingPointError, match="the step"):
        with files:
            raise FloatingPointError("the step")
    assert "no space left" in capsys.readouterr().err
    with pytest.raises(OSError, match="no space"):
        with files:
            pass


def test_gpuwm_run_of_one_domain_writes_beside_every_step(monkeypatch, tmp_path):
    """The fixed-step loop took tslist and p_lev_diags and wrote none of their files."""
    from test_fractional_step_time import _integrate

    calls, made = [], {}

    def of(cfg, state, clock, outdir, start, **more):
        made.update(clock=clock, outdir=Path(outdir), start=start, restored=more["restored"])
        return Recorder(clock)

    class Recorder:
        def __init__(self, clock): self.clock = clock
        def bind(self, state, stepper): calls.append("bind")
        def begin_step(self): calls.append(("begin", self.clock.ticks))
        def end_step(self): calls.append(("end", self.clock.ticks))
        def drain(self): calls.append("drain")
        def __enter__(self): return self
        def __exit__(self, *failure): calls.append("close")

    monkeypatch.setattr(side_files.SideFiles, "of", of)
    _integrate(monkeypatch, tmp_path, dt=6.0, steps=3, restart_interval_s=12.0)
    assert calls == ["bind", ("begin", 0), ("end", 0), ("begin", 6), ("end", 6), "drain", ("begin", 12), ("end", 12),
                     "close"]
    assert made["outdir"] == tmp_path and made["restored"] is False and made["clock"].ticks == 18


def test_the_header_of_a_station_file_in_tiles_gives_the_stations_own_place(monkeypatch, tmp_path):
    """It gave the latitude of the last row of one window."""
    import sys

    from gpuwm.core import tslist

    (tmp_path / "tslist").write_text("#\n# 24 characters for name | pfx |  LAT  |   LON  |\n#\n"
                                     "Low corner                low      2       2\n")
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(ndarray=type("card", (), {}), asarray=np.asarray))
    cfg = config(tslist=str(tmp_path / "tslist"), map_proj=0)
    lat = np.linspace(27.0, 31.0, 9 * 12, dtype=np.float32).reshape(9, 12)
    window = dict(tslist_lat=lat[-1:], tslist_lon=-lat[-1:])
    node = SimpleNamespace(cfg=SimpleNamespace(run=cfg), grid=None, state=SimpleNamespace(
        ht=np.full((9, 12), 7.0, np.float32), physics=SimpleNamespace(fields=window)))
    streamed = SimpleNamespace(_geography=None, store={"fields/tslist_lat": lat, "fields/tslist_lon": -lat})
    _, plan, ij = tslist.placement(node, streamed)
    (i, j), = ij
    words = [int(word, 16) for word in plan.splitlines()[0].split("\t")[3:6]]
    assert np.array(words, dtype=np.uint32).view(np.float32).tolist() == [lat[j, i], -lat[j, i], 7.0]


@pytest.mark.parametrize("history,folder", [("run-1", "run-1"), ("run-1/wrfout", "run-1")])
def test_level_files_lie_in_the_folder_of_their_run(monkeypatch, tmp_path, history, folder):
    """`gpuwm run` wrote them beside the run's folder, where the next run replaced them."""
    from gpuwm.io import level_output

    opened = []

    class Tape:
        def __init__(self, path, **_): opened.append(path)
        def write_frame(self, stamp, fields): pass
        def close(self): pass

    monkeypatch.setattr(level_output, "LevelTape", Tape)
    monkeypatch.setattr(level_output, "writer_session", lambda engine: nullcontext())
    parent = SimpleNamespace(output_dir=tmp_path / history, title="", model=SimpleNamespace(walk_parent_first=tuple),
                             _writers={1: SimpleNamespace(global_attrs={})})
    writers = level_output.LevelOutputWriters(parent)
    node = SimpleNamespace(cfg=SimpleNamespace(run=config(**LEVELS), grid_id=1))
    stream = level_output._Stream(writers, node, "p", 23)
    stream._write(START, {}, SimpleNamespace(synchronize=lambda: None), [], nullcontext())
    stream.close()
    assert opened == [tmp_path / folder / "auxhist23_d01_2026-09-09_00:00:00"]


def test_the_first_level_file_takes_the_levels_of_the_start(monkeypatch, tmp_path):
    import sys

    from gpuwm.core import level_output as levels
    from gpuwm.io import level_output

    written = []
    event = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(
        Device=nullcontext, Event=lambda: event)))
    monkeypatch.setattr(level_output._Stream, "_write", lambda self, valid, fields, *rest: written.append(fields))
    start = {"level_pl": np.arange(8 * 9 * 12, dtype=np.float32).reshape(8, 1, 9, 12)}
    monkeypatch.setattr(levels, "initial_diagnostics", lambda state, cfg, metadata: start)
    cfg = config(**LEVELS)
    node = SimpleNamespace(cfg=SimpleNamespace(run=cfg, grid_id=1), state=SimpleNamespace(),
                           clock=side_files.LoopClock(6.0))
    writers = level_output.LevelOutputWriters(SimpleNamespace(
        output_dir=tmp_path, start_time=START, title="", _writers={1: SimpleNamespace(global_attrs={})},
        _metadata_by_grid_id={1: {}}, model=SimpleNamespace(walk_parent_first=lambda: (node,), node=lambda _: node)))
    writers.close()
    fields, = written
    assert fields["P_PL"].tolist() == [85000.0] and (fields["V_PL"] == start["level_pl"][1]).all()


@pytest.mark.parametrize("rows", [1, 4, 9, None])
def test_the_first_levels_of_a_domain_in_main_memory_are_made_in_bands(monkeypatch, rows):
    """The kernel was handed main-memory addresses, and a run in tiles with level files stopped before step 1."""
    from gpuwm.core import level_output

    cfg = config(z_lev_diags=1, z_levels=(100.0, 1000.0), auxhist22_interval_s=600.0, **LEVELS)
    rng = np.random.default_rng(3)
    mass, face = (cfg.nz, cfg.ny, cfg.nx), (cfg.nz + 1, cfg.ny, cfg.nx)
    shapes = dict(u=(cfg.nz, cfg.ny, cfg.nx + 1), v=(cfg.nz, cfg.ny + 1, cfg.nx), thp=mass, php=face, p=mass,
                  phb=face, pb=mass, ht=mass[1:], thb=(cfg.nz,), c3f=(cfg.nz + 1,), c4f=(cfg.nz + 1,))
    state = SimpleNamespace(qv=None, p_top=5000.0,
                            **{name: rng.random(shape, dtype=np.float32) for name, shape in shapes.items()})
    seen = []

    def columns(state, cfg, metadata, fields):
        seen.append(cfg.ny)
        assert fields["qv"] is None and fields["thb"].shape == (cfg.nz,) and fields["ht"].shape == (cfg.ny, cfg.nx)
        plane = (fields["v"][0, 1:] + fields["v"][0, :-1]) * fields["thb"][1] + fields["u"][3, :, 1:] + fields["ht"]
        return {"level_pl": np.broadcast_to(plane, (8, 1, *plane.shape)),
                "level_zl": np.broadcast_to(plane * 2, (9, 2, *plane.shape))}

    monkeypatch.setattr(level_output, "_levels_of_band", columns)
    whole = columns(state, cfg, {}, {name: getattr(state, name) for name in (*shapes, "qv")})
    seen.clear()
    got = (level_output.initial_diagnostics(state, cfg, {}) if rows is None else
           level_output.first_levels_in_bands(state, cfg, {}, rows=rows))
    assert sum(seen) == cfg.ny and (rows is None or max(seen) <= rows)
    assert {name: value.tobytes() for name, value in got.items()} == {name: value.tobytes() for name, value in whole.items()}
    fields = level_output.device_fields(state, cfg, "z", held=got)
    assert fields["Z_ZL"].tolist() == [100.0, 1000.0] and fields["U_ZL"].shape == (2, cfg.ny, cfg.nx)


def test_a_checkpoint_of_a_run_without_station_files_begins_them(tmp_path, capsys):
    """`gpuwm run` of one domain on a fixed step wrote none up to 3.1.3, and its checkpoints could not be gone on from."""
    from gpuwm.core.tslist import validate_saved
    from gpuwm.tslist_bridge import validate_files
    stations = tmp_path / "tslist"
    stations.write_text("one\n")
    cfg = SimpleNamespace(tslist=str(stations), max_ts_locs=5, max_ts_level=3, tslist_unstagger_winds=False, grid_id=1)
    validate_saved(None, cfg)
    assert "d01: the checkpoint is of a run that wrote no station files" in capsys.readouterr().out
    with pytest.raises(ValueError, match="wind sampling or domain differs"):
        validate_saved({"schema": "other"}, cfg)
    with pytest.raises(ValueError, match="Put the run's folder back in its place"):
        validate_files({"directory": str(tmp_path / "moved")})


def _mean_files(steps, **settings):
    """The seconds at which ``steps`` of a run leave a mean file, and those at which the averages are closed."""
    from datetime import timedelta
    from gpuwm.core import rasm
    from gpuwm.core.output_diagnostics import domain_marks
    settings = {"mean_diag": 1, "diurnal_diag": 0, "mean_freq": 2, "mean_interval": 5, "use_adaptive_time_step": False,
                **settings}
    state, files, closed = SimpleNamespace(elapsed_seconds=0.0, domain_start_offset=0.0), [], []
    for dt in steps:
        cfg = SimpleNamespace(dt=dt, **settings)
        before, state.elapsed_seconds = state.elapsed_seconds, state.elapsed_seconds + dt
        now = datetime(2024, 5, 25, 18) + timedelta(seconds=before)
        if rasm.files_due(state, cfg, before, now)[0]:
            files.append(round(state.elapsed_seconds, 3))
        at_start = SimpleNamespace(elapsed_seconds=before, domain_start_offset=0.0)
        if domain_marks(at_start, cfg, rasm.mean_minutes(cfg)) & 2:
            closed.append(round(state.elapsed_seconds, 3))
    return files, closed


def test_mean_files_come_with_every_interval_of_an_adaptive_step(monkeypatch):
    from gpuwm.core import nwp_diagnostics
    monkeypatch.setattr(nwp_diagnostics, "native_window", lambda: False)
    # The steps of a real run of ten minutes; the native count left the file of the second interval out.
    steps = [12.0, 12.6, 13.23, 13.89, 14.58, 15.31, 16.08, 16.88, 17.72, 18.61, 19.54, 20.52, 21.55, 22.63, 23.76,
             20.55, 20.55, *[24.0] * 11, 18.0, 18.0]
    files, closed = _mean_files(steps, use_adaptive_time_step=True)
    assert files == closed == [300.0, 600.0]
    # A fixed step that divides the interval, and one that does not: the first step at or after each mark.
    assert _mean_files([12.0] * 50) == ([300.0, 600.0],) * 2
    files, closed = _mean_files([18.0] * 50)
    assert files == closed == [306.0, 612.0, 900.0]


def test_mean_files_of_strict_numerics_keep_the_native_count(monkeypatch):
    from gpuwm.core import nwp_diagnostics, rasm
    monkeypatch.setattr(nwp_diagnostics, "native_window", lambda: True)
    files, _ = _mean_files([18.0] * 50)
    assert files == [18.0 * step for step in range(1, 51) if rasm.alarm(18.0 * (step - 1), 18.0, 300)[1]]


def test_the_first_file_of_extremes_is_handed_over_as_the_domain_starts(monkeypatch, tmp_path):
    """The breakage this prevents: the history writer took on a new question to itself, and gpuwm downscale and gpuwm run
    of one domain stopped at their start where the settings ask for extremes or means."""
    from gpuwm.filesystem_paths import time_in_name
    from gpuwm.io import wrfout
    handed = []
    monkeypatch.setattr(wrfout, "AsyncDomainWrfoutWriter", lambda **_: SimpleNamespace(
        submit=lambda path, valid, state, **more: handed.append((path.name, more["extra_fields"]))))
    words = {"XLAT": np.zeros((9, 12), np.float32)}
    cfg = config(output_diagnostics=1, auxhist3_interval=60)
    side_files.SideFiles.of(cfg, SimpleNamespace(), side_files.LoopClock(cfg.dt), tmp_path, START, grid=lambda: None, attrs={},
                            metadata=lambda: words)
    assert handed == [("auxhist3_d01_" + time_in_name(f"{START:%Y-%m-%d_%H:%M:%S}"), words)]
