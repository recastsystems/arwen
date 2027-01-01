"""The met_em door: WRF's delayed nest, and ``--tiles``.

Two gaps an outside runner mapped against the 3.0.13 wheel:

1. ``gpuwm run --met-em`` and ``gpuwm check --met-em`` refused a nest whose
   ``namelist.input start_*`` is later than d01's (WRF's delayed nest with
   ``fine_input_stream = 2``): the door wrote the ROOT's start for every
   domain into the namelist.wps it synthesizes, so the importer refused a
   "per-domain start mismatch" against a file the user never wrote, and it
   then required every domain's met_em series to begin at the root start.
2. ``gpuwm run --met-em`` had no way to turn on ``[tiles]``.

CPU only: the met_em layout is read from the runner's real case (attributes
copied from metgrid's own files, d01 9 km 121x101, d02 3 km 151x121 at
i/j_parent_start 36/31); no file is decoded and no card is opened.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import metem_door
from conftest import requires_cupy

LAYOUT = {
    1: dict(nx=120, ny=100, GRID_ID=1.0, PARENT_ID=1.0, I_PARENT_START=1.0, J_PARENT_START=1.0,
            PARENT_GRID_RATIO=1.0, DX=9000.0, DY=9000.0, CEN_LAT=38.0000114440918),
    2: dict(nx=150, ny=120, GRID_ID=2.0, PARENT_ID=1.0, I_PARENT_START=36.0, J_PARENT_START=31.0,
            PARENT_GRID_RATIO=3.0, DX=3000.0, DY=3000.0, CEN_LAT=38.000022888183594),
}

NAMELIST = """&time_control
 run_days = 0, run_hours = 4, run_minutes = 0, run_seconds = 0,
 start_year = 2026, 2026, start_month = 03, 03, start_day = 02, 02,
 start_hour = 12, {d02_hour}, start_minute = 00, 00, start_second = 00, 00,
 end_year = 2026, 2026, end_month = 03, 03, end_day = 02, 02,
 end_hour = 16, 16, end_minute = 00, 00, end_second = 00, 00,
 interval_seconds = 10800,
 input_from_file = .true., .true.,
 fine_input_stream = {stream}, {stream},
 history_interval = 15, 60,
 frames_per_outfile = 1, 1,
 restart = .false., restart_interval = 60,
 io_form_history = 2, io_form_restart = 2, io_form_input = 2, io_form_boundary = 2,
/
&domains
 time_step = 45,
 max_dom = {max_dom},
 e_we = 121, 151, e_sn = 101, 121, e_vert = 45, 45,
 p_top_requested = 5000,
 num_metgrid_levels = 34, num_metgrid_soil_levels = 4,
 dx = 9000, 3000, dy = 9000, 3000,
 grid_id = 1, 2, parent_id = 0, 1,
 i_parent_start = 1, 36, j_parent_start = 1, 31,
 parent_grid_ratio = 1, 3, parent_time_step_ratio = 1, 3,
 feedback = 0, smooth_option = 0,
/
&physics
 mp_physics = 8, 8,
 ra_lw_physics = 4, 4, ra_sw_physics = 4, 4, radt = 9, 9,
 bl_pbl_physics = 1, 1, sf_sfclay_physics = 1, 1, sf_surface_physics = 2, 2,
 bldt = 0, 0, cu_physics = 1, 0, cudt = 5, 5,
 isfflx = 1, ifsnow = 1, icloud = 1, surface_input_source = 1,
 num_soil_layers = 4, num_land_cat = 21, sf_urban_physics = 0, 0,
/
&dynamics
 hybrid_opt = 2, w_damping = 0, diff_opt = 1, 1, km_opt = 4, 4, diff_6th_opt = 0, 0,
 diff_6th_factor = 0.12, 0.12, base_temp = 290., damp_opt = 3, zdamp = 5000., 5000.,
 dampcoef = 0.2, 0.2, khdif = 0, 0, kvdif = 0, 0, non_hydrostatic = .true., .true.,
 moist_adv_opt = 1, 1, scalar_adv_opt = 1, 1, gwd_opt = 0,
/
&bdy_control
 spec_bdy_width = 5, specified = .true.,
/
&namelist_quilt
 nio_tasks_per_group = 0, nio_groups = 1,
/
"""


def _one_domain(text):
    """The namelist cut to d01's column (max_dom = 1 refuses a second value)."""
    out = []
    for line in text.splitlines():
        if "=" in line and "," in line and not line.strip().startswith("&"):
            parts = re.split(r",\s*(?=[a-z_0-9]+\s*=)", line.strip().rstrip(","))
            kept = []
            for part in parts:
                key, value = part.split("=", 1)
                kept.append(f"{key.strip()} = {value.split(',')[0].strip()}")
            line = " " + ", ".join(kept) + ","
        out.append(line)
    return "\n".join(out) + "\n"


def _met_em_name(gid, hour):
    # WPS nocolons on Windows, the usual metgrid spelling elsewhere.
    sep = "_" if sys.platform == "win32" else ":"
    return f"met_em.d{gid:02d}.2026-03-02_{hour}{sep}00{sep}00.nc"


def _case(tmp_path, monkeypatch, *, d02_hour=15, stream=2, d02_files=("15",), max_dom=2,
          d01_files=("12", "15", "18")):
    directory = tmp_path / "metgrid"
    directory.mkdir()
    text = NAMELIST.format(d02_hour=d02_hour, stream=stream, max_dom=max_dom)
    if max_dom == 1:
        text = _one_domain(text)
    (directory / "namelist.input").write_text(text, encoding="utf-8")
    for hour in d01_files:
        (directory / _met_em_name(1, hour)).write_bytes(b"")
    if max_dom > 1:
        for hour in d02_files:
            (directory / _met_em_name(2, hour)).write_bytes(b"")

    def metadata(path):
        gid = int(path.name.split(".")[1][1:])
        layout = dict(LAYOUT[gid])
        nx, ny = layout.pop("nx"), layout.pop("ny")
        attributes = dict(layout, MAP_PROJ=1.0, CEN_LON=-97.0, TRUELAT1=30.0, TRUELAT2=60.0,
                          STAND_LON=-97.0, MOAD_CEN_LAT=38.0000114440918, POLE_LAT=90.0,
                          POLE_LON=0.0, MMINLU="MODIFIED_IGBP_MODIS_NOAH", NUM_LAND_CAT=21.0)
        _, time = metem_door.parse_met_em_name(path)
        return SimpleNamespace(path=path, global_attributes=attributes, nx=nx, ny=ny,
                               start_date=time.strftime("%Y-%m-%d_%H:%M:%S"),
                               variables={"LAI12M": (1, 12, ny, nx)})

    monkeypatch.setattr(metem_door, "_metadata", metadata)
    monkeypatch.setattr(metem_door, "met_em_source_top_pressure_pa", lambda path: 1000.0)
    return directory


# ---- the WRF release whose code a scheme runs --------------------------------

def _versions(run):
    return {(domain.run.shinhong_version, domain.run.diff_opt1_version) for domain in run.experiment.domains}


def test_a_met_em_run_takes_the_scheme_versions_it_is_asked_for(tmp_path, monkeypatch):
    """``shinhong_version`` was refused as "not a WRF key" and ``--wrf-version`` as an option of --wrfinput alone."""
    directory = _case(tmp_path, monkeypatch)
    assert _versions(metem_door.resolve_metem_run(directory)) == {("wrf_481", "wrf_481")}
    assert _versions(metem_door.resolve_metem_run(directory, wrf_version="4.8.0")) == {("wrf_480", "wrf_480")}
    assert _versions(metem_door.resolve_metem_run(directory, wrf_version="4.7.1")) == {("wrf_461", "wrf_480")}
    namelist = directory / "namelist.input"
    text = namelist.read_text(encoding="utf-8")
    namelist.write_text(text.replace("&physics", "&physics\n shinhong_version = 'wrf_480',"), encoding="utf-8")
    assert _versions(metem_door.resolve_metem_run(directory)) == {("wrf_480", "wrf_481")}
    assert _versions(metem_door.resolve_metem_run(directory, wrf_version="4.7.1")) == {("wrf_480", "wrf_480")}
    namelist.write_text(text.replace("&physics", "&physics\n shinhong_version = 'wrf_47',"), encoding="utf-8")
    with pytest.raises(ValueError, match="shinhong_version = .*must be one of"):
        metem_door.resolve_metem_run(directory)


@requires_cupy
def test_the_release_reaches_the_met_em_run_its_worker_and_its_check(tmp_path, monkeypatch, capsys):
    from gpuwm import cli, metem_forecast
    asked = []
    monkeypatch.setattr(metem_forecast, "run_metem_forecast", lambda *a, **k: asked.append(k.get("wrf_version")) or 0)
    assert cli.main(["run", "--met-em", str(tmp_path), "--wrf-version", "4.8.0", "--outdir", str(tmp_path / "o")]) == 0
    assert metem_forecast.main(["--met-em", str(tmp_path), "--wrf-version", "4.8.0", "--outdir", str(tmp_path / "o")]) == 0

    def resolve(directory, **options):
        asked.append(options.get("wrf_version"))
        raise ValueError("far enough")
    monkeypatch.setattr(metem_door, "resolve_metem_run", resolve)
    assert cli.main(["check", "--met-em", str(tmp_path), "--wrf-version", "4.8.0"]) == 2
    assert asked == ["4.8.0"] * 3
    config = tmp_path / "run.toml"
    config.write_text("", encoding="utf-8")
    assert cli.main(["check", str(config), "--wrf-version", "4.8.0"]) == 2
    assert "set the versions in CONFIG" in capsys.readouterr().err


# ---- GAP 1: WRF's delayed nest ----------------------------------------------

def test_check_prices_the_radiation_the_met_em_run_is_asked_for(tmp_path, monkeypatch, capsys):
    """THE BREAKAGE: 449 x 369 x 122 on 16 GB. ``run --rrtmg-variant rte-rrtmgp`` went whole, and ``check``, which had no
    such option, priced the older radiation and answered with tiles."""
    from gpuwm import cli

    seen = []

    def resolve(directory, **asked):
        seen.append(asked)
        raise ValueError("far enough")

    monkeypatch.setattr("gpuwm.metem_door.resolve_metem_run", resolve)
    assert cli.main(["check", "--met-em", str(tmp_path), "--rrtmg-variant", "rte-rrtmgp"]) == 2
    assert cli.main(["check", "--met-em", str(tmp_path)]) == 2
    assert seen == [{"rrtmg_variant": "rte-rrtmgp"}, {}]
    config = tmp_path / "case.toml"
    config.write_text("")
    capsys.readouterr()
    assert cli.main(["check", str(config), "--rrtmg-variant", "rte-rrtmgp"]) == 2
    assert "set ra_rrtmg_variant in CONFIG" in capsys.readouterr().err


def test_a_delayed_stream_2_nest_is_accepted_and_born_from_its_parent(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch)
    run = metem_door.resolve_metem_run(directory)
    exp = run.experiment
    assert exp.start_time.isoformat() == "2026-03-02T12:00:00"
    assert exp.domain_start_time(2).isoformat() == "2026-03-02T15:00:00"
    (nest,) = run.delayed_nests
    assert (nest.grid_id, nest.parent_id, nest.birth) == (2, 1, metem_door.NEST_BIRTH_PARENT)
    assert "born from d01's state" in nest.sentence(exp.start_time)
    assert run.paths[2][0].name == _met_em_name(2, "15")
    # The importer's "own analysis" sentence does not describe this door's
    # run: the key is booked as honoured instead.
    assert not [item for item in run.substitution_report.substitutions
                if item.key == "fine_input_stream"]
    (row,) = [row for row in run.substitution_report.fixed if row.key == "fine_input_stream"]
    assert "honoured for d02" in row.reason


def test_a_column_with_both_kinds_of_nest_books_them_apart(tmp_path):
    # d02 starts with d01 and d03 an hour later, every entry 2: a common WRF
    # namelist.  One sentence for both would record two sources for d03.
    import tomllib
    from gpuwm.experiment import build_experiment
    from gpuwm.namelist_import import import_namelists
    from gpuwm.wrfinput_door import synthesize_wps_namelist

    def third(line):
        parts = re.split(r",\s*(?=[a-z_0-9]+\s*=)", line.strip().rstrip(","))
        return " " + ", ".join(
            part if len(values := part.split("=", 1)[1].split(",")) < 2
            else part.rstrip() + "," + values[-1] for part in parts) + ","
    text = "\n".join(third(line) if "=" in line and not line.strip().startswith("&") else line
                     for line in NAMELIST.format(d02_hour=12, stream=2, max_dom=3).splitlines()) + "\n"
    for old, new in (("start_hour = 12, 12, 12", "start_hour = 12, 12, 13"),
                     ("parent_id = 0, 1, 1", "parent_id = 0, 1, 2"),
                     ("grid_id = 1, 2, 2", "grid_id = 1, 2, 3"),
                     ("dx = 9000, 3000, 3000", "dx = 9000, 3000, 1000"),
                     ("dy = 9000, 3000, 3000", "dy = 9000, 3000, 1000")):
        assert old in text, old
        text = text.replace(old, new)
    layout = {**LAYOUT, 3: dict(LAYOUT[2], GRID_ID=3.0, PARENT_ID=2.0, DX=1000.0, DY=1000.0)}
    items = {}
    for gid, row in layout.items():
        attributes = dict(row, MAP_PROJ=1.0, CEN_LON=-97.0, TRUELAT1=30.0, TRUELAT2=60.0,
                          STAND_LON=-97.0)
        items[gid] = SimpleNamespace(
            path=Path(f"met_em.d{gid:02d}.2026-03-02_12:00:00.nc"), grid_id=gid,
            start_date="2026-03-02_12:00:00", global_attributes=attributes,
            nx=attributes.pop("nx"), ny=attributes.pop("ny"))
    (tmp_path / "namelist.wps").write_text(synthesize_wps_namelist(items, start_dates=False))
    (tmp_path / "namelist.input").write_text(text)

    def book(**kw):
        return import_namelists(tmp_path / "namelist.wps", tmp_path / "namelist.input",
                                landuse_identity={"MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "NUM_LAND_CAT": 21},
                                metgrid_initialization=True, **kw)
    toml, report = book(delayed_nest_parent_birth=True)
    exp = build_experiment(tomllib.loads(toml), source="test")
    assert exp.domain_start_time(3).isoformat() == "2026-03-02T13:00:00"
    (row,) = [row for row in report.fixed if row.key == "fine_input_stream"]
    assert "honoured for d03" in row.reason and "d02" not in row.reason.split(":")[0]
    (declared,) = [row for row in report.substitutions if row.key == "fine_input_stream"]
    assert "domains [1, 2]" in declared.reason
    # Every other door keeps the one declared divergence.
    plain_toml, plain = book()
    assert plain_toml == toml
    (declared,) = [row for row in plain.substitutions if row.key == "fine_input_stream"]
    assert "domains [1, 2, 3]" in declared.reason
    assert not [row for row in plain.fixed if row.key == "fine_input_stream"]


def test_a_parent_born_nest_need_not_start_on_a_forcing_time(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, d02_hour=13, d02_files=("13",))
    (nest,) = metem_door.resolve_metem_run(directory).delayed_nests
    assert nest.start_time.isoformat() == "2026-03-02T13:00:00"


def test_a_stream_0_nest_off_a_forcing_time_is_refused_at_plan_review(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, d02_hour=13, d02_files=("13",), stream=0)
    with pytest.raises(ValueError, match="Set fine_input_stream = 2"):
        metem_door.resolve_metem_run(directory)


def test_met_em_files_before_the_nest_start_are_left_out(tmp_path, monkeypatch):
    # What a second metgrid run in the same directory leaves behind.
    directory = _case(tmp_path, monkeypatch, d02_files=("12", "15"))
    run = metem_door.resolve_metem_run(directory)
    assert [path.name for path in run.paths[2]] == [_met_em_name(2, "15")]


def test_a_delayed_nest_whose_met_em_is_missing_at_its_start_is_refused_by_file(
        tmp_path, monkeypatch):
    # d02 starts 13Z but metgrid wrote d02 only at 15Z (case2d/nest2late's shape).
    directory = _case(tmp_path, monkeypatch, d02_hour=13, d02_files=("15",))
    with pytest.raises(ValueError) as refused:
        metem_door.resolve_metem_run(directory)
    message = str(refused.value)
    assert _met_em_name(2, "13") in message
    assert "which is not there" in message
    assert "2026-03-02_15:00:00" in message
    assert "per-domain start mismatch" not in message


def test_a_delayed_nest_with_met_em_only_at_the_root_start_is_refused_by_file(
        tmp_path, monkeypatch):
    # case2d/nest2late: d02 met_em at 12Z, d02 start_* 13Z.
    directory = _case(tmp_path, monkeypatch, d02_hour=13, d02_files=("12",))
    with pytest.raises(ValueError, match=re.escape(_met_em_name(2, "13"))):
        metem_door.resolve_metem_run(directory)


def test_a_delayed_stream_0_nest_starts_from_its_own_met_em(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, stream=0)
    run = metem_door.resolve_metem_run(directory)
    assert run.experiment.domain_start_time(2).isoformat() == "2026-03-02T15:00:00"
    (nest,) = run.delayed_nests
    assert nest.birth == metem_door.NEST_BIRTH_OWN_INPUT
    assert run.paths[2][0].name == _met_em_name(2, "15")


def test_a_concurrent_nest_is_unchanged(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, d02_hour=12, d02_files=("12",))
    run = metem_door.resolve_metem_run(directory)
    assert run.experiment.domain_start_time(2) == run.experiment.start_time
    assert run.delayed_nests == ()
    # Stream 2 on a nest that starts with its parent keeps the importer's
    # declared divergence, as before.
    assert "fine_input_stream" in [item.key for item in run.substitution_report.substitutions]
    assert "[tiles]" not in run.toml_text


def test_a_nest_the_namelist_does_not_run_leaves_its_met_em_unread(tmp_path, monkeypatch):
    """max_dom lowered to 1 in a directory that still holds d02's met_em."""
    directory = _case(tmp_path, monkeypatch, d02_hour=12, stream=0, d02_files=("12", "15"))
    namelist = directory / "namelist.input"
    both = namelist.read_text()
    namelist.write_text(both.replace("max_dom = 2", "max_dom = 1"))
    run = metem_door.resolve_metem_run(directory)
    assert [domain.grid_id for domain in run.experiment.domains] == [1]
    assert tuple(run.paths) == (1,)
    # A nest that runs and has no met_em is named, not a temporary namelist.wps.
    namelist.write_text(both)
    for path in directory.glob("met_em.d02*"):
        path.unlink()
    with pytest.raises(ValueError, match=r"has no met_em\.d02.*set max_dom = 1"):
        metem_door.resolve_metem_run(directory)


def test_a_namelist_with_a_latin1_comment_starts_the_same_run(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch)
    plain = metem_door.resolve_metem_run(directory)
    namelist = directory / "namelist.input"
    namelist.write_bytes(b"! caf\xe9\n" + namelist.read_bytes())
    commented = metem_door.resolve_metem_run(directory)
    assert repr(commented) == repr(plain)


def test_a_namelist_that_cannot_be_read_is_refused_by_its_name(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch)
    namelist = directory / "namelist.input"
    namelist.unlink()
    namelist.mkdir()
    with pytest.raises(ValueError, match=r"namelist\.input"):
        metem_door.resolve_metem_run(directory)


@pytest.mark.parametrize("keys", [
    " num_moves = 1, move_id = 2, move_interval = 30, move_cd_x = 1, move_cd_y = 0,\n",
    " vortex_interval = 15, 15, track_level = 50000,\n"])
def test_a_nest_that_moves_is_planned_from_met_em(tmp_path, monkeypatch, capsys, keys):
    """The met_em door refused every nest that moves: its files hold the ground of its first place only."""
    from gpuwm import cli
    directory = _case(tmp_path, monkeypatch, d02_hour=12, stream=0, d02_files=("12", "15"))
    namelist = directory / "namelist.input"
    namelist.write_text(namelist.read_text().replace("&domains\n", "&domains\n" + keys))
    relocation = metem_door.resolve_metem_run(directory).experiment.relocation
    assert relocation.enabled and relocation.grid_id == 2
    assert bool(relocation.moves) == ("num_moves" in keys) == (relocation.follow is None)
    cli.combined_check_main(_check_args("--met-em", str(directory)))
    said = capsys.readouterr()
    assert "moving nests need" not in said.err + said.out


def test_a_moving_nest_with_a_sea_series_passes_the_check(tmp_path, monkeypatch, capsys):
    from gpuwm import cli
    directory = _case(tmp_path, monkeypatch, d02_hour=12, stream=0, d02_files=("12", "15"))
    namelist = directory / "namelist.input"
    namelist.write_text(namelist.read_text().replace(
        "&domains\n", "&domains\n vortex_interval = 15, 15, track_level = 50000,\n").replace(
        "&physics\n", "&physics\n sst_update = 1,\n"))
    cli.combined_check_main(_check_args("--met-em", str(directory)))
    said = capsys.readouterr()
    assert "d02, which moves" not in said.err + said.out


def test_a_late_nest_is_asked_whether_the_nest_around_it_has_moved(tmp_path, monkeypatch):
    """THE BREAKAGE: such a nest was laid down where its parent stood by then, on the ground of where it had been.
    What the question answers goes on, text and experiment both."""
    from gpuwm.static import wrf_ground
    asked, theirs = [], []

    def born(exp, text, files):
        asked.append((files, (exp.domain_start_time(2) - exp.start_time).total_seconds()))
        theirs.append(text + "# born\n")
        return exp, theirs[-1]
    monkeypatch.setattr(wrf_ground, "born_where_the_parent_stands", born)
    run = metem_door.resolve_metem_run(_case(tmp_path, monkeypatch))
    assert asked == [("met_em", 10800.0)]
    assert run.toml_text == theirs[-1]


def test_the_root_still_needs_met_em_at_its_own_start(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, d01_files=("15", "18"))
    missing = re.escape(_met_em_name(1, "12"))
    with pytest.raises(ValueError, match=rf"needs .*{missing}, which is not there"):
        metem_door.resolve_metem_run(directory)


def _hours(run, gid=1):
    return [metem_door.parse_met_em_name(path)[1].hour for path in run.paths[gid]]


def test_d01_starts_inside_its_met_em_series_as_real_exe_does(tmp_path, monkeypatch):
    # metgrid wrote from 06Z, namelist.input starts at 12Z.
    directory = _case(tmp_path, monkeypatch, d02_hour=12, d02_files=("12",),
                      d01_files=("06", "09", "12", "15", "18"))
    run = metem_door.resolve_metem_run(directory)
    assert _hours(run) == [12, 15, 18]
    assert run.coverage_seconds == 21600


def test_met_em_files_between_the_forcing_times_stay_unread(tmp_path, monkeypatch):
    # Hourly met_em with interval_seconds = 10800.
    hours = tuple(f"{hour:02d}" for hour in range(12, 19))
    directory = _case(tmp_path, monkeypatch, d02_hour=12, d02_files=hours, d01_files=hours)
    run = metem_door.resolve_metem_run(directory)
    assert _hours(run) == _hours(run, 2) == [12, 15, 18]


@pytest.mark.parametrize("files, missing", [
    (("12", "18"), "15"), (("12", "15"), "18"), (("12",), "15"), (("12", "13", "14"), "15")])
def test_the_met_em_time_a_run_needs_and_lacks_is_named(tmp_path, monkeypatch, files, missing):
    directory = _case(tmp_path, monkeypatch, d02_hour=12, d02_files=("12",), d01_files=files)
    with pytest.raises(ValueError) as refused:
        metem_door.resolve_metem_run(directory)
    message = str(refused.value)
    assert f"{directory / _met_em_name(1, missing)}, which is not there" in message
    assert "interval_seconds = 10800" in message and "Run metgrid.exe for that time" in message


def test_a_missing_met_em_is_spelled_as_the_files_beside_it(tmp_path, monkeypatch):
    # nocolons = .true., the only spelling a Windows folder can hold.
    directory = _case(tmp_path, monkeypatch, d02_hour=15, d02_files=("12", "15"), d01_files=("12",))
    for path in directory.glob("met_em.*"):
        if ":" in path.name:
            path.rename(path.with_name(path.name.replace(":", "_")))
    with pytest.raises(ValueError, match=r"needs .*met_em\.d01\.2026-03-02_15_00_00\.nc, which"):
        metem_door.resolve_metem_run(directory)
    (directory / "met_em.d02.2026-03-02_15_00_00.nc").unlink()
    for hour in ("15", "18"):
        (directory / f"met_em.d01.2026-03-02_{hour}_00_00.nc").write_bytes(b"")
    with pytest.raises(ValueError, match=r"needs .*met_em\.d02\.2026-03-02_15_00_00\.nc, which"):
        metem_door.resolve_metem_run(directory)


def test_a_layout_refusal_names_the_met_em_files_not_a_temporary_file(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, d02_hour=12, d02_files=("12",))
    namelist = directory / "namelist.input"
    namelist.write_text(namelist.read_text(encoding="utf-8").replace("e_we = 121", "e_we = 131"),
                        encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        metem_door.resolve_metem_run(directory)
    message = str(refused.value)
    assert "gpuwm-metgrid-" not in message and "namelist.wps" not in message
    assert f"the met_em files say [121, 151] but {namelist} says [131, 151]" in message
    assert "set in &domains of namelist.input: e_we = 121, 151" in message


def test_analysis_nudging_is_refused_with_the_folder(tmp_path, monkeypatch):
    """The forecast found no analyses only once its state was on the card."""
    directory = _case(tmp_path, monkeypatch, d02_hour=12, d02_files=("12",))
    namelist = directory / "namelist.input"
    plain = namelist.read_text(encoding="utf-8")
    fdda = ("&fdda\n grid_fdda = 1, 0, gfdda_inname = 'wrffdda_d<domain>', gfdda_interval_m = 180, 0,"
            " gfdda_end_h = 6, 0, io_form_gfdda = 2, guv = {0}, 0., gt = {0}, 0., gq = {0}, 0.,\n/\n&dynamics")
    namelist.write_text(plain.replace("&dynamics", fdda.format("0.0003")), encoding="utf-8")
    with pytest.raises(ValueError, match=r"namelist\.input: grid_fdda is on for d01, .*grid_fdda = 0"):
        metem_door.resolve_metem_run(directory)
    # Coefficients of zero nudge nothing, in WRF as here.
    namelist.write_text(plain.replace("&dynamics", fdda.format("0.")), encoding="utf-8")
    metem_door.resolve_metem_run(directory)


def test_the_synthesized_wps_namelist_can_leave_the_start_to_namelist_input():
    from gpuwm.wrfinput_door import synthesize_wps_namelist
    item = SimpleNamespace(path=Path("met_em.d01.2026-03-02_12:00:00.nc"), grid_id=1,
                           start_date="2026-03-02_12:00:00",
                           global_attributes=dict(LAYOUT[1], MAP_PROJ=1.0, CEN_LON=-97.0,
                                                  TRUELAT1=30.0, TRUELAT2=60.0, STAND_LON=-97.0),
                           nx=120, ny=100)
    assert "start_date" in synthesize_wps_namelist({1: item})
    assert "start_date" not in synthesize_wps_namelist({1: item}, start_dates=False)


def _initializer(monkeypatch, **kwargs):
    import gpuwm.case_data as case_data
    from gpuwm.metem_forecast import MetemInitialization
    monkeypatch.setattr(case_data, "trace_gas_overrides_from_config", lambda *a, **k: None)
    inputs = SimpleNamespace(boundaries=None, experiment_config=None,
                             authority_sha256={"experiment_config": None})
    return MetemInitialization(inputs, **kwargs)


def test_only_a_parent_born_nest_is_free_of_the_forcing_seam(monkeypatch):
    from datetime import datetime
    start = datetime(2026, 3, 2, 15)
    nests = (metem_door.DelayedNest(2, 1, start, 2, metem_door.NEST_BIRTH_PARENT, Path("a")),
             metem_door.DelayedNest(3, 1, start, 0, metem_door.NEST_BIRTH_OWN_INPUT, Path("b")))
    assert _initializer(monkeypatch, delayed_nests=nests).live_born_children == (2,)
    assert _initializer(monkeypatch).live_born_children == ()


def test_run_seconds_must_reach_every_nest():
    from datetime import datetime, timedelta
    from gpuwm.metem_forecast import refuse_nest_after_window
    start = datetime(2026, 3, 2, 12)
    nest = metem_door.DelayedNest(2, 1, start + timedelta(hours=3), 2, "parent", Path("m"))
    run = SimpleNamespace(experiment=SimpleNamespace(start_time=start), delayed_nests=(nest,))
    refuse_nest_after_window(run, 3 * 3600 + 45)
    with pytest.raises(ValueError, match="at or before d02 starts"):
        refuse_nest_after_window(run, 3 * 3600)


# ---- GAP 2: --tiles ------------------------------------------------------------

@pytest.mark.parametrize("mode", ["on", "auto"])
def test_tiles_writes_the_table_the_toml_door_reads(tmp_path, monkeypatch, mode):
    directory = _case(tmp_path, monkeypatch, max_dom=1)
    run = metem_door.resolve_metem_run(directory, tiles=mode)
    assert f'[tiles]\nmode = "{mode}"' in run.toml_text
    assert run.experiment.tiles.mode == mode and run.experiment.tiles.enabled
    assert run.tiles == mode


def test_no_tiles_flag_leaves_the_run_unchanged(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, max_dom=1)
    plain = metem_door.resolve_metem_run(directory)
    assert "[tiles]" not in plain.toml_text
    assert plain.tiles is None
    assert not (getattr(plain.experiment, "tiles", None) and plain.experiment.tiles.enabled)
    assert metem_door.with_tiles_table(plain.toml_text, None) == plain.toml_text


def test_with_tiles_table_refuses_a_bad_mode_and_a_second_table():
    with pytest.raises(ValueError, match="--tiles must be one of"):
        metem_door.with_tiles_table("x = 1\n", "sometimes")
    assert metem_door.with_tiles_table("x = 1\n", "off").endswith('[tiles]\nmode = "off"\n')
    with pytest.raises(ValueError, match="already carries a \\[tiles\\] table"):
        metem_door.with_tiles_table('[tiles]\nmode = "on"\n', "auto")


def _run_args(*tokens):
    from gpuwm import cli
    return cli.build_parser().parse_args(["run", *tokens])


def test_run_takes_tiles_on_met_em_only():
    args = _run_args("--met-em", "m", "--tiles", "auto")
    assert args.tiles == "auto"
    assert _run_args("--met-em", "m").tiles is None


def test_the_met_em_worker_parser_forwards_tiles(monkeypatch):
    from gpuwm import metem_forecast, provenance_gate
    forwarded = []
    monkeypatch.setattr(provenance_gate, "announce", lambda *a: None)
    monkeypatch.setattr(metem_forecast, "run_metem_forecast",
                        lambda *a, **kw: forwarded.append(kw) or 0)
    assert metem_forecast.main(["--met-em", "m", "--outdir", "o", "--tiles", "on"]) == 0
    assert forwarded[-1]["tiles"] == "on"
    assert metem_forecast.main(["--met-em", "m", "--outdir", "o"]) == 0
    assert "tiles" not in forwarded[-1]


def test_import_namelist_tiles_writes_the_table(tmp_path, monkeypatch):
    from gpuwm import cli
    import gpuwm.namelist_import as importer
    monkeypatch.setattr(importer, "import_namelists",
                        lambda *a, **k: ('[experiment]\nname = "x"\n',
                                         SimpleNamespace(format=lambda: "report")))
    wps = tmp_path / "namelist.wps"
    nml = tmp_path / "namelist.input"
    wps.write_text("&share\n/\n")
    nml.write_text("&time_control\n/\n")
    out = tmp_path / "big.toml"
    assert cli.main(["import-namelist", str(wps), str(nml), "--output", str(out),
                     "--tiles", "auto"]) == 0
    assert '[tiles]\nmode = "auto"' in out.read_text(encoding="utf-8")
    plain = tmp_path / "plain.toml"
    assert cli.main(["import-namelist", str(wps), str(nml), "--output", str(plain)]) == 0
    assert "[tiles]" not in plain.read_text(encoding="utf-8")


def test_the_met_em_initializer_offers_the_store_direct_restore(monkeypatch):
    # What lets the prepared tree restore a streamed met_em domain straight
    # into the host store (as the TOML [tiles] route does) instead of
    # holding its whole state on the card beside the tile buffers.
    door = _initializer(monkeypatch)
    bundle = SimpleNamespace(fractional_seaice=True, isoilwater=14,
                             geog_selection=SimpleNamespace(
                                 landuse_global_attrs=lambda: {"MMINLU": "MODIFIED_IGBP_MODIS_NOAH"}))
    domain = SimpleNamespace(grid_id=1)
    assert door.store_physics(SimpleNamespace(sst_update=0), domain, bundle) == {
        "fractional_seaice": True, "isoilwater": 14}
    assert door.store_landuse_attrs(bundle) == {"MMINLU": "MODIFIED_IGBP_MODIS_NOAH"}


def _fallback_tree(**run):
    from gpuwm.core import streaming
    fields = dict(dfi_opt=0, sst_update=0)
    fields.update(run)
    domain = SimpleNamespace(run=SimpleNamespace(**fields), tiles=None)
    from dataclasses import make_dataclass
    tree = make_dataclass("Tree", ["root", "domains", "tiles"])
    return tree(domain, (domain,), streaming.OFF)


def test_a_tree_that_does_not_fit_streams_store_direct_when_a_nest_starts_late(capsys):
    from gpuwm import prepared_domain_tree_forecast as tree
    gib = 2**30
    refusal = SimpleNamespace(free_bytes=10 * gib, need_bytes=20 * gib, terms={"model state": 6 * gib})
    plain = tree._external_door_streams(_fallback_tree(), object(), refusal)
    # Whole for the start, then in host memory: the steps have the whole card.
    assert plain.tiles.mode == "auto" and plain.tiles.vram_budget_bytes is None
    no_start = SimpleNamespace(free_bytes=5 * gib, need_bytes=20 * gib, terms={"model state": 6 * gib})
    assert tree._external_door_streams(_fallback_tree(), object(), no_start) is None
    late = tree._external_door_streams(_fallback_tree(), object(), refusal, store_direct=True)
    assert late.tiles.mode == "auto" and late.tiles.vram_budget_bytes is None
    # Windows load their own cut of the sea temperature records, so an update asks for no whole domain.
    assert tree._external_door_streams(_fallback_tree(sst_update=1), object(), refusal).tiles.mode == "auto"


def _check_args(*tokens):
    import argparse
    from gpuwm.core import preflight as pf
    from gpuwm.ingest.preflight import register_cli as ingest_register
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    pf.register_cli(sub)
    ingest_register(sub)
    return parser.parse_args(["check", *tokens])


def test_check_met_em_prices_the_tiles_the_run_would_write(monkeypatch, tmp_path, capsys):
    from gpuwm import cli
    seen = []

    def resolve(path, **kw):
        seen.append(kw)
        raise ValueError("resolved")

    monkeypatch.setattr("gpuwm.metem_door.resolve_metem_run", resolve)
    assert cli.combined_check_main(_check_args("--met-em", str(tmp_path), "--tiles", "on")) == 2
    assert seen[-1] == {"tiles": "on", "tiles_vram_gib": None}
    assert cli.combined_check_main(_check_args("--met-em", str(tmp_path), "--tiles", "auto",
                                               "--tiles-vram-gib", "12")) == 2
    assert seen[-1] == {"tiles": "auto", "tiles_vram_gib": 12.0}
    assert cli.combined_check_main(_check_args("--met-em", str(tmp_path))) == 2
    assert seen[-1] == {}
    assert cli.combined_check_main(_check_args("--met-em", str(tmp_path), "--tiles-vram-gib", "12")) == 2
    assert seen[-1]["tiles_vram_gib"] == 12.0


def test_tiles_vram_gib_bounds_the_planner_in_the_same_table(tmp_path, monkeypatch):
    directory = _case(tmp_path, monkeypatch, max_dom=1)
    run = metem_door.resolve_metem_run(directory, tiles="auto", tiles_vram_gib=12.5)
    assert f'[tiles]\nmode = "auto"\nvram_budget_bytes = {int(12.5 * 2**30)}' in run.toml_text
    assert run.experiment.tiles.vram_budget_bytes == int(12.5 * 2**30)
    alone = metem_door.resolve_metem_run(directory, tiles_vram_gib=12.5).experiment.tiles
    assert (alone.mode, alone.vram_budget_bytes) == ("on", int(12.5 * 2**30))
    with pytest.raises(ValueError, match="positive number of GiB"):
        metem_door.with_tiles_table("x = 1\n", "on", vram_gib=0.0)


def test_the_worker_and_the_run_door_carry_tiles_vram_gib(monkeypatch):
    from gpuwm import metem_forecast, provenance_gate
    forwarded = []
    monkeypatch.setattr(provenance_gate, "announce", lambda *a: None)
    monkeypatch.setattr(metem_forecast, "run_metem_forecast",
                        lambda *a, **kw: forwarded.append(kw) or 0)
    assert metem_forecast.main(["--met-em", "m", "--outdir", "o", "--tiles", "auto",
                                "--tiles-vram-gib", "12"]) == 0
    assert forwarded[-1]["tiles"] == "auto" and forwarded[-1]["tiles_vram_gib"] == 12.0
    args = _run_args("--met-em", "m", "--tiles", "on", "--tiles-vram-gib", "9.5")
    assert args.tiles_vram_gib == 9.5


def test_the_door_reserves_the_streamed_peak_for_a_tiled_run(monkeypatch):
    # `gpuwm run --met-em DIR --tiles auto` on 3 km 1000x800x45 was refused at
    # the door against its 28.5 GiB resident envelope on a 24 GiB card whose
    # streamed plan needs about 11 GiB.
    import gpuwm.core.preflight as preflight
    import gpuwm.core.streaming as streaming
    import gpuwm.core.mynn_pbl_scratch as mynn
    from gpuwm import supervisor
    from gpuwm.core.streaming import StreamingOptions
    gib = 2**30
    monkeypatch.setattr(preflight, "device_memory_probe_subprocess", lambda: {"total_bytes": 24 * gib})
    monkeypatch.setattr(preflight, "profile_from_device_probe", lambda probe: SimpleNamespace(name="card"))
    monkeypatch.setattr(streaming, "planner_machine", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(mynn, "card_from_device_probe", lambda probe: None)
    monkeypatch.setattr(preflight, "admission_estimate",
                        lambda exp, **kw: SimpleNamespace(peak_envelope_bytes=28 * gib))
    monkeypatch.setattr(preflight, "streamed_forecast_envelope",
                        lambda exp, **kw: SimpleNamespace(peak_vram_bytes=11 * gib))
    tiled = SimpleNamespace(tiles=StreamingOptions(mode="auto"))
    plain = SimpleNamespace(tiles=None)
    assert supervisor.priced_reservation_bytes(tiled) == 11 * gib
    assert supervisor.priced_reservation_bytes(plain) == 28 * gib


def test_terrain_drag_without_its_statistics_is_refused_at_plan_review(tmp_path, monkeypatch):
    """The run stopped for them at its physics start, after the whole preparation."""
    from gpuwm.static.orographic import drag_static_fields
    directory = _case(tmp_path, monkeypatch)
    namelist = directory / "namelist.input"
    namelist.write_text(namelist.read_text().replace("gwd_opt = 0,", "gwd_opt = 3, 3,"))
    with pytest.raises(ValueError, match=r"gwd_opt = 3, .* needs \['VARLS'"):
        metem_door.resolve_metem_run(directory)
    held = metem_door._metadata

    def with_statistics(path):
        item = held(path)
        item.variables.update({name: (1, item.ny, item.nx) for name in drag_static_fields(0, 3)})
        return item

    monkeypatch.setattr(metem_door, "_metadata", with_statistics)
    run = metem_door.resolve_metem_run(directory)
    assert [domain.run.gwd_opt for domain in run.experiment.domains] == [3, 3]


def test_sst_update_needs_every_domains_files_to_the_end():
    """A nest with met_em at its start alone ran one interval and stopped there."""
    from datetime import datetime
    from gpuwm.metem_forecast import refuse_short_nest_surface_series
    def run(sst_update, *hours):
        domains = [SimpleNamespace(grid_id=gid, parent_id=gid - 1, run=SimpleNamespace(sst_update=sst_update))
                   for gid in (1, 2)]
        names = lambda gid, times: tuple(Path(f"met_em.d0{gid}.2026-03-02_{hour}:00:00.nc") for hour in times)
        return SimpleNamespace(
            experiment=SimpleNamespace(start_time=datetime(2026, 3, 2, 12), run_seconds=6 * 3600., domains=domains),
            interval_seconds=10800, paths={1: names(1, (12, 15, 18)), 2: names(2, hours)})
    with pytest.raises(ValueError, match="d02's own met_em files .* end at 2026-03-02_12"):
        refuse_short_nest_surface_series(run(1, 12))
    refuse_short_nest_surface_series(run(1, 12), 3 * 3600)
    # One that moves, or is born from its parent, follows d01's files: its own are read at its start alone.
    for word in ("follow", "spawn"):
        followed = run(1, 12)
        setattr(followed.experiment.domains[1], word, object())
        refuse_short_nest_surface_series(followed)
    refuse_short_nest_surface_series(run(1, 12, 15, 18))
    refuse_short_nest_surface_series(run(0, 12))


def test_the_check_refuses_a_nests_short_surface_series_and_qnbca_as_the_run_does(
        tmp_path, monkeypatch, capsys):
    """`gpuwm check --met-em` priced such a directory with exit 0; the run
    then refused it (and, before that, stopped in mid run)."""
    from gpuwm import cli
    directory = _case(tmp_path, monkeypatch, d02_hour=12, stream=0, d02_files=("12",))
    namelist = directory / "namelist.input"
    plain = namelist.read_text()
    namelist.write_text(plain.replace("run_hours = 4", "run_hours = 6").replace("end_hour = 16, 16", "end_hour = 18, 18")
                        .replace("&physics\n", "&physics\n sst_update = 1,\n")
                        .replace("&time_control\n", "&time_control\n io_form_auxinput4 = 2, auxinput4_inname = 'wrflowinp_d<domain>',"
                                 " auxinput4_interval = 180, 180,\n"))
    assert cli.combined_check_main(_check_args("--met-em", str(directory))) == 2
    assert "d02's own met_em files through the whole run" in capsys.readouterr().err
    namelist.write_text(plain.replace("mp_physics = 8, 8", "mp_physics = 28, 28"))
    held = metem_door._metadata

    def with_black_carbon(path):
        item = held(path)
        item.global_attributes["FLAG_QNBCA"] = 1
        return item

    monkeypatch.setattr(metem_door, "_metadata", with_black_carbon)
    assert cli.combined_check_main(_check_args("--met-em", str(directory))) == 2
    assert "FLAG_QNBCA=1" in capsys.readouterr().err


def test_the_check_says_that_noahmp_irrigation_and_tile_drainage_do_nothing_from_met_em(
        tmp_path, monkeypatch, capsys):
    """opt_irr and opt_tdrn ran on maps of zeros, so on no cell, without a word."""
    from gpuwm import cli
    directory = _case(tmp_path, monkeypatch, max_dom=1)
    namelist = directory / "namelist.input"
    text = namelist.read_text().replace("sf_surface_physics = 2", "sf_surface_physics = 4")
    namelist.write_text(text + " &noah_mp\n opt_irr = 1,\n opt_tdrn = 1,\n /\n")
    monkeypatch.setattr(cli, "check_main", lambda args: 0, raising=False)
    cli.combined_check_main(_check_args("--met-em", str(directory)))
    said = capsys.readouterr().err
    assert "d01: opt_irr = 1 does nothing" in said and "IRFRACT" in said, said
    assert "d01: opt_tdrn = 1 does nothing" in said and "TD_FRACTION" in said
