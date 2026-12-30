"""The sea temperature and ice series a GFS or ERA5 preparation writes (item 257), on the host."""
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import surface_series as ss
from gpuwm.surface_analysis import _series_identity, selected_records

START = datetime(2024, 11, 25, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Run:
    nx: int = 6
    ny: int = 5
    dx: float = 12000.0
    sst_update: int = 1
    surface_analysis: str = ""
    fractional_seaice: int = 0
    seaice_threshold: float = 100.0


def domain(grid_id=1, parent_id=0, nx=6, ny=5, **run):
    cfg = Run(nx=nx, ny=ny, **run)
    return SimpleNamespace(grid_id=grid_id, parent_id=parent_id, run=cfg, start_time=None,
                           i_parent_start=2, j_parent_start=2, parent_grid_ratio=3)


def experiment(*domains, hours=72):
    return SimpleNamespace(root=domains[0], domains=domains, run_seconds=hours * 3600.0,
                           start_time=START.replace(tzinfo=None), relocation=None)


def statics(ny=5, nx=6):
    land = np.zeros((ny, nx))
    land[:, 0] = 1.0
    lu = np.where(land > 0, 10, 17).astype(np.float64)
    lu[0, 5] = 21
    return dict(LANDMASK=land, LU_INDEX=lu)


def grid(ny=5, nx=6):
    lat, lon = np.meshgrid(np.linspace(55, 56, ny), np.linspace(-90, -88, nx), indexing="ij")
    return SimpleNamespace(latlon_mass=lambda: (lat, lon))


ATTRS = dict(ISWATER=17, ISICE=15, ISLAKE=21)


def writer(tmp_path, exp=None, times=None):
    exp = exp or experiment(domain())
    times = times or [START + timedelta(hours=3 * k) for k in range(25)]
    return ss.series_writer(tmp_path / "prepared", exp, times, static=statics(), landuse_attrs=ATTRS,
                            grid=grid(), route="GFS")


def fields(skin, ice=None):
    out = dict(SKINTEMP=np.full((5, 6), skin))
    if ice is not None:
        out["XICE"] = np.asarray(ice, dtype=np.float64)
    return out


def test_no_writer_unless_asked(tmp_path):
    exp = experiment(domain(sst_update=0))
    assert ss.series_writer(tmp_path / "p", exp, [START], static=statics(), landuse_attrs=ATTRS,
                            grid=grid(), route="GFS") is None
    own = experiment(domain(surface_analysis="/elsewhere/manifest.json"))
    assert ss.series_writer(tmp_path / "p", own, [START], static=statics(), landuse_attrs=ATTRS,
                            grid=grid(), route="GFS") is None


def test_each_time_is_a_record_held_until_the_next(tmp_path):
    w = writer(tmp_path)
    w.write(0, fields(275.0), xice=np.zeros((5, 6)))
    w.write(1, fields(276.0, ice=np.zeros((5, 6))))
    manifest = json.loads((tmp_path / "prepared-surface" / "d01" / "manifest.json").read_text())
    assert manifest["schema"] == ss.SCHEMA and manifest["time_policy"] == ss.TIME_POLICY
    assert [(r["target"], r["mask"]) for r in manifest["records"]] == [("SST", "ocean"), ("SEAICE", "ocean")] * 2
    assert manifest["records"][0]["interval_seconds"] == 3 * 3600
    # The last forcing time holds past the run's end.
    assert manifest["schedule"][-1]["interval_seconds"] == 3 * 3600
    sst1 = np.frombuffer((w.dir / "sst-00001.f32").read_bytes(), "<f4").reshape(5, 6)
    assert np.isnan(sst1[:, 0]).all() and (sst1[:, 1:] == 276.0).all()
    lake = np.frombuffer((w.dir / "lake.f32").read_bytes(), "<f4").reshape(5, 6)
    assert lake[0, 5] == 1 and lake.sum() == 1
    instant = (START + timedelta(hours=4)).timestamp()
    chosen = selected_records(manifest["records"], instant)
    assert {r["filename"] for r in chosen} == {"sst-00001.f32", "ice-00001.f32"}


def test_a_growing_manifest_keeps_one_identity(tmp_path):
    w = writer(tmp_path)
    w.write(0, fields(275.0), xice=np.zeros((5, 6)))
    path = w.dir / "manifest.json"
    first = json.loads(path.read_text())
    w.write(2, fields(277.0, ice=np.zeros((5, 6))))
    w.write(1, fields(276.0, ice=np.zeros((5, 6))))
    later = json.loads(path.read_text())
    assert _series_identity(first) == _series_identity(later)
    assert later["records"][:2] == first["records"]
    assert [r["filename"] for r in later["records"]][::2] == ["sst-00000.f32", "sst-00001.f32", "sst-00002.f32"]


def test_ice_snaps_as_the_start(tmp_path):
    land = np.zeros((1, 4), bool)
    land[0, 0] = True
    binary = ss.snapped_ice([[0.9, 0.4, 0.6, 255.0]], land, fractional=False)
    assert np.isnan(binary[0, 0]) and binary[0, 1:].tolist() == [0.0, 1.0, 0.0]
    fractional = ss.snapped_ice([[0.9, 0.01, 0.6, 0.3]], land, fractional=True)
    assert fractional[0, 1:].tolist() == [0.0, pytest.approx(0.6), pytest.approx(0.3)]
    cold = ss.snapped_ice([[0.0, 0.0, 0.0, 0.0]], land, fractional=False,
                          skin=np.asarray([[250.0, 268.0, 275.0, 268.0]]), seaice_threshold=271.0)
    assert cold[0, 1:].tolist() == [1.0, 0.0, 1.0]


def test_ice_at_some_times_only_is_refused(tmp_path):
    w = writer(tmp_path)
    w.write(0, fields(275.0), xice=np.zeros((5, 6)))
    with pytest.raises(ValueError, match="sea ice at some times and not at others"):
        w.write(1, fields(276.0))


def test_forcing_without_ice_holds_the_starts(tmp_path):
    """The roads write the start last: its own ice is not a record the other times lack."""
    w = writer(tmp_path)
    w.write(1, fields(276.0))
    w.write(2, fields(277.0))
    w.write(0, fields(275.0), xice=np.zeros((5, 6)))
    manifest = json.loads((w.dir / "manifest.json").read_text())
    assert [r["target"] for r in manifest["records"]] == ["SST"] * 3
    with pytest.raises(ValueError, match="sea ice at some times and not at others"):
        w.write(0, fields(275.0, ice=np.zeros((5, 6))), xice=np.zeros((5, 6)))


def test_overlay_refused_by_name(tmp_path):
    with pytest.raises(ValueError, match="water-temperature overlay"):
        ss.series_writer(tmp_path / "p", experiment(domain()), [START], static=statics(), landuse_attrs=ATTRS,
                         grid=grid(), route="GFS", water_overlay=object())


def test_a_nest_born_during_the_run_follows_the_forcings_sea(tmp_path):
    """``gpuwm domain`` writes sst_update = 1 for a run over 24 h; a spawned nest then kept the sea of its birth."""
    from gpuwm.experiment import load_experiment
    from test_nest_spawn import BASE, TIME_SPAWN

    path = tmp_path / "exp.toml"
    path.write_text(BASE.replace("{d02}", TIME_SPAWN).replace("ztop = 12000.0\n", "ztop = 12000.0\nsst_update = 1\n"),
                    encoding="utf-8")
    exp = load_experiment(path)
    assert [dc.run.sst_update for dc in exp.domains] == [1, 1]
    assert [ss.goes_on_from_its_state(exp, dc) for dc in exp.domains] == [False, True]


def test_which_nests_go_on_from_the_sea_they_hold():
    """A mover, a newborn and all below them; with a sliding tree every nest; a late one has a start of its own."""
    def tree(**given):
        nests = [domain(), domain(grid_id=2, parent_id=1), domain(grid_id=3, parent_id=2), domain(grid_id=4, parent_id=1)]
        for name, value in given.items():
            setattr(nests[1], name, value)
        return experiment(*nests)

    def who(exp):
        return [int(d.grid_id) for d in exp.domains if ss.goes_on_from_its_state(exp, d)]

    assert who(tree()) == who(tree(start_time=START.replace(tzinfo=None) + timedelta(hours=6))) == []
    assert who(tree(follow=object())) == who(tree(spawn=object())) == [2, 3]
    exp = tree()
    exp.relocation = SimpleNamespace(enabled=True, grid_id=3, follow=object(), moves=(), containment=None)
    assert who(exp) == [3]
    exp.relocation = SimpleNamespace(enabled=True, grid_id=3, follow=object(), moves=(), containment=object())
    assert who(exp) == [2, 3, 4]
    exp.relocation = SimpleNamespace(enabled=True, grid_id=3, follow=None, moves=(), containment=None)
    assert who(exp) == []


def _outer_series(tmp_path, exp):
    """Three times of a sea that warms by 1 K and then by 2 K, and ice that comes into the last column."""
    w = writer(tmp_path, exp, [START + timedelta(hours=3 * k) for k in range(3)])
    for index, (kelvin, ice) in enumerate(((275.0, 0.0), (276.0, 0.0), (278.0, 0.9))):
        frozen = np.zeros((5, 6))
        frozen[:, 5] = ice
        w.write(index, fields(kelvin, ice=frozen), **({"xice": frozen} if index == 0 else {}))
    return w


def _followed(exp, nest, w, **given):
    """The records of a nest that is rebuilt where it stands, as a move, a birth and a resumed run bind them."""
    series = SimpleNamespace(path=w.dir / "manifest.json", member_offset=None)
    root = SimpleNamespace(parent=None, cfg=exp.root, state=SimpleNamespace(physics=SimpleNamespace(
        surface_analysis=series)))
    exp.start_time = START.replace(tzinfo=None)
    static = dict(LANDMASK=np.zeros((nest.run.ny, nest.run.nx)), LU_INDEX=np.full((nest.run.ny, nest.run.nx), 17.0))
    return ss.followed_series(exp, None, nest, root, static=static, landuse_attrs=ATTRS, whole=False, **given)


def test_a_moving_nest_loads_a_record_once_wherever_the_run_goes_on(tmp_path):
    """Its fields hold the record of its last step: a move or a resumed run at a record's time loads that record, one
    between two records loads nothing."""
    nest = domain(grid_id=2, parent_id=1)
    nest.follow = object()
    exp = experiment(domain(), nest, hours=6)
    w = _outer_series(tmp_path, exp)
    hour = 3600.0
    ran = _followed(exp, nest, w)
    assert ran.due(0.0) == [] and ran.due(hour) == []
    first = ran.due(3 * hour)
    assert [row["target"] for row in first] == ["SST", "SEAICE"]
    change, there = ran.host_planes(first[0])
    np.testing.assert_allclose(change, 1.0)
    np.testing.assert_allclose(there, 276.0)
    assert ran.due(3 * hour + 60.0) == [] and ran.due(5 * hour) == []
    second = ran.due(6 * hour)
    np.testing.assert_allclose(ran.host_planes(second[0])[0], 2.0)
    for elapsed, loads in ((0.0, []), (3 * hour, first), (4 * hour, []), (6 * hour, second)):
        again = _followed(exp, nest, w)
        assert again.sha256 == ran.sha256 and again.due(elapsed) == loads, elapsed
        assert again.due(elapsed + 60.0) == []
    # Two records after its last step, as nothing in between was asked: the change from the one it holds.
    late = _followed(exp, nest, w)
    assert late.due(hour) == []
    np.testing.assert_allclose(late.host_planes(late.due(6 * hour)[0])[0], 3.0)


def test_a_nest_at_its_first_place_has_the_identity_of_one_that_was_rebuilt_there(tmp_path):
    """A resumed run compares it with the checkpoint's: it may have moved away and come back."""
    from gpuwm.surface_analysis import open_series
    nest = domain(grid_id=2, parent_id=1)
    nest.follow = object()
    exp = experiment(domain(), nest, hours=6)
    w = _outer_series(tmp_path, exp)
    rebuilt = _followed(exp, nest, w)
    static = dict(LANDMASK=np.zeros((5, 6)), LU_INDEX=np.full((5, 6), 17.0))
    link = ss.write_nest_link(tmp_path / "prepared", exp, nest, grid=grid(), static=static, landuse_attrs=ATTRS)
    lat, lon = grid().latlon_mass()
    started = open_series(link, shape=(5, 6), start_time=START, cfg=nest.run, latitude=lat, longitude=lon,
                          start_sst=np.full((5, 6), 280.0), start_xice=np.zeros((5, 6)), whole=False)
    assert type(started) is type(rebuilt) and started.sha256 == rebuilt.sha256
    nest.i_parent_start = 3
    assert _followed(exp, nest, w).sha256 != rebuilt.sha256


def test_a_moving_nest_from_wrfs_own_files_follows_the_outer_files(tmp_path):
    """Its wrflowinp holds the sea where it starts; after the first move the run stopped on its coordinates."""
    from gpuwm.static.wrf_ground import sea_to_follow
    from gpuwm.surface_analysis import open_series
    nest = domain(grid_id=2, parent_id=1)
    nest.follow = object()
    exp = experiment(domain(), nest, hours=6)
    made = json.loads((_outer_series(tmp_path, exp).dir / "manifest.json").read_text())
    # As the reader of wrflowinp writes it: no times declared, plants among the records.
    del made["schedule"]
    made["records"].append({**made["records"][0], "target": "VEGFRA", "mask": "all"})
    folder = tmp_path / "input" / "surface-d01"
    (tmp_path / "input").mkdir()
    ss.series_path(tmp_path / "prepared").rename(folder)
    (folder / "manifest.json").write_text(json.dumps(made))
    lat, lon = (np.float32(value) for value in grid().latlon_mass())
    static = dict(LANDMASK=np.zeros((5, 6)), LU_INDEX=np.full((5, 6), 17.0))
    place = {gid: (grid(), static, ATTRS, (lat, lon)) for gid in (1, 2)}
    given = dict(directory=tmp_path / "input", domains=place, fractional=True)
    links, lines = sea_to_follow(exp, {1: folder / "manifest.json"}, **given)
    assert list(links) == [2] and lines == [
        "d02 moves: its sea temperature and ice follow d01's files; its own hold them only where it starts"]
    outer = json.loads((folder / "manifest.json").read_text())
    assert [row["interval_seconds"] for row in outer["schedule"]] == [10800] * 3
    series = open_series(links[2], shape=(5, 6), start_time=START, cfg=nest.run, latitude=lat, longitude=lon,
                         start_sst=np.full((5, 6), 280.0), start_xice=np.zeros((5, 6)), whole=False)
    assert series.fractional and {row["target"] for row in series.records} == {"SST", "SEAICE"}
    assert series.due(0.0) == []
    np.testing.assert_allclose(series.host_planes(series.due(3 * 3600.0)[0])[0], 1.0)
    # Asked again for a run carried on in the same folder, nothing changes; a nest that stands keeps its own files.
    before = (folder / "manifest.json").read_bytes()
    assert sea_to_follow(exp, {1: folder / "manifest.json"}, **given)[0] == links
    assert (folder / "manifest.json").read_bytes() == before
    nest.follow = None
    assert sea_to_follow(exp, {1: folder / "manifest.json"}, **given) == ({}, [])


def test_the_land_of_the_outer_files_stays_out_of_a_nests_sea(tmp_path):
    """WRF's own files hold a value over land too; a coast cell of a moving nest took its change in with the sea's."""
    import hashlib
    nest = domain(grid_id=2, parent_id=1)
    exp = experiment(domain(), nest, hours=6)
    w = _outer_series(tmp_path, exp)
    manifest = w.dir / "manifest.json"
    made = json.loads(manifest.read_text())

    def put(row, value):
        plane = np.frombuffer((w.dir / row["filename"]).read_bytes(), "<f4").reshape(5, 6).copy()
        plane[2, 2] = value
        (w.dir / row["filename"]).write_bytes(plane.tobytes())
        row["sha256"] = hashlib.sha256(plane.tobytes()).hexdigest()

    put(made["water"], 0.0)
    for row, kelvin in zip([row for row in made["records"] if row["target"] == "SST"], (300.0, 340.0, 300.0)):
        put(row, kelvin)
    manifest.write_text(json.dumps(made))
    series = _followed(exp, nest, w)
    assert series.due(0.0) == []
    np.testing.assert_allclose(series.host_planes(series.due(3 * 3600.0)[0])[0], 1.0)


def test_a_nest_that_starts_later_takes_the_change_since_its_own_start(tmp_path):
    """Its start values are the forcing's at its own start; they took the change since the run's start on top."""
    from gpuwm.surface_analysis import open_series
    nest = domain(grid_id=2, parent_id=1)
    nest.start_time = (START + timedelta(hours=3)).replace(tzinfo=None)
    exp = experiment(domain(), nest, hours=6)
    _outer_series(tmp_path, exp)
    static = dict(LANDMASK=np.zeros((5, 6)), LU_INDEX=np.full((5, 6), 17.0))
    link = ss.write_nest_link(tmp_path / "prepared", exp, nest, grid=grid(), static=static, landuse_attrs=ATTRS)
    lat, lon = grid().latlon_mass()
    own = 276.0 + np.arange(30, dtype=np.float64).reshape(5, 6) / 100.0
    series = open_series(link, shape=(5, 6), start_time=START, cfg=nest.run, latitude=lat, longitude=lon,
                         start_sst=own, start_xice=np.zeros((5, 6)), whole=False)
    sst, _ = series.due(3 * 3600.0)
    np.testing.assert_allclose(series.plane(sst), own, atol=1e-4)            # its first step changes nothing
    sst, _ = series.due(6 * 3600.0)
    np.testing.assert_allclose(series.plane(sst), own + 2.0, atol=1e-4)


def test_forecast_binds_the_series_or_refuses_by_name(tmp_path):
    exp = experiment(domain())
    cfg = exp.root.run
    with pytest.raises(ValueError, match="there is none"):
        ss.bind_prepared_series(cfg, tmp_path / "prepared", 1, exp=exp)
    w = writer(tmp_path, exp)
    w.write(0, fields(275.0), xice=np.zeros((5, 6)))
    bound = ss.bind_prepared_series(cfg, tmp_path / "prepared", 1, exp=exp)
    assert bound.surface_analysis == str((w.dir / "manifest.json").resolve())
    off = SimpleNamespace(sst_update=0, surface_analysis="")
    assert ss.bind_prepared_series(off, tmp_path / "nowhere", 1, exp=exp) is off


def _numbers(rows, columns):
    return np.arange(rows * columns, dtype=np.float32).reshape(rows, columns)


def test_the_parts_of_a_domain_ask_for_a_step_in_any_order():
    """Two cards' windows ask for the same step at different times, and a window asks twice when it is stepped twice."""
    from gpuwm.core import sea_windows
    from gpuwm.core.wind_windows import Place

    planes = {"a": _numbers(6, 8), "b": 100 + _numbers(6, 8)}
    asked = []

    class Source:
        shape = (6, 8)

        def due(self, elapsed):
            asked.append(elapsed)
            return {0.0: ["a"], 30.0: ["b"]}.get(elapsed, [])

        def host_planes(self, row):
            return (planes[row],)

    sea = sea_windows.DomainSea(Source())
    for elapsed, row in ((0.0, "a"), (0.0, "a"), (15.0, None), (30.0, "b"), (15.0, None), (30.0, "b"), (0.0, "a")):
        got = sea.due(elapsed)
        assert [name for name, _ in got] == ([] if row is None else [row])
    assert asked == [0.0, 15.0, 30.0]                       # the records themselves are asked once for each step
    # A run that takes a step again after going back asks the records again: nothing later may stand in for it.
    sea.due(0.0)
    assert 30.0 in sea.steps
    window = Place(6, 4, 4, 4, 0, 0, 0, 0)
    np.testing.assert_array_equal(sea.cut(planes["a"], window), planes["a"][np.ix_([4, 5, 0, 1], [6, 7, 0, 1])])
    np.testing.assert_array_equal(sea.cut(planes["a"], Place.rows(2, 3, 8)), planes["a"][2:5])


def test_the_copy_lists_of_a_domain_in_tiles_move_all_that_the_update_touches():
    """What it writes in every step may not be left out as an input nobody writes or an output nobody reads."""
    from gpuwm.config import RunConfig
    from gpuwm.core import sea_windows

    still = RunConfig(nx=64, ny=64, nz=40, dx=3000.0, dy=3000.0, dt=15.0, ztop=20000.0,
                      run_seconds=3600.0)
    moving = replace(still, sst_update=1, surface_analysis="/sea/manifest.json")
    assert sea_windows.moved_by(still) == frozenset() and sea_windows.without_updates(still) is still
    assert sea_windows.without_updates(moving) == still
    package = Path(__file__).resolve().parents[1] / "gpuwm"
    source = (package / "surface_analysis.py").read_text(encoding="utf-8")
    body = source[source.index("def follow_records"):source.index("def open_series")]
    named = set(re.findall(r'"([a-z_0-9]+)"', body)) - {"surface_analysis", "surface_update_column", "water", "ice",
                                                        "seaice_albedo_opt"}
    # The sea-ice model's fields, where a record gives the ice another fraction.
    source = (package / "ocean" / "seaice" / "__init__.py").read_text(encoding="utf-8")
    body = source[source.index("def follow_analysis"):source.index("def capture_precipitation")]
    named |= set(re.findall(r'\["(ice_[a-z_]+)"\]', body)) - {"ice_ocean_mask"}
    assert named == set(sea_windows.FIELDS)
    assert sea_windows.moved_by(moving) == {"fields/" + name for name in named}


def test_a_run_that_held_the_start_resumes_whole(tmp_path, monkeypatch):
    """An earlier version held the start's sea in tiles and over cards; its checkpoint goes on as it began."""
    from gpuwm.core.model import restart_identity_payload
    from gpuwm.core.tempo import adopt_checkpoint_generation
    from gpuwm.experiment import load_experiment
    from gpuwm.io import restart

    exp = load_experiment(Path(__file__).resolve().parents[1] / "configs" / "gfs_12km_quickstart.toml")
    exp = replace(exp, domains=tuple(replace(d, run=replace(d.run, sst_update=1)) for d in exp.domains))
    split = replace(exp, domains=tuple(replace(d, run=replace(d.run, sst_update=0)) for d in exp.domains))
    for ran in (split, exp):
        stored = json.loads(json.dumps(restart.configuration_echo(ran.root.run), default=str))
        monkeypatch.setattr(restart, "read_restart_header", lambda path: {"config": stored})
        resumed = adopt_checkpoint_generation(exp, tmp_path / "c.npz")
        restart._require_config_match(stored, resumed.root.run, tmp_path / "c.npz")
        assert restart_identity_payload(resumed) == restart_identity_payload(ran)
        assert resumed.root.run.sst_update == ran.root.run.sst_update
    assert adopt_checkpoint_generation(exp, None) is exp
    # Up to 3.1.3 a nest born during the run held its sea while the outer domain followed.
    identity = restart_identity_payload(split)
    stored = json.loads(json.dumps(restart.configuration_echo(exp.root.run), default=str))
    monkeypatch.setattr(restart, "read_restart_header", lambda path: {
        "config": stored, "experiment_fingerprint_components": {"experiment_identity": identity}})
    assert adopt_checkpoint_generation(exp, tmp_path / "c.npz").root.run.sst_update == 0


def test_nest_points_sit_on_their_parent_cells():
    # A ratio-3 child whose corner is the parent's (2, 2) corner: its middle
    # point of each three lies on a parent mass point.
    outer = np.arange(8 * 8, dtype=np.float64).reshape(8, 8)
    interpolate = ss._OuterToNest([[2, 2, 3]], (6, 6), (8, 8))
    nested = interpolate(outer)
    assert nested[1, 1] == outer[1, 1] and nested[4, 4] == outer[2, 2]
    # Land (NaN) is skipped, and a point with no water in reach takes the nearest.
    outer[:, :2] = np.nan
    nested = interpolate(outer)
    assert np.isfinite(nested).all() and nested[1, 1] == outer[1, 2]


def test_wizard_turns_it_on_for_long_gfs_and_era5_runs():
    from gpuwm.domain_wizard import with_sst_update
    text = "[experiment]\nname = 'x'\n\n[shared]\nnz = 49\n\n[[domain]]\ngrid_id = 1\n"
    assert with_sst_update(text, None, hours=24, source="gfs") == text
    assert with_sst_update(text, "auto", hours=72, source="hrrr") == text
    assert with_sst_update(text, "off", hours=72, source="gfs") == text
    for source in ("gfs", "era5"):
        out = with_sst_update(text, None, hours=72, source=source)
        shared = out.split("[shared]\n", 1)[1].split("[[domain]]", 1)[0]
        assert "sst_update = 1\n" in shared
    assert "sst_update = 1" in with_sst_update(text, "on", hours=6, source="gfs")
    with pytest.raises(ValueError, match="does not write the sea temperature"):
        with_sst_update(text, "on", hours=72, source="hrrr")


def test_in_process_preparation_binds_its_own_series(tmp_path, monkeypatch):
    """The route that prepares and runs in one process (gpuwm/runtime.py)."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(ss, "_RUNTIME", {})
    cfg = Run()
    naive = START.replace(tzinfo=None)
    with pytest.raises(ValueError, match="wrote no sea temperature series in this process"):
        ss.bind_runtime_series(cfg, naive, grid_id=1)
    times = [START + timedelta(hours=3 * k) for k in range(25)]
    w = ss.runtime_writer(cfg, times, start_time=naive, static=statics(), landuse_attrs=ATTRS,
                          grid=grid(), grid_id=1, route="case")
    w.write(0, fields(275.0), xice=np.zeros((5, 6)))
    bound = ss.bind_runtime_series(cfg, naive, grid_id=1)
    manifest = json.loads((w.dir / "manifest.json").read_text())
    assert bound.surface_analysis == str((w.dir / "manifest.json").resolve())
    assert str(tmp_path / ".gpuwm" / "cache" / "surface-series") in bound.surface_analysis
    # The last time holds one forcing interval past the last forcing time.
    assert manifest["schedule"][-1]["interval_seconds"] == 3 * 3600
    # A slab of rows names the whole domain's series and loads its own cut of it.
    assert ss.bind_runtime_series(Run(ny=3), naive, grid_id=1).surface_analysis == bound.surface_analysis
    off = Run(sst_update=0)
    assert ss.runtime_writer(off, times, start_time=naive, static=statics(), landuse_attrs=ATTRS,
                             grid=grid(), grid_id=1, route="case") is None
    assert ss.bind_runtime_series(off, naive, grid_id=1) is off


def test_an_open_lake_keeps_its_start_where_the_source_has_an_sst_on_it(tmp_path, monkeypatch):
    """ERA5's SST on a large lake is not the water its start is made of (its lake model's); the update reads the carrier."""
    from gpuwm.ingest.water_temperature import model_sst_with_skin_fill
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(ss, "_RUNTIME", {})
    static = statics()
    static["LU_INDEX"][1:4, 5] = 21
    lake, sea = static["LU_INDEX"] == 21, static["LU_INDEX"] == 17
    skin = np.where(lake, 278.0, 282.0).astype(np.float32)
    skin[3, 5] = 262.0
    ice = np.zeros((5, 6))
    ice[3, 5] = 1.0
    source = np.where(static["LANDMASK"] > 0, 0.0, np.where(lake, 283.6, 282.25)).astype(np.float32)
    source[1, 5] = 0.0
    w = ss.runtime_writer(Run(), [START, START + timedelta(hours=3)], start_time=START.replace(tzinfo=None),
                          static=static, landuse_attrs=ATTRS, grid=grid(), grid_id=1, route="case")
    carrier, _ = model_sst_with_skin_fill(source, skin=skin, landmask=static["LANDMASK"])
    assert carrier[2, 5] == np.float32(283.6)
    given, carrier = carrier, w.start_sst(carrier, skin=skin, xice=ice)
    np.testing.assert_array_equal(carrier[lake & (ice == 0)], np.float32(278.0))
    np.testing.assert_array_equal(carrier[sea], np.float32(282.25))
    assert carrier[3, 5] == np.float32(283.6) and carrier.dtype == given.dtype


def test_kernel_warm_column_runs_without_the_series():
    """The synthetic column has no series to read (gpuwm/warm_kernels.py)."""
    from gpuwm.config import RunConfig
    from gpuwm.warm_kernels import forecast_column_config

    run = RunConfig(nx=40, ny=40, nz=30, dx=12000.0, dy=12000.0, ztop=20000.0, dt=60.0,
                    run_seconds=3600.0, sst_update=1, surface_analysis="/elsewhere/manifest.json")
    column = forecast_column_config(run)
    assert (column.sst_update, column.surface_analysis) == (0, "")


@pytest.fixture
def host_cupy(monkeypatch):
    """NumPy in CuPy's place, for the series' planes."""
    import sys
    import gpuwm.core.dycore, gpuwm.core.physics  # noqa: E401,F401  (they keep the real CuPy)
    cuda = SimpleNamespace(alloc_pinned_memory=bytearray, get_current_stream=lambda: None)
    class Array(np.ndarray):
        def set(self, value, stream=None):
            self[...] = value

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        asarray=np.asarray, empty=lambda *a, **k: np.empty(*a, **k).view(Array), empty_like=np.empty_like,
        copyto=np.copyto,
        zeros_like=np.zeros_like, full_like=np.full_like, float32=np.float32, maximum=np.maximum, where=np.where,
        count_nonzero=np.count_nonzero, isfinite=np.isfinite, any=np.any, cuda=cuda))


@pytest.fixture(scope="module")
def kernel_texts(tmp_path_factory):
    """The surface update's, sea skin's, slab ocean's and sea-ice model's kernels, compiled for the CPU."""
    import ctypes
    import shutil
    import subprocess
    from pathlib import Path
    from gpuwm.core import kernels
    from gpuwm.ocean import mixed_layer, seaice
    from test_noah_rain_on_snow import SHIM

    if shutil.which("g++") is None:
        pytest.skip("needs g++ to compile the kernel text for the CPU")
    where = tmp_path_factory.mktemp("sea")
    for unit, text in (("surface", kernels.module_source("surface_analysis")),
                       ("skin", kernels.module_source("sstskin")),
                       ("slab", Path(mixed_layer.__file__).with_name("slab.cu").read_text(encoding="utf-8")),
                       ("ice", Path(seaice.__file__).with_name("thermodynamics.cu").read_text(encoding="utf-8"))):
        (where / f"{unit}.cpp").write_text(SHIM + "#define WATER_ALBEDO 0.08f\n" + text
                                           + '\nextern "C" void at_column(int i) { threadIdx.x = i; }\n', encoding="utf-8")
        subprocess.run(["g++", "-std=c++17", "-O1", "-w", "-fPIC", "-shared", "-o", str(where / f"{unit}.so"),
                        str(where / f"{unit}.cpp")], check=True)
    units = {unit: ctypes.CDLL(str(where / f"{unit}.so")) for unit in ("surface", "skin", "slab", "ice")}

    def kernel(unit, name):
        def launch(grid, block, args):
            words = [a.ctypes.data_as(ctypes.c_void_p) if isinstance(a, np.ndarray)
                     else ctypes.c_int(int(a)) if isinstance(a, np.integer) else ctypes.c_float(float(a)) for a in args]
            for column in range(int(args[-1])):
                units[unit].at_column(column)
                getattr(units[unit], name)(*words)
        return launch
    return kernel


@pytest.fixture
def sea(tmp_path, monkeypatch, host_cupy, kernel_texts):
    """Open water and ice under a series with the given ice at 0, 3 and 6 h, stepped by the model's own kernels."""
    from gpuwm.core import kernels
    from gpuwm.ocean import seaice
    from gpuwm.surface_analysis import bind_surface_analysis
    from test_prognostic_seaice import config

    monkeypatch.setattr(kernels, "get_kernel", lambda unit, name: kernel_texts("surface", name))
    monkeypatch.setattr(seaice, "_module", lambda: SimpleNamespace(get_function=lambda name: kernel_texts("ice", name)))
    exp = experiment(domain(), hours=6)
    w = writer(tmp_path, exp, [START + timedelta(hours=k) for k in (0, 3, 6)])

    def start(ice, driver=None, air=250.0, glw=180.0):
        ice = [np.broadcast_to(np.asarray(one, np.float64), (5, 6)) for one in ice]
        first = np.where(statics()["LANDMASK"] > 0, 0.0, ice[0])
        if not w.records:
            w.write(0, fields(275.0), xice=first)
            for k in (1, 2):
                w.write(k, fields(275.0, ice=ice[k]))
        values = dict(tsk=271.35, sst=271.5, xice=0.0, xicem=0.0, xice_save=0.0, xland=2.0, lakemask=0.0, vegfra=0.0,
                      tmn=271.4, albedo=0.08, albbck=0.08, emiss=0.98, embck=0.98, tsk_save=271.35, snow=0.0, snowc=0.0,
                      snowh=0.0, psfc=1e5, chs=0.002, swdown=0.0, glw=glw, hfx=0.0, lh=0.0, qfx=0.0, grdflx=0.0,
                      qsfc=0.002, znt=1e-4, sr=0.0)
        f = {name: np.full((5, 6), value, np.float32) for name, value in values.items()}
        f.update({name: np.full((4, 5, 6), 271.0, np.float32) for name in ("tslb", "smois", "sh2o")})
        f.update(ivgtyp=np.full((5, 6), 17, np.int32), isltyp=np.full((5, 6), 14, np.int32))
        frozen = first > 0
        f["xice"][...] = f["xicem"][...] = first
        f["ivgtyp"][frozen], f["isltyp"][frozen], f["xland"][frozen] = 15, 16, 1.0
        f["xland"][:, 0] = 1.0
        f["ivgtyp"][:, 0] = 10
        cfg = SimpleNamespace(**vars(config()), sst_update=1, sf_lake_physics=0,
                              surface_analysis=str(w.dir / "manifest.json"))
        driver = SimpleNamespace() if driver is None else driver
        driver.fields, driver.bldt_seconds = f, 600.0
        driver.noah_params = SimpleNamespace(lutype="MODIFIED_IGBP_MODIS_NOAH")
        seaice.initialize(f, cfg)
        bind_surface_analysis(driver, cfg, START, *grid().latlon_mass())

        def step(seconds):
            driver.surface_analysis.advance(f, seconds)
            seaice.step(driver, dict(temperature=np.full((1, 5, 6), air, np.float32),
                                     qv=np.full((1, 5, 6), 2e-4, np.float32)), cfg)
        return f, step
    return start


def test_a_resumed_run_keeps_the_ice_that_melted_since_the_last_forcing_time(tmp_path, monkeypatch, sea):
    """sst_update = 1 with the sea-ice model, a checkpoint between two forcing times."""
    from gpuwm.io import restart
    from test_restart import _cfg, _fill_setup, _shim_driver_state

    cfg = _cfg(ny=5, sst_update=1)
    runs = []
    for _ in range(2):
        state, driver = _shim_driver_state(cfg, monkeypatch)
        _fill_setup(state)
        runs.append((state, driver, *sea((0.8, 0.8, 0.8), driver, air=290.0, glw=400.0)))
    (unbroken, _, ice, step), (resumed, other, again, step_again) = runs
    for k in range(5):
        step(600.0 * k)
    assert (ice["xice"][:, 1:] < 0.8).all()
    unbroken.elapsed_seconds = 3000.0
    path = restart.write_restart(tmp_path / "between.npz", unbroken, cfg)
    restart.restore_restart(path, resumed, cfg)
    step(3000.0), step_again(3000.0)
    for name in ("xice", "ice_volume", "tsk"):
        assert other.fields[name].tobytes() == ice[name].tobytes(), name
    # The next forcing time is still taken.
    step(3 * 3600.0), step_again(3 * 3600.0)
    assert {row["filename"] for row in other.surface_analysis.events} == {"sst-00001.f32", "ice-00001.f32"}
    assert other.fields["xice"].tobytes() == ice["xice"].tobytes()


def test_the_ice_edge_moves_with_the_forcing_in_the_sea_ice_model(sea):
    """sst_update = 1 beside the sea-ice model, which is on wherever a run starts with sea ice."""
    f, step = sea(([0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 0], [0, 0, 1, 1, 1, 0]))
    for k in range(18):
        step(600.0 * k)
    before = {name: f[name][1].copy() for name in ("ice_volume", "ice_thickness", "ice_energy")}
    assert (before["ice_volume"][3:] > 1.0).all() and (f["xice"][1] == [0, 0, 0, 1, 1, 1]).all()
    for k in range(18, 24):
        step(600.0 * k)
    row = {name: f[name][1] for name in ("xice", "ice_volume", "ice_thickness", "xland")}
    print(row)
    # Column 2 froze, columns 3 and 4 went on, column 5 opened.
    assert (row["xice"][2:] == [1, 1, 1, 0]).all() and (row["xland"][2:] == [1, 1, 1, 2]).all()
    assert row["ice_volume"][2] == pytest.approx(0.5, abs=0.02) and row["ice_volume"][5] == row["ice_thickness"][5] == 0
    assert (row["ice_volume"][3:5] > before["ice_volume"][3:5]).all()
    # The heat of the ice the forcing took away is in the budget.
    assert f["ice_energy"][1, 5] - before["ice_energy"][5] == pytest.approx(333700 * 917 * before["ice_volume"][5], rel=1e-3)
    assert np.abs(f["ice_energy_error"]).max() < 100.0


@pytest.mark.parametrize("option", ["sst_update", "sst_skin"])
@pytest.mark.parametrize("strict", [False, True])
def test_the_air_meets_the_water_the_ocean_model_made(sea, kernel_texts, monkeypatch, option, strict):
    """sf_ocean_physics = 1 beside sst_update or sst_skin, no sea ice.  Strict numerics keeps WRF's order."""
    from gpuwm import numerics
    from gpuwm.core import pbl_budget, physics
    from gpuwm.ocean import mixed_layer

    monkeypatch.setattr(physics, "cp", np)
    monkeypatch.setattr(numerics, "is_strict", lambda: strict)
    monkeypatch.setattr(pbl_budget, "ocean_heat_flux", lambda state, cfg, fields, psfc: fields["hfx"])
    monkeypatch.setattr(mixed_layer, "carry_fields", lambda selection: mixed_layer.SLAB_CARRY)
    monkeypatch.setattr(mixed_layer, "slab_kernel", lambda: kernel_texts("slab", "slab_step"))
    import gpuwm.core.surface_ocean as surface_ocean
    monkeypatch.setattr(surface_ocean, "update_ocean_diagnostics", lambda fields: None)

    driver = SimpleNamespace()
    f, _ = sea((0, 0, 0), driver)
    assert "ice_volume" not in f
    f.update(tml=np.full((5, 6), 275.0, np.float32), t0ml=np.full((5, 6), 275.0, np.float32),
             hml=np.full((5, 6), 10.0, np.float32), h0ml=np.full((5, 6), 10.0, np.float32),
             tmoml=np.full((5, 6), 270.0, np.float32), dtw=np.zeros((5, 6), np.float32),
             sstsk=np.full((5, 6), 275.0, np.float32), gsw=np.zeros((5, 6), np.float32),
             ust=np.full((5, 6), 0.5, np.float32), **{n: np.zeros((5, 6), np.float32) for n in ("huml", "hvml")})
    f["sst"][:], f["tsk"][:], f["lh"][:], f["hfx"][:] = 275.0, 275.0, 400.0, 200.0
    cfg = SimpleNamespace(sst_update=0, sst_skin=0, sf_ocean_physics=1, sf_lake_physics=0, oml_gamma=0.14,
                          oml_relaxation_time=0.0, dx=12000.0, dy=12000.0, omdt=1.0)
    setattr(cfg, option, 1)
    driver.state = SimpleNamespace(f=np.full((5, 6), 1e-4, np.float32))
    air = {name: np.full((1, 5, 6), value, np.float32) for name, value in (("u", 15.0), ("v", 0.0), ("p_interface", 1e5))}
    water = np.s_[1:, 1:]                                       # column 0 is land, [0, 5] a lake

    def before_the_fluxes(seconds):
        if option == "sst_update":
            driver.surface_analysis.advance(f, seconds)
        else:
            args = [f[n] for n in ("xland", "glw", "gsw", "hfx", "qfx", "tsk", "ust", "emiss", "sst", "dtw", "sstsk")]
            kernel_texts("skin", "sstskin_column")(None, None, (*args, f["tslb"][0], np.float32(600.0), np.float32(5.67e-8),
                                                               np.int32(0), np.int32(30)))
    land = f["sst"][:, 0].copy()
    for k in range(6):
        before_the_fluxes(600.0 * k)
        physics.PhysicsDriver._run_surface_ocean(driver, air, cfg)
    cooled = f["tml"][water].copy()
    assert (cooled < 274.95).all()
    before_the_fluxes(3600.0)                                   # TSK as the surface layer takes it
    met = f["tsk"][water]
    print(option, strict, float(met[0, 0]), float(cooled[0, 0]))
    if strict:
        assert (f["sst"][water] == 275.0).all()
    else:
        skin = 0.0 if option == "sst_update" else 1.0           # the skin's own difference from the water below it
        assert (np.abs(met - cooled) <= skin).all() and (f["sst"][water] == cooled).all()
    assert (f["sst"][:, 0] == land).all()


@pytest.mark.parametrize("nested", [False, True])
def test_a_run_goes_on_to_a_later_hour_on_the_series_prepared_for_it(tmp_path, monkeypatch, host_cupy, nested):
    """gpuwm resume --hours 72 after a 48 h GFS run, both with sst_update = 1 as gpuwm domain writes it."""
    from gpuwm.config import RunConfig
    from gpuwm.io import restart
    from gpuwm.surface_analysis import bind_surface_analysis

    lat, lon = grid().latlon_mass()
    exp = experiment(domain(), domain(grid_id=2, parent_id=1))

    def forecast(folder, hours, start=START, skin=275.0):
        times = [start + timedelta(hours=k) for k in range(0, hours + 1, 3)]
        exp.run_seconds = hours * 3600.0
        w = writer(tmp_path / folder, exp, times)
        w.write(0, fields(skin), xice=np.zeros((5, 6)))
        run = domain(grid_id=2, parent_id=1) if nested else exp.root
        cfg = ss.bind_prepared_series(run.run, tmp_path / folder / "prepared", run.grid_id, exp=exp, grid=grid(),
                                      static=statics(), landuse_attrs=ATTRS)
        driver = SimpleNamespace(fields=dict(tsk=np.zeros((5, 6), np.float32), lakemask=np.zeros((5, 6), np.float32),
                                             sst=np.full((5, 6), 275.0, np.float32), xice=np.zeros((5, 6), np.float32)))
        bind_surface_analysis(driver, SimpleNamespace(sst_update=1, surface_analysis=cfg.surface_analysis,
                                                      sf_lake_physics=0), start, lat, lon)
        return SimpleNamespace(physics=driver)

    monkeypatch.setattr(restart, "physics_setup_identity", lambda state, cfg: dict(
        schema_version=restart.PHYSICS_SETUP_SCHEMA_VERSION, configuration_sha256=restart._configuration_fingerprint(cfg),
        surface_analysis=dict(manifest_sha256=state.physics.surface_analysis.sha256,
                              start_epoch_seconds=state.physics.surface_analysis.start, time_policy=ss.TIME_POLICY)))
    cfg = RunConfig(6, 5, 8, 12000.0, 12000.0, 20000.0, 60.0, 72 * 3600.0, sst_update=1)
    setup = restart.physics_setup_identity(forecast("two-days", 48), cfg)
    header = dict(physics_setup=setup, physics_setup_fingerprint=restart._json_sha256(setup))
    restart._require_physics_setup_match(header, forecast("again", 48), cfg, "checkpoint")
    restart._require_physics_setup_match(header, forecast("three-days", 72), cfg, "checkpoint")
    # Another run's series is still refused, and so is one that ends before the checkpoint's.
    for other in (forecast("later", 72, start=START + timedelta(hours=3)), forecast("one-day", 24)):
        with pytest.raises(restart.RestartMismatchError, match="components differ: surface_analysis"):
            restart._require_physics_setup_match(header, other, cfg, "checkpoint")


@pytest.mark.parametrize("nest_ice", ["further out", "none"])
def test_the_outer_domain_takes_the_nests_ice_whole(monkeypatch, host_cupy, kernel_texts, nest_ice):
    """Two-way nesting (feedback = 1) over an ice edge: fraction, volume and thickness stay one ice."""
    from gpuwm.core import nest_interp
    from gpuwm.core.nest_physics_feedback import feedback_physics
    from gpuwm.ocean import seaice
    from test_prognostic_seaice import config

    monkeypatch.setattr(seaice, "_module", lambda: SimpleNamespace(get_function=lambda name: kernel_texts("ice", name)))

    def pick(coarse, fine, reg, *, spec_zone):
        i0, i1, j0, j1 = nest_interp.feedback_parent_bounds(reg, spec_zone=spec_zone)
        y, x = np.mgrid[j0:j1 + 1, i0:i1 + 1]
        coarse[y, x] = fine[(y + 1 - reg.j_parent_start) * 3 + 1, (x + 1 - reg.i_parent_start) * 3 + 1]
    for name in ("copy_fcn", "copy_fcnm", "copy_fcni"):
        monkeypatch.setattr(nest_interp, name, pick)

    def ocean(shape, frozen, lake):
        """Water just above freezing, ice where ``frozen``, the ice model on where there is any; the ``lake`` rows frozen."""
        values = dict(tsk=271.5, sst=271.5, xland=2.0, lakemask=0.0, psfc=1e5, chs=0.002, glw=300.0, qsfc=0.002,
                      albedo=0.1, emiss=0.98, znt=1e-4)
        f = {name: np.full(shape, values.get(name, 0.0), np.float32) for name in (
            *values, "snow", "snowh", "swdown", "hfx", "lh", "qfx", "grdflx")}
        f["xice"] = np.broadcast_to(np.asarray(frozen, np.float32), shape).copy()
        f["xice"][lake], f["lakemask"][lake] = 1.0, 1.0
        seaice.initialize(f, config())
        driver = SimpleNamespace(fields=f, bldt_seconds=60.0)
        air = dict(temperature=np.full((1, *shape), 268.0, np.float32), qv=np.full((1, *shape), 0.002, np.float32))
        return SimpleNamespace(physics=driver), f, lambda: seaice.step(driver, air, config())

    reg = nest_interp.register_nest(nri=3, nrj=3, i_parent_start=4, j_parent_start=4, child_nx=18, child_ny=18,
                                    parent_nx=12, parent_ny=12)
    edge = 6 if nest_ice == "further out" else 99
    outer, whole, step_outer = ocean((12, 12), np.arange(12) >= 7, 7)
    nest, inner, step_nest = ocean((18, 18), np.arange(18) >= edge, np.s_[12:15])  # its column 6 is the outer domain's 5
    assert ("ice_volume" in inner) is (nest_ice != "none")
    run = SimpleNamespace(run=SimpleNamespace(spec_zone=1, seaice_new_ice_thickness=0.5))
    node = SimpleNamespace(state=nest, cfg=run, parent=SimpleNamespace(state=outer, cfg=run))
    coupler = SimpleNamespace(registrations={"m": reg}, feedback_sync_bytes=0)
    for _ in range(3):
        step_outer(), step_nest()
        feedback_physics(coupler, node)
    under = np.s_[5:7, 5:8]
    ice, volume, thick = (whole[name][under] for name in ("xice", "ice_volume", "ice_thickness"))
    print(ice[0], volume[0], thick[0])
    assert ((ice > 0.5) == (nest_ice != "none")).all()
    np.testing.assert_allclose(volume, ice * thick, rtol=1e-6)
    assert ((volume > 0.5) == (ice > 0.5)).all() and ((volume == 0) | (ice > 0)).all()
    # Lake ice under the nest is not the sea-ice model's, in either domain.
    assert (whole["xice"][7, 5:8] == 1).all()
    assert (whole["ice_volume"][7, 5:8] == 0).all() and (whole["ice_thickness"][7, 5:8] == 0).all()
    step_outer()                                                              # and it is still there a step later
    assert ((whole["xice"][under] > 0.5) == (nest_ice != "none")).all()
