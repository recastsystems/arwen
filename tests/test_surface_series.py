"""The sea temperature and ice series a GFS or ERA5 preparation writes (item 257), on the host."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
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


def test_overlay_and_moving_nests_refused_by_name(tmp_path):
    exp = experiment(domain())
    with pytest.raises(ValueError, match="water-temperature overlay"):
        ss.series_writer(tmp_path / "p", exp, [START], static=statics(), landuse_attrs=ATTRS, grid=grid(),
                         route="GFS", water_overlay=object())
    nest = domain(grid_id=2, parent_id=1)
    nest.follow = object()
    with pytest.raises(ValueError, match="moving or spawned nest d02"):
        ss.series_writer(tmp_path / "p", experiment(domain(), nest), [START], static=statics(),
                         landuse_attrs=ATTRS, grid=grid(), route="GFS")
    late = domain(grid_id=2, parent_id=1)
    late.start_time = START.replace(tzinfo=None) + timedelta(hours=6)
    with pytest.raises(ValueError, match="starting at .* after the run's start"):
        ss.series_writer(tmp_path / "p", experiment(domain(), late), [START], static=statics(),
                         landuse_attrs=ATTRS, grid=grid(), route="GFS")


def test_forecast_binds_the_series_or_refuses_by_name(tmp_path):
    exp = experiment(domain())
    cfg = exp.root.run
    with pytest.raises(ValueError, match="there is none"):
        ss.bind_prepared_series(cfg, tmp_path / "prepared", 1, exp=exp)
    w = writer(tmp_path, exp)
    w.write(0, fields(275.0), xice=np.zeros((5, 6)))
    bound = ss.bind_prepared_series(cfg, tmp_path / "prepared", 1, exp=exp)
    assert bound.surface_analysis == str((w.dir / "manifest.json").resolve())
    with pytest.raises(ValueError, match="split over cards"):
        ss.bind_prepared_series(cfg, tmp_path / "prepared", 1, exp=exp, sliced=True)
    off = SimpleNamespace(sst_update=0, surface_analysis="")
    assert ss.bind_prepared_series(off, tmp_path / "nowhere", 1, exp=exp) is off


def test_a_divided_domain_holds_the_start_and_says_so():
    """A long GFS run the card cannot hold runs in tiles, and `gpuwm domain` had already written sst_update = 1."""
    @dataclass(frozen=True)
    class Domain:
        grid_id: int
        run: Run

    @dataclass(frozen=True)
    class Experiment:
        domains: tuple

    said = []
    exp = Experiment((Domain(1, Run()), Domain(2, Run(surface_analysis="/elsewhere/manifest.json"))))
    assert ss.held_where_divided(exp, (), log=said.append) is exp and not said
    held = ss.held_where_divided(exp, (1,), log=said.append)
    assert [d.run.sst_update for d in held.domains] == [0, 1]                        # his own manifest stays
    assert len(said) == 1 and said[0].startswith("WARNING") and "d01 runs in tiles or over several cards" in said[0]
    off = Experiment((Domain(1, Run(sst_update=0)),))
    assert ss.held_where_divided(off, (1,), log=said.append) is off and len(said) == 1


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
    with pytest.raises(ValueError, match="row windows"):
        ss.bind_runtime_series(Run(ny=3), naive, grid_id=1)
    off = Run(sst_update=0)
    assert ss.runtime_writer(off, times, start_time=naive, static=statics(), landuse_attrs=ATTRS,
                             grid=grid(), grid_id=1, route="case") is None
    assert ss.bind_runtime_series(off, naive, grid_id=1) is off


def test_kernel_warm_column_runs_without_the_series():
    """The synthetic column has no series to read (gpuwm/warm_kernels.py)."""
    from gpuwm.config import RunConfig
    from gpuwm.warm_kernels import forecast_column_config

    run = RunConfig(nx=40, ny=40, nz=30, dx=12000.0, dy=12000.0, ztop=20000.0, dt=60.0,
                    run_seconds=3600.0, sst_update=1, surface_analysis="/elsewhere/manifest.json")
    column = forecast_column_config(run)
    assert (column.sst_update, column.surface_analysis) == (0, "")
