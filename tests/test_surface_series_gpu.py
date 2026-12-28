"""The written series on the card (item 257): the outer domain and a nest move with each forcing time."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu

START = datetime(2024, 11, 25, 0, tzinfo=timezone.utc)
ATTRS = dict(ISWATER=17, ISICE=15, ISLAKE=21)


@dataclass(frozen=True)
class Run:
    nx: int
    ny: int
    sst_update: int = 1
    surface_analysis: str = ""
    fractional_seaice: int = 0
    seaice_threshold: float = 100.0
    sf_lake_physics: int = 0
    seaice_albedo_default: float = 0.8


def place(ny, nx, lat0=55.0):
    lat, lon = np.meshgrid(np.linspace(lat0, lat0 + 1, ny), np.linspace(-90, -88, nx), indexing="ij")
    return lat, lon


def driver_fields(water, sst, xice):
    import cupy as cp
    from test_surface_analysis_gpu import complete
    fields = {"sst": cp.asarray(sst, dtype=cp.float32), "tsk": cp.asarray(sst, dtype=cp.float32),
              "xice": cp.asarray(xice, dtype=cp.float32),
              "xland": cp.asarray(np.where(xice >= 0.5, 1, 2), dtype=cp.float32),
              "ivgtyp": cp.asarray(np.where(water, np.where(xice >= 0.5, 15, 17), 10), dtype=cp.int32)}
    return complete(fields, water.astype(np.float32))


@pytest.mark.gpu
@requires_gpu
def test_outer_and_nest_follow_each_forcing_time(tmp_path):
    import cupy as cp
    from gpuwm import surface_series as ss
    from gpuwm.surface_analysis import bind_surface_analysis

    outer_run, nest_run = Run(nx=8, ny=8), Run(nx=6, ny=6)
    root = SimpleNamespace(grid_id=1, parent_id=0, run=outer_run, start_time=None)
    nest = SimpleNamespace(grid_id=2, parent_id=1, run=nest_run, start_time=None,
                           i_parent_start=3, j_parent_start=3, parent_grid_ratio=3)
    exp = SimpleNamespace(root=root, domains=(root, nest), run_seconds=6 * 3600.0,
                          start_time=START.replace(tzinfo=None), relocation=None)
    land = np.zeros((8, 8))
    land[:, :2] = 1
    lu = np.where(land > 0, 10, 17).astype(float)
    lu[7, 7] = 21
    lat, lon = place(8, 8)
    times = [START + timedelta(hours=h) for h in (0, 3, 6)]
    prepared = tmp_path / "prepared"
    writer = ss.series_writer(prepared, exp, times, static=dict(LANDMASK=land, LU_INDEX=lu),
                              landuse_attrs=ATTRS, grid=SimpleNamespace(latlon_mass=lambda: (lat, lon)),
                              route="GFS")
    ice0 = np.zeros((8, 8))
    writer.write(0, dict(SKINTEMP=np.full((8, 8), 280.0)), water_temperature=np.full((8, 8), 280.0), xice=ice0)

    # The forecast binds while only the start is written (a chained preparation).
    outer_cfg = ss.bind_prepared_series(outer_run, prepared, 1, exp=exp)
    water = land < 0.5
    outer = SimpleNamespace(fields=driver_fields(water, np.full((8, 8), 280.0), ice0))
    outer.fields["lakemask"][...] = cp.asarray((lu == 21).astype(np.float32))
    bind_surface_analysis(outer, outer_cfg, START, lat, lon)

    nest_land = np.zeros((6, 6))
    nlat, nlon = place(6, 6, lat0=55.3)
    nest_sst = 280.0 + np.arange(36, dtype=float).reshape(6, 6) / 100.0
    nest_cfg = ss.bind_prepared_series(nest_run, prepared, 2, exp=exp,
                                       grid=SimpleNamespace(latlon_mass=lambda: (nlat, nlon)),
                                       static=dict(LANDMASK=nest_land, LU_INDEX=np.full((6, 6), 17.0)),
                                       landuse_attrs=ATTRS)
    inner = SimpleNamespace(fields=driver_fields(nest_land < 0.5, nest_sst, np.zeros((6, 6))))
    bind_surface_analysis(inner, nest_cfg, START, nlat, nlon)

    outer.surface_analysis.advance(outer.fields, 0.0)
    inner.surface_analysis.advance(inner.fields, 0.0)
    assert np.allclose(cp.asnumpy(inner.fields["sst"]), nest_sst)

    # The second forcing time is written after the bind: 2 K warmer, and ice
    # on one open-water column.
    skin = np.full((8, 8), 282.0)
    ice = np.zeros((8, 8))
    ice[:, 7] = 0.9
    writer.write(1, dict(SKINTEMP=skin, XICE=ice), water_temperature=skin)
    outer.surface_analysis.advance(outer.fields, 3 * 3600.0)
    inner.surface_analysis.advance(inner.fields, 3 * 3600.0)

    sst = cp.asnumpy(outer.fields["sst"])
    tsk = cp.asnumpy(outer.fields["tsk"])
    assert (sst[:, 2:7] == 282.0).all() and (tsk[:7, 2:7] == 282.0).all()
    assert (sst[:, :2] == 280.0).all() and (tsk[:, :2] == 280.0).all()     # land untouched
    assert sst[7, 7] == 280.0                                                  # the lake keeps its own
    xland = cp.asnumpy(outer.fields["xland"])
    assert (xland[:7, 7] == 1.0).all() and (cp.asnumpy(outer.fields["xice"])[:7, 7] == 1.0).all()
    # The nest keeps its own pattern and takes the outer change.
    assert np.allclose(cp.asnumpy(inner.fields["sst"]), nest_sst + 2.0, atol=1e-4)
    assert len(outer.surface_analysis.events) == 4 and len(inner.surface_analysis.events) == 4

    # Past the last written time the run stops by name, never holds stale water.
    with pytest.raises(ValueError, match="holds no record for this time"):
        outer.surface_analysis.advance(outer.fields, 6 * 3600.0 + 1)


@pytest.mark.gpu
@requires_gpu
def test_a_member_keeps_its_sea_temperature_offset_through_every_record(tmp_path):
    """An ensemble member's offset was put on the start alone; the first record took it off again."""
    import cupy as cp
    from gpuwm import surface_series as ss
    from gpuwm.ensemble.surface_recipe import apply_surface_recipe
    from gpuwm.surface_analysis import bind_surface_analysis

    run = Run(nx=8, ny=8)
    root = SimpleNamespace(grid_id=1, parent_id=0, run=run, start_time=None)
    exp = SimpleNamespace(root=root, domains=(root,), run_seconds=6 * 3600.0,
                          start_time=START.replace(tzinfo=None), relocation=None)
    land = np.zeros((8, 8))
    land[:, :2] = 1
    lu = np.where(land > 0, 10, 17).astype(float)
    lat, lon = place(8, 8)
    prepared = tmp_path / "prepared"
    writer = ss.series_writer(prepared, exp, [START + timedelta(hours=h) for h in (0, 3, 6)],
                              static=dict(LANDMASK=land, LU_INDEX=lu), landuse_attrs=ATTRS,
                              grid=SimpleNamespace(latlon_mass=lambda: (lat, lon)), route="GFS")
    ice = np.zeros((8, 8))
    ice[:, 7] = 1.0
    for index, kelvin in enumerate((280.0, 282.0)):
        sea = np.full((8, 8), kelvin)
        writer.write(index, dict(SKINTEMP=sea, XICE=ice * (index == 0)), water_temperature=sea,
                     xice=ice * (index == 0))
    cfg = ss.bind_prepared_series(run, prepared, 1, exp=exp)

    def member(elapsed):
        physics = SimpleNamespace(fields=driver_fields(land < 0.5, np.full((8, 8), 280.0), ice))
        physics.fields["landmask"] = cp.asarray(land, dtype=cp.float32)
        bind_surface_analysis(physics, cfg, START, lat, lon)
        state = SimpleNamespace(physics=physics, elapsed_seconds=elapsed, domain_start_offset=0.0)
        apply_surface_recipe(state, value={"kind": "surface-state", "sst_offset_k": 0.75}, member_id=1, seed=7,
                             domain_id=1)
        return physics

    started = member(0.0)
    before = cp.asnumpy(started.fields["sst"])
    assert (before[:, 2:7] == 280.75).all() and (before[:, 7] == 280.0).all()
    started.surface_analysis.advance(started.fields, 0.0)
    assert (cp.asnumpy(started.fields["sst"]) == before).all()      # the first step changes nothing
    started.surface_analysis.advance(started.fields, 3 * 3600.0)
    continued = member(3 * 3600.0)
    continued.surface_analysis.advance(continued.fields, 3 * 3600.0)
    for physics in (started, continued):
        sst = cp.asnumpy(physics.fields["sst"])
        assert (sst[:, 2:] == 282.75).all()                         # the ice has gone from the last column
        assert (sst[:, :2] == 280.0).all()
