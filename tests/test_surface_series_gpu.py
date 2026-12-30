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


def _nest_fields(kelvin, ice=None):
    sst = np.broadcast_to(np.asarray(kelvin, dtype=np.float64), (6, 6)).copy()
    return driver_fields(np.ones((6, 6), bool), sst, np.zeros((6, 6)) if ice is None else ice)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("fractional", [0, 1])
def test_a_moving_nest_goes_on_from_the_sea_it_holds(tmp_path, fractional):
    """At one place it takes what a fixed nest takes; rebuilt between two records, whole or in two parts, it goes on
    with the same words."""
    import cupy as cp
    from gpuwm import surface_series as ss
    from gpuwm.core import sea_windows
    from gpuwm.surface_analysis import bind_surface_analysis

    run = dict(fractional_seaice=fractional)
    root = SimpleNamespace(grid_id=1, parent_id=0, run=Run(nx=8, ny=8, **run), start_time=None)
    nest = SimpleNamespace(grid_id=2, parent_id=1, run=Run(nx=6, ny=6, **run), start_time=None, follow=None,
                           i_parent_start=3, j_parent_start=3, parent_grid_ratio=3)
    exp = SimpleNamespace(root=root, domains=(root, nest), run_seconds=9 * 3600.0,
                          start_time=START.replace(tzinfo=None), relocation=None)
    land, lu = np.zeros((8, 8)), np.full((8, 8), 17.0)
    lat, lon = place(8, 8)
    writer = ss.series_writer(tmp_path / "prepared", exp, [START + timedelta(hours=3 * k) for k in range(4)],
                              static=dict(LANDMASK=land, LU_INDEX=lu), landuse_attrs=ATTRS,
                              grid=SimpleNamespace(latlon_mass=lambda: (lat, lon)), route="GFS")
    rng = np.random.default_rng(1)
    # Ice comes over the lower rows (up to row 3 of the nest), then leaves some of them, then all.
    for index, rows in enumerate((0, 3, 2, 0)):
        ice = np.zeros((8, 8))
        ice[:rows] = 0.8
        sea = 280.0 + index + rng.uniform(-1.0, 1.0, (8, 8))
        writer.write(index, dict(SKINTEMP=sea, XICE=ice), water_temperature=sea, **({"xice": ice} if not index else {}))
    nlat, nlon = place(6, 6, lat0=55.3)
    static = dict(LANDMASK=np.zeros((6, 6)), LU_INDEX=np.full((6, 6), 17.0))
    own = 281.0 + np.arange(36, dtype=float).reshape(6, 6) / 100.0
    given = dict(exp=exp, grid=SimpleNamespace(latlon_mass=lambda: (nlat, nlon)), static=static, landuse_attrs=ATTRS)

    def started():
        physics = SimpleNamespace(fields=_nest_fields(own))
        cfg = ss.bind_prepared_series(nest.run, tmp_path / "prepared", 2, **given)
        bind_surface_analysis(physics, cfg, START, nlat, nlon)
        return physics

    fixed = started()
    nest.follow = object()
    moving = started()
    assert type(fixed.surface_analysis) is not type(moving.surface_analysis)
    model_root = SimpleNamespace(parent=None, cfg=root, state=SimpleNamespace(physics=SimpleNamespace(
        surface_analysis=SimpleNamespace(path=writer.dir / "manifest.json", member_offset=None))))
    hour = 3600.0
    copies = None
    for elapsed in np.arange(0.0, 9.5, 0.5) * hour:
        if elapsed in (4 * hour, 6 * hour):      # between two records, and at one: rebuilt where it stands
            whole = SimpleNamespace(fields={name: value.copy() for name, value in moving.fields.items()})
            series = ss.followed_series(exp, None, nest, model_root, static=static, landuse_attrs=ATTRS)
            with sea_windows.within(series):
                bind_surface_analysis(whole, nest.run, START, nlat, nlon)
            parts = []
            sea = ss.followed_in_parts(exp, None, nest, model_root, static=static, landuse_attrs=ATTRS)
            for rows in (slice(0, 2), slice(2, 6)):
                part = SimpleNamespace(fields={name: value[..., rows, :].copy() for name, value in moving.fields.items()})
                with sea_windows.within_window(sea, (rows, slice(0, 6))):
                    bind_surface_analysis(part, nest.run, START, nlat[rows], nlon[rows])
                parts.append((rows, part))
            copies = whole, parts
        for physics in (fixed, moving) + (() if copies is None else (copies[0], *(part for _, part in copies[1]))):
            physics.surface_analysis.advance(physics.fields, float(elapsed))
        if copies is not None:
            for name, value in moving.fields.items():
                want = cp.asnumpy(value)
                assert want.tobytes() == cp.asnumpy(copies[0].fields[name]).tobytes(), (name, elapsed)
                for rows, part in copies[1]:
                    assert want[..., rows, :].tobytes() == cp.asnumpy(part.fields[name]).tobytes(), (name, elapsed)
        ice, open_all_the_time = cp.asnumpy(fixed.fields["xice"]), cp.asnumpy(fixed.fields["sst"])
        np.testing.assert_allclose(cp.asnumpy(moving.fields["xice"]), ice, atol=1e-6)
        never = slice(4, 6)                      # rows the ice never reaches
        np.testing.assert_allclose(cp.asnumpy(moving.fields["sst"])[never], open_all_the_time[never], atol=2e-4)
    assert len(moving.surface_analysis.events) == 6 and len(fixed.surface_analysis.events) == 8
    assert (cp.asnumpy(moving.fields["xland"]) == 2.0).all()


@pytest.mark.gpu
@requires_gpu
def test_the_land_of_a_moving_nest_keeps_what_it_holds(tmp_path):
    """WRF's own files name every cell in their rows: ice beside a coast was laid on the nest's land too, and made
    water of it when it went."""
    import hashlib
    import json

    import cupy as cp
    from gpuwm import surface_series as ss
    from gpuwm.core import sea_windows
    from gpuwm.surface_analysis import bind_surface_analysis

    root = SimpleNamespace(grid_id=1, parent_id=0, run=Run(nx=8, ny=8), start_time=None)
    nest = SimpleNamespace(grid_id=2, parent_id=1, run=Run(nx=6, ny=6), start_time=None, follow=object(),
                           i_parent_start=4, j_parent_start=3, parent_grid_ratio=3)
    exp = SimpleNamespace(root=root, domains=(root, nest), run_seconds=6 * 3600.0,
                          start_time=START.replace(tzinfo=None), relocation=None)
    land = np.zeros((8, 8))
    land[:, :4] = 1.0                            # the nest's first three columns lie on the last of them
    lat, lon = place(8, 8)
    writer = ss.series_writer(tmp_path / "prepared", exp, [START + timedelta(hours=3 * k) for k in range(3)],
                              static=dict(LANDMASK=land, LU_INDEX=np.where(land > 0, 10.0, 17.0)),
                              landuse_attrs=ATTRS, grid=SimpleNamespace(latlon_mass=lambda: (lat, lon)), route="GFS")
    for index, ice in enumerate((0.0, 0.8, 0.0)):
        ice, sea = np.where(land > 0, 0.0, ice), np.full((8, 8), 280.0 + index)
        writer.write(index, dict(SKINTEMP=sea, XICE=ice), water_temperature=sea, **({"xice": ice} if not index else {}))
    # As the reader of met_em and wrflowinp files writes it: every row for all cells, a value over land too.
    manifest = writer.dir / "manifest.json"
    made = json.loads(manifest.read_text())
    for row in made["records"]:
        plane = np.frombuffer((writer.dir / row["filename"]).read_bytes(), "<f4").reshape(8, 8).copy()
        plane[land > 0] = 300.0 if row["target"] == "SST" else 0.0
        (writer.dir / row["filename"]).write_bytes(plane.tobytes())
        row.update(mask="all", sha256=hashlib.sha256(plane.tobytes()).hexdigest())
    manifest.write_text(json.dumps(made))

    water = np.zeros((6, 6), bool)
    water[:, 3:] = True
    physics = SimpleNamespace(fields=driver_fields(water, np.where(water, 280.0, 295.0), np.zeros((6, 6))))
    physics.fields["xland"][:, :3] = 1.0
    outer = SimpleNamespace(parent=None, cfg=root, state=SimpleNamespace(physics=SimpleNamespace(
        surface_analysis=SimpleNamespace(path=manifest, member_offset=None))))
    static = dict(LANDMASK=np.where(water, 0.0, 1.0), LU_INDEX=np.where(water, 17.0, 10.0))
    series = ss.followed_series(exp, None, nest, outer, static=static, landuse_attrs=ATTRS)
    nlat, nlon = place(6, 6, lat0=55.3)
    with sea_windows.within(series):
        bind_surface_analysis(physics, nest.run, START, nlat, nlon)
    physics.surface_analysis.advance(physics.fields, 0.0)
    before = {name: cp.asnumpy(value)[..., :3].tobytes() for name, value in physics.fields.items()}
    for hour, kelvin, ice in ((1, 280.0, 0.0), (3, 281.0, 1.0), (6, 282.0, 0.0)):
        physics.surface_analysis.advance(physics.fields, hour * 3600.0)
        assert (cp.asnumpy(physics.fields["xice"])[:, 3:] == ice).all()
        np.testing.assert_allclose(cp.asnumpy(physics.fields["sst"])[:, 3:], kelvin, atol=1e-4)
        for name, value in physics.fields.items():
            assert cp.asnumpy(value)[..., :3].tobytes() == before[name], (name, hour)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("fractional", [0, 1])
def test_a_nest_born_over_an_ice_edge_keeps_its_edge(tmp_path, fractional):
    """With whole-cell ice the fractions of its birth, 0.67 and 0.33, changed places at the next record."""
    import cupy as cp
    from gpuwm import surface_series as ss
    from gpuwm.core import sea_windows
    from gpuwm.surface_analysis import bind_surface_analysis

    run = dict(fractional_seaice=fractional)
    root = SimpleNamespace(grid_id=1, parent_id=0, run=Run(nx=8, ny=8, **run), start_time=None)
    nest = SimpleNamespace(grid_id=2, parent_id=1, run=Run(nx=6, ny=6, **run), start_time=None, follow=object(),
                           i_parent_start=4, j_parent_start=3, parent_grid_ratio=3)
    exp = SimpleNamespace(root=root, domains=(root, nest), run_seconds=6 * 3600.0,
                          start_time=START.replace(tzinfo=None), relocation=None)
    ice = np.zeros((8, 8))
    ice[:, :4] = 1.0                             # the edge lies between the nest's third and fourth column
    lat, lon = place(8, 8)
    writer = ss.series_writer(tmp_path / "prepared", exp, [START + timedelta(hours=3 * k) for k in range(3)],
                              static=dict(LANDMASK=np.zeros((8, 8)), LU_INDEX=np.full((8, 8), 17.0)),
                              landuse_attrs=ATTRS, grid=SimpleNamespace(latlon_mass=lambda: (lat, lon)), route="GFS")
    for index in range(3):
        sea = np.full((8, 8), 272.0 + index)
        writer.write(index, dict(SKINTEMP=sea, XICE=ice), water_temperature=sea, **({"xice": ice} if not index else {}))
    outer = SimpleNamespace(parent=None, cfg=root, state=SimpleNamespace(physics=SimpleNamespace(
        surface_analysis=SimpleNamespace(path=writer.dir / "manifest.json", member_offset=None))))
    static = dict(LANDMASK=np.zeros((6, 6)), LU_INDEX=np.full((6, 6), 17.0))
    born = np.broadcast_to(np.array([1.0, 1.0, 2 / 3, 1 / 3, 0.0, 0.0]), (6, 6)).copy()
    physics = SimpleNamespace(fields=_nest_fields(272.0, born))
    series = ss.followed_series(exp, None, nest, outer, static=static, landuse_attrs=ATTRS)
    nlat, nlon = place(6, 6, lat0=55.3)
    with sea_windows.within(series):
        bind_surface_analysis(physics, nest.run, START, nlat, nlon)
    for hour in (0, 3, 6):
        physics.surface_analysis.advance(physics.fields, hour * 3600.0)
        got = cp.asnumpy(physics.fields["xice"])
        if fractional:
            np.testing.assert_allclose(got, born, atol=1e-6)
        else:
            np.testing.assert_array_equal(got >= 0.5, born >= 0.5)
