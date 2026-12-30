"""Later direct frames use the same columns as a complete REAL build."""
from datetime import datetime
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.config import RunConfig
from gpuwm.core.grid import make_vertical_coord
from gpuwm.ingest.boundary_real import initialize_direct_time
from gpuwm.ingest.horiz import HorizontalSnapshot
from gpuwm.ingest.lateral_bc import (
    CoupledBoundaryFrame, RingMotionPlan, StateBoundaryFrames, interval_ring_motion)
from gpuwm.ingest.real import initialize_real


def _case(ny, nx, *, cloud=False, gfs=False, nz=12, levels=None, mp=8):
    rng = np.random.default_rng(820)
    if levels is None:
        levels = np.array([100., 200., 350., 500., 700., 850., 925., 1000.])
    p = levels[:, None, None] / 1000.0
    mass = (ny, nx)
    volume = (len(p), ny, nx)
    u, v = (ny, nx + 1), (ny + 1, nx)
    terrain = rng.uniform(100., 640., mass)

    def f(value):
        return np.asarray(value, np.float32)

    t2 = f(rng.uniform(281., 299., mass))
    fields = {
        "TT": f(208. + 83. * p ** 0.38 + rng.normal(0., 1., volume)),
        "GHT": f(-7800. * np.log(p) + rng.normal(0., 1., volume)),
        "RH": f(rng.uniform(22., 93., volume)),
        "UU": f(rng.uniform(-17., 9., (len(p), *u))),
        "VV": f(rng.uniform(-7., 14., (len(p), *v))),
        "U10": f(rng.uniform(-3., 8., u)),
        "V10": f(rng.uniform(-4., 4., v)),
        "T2": t2,
        "PSFC": f(100500. - terrain * 10.),
        "PMSL": f(101300. + rng.uniform(-300., 400., mass)),
        "SKINTEMP": f(t2 + 0.6),
    }
    if gfs:
        fields["RH2"] = f(rng.uniform(42., 92., mass))
        fields["SOURCE_OROGRAPHY"] = f(terrain + 18.)
    else:
        fields["D2"] = f(t2 - 6.)
    species = ("QC", "QR", "QI", "QS", "QG") if cloud else ()
    for name in species:
        fields[name] = f(rng.uniform(0., 4.e-5, volume))
    met = HorizontalSnapshot(datetime(2001, 2, 3), levels, fields, analyzed_species=species)
    cfg = RunConfig(
        nx=nx, ny=ny, nz=nz, dx=3000., dy=3000., ztop=18000., dt=12.,
        run_seconds=3600., hybrid_opt=2, etac=0.2, moist=True, terrain_opt=1, specified=True,
        mp_physics=mp, mp28_aerosol_source="synthetic")
    static = dict(
        HGT_M=terrain, LANDMASK=f(terrain > 220.),
        MAPFAC_M=rng.uniform(.9, 1.1, mass), MAPFAC_U=rng.uniform(.9, 1.1, u),
        MAPFAC_V=rng.uniform(.9, 1.1, v), F=np.full(mass, 1.e-4), E=np.zeros(mass),
        SINALPHA=np.zeros(mass), COSALPHA=np.ones(mass))
    return met, cfg, static


def _build(case, forcing, *, whole, rows=None, backend="cpu", boundary=True):
    met, cfg, static = case
    coord = make_vertical_coord(cfg.nz, hybrid_opt=cfg.hybrid_opt, etac=cfg.etac,
                                eta_levels=np.linspace(1., 0., cfg.nz + 1))
    declared = "D2" in met.fields
    return initialize_direct_time(
        initialize_real, met, cfg, coord, static, grid=None, forcing=forcing,
        need_whole=whole, boundary_only=boundary,
        p_top=10000., sfcp_to_sfcp=declared,
        source_orography=static["HGT_M"] - 20. if declared else None,
        state_backend="preprocess", preprocess_backend=backend,
        preprocess_workers=1 if isinstance(backend, str) else None,
        column_block_rows=rows, boundary_species=tuple(name.lower() for name in met.analyzed_species))


def _same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert a.tobytes() == b.tobytes()


def _compare(case, motion, rows, backend):
    first, later = StateBoundaryFrames(motion=motion), StateBoundaryFrames(motion=motion)
    baseline = _build(case, first, whole=True, backend=backend)
    second_met = replace(case[0], fields={**case[0].fields, "TT": case[0].fields["TT"] + np.float32(.5)})
    next_case = second_met, *case[1:]
    reference = _build(next_case, first, whole=True, backend=backend)
    compact = _build(next_case, later, whole=False, rows=rows, backend=backend)
    assert isinstance(compact.state, CoupledBoundaryFrame)
    for frames, result in ((first, reference), (later, compact)):
        frames.add_state(baseline.state, index=0)
        frames.add_state(result.state, index=1)
    assert first.retained_bytes == later.retained_bytes
    for side in ("west", "east", "south", "north"):
        for name in first.inventory:
            _same(first._frames[1][side][name], later._frames[1][side][name])
        if motion is not None:
            expected = first._bands[1][side]
            actual = later._bands[1][side]
            for name, band in expected[0].items():
                _same(band, actual[0][name])
            for a, b in zip(expected[1], actual[1], strict=True):
                _same(a, b)
    a, b = (seq.interval(0, (0., 3600.)) for seq in (first, later))
    assert a.end_frame_sha256 == b.end_frame_sha256
    for name in a.fields:
        for side in ("west", "east", "south", "north"):
            x, y = getattr(a.fields[name], side), getattr(b.fields[name], side)
            _same(x.value, y.value)
            _same(x.tendency, y.tendency)
    if motion is not None:
        left, right = interval_ring_motion(a), interval_ring_motion(b)
        assert left.knots.keys() == right.knots.keys()
        for key in left.knots:
            _same(left.knots[key], right.knots[key])


@pytest.mark.parametrize("rows", [None, 7])
@pytest.mark.parametrize("gfs,cloud,moved", [(False, False, False), (True, True, True),
                                               (False, True, False)])
def test_direct_perimeter_cpu(gfs, cloud, moved, rows):
    _compare(_case(53, 62, cloud=cloud, gfs=gfs),
             RingMotionPlan(9, 3000.) if moved else None, rows, "cpu")


def test_direct_full_state_for_nudging_and_small_domains():
    forcing = StateBoundaryFrames()
    for case, whole in ((_case(57, 60), True), (_case(13, 15), False)):
        result = _build(case, forcing, whole=whole)
        assert result.state.mup.shape == case[2]["HGT_M"].shape


def test_interior_bad_mass_still_refused():
    case = _case(53, 62, cloud=True)
    case[0].fields["QC"][0, 20, 24] = -1.
    with pytest.raises(ValueError, match="non-finite or negative"):
        _build(case, StateBoundaryFrames(), whole=False)


@requires_gpu
@pytest.mark.gpu
def test_direct_perimeter_cuda():
    _compare(_case(53, 62, cloud=True, gfs=True), RingMotionPlan(9, 3000.), None, "cuda")


def _projection_case(gfs, ny=53, nx=62, nsrc=8, top=100.):
    from gpuwm.ingest.grib import Era5Snapshot
    from gpuwm.static.lambert import LambertGrid

    levels = np.linspace(top, 1000., nsrc)
    lat = np.arange(28., 52.1, .25)
    lon = np.arange(-114., -79.9, .25)
    met, _, _ = _case(len(lat), len(lon), levels=levels, cloud=True, gfs=gfs)
    fields = {name: value.astype(np.float64) for name, value in met.fields.items()}
    fields["T"] = fields.pop("TT")
    fields["U"] = fields.pop("UU")[..., :-1]
    fields["V"] = fields.pop("VV")[..., :-1, :]
    fields["U10"] = fields["U10"][:, :-1]
    fields["V10"] = fields["V10"][:-1, :]
    fields["LANDSEA"] = np.broadcast_to(lon[None, :] >= -97., fields["T2"].shape).astype(float)
    fields["SEAICE"] = np.zeros_like(fields["T2"])
    fields["SST"] = np.where(fields["LANDSEA"], np.nan, fields["SKINTEMP"])
    if not gfs:
        fields["Z"] = fields.pop("GHT") * 9.81
    source = Era5Snapshot(met.valid_time, levels, lat, lon, fields,
                          analyzed_species=met.analyzed_species)
    grid = LambertGrid(40., -97., 30., 60., -95., 3000., 3000., nx + 1, ny + 1)
    _, cfg, static = _case(ny, nx, gfs=gfs)
    return source, grid, cfg, static


def _map(case, frames, compact, backend):
    from gpuwm.ingest.boundary_real import map_direct_time
    from gpuwm.ingest.horiz import interpolate_era5_to_lambert
    source, grid, cfg, static = case
    return map_direct_time(
        interpolate_era5_to_lambert, source, grid, cfg=cfg,
        forcing=frames, boundary_species=tuple(name.lower() for name in source.analyzed_species),
        compact=compact, backend=backend, workers=1 if isinstance(backend, str) else None,
        target_landmask=static["LANDMASK"] > 0.5,
        relative_humidity_convention="era5_mixed" if "D2" in source.fields else "gfs_mixed")


def _projection_compare(gfs, backend):
    from gpuwm.ingest.boundary_real import _end_pair
    case = _projection_case(gfs)
    _, _, cfg, static = case
    frames = StateBoundaryFrames(motion=RingMotionPlan(9, 3000.) if gfs else None)
    original = _map(case, frames, False, backend)
    compact = _map(case, frames, True, backend)
    assert original.fields.keys() == compact.fields.keys()
    layout = compact.boundary_targets

    def host(value):
        return value.get() if hasattr(value, "get") else value

    for name, field in original.fields.items():
        projected = compact.fields[name]
        if field.ndim == 3:
            assert projected.size < field.size
            for axis, length in ((-1, cfg.nx), (-2, cfg.ny)):
                expected = _end_pair(field, axis, length, layout.depth)
                _same(host(expected), host(layout.unpack(projected, name, axis)))
        else:
            _same(host(field), host(projected))
    for index, met in enumerate((original, compact)):
        result = _build((met, cfg, static), frames, whole=index == 0, backend=backend)
        frames.add_state(result.state, index=index)
    for side in ("west", "east", "south", "north"):
        for name in frames.inventory:
            _same(frames._frames[0][side][name], frames._frames[1][side][name])
    frames.interval(0, (0., 3600.))


@pytest.mark.parametrize("gfs", (False, True))
def test_direct_projection_cpu(gfs):
    _projection_compare(gfs, "cpu")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("gfs", (False, True))
def test_direct_projection_cuda(gfs):
    _projection_compare(gfs, "cuda")


@pytest.mark.parametrize("name,bad", [("T2", np.nan), ("PSFC", 10000.), ("TT", np.nan),
                                       ("UU", np.inf), ("V10", np.nan)])
def test_interior_bad_input_keeps_full_refusal(name, bad):
    case = _case(53, 62)
    case[0].fields[name][..., 20, 25] = bad
    frames = StateBoundaryFrames()
    with pytest.raises(ValueError) as expected:
        _build(case, frames, whole=True)
    with pytest.raises(type(expected.value)) as actual:
        _build(case, frames, whole=False)
    assert actual.value.args == expected.value.args


def test_boundary_projection_does_not_discard_invalid_source_wind():
    case = _projection_case(True)
    source = case[0]
    wind = source.fields["U"].copy()
    wind[:, len(source.latitude) // 2, len(source.longitude) // 2] = np.nan
    source = replace(source, fields={**source.fields, "U": wind})
    frames = StateBoundaryFrames()
    with pytest.raises(ValueError, match="non-finite") as expected:
        _map((source, *case[1:]), frames, False, "cpu")
    with pytest.raises(ValueError) as actual:
        _map((source, *case[1:]), frames, True, "cpu")
    assert actual.value.args == expected.value.args


@pytest.mark.parametrize("stagger", ["mass", "u", "v"])
def test_boundary_indices_include_the_outer_face_and_keep_both_corners(stagger):
    from gpuwm.ingest.boundary_real import boundary_column_indices, _end_pair

    ny, nx, depth = 17, 18, 5
    shape = ny + int(stagger == "v"), nx + int(stagger == "u")
    full = np.arange(np.prod(shape)).reshape(shape)
    index = boundary_column_indices(ny, nx, depth, stagger=stagger)
    expected = np.concatenate((_end_pair(full, -1, nx, depth).ravel(),
                               _end_pair(full, -2, ny, depth).ravel()))
    np.testing.assert_array_equal(full[index], expected)
    assert np.count_nonzero(full[index] == full[-1, -1]) == 2


@pytest.mark.parametrize("gfs", [False, True])
def test_pressure_times_parallel_blocked_and_whole(gfs):
    """All ten distinct hours, including the eight builds after the first interval."""
    from gpuwm.ingest.boundary_stream import PreparedTreeWriter
    from gpuwm.ingest.preprocess_backend import resolve_preprocess_backend

    source, grid, cfg, static = _projection_case(gfs, ny=38, nx=42)
    engine = resolve_preprocess_backend("cpu", workers=1)
    count = 10

    def series(compact, workers, rows):
        frames = StateBoundaryFrames()
        intervals = []
        surface = {}

        def build(index):
            inputs = dict(source.fields)
            inputs["T"] = inputs["T"] + index / 8.
            inputs["U"] = inputs["U"] - index / 16.
            inputs["SKINTEMP"] = inputs["SKINTEMP"] + index / 8.
            snap = replace(source, fields=inputs)
            met = _map((snap, grid, cfg, static), frames, compact and index != 0, engine)
            surface[index] = {k: v.tobytes() for k, v in met.fields.items() if v.ndim == 2}
            return met, _build((met, cfg, static), frames, whole=not compact or index == 0,
                               rows=rows, backend=engine, boundary=index != 0)

        class Sink(PreparedTreeWriter):
            def __init__(self):
                pass

            def note_build_seconds(self, seconds):
                pass

            def write_segment(self, index, interval):
                assert index == len(intervals)
                intervals.append(interval)

        _, initial = build(0)
        frames.add_state(initial.state, index=0)
        Sink().stream_forcing_times(count=count, build_forcing_time=build, forcing=frames,
                                    times=tuple(3600. * i for i in range(count)), workers=workers)
        return initial, intervals, surface

    expected, reference, surface = series(False, 1, None)
    for workers, rows in ((1, None), (8, 7)):
        actual, intervals, mapped = series(True, workers, rows)
        assert mapped == surface
        for x, y in ((expected, actual), (expected.state, actual.state), (expected.base, actual.base)):
            for name, value in vars(x).items():
                if isinstance(value, np.ndarray):
                    _same(value, getattr(y, name))
        assert len(reference) == len(intervals) == count - 1
        for before, after in zip(reference, intervals, strict=True):
            assert before.end_frame_sha256 == after.end_frame_sha256
            assert before.fields.keys() == after.fields.keys()
            for name in before.fields:
                for side in ("west", "east", "south", "north"):
                    a, b = getattr(before.fields[name], side), getattr(after.fields[name], side)
                    _same(a.value, b.value)
                    _same(a.tendency, b.tendency)


def _met_em_time(case, *, whole=False, **statics):
    """One later met_em time as `gpuwm run --met-em` prepares it: its edges, or ``None`` for the whole-domain way."""
    from gpuwm.metem_forecast import later_edges

    met, cfg, static = case
    # metgrid gives each analyzed water mass a surface level of its own.
    met = replace(met, fields={**met.fields, **{name + "_SFC": met.fields[name][0] * np.float32(.5) for name in met.analyzed_species}})
    source = SimpleNamespace(snapshot=met, terrain=static["HGT_M"], source_orography=static["HGT_M"] - 20.,
                             statics={name: value for name, value in {**static, **statics}.items() if value is not None})
    coord = make_vertical_coord(cfg.nz, hybrid_opt=cfg.hybrid_opt, etac=cfg.etac,
                                eta_levels=np.linspace(1., 0., cfg.nz + 1))
    ny, nx = static["HGT_M"].shape
    grid = {"XLAT_M": np.linspace(30., 40., ny * nx).reshape(ny, nx),
            "XLONG_M": np.linspace(-100., -90., ny * nx).reshape(ny, nx)}
    frames = StateBoundaryFrames(motion=RingMotionPlan(9, 3000.) if met.analyzed_species else None)
    species = tuple(name.lower() for name in met.analyzed_species)
    options = dict(grid=grid, source_orography=source.source_orography, p_top=10000., boundary_only=True,
                   boundary_species=species, preprocess_backend="cpu", state_backend="preprocess",
                   sfcp_to_sfcp=True, use_sh_qv=False, analyzed_species=met.analyzed_species,
                   analyzed_surface_fields=met.analyzed_species, analyzed_number_fields=())
    if not whole:
        result = later_edges(initialize_real, source, cfg, coord, frames, options)
        if result is None:
            return None
    else:
        result = initialize_real(met, cfg, coord, source.terrain, landmask=static["LANDMASK"], **options)
        result.state.set_map_coriolis(*(static[name] for name in ("MAPFAC_M", "MAPFAC_U", "MAPFAC_V", "F", "E")),
                                      sina=static["SINALPHA"], cosa=static["COSALPHA"])
    frames.add_state(result.state, index=1)
    return result.state, frames


@pytest.mark.parametrize("mp", (8, 28))
@pytest.mark.parametrize("cloud", (False, True))
def test_a_later_met_em_time_gives_the_same_edges_from_the_columns_near_them(cloud, mp):
    case = _case(53, 62, cloud=cloud, mp=mp)
    narrow, frames = _met_em_time(case)
    whole, expected = _met_em_time(case, whole=True)
    assert isinstance(narrow, CoupledBoundaryFrame) and whole.mup.shape == (53, 62)
    for side in ("west", "east", "south", "north"):
        for name in expected.inventory:
            _same(expected._frames[1][side][name], frames._frames[1][side][name])
        if cloud:
            for name, band in expected._bands[1][side][0].items():
                _same(band, frames._bands[1][side][0][name])


def test_a_later_met_em_time_out_of_the_ordinary_is_prepared_whole():
    case = _case(53, 62)
    holed = case[2]["MAPFAC_M"].copy()
    holed[20, 20] = np.nan
    assert _met_em_time(case, LANDMASK=None) is None
    assert _met_em_time(case, MAPFAC_M=holed) is None
    # Pressure that varies along a level comes as a field of its own and needs every column.
    met = case[0]
    levels = met.levels_hpa.astype(np.float32)[:, None, None] * 100.
    pressure = np.broadcast_to(levels, met.fields["TT"].shape) + np.arange(62, dtype=np.float32)
    hybrid = replace(met, fields={**met.fields, "PRES": pressure})
    from gpuwm.ingest.boundary_real import _can_pack
    assert _can_pack(met, case[1], 6) and not _can_pack(hybrid, case[1], 6)
