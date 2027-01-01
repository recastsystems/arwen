"""A downscaled child's columns, its boundary winds and its handed-over numbers, made in Rust: every value equals the
NumPy statements the entries replaced (tests/numpy_references.py), bit for bit."""
from types import SimpleNamespace

import numpy as np
import pytest

import numpy_references as ref
from gpuwm.core import constants as c
from gpuwm.core.grid import finalize_vertical_coord, make_vertical_coord
from gpuwm.ingest import handover_numbers as hn, host_arrays

NZ, NY, NX = 40, 57, 73


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _numpy_has_its_own_logarithm():
    """On a processor with AVX-512 numpy takes log and power from its vector library, whose last digits are not libm's."""
    from numpy._core._multiarray_umath import __cpu_features__ as features
    return any(features.get(name) for name in ("AVX512_SKX", "X86_V4"))


def _columns(rng, dtype=np.float32):
    coord = make_vertical_coord(NZ, hybrid_opt=2, etac=0.2)
    finalize_vertical_coord(coord, 5000.0)
    ground = np.clip(rng.normal(900.0, 700.0, (NY, NX)), 0.0, None)
    child = ground + rng.normal(0.0, 150.0, ground.shape)
    child[:4], child[-4:] = ground[:4], ground[-4:]
    theta = (np.linspace(-15, 120, NZ)[:, None, None] + rng.normal(0, 2, (NZ, NY, NX))).astype(dtype)
    vapour = (np.linspace(0.016, 1e-6, NZ)[:, None, None] * rng.uniform(0.2, 1, (NZ, NY, NX))).astype(dtype)
    return coord, ground, child, theta, vapour, rng.normal(0, 400, (NY, NX)).astype(dtype)


@pytest.mark.parametrize("option", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_column_rebalanced_on_the_childs_terrain(option, dtype):
    from gpuwm.offline_child_geography import rebalance_to_child_terrain
    coord, ground, child, theta, vapour, mass = _columns(np.random.default_rng(1), dtype)
    for terrain in (child, ground):
        given = dict(theta=theta, mu=mass, qv=vapour, coord=coord, p_top=5000.0, terrain_interpolated=ground,
                     terrain_child=terrain, base_temp=290.0, hypsometric_opt=option)
        got, want = rebalance_to_child_terrain(**given), ref.rebalance_to_child_terrain(**given)
        for name in ("theta", "p", "ph", "alt", "psfc", "theta_shift"):
            assert _same(getattr(got, name), getattr(want, name)), name
        for name in ("mub", "pb", "alb", "thb", "phb", "terrain_z"):
            assert _same(getattr(got.base, name), getattr(want.base, name)), name
    rise, drop, mean, before, after = host_arrays.terrain_change(ground, child)
    change = child - ground
    assert (rise, drop, mean, before, after) == (change.max(), -change.min(), np.mean(np.abs(change)), ground.max(),
                                                 child.max())


@pytest.mark.parametrize("option", [1, 2])
def test_the_base_a_pressure_and_a_geopotential_imply(option):
    from gpuwm.ingest.real import _make_real_base_serial
    coord, ground, *_ = _columns(np.random.default_rng(2))
    base = _make_real_base_serial(coord, ground, 5000.0, 290.0, option)
    given = [np.asarray(value, np.float32).astype(np.float64) for value in (base.mub, base.pb, base.phb)]
    constants, cfg = (5000.0, c.RD, c.P0, c.RCP), SimpleNamespace(hypsometric_opt=option)
    alb, thb, wrong = host_arrays.base_from_columns(*given, coord, constants, option)
    want = ref.base_from_columns(*given, coord, 5000.0, cfg)
    assert wrong == 0 and _same(alb, want[0]) and _same(thb, want[1])
    for n, (at, value, code) in enumerate(((0, -9e4, 1), (2, 0.0, 2), (1, -5.0, 3))):
        broken = [value.copy() for value in given]
        broken[at][(0, 0) if at == 0 else (3, 0, 0)] = value
        assert host_arrays.base_from_columns(*broken, coord, constants, option)[2] == code
        with pytest.raises(ValueError):
            ref.base_from_columns(*broken, coord, 5000.0, cfg)


@pytest.mark.parametrize("moist", [0, 1])
def test_a_boundary_frame_coupled_with_the_childs_mass(moist):
    rng = np.random.default_rng(3)
    coord = _columns(rng)[0]
    coeffs = {name: getattr(coord, name) for name in ("c1h", "c2h", "c1f", "c2f")}

    def f32(*shape):
        return rng.normal(1.0, 8.0, shape).astype(np.float32)

    fields = {"MU": 300 * f32(NY, NX), "MUB": rng.uniform(6e4, 9.5e4, (NY, NX)), "U": f32(NZ, NY, NX + 1),
              "V": f32(NZ, NY + 1, NX), "W": f32(NZ + 1, NY, NX), "T": f32(NZ, NY, NX), "THM": f32(NZ, NY, NX),
              "PH": 90 * f32(NZ + 1, NY, NX), "MAPFAC_U": 1 + f32(NY, NX + 1) / 500,
              "MAPFAC_V": 1 + f32(NY + 1, NX) / 500, "MAPFAC_M": 1 + f32(NY, NX) / 500}
    species = {"qv": f32(NZ, NY, NX) / 900, "nr": 1e4 * f32(NZ, NY, NX)}
    want = ref.couple_boundary_frame(coeffs, fields, species, SimpleNamespace(use_theta_m=moist))
    total = host_arrays.sum_fields([fields["MUB"], fields["MU"]])
    half, full = (coeffs["c1h"], coeffs["c2h"]), (coeffs["c1f"], coeffs["c2f"])
    got = {"u": host_arrays.couple(fields["U"], *half, host_arrays.face_mass(total, 1), fields["MAPFAC_U"]),
           "v": host_arrays.couple(fields["V"], *half, host_arrays.face_mass(total, 0), fields["MAPFAC_V"]),
           "w": host_arrays.couple(fields["W"], *full, total, fields["MAPFAC_M"]),
           "theta": host_arrays.couple(fields["THM" if moist else "T"], *half, total),
           "phi": host_arrays.couple(fields["PH"], *full, total), "mu": fields["MU"][None],
           **{name: host_arrays.couple(value, *half, total) for name, value in species.items()}}
    assert set(got) == set(want) and all(_same(got[name], want[name]) for name in want)


def test_moist_and_dry_potential_temperature():
    rng = np.random.default_rng(4)
    theta, vapour = rng.normal(10, 30, (9, 40, 50)).astype("f4"), rng.uniform(0, 0.02, (9, 40, 50)).astype("f4")
    factor = np.float32(1.0) + np.float32(c.RVOVRD) * vapour
    assert _same(host_arrays.moist_theta(theta, vapour, c.RVOVRD, moist=True),
                 (theta + np.float32(300.0)) * factor - np.float32(300.0))
    assert _same(host_arrays.moist_theta(theta, vapour, c.RVOVRD, moist=False),
                 (theta + np.float32(300.0)) / factor - np.float32(300.0))


@pytest.mark.parametrize("kind", [np.float32, np.float64])
@pytest.mark.parametrize("maps,phi", [(True, True), (False, False)])
def test_the_winds_of_a_domains_boundary_tables(kind, maps, phi):
    from gpuwm.ingest.lateral_bc import FieldBoundary, SideBoundary
    from gpuwm.terrain_clock import BoundaryGeometry, BoundaryWinds
    from gpuwm.terrain_clock_local import boundary_column_band
    rng = np.random.default_rng(5)
    coord, ground, *_ = _columns(rng)
    width = 9
    levels = {"u": (NZ, NY, NX + 1), "v": (NZ, NY + 1, NX), "mu": (1, NY, NX), "phi": (NZ + 1, NY, NX)}
    size = {"u": 2e6, "v": 2e6, "mu": 500.0, "phi": 3e6}

    def table(name):
        nz, ny, nx = levels[name]
        sides = {side: SideBoundary(*((rng.normal(0, size[name], shape) * scale).astype(kind) for scale in (1, 1e-4)))
                 for side, shape in (("west", (nz, ny, width)), ("east", (nz, ny, width)),
                                     ("south", (nz, width, nx)), ("north", (nz, width, nx)))}
        return FieldBoundary(**sides)

    fields = {name: table(name) for name in levels if phi or name != "phi"}
    height = np.linspace(0, 1.6e5, NZ + 1)[:, None, None] + 9.81 * ground
    geometry = BoundaryGeometry(
        mub=rng.uniform(6e4, 9.5e4, (NY, NX)).astype(kind), phb=height.astype(kind),
        **{name: getattr(coord, name) for name in ("c1h", "c2h", "c1f", "c2f")},
        msfu=rng.uniform(0.95, 1.05, (NY, NX + 1)).astype(kind) if maps else None,
        msfv=rng.uniform(0.95, 1.05, (NY + 1, NX)).astype(kind) if maps else None)
    winds = BoundaryWinds("test", SimpleNamespace(intervals=[]), geometry, 3600.0)
    tops = 9.81 * ground / 9.81 + rng.uniform(0, 3000, ground.shape)
    best = np.full(tops.shape, -np.inf)
    for side in ("west", "east", "south", "north"):
        got, want = winds._side_winds(fields, side, 1800.0), ref.side_winds(winds, fields, side, 1800.0)
        assert all(_same(a, b) for a, b in zip(got[:3], want[:3]))
        jj, ii = want[3:]
        speed = np.hypot(want[0], want[1])
        assert got[3] == (ii if side in ("west", "east") else jj).min()
        for crest in (0.0, 2500.0, 1e9):
            assert winds._side(fields, side, 1800.0, crest) == ref._strongest(speed, want[2], crest)
        both = np.abs(want[0]) + np.abs(want[1])
        assert host_arrays.side_jet(*got[:2]) == both.max()
        under = np.concatenate([np.ones((1, *jj.shape), bool), want[2][:-1] < tops[jj, ii][None]])
        np.maximum.at(best, (jj.ravel(), ii.ravel()), np.where(under, speed, -np.inf).max(axis=0).ravel())
    interval = SimpleNamespace(fields=fields, start_seconds=1800.0, end_seconds=1800.0)
    moved = BoundaryWinds("test", SimpleNamespace(intervals=[interval]), geometry, 1800.0)
    object.__setattr__(moved, "instants", lambda: [(interval, 1800.0, 1800.0)])
    assert _same(boundary_column_band(moved, tops), np.where(np.isfinite(best), best, np.nan))


def _handover(rng, mp):
    shape = (NZ, NY, NX)
    theta = (np.linspace(-10, 60, NZ)[:, None, None] + rng.normal(0, 4, shape)).astype("f4")
    base = np.broadcast_to(np.linspace(9.8e4, 2e4, NZ)[:, None, None], shape).copy()
    pressure, vapour = rng.normal(0, 300, shape).astype("f4"), rng.uniform(0, 0.015, shape).astype("f4")
    masses, numbers = {}, {}
    for mass, number in hn._closure_pairs(mp):
        q = 10.0 ** rng.uniform(-9, -2.5, shape) * (rng.random(shape) < 0.4)
        q[rng.random(shape) < 0.01] = 1e-45
        masses[mass] = q.astype("f4")
        n = 10.0 ** rng.uniform(-8, 8, shape) * (rng.random(shape) < 0.6)
        numbers[number] = n.astype("f4")
    if mp in (38, 900):
        numbers["qvolg" if mp == 38 else "volg"] = np.zeros(shape, "f4")
    air = hn.CellAir(theta=theta, offset=300.0, pressure=pressure, base=base, vapour=vapour)
    return masses, numbers, air, (10 ** rng.uniform(6, 10, shape)).astype("f4"), np.where(
        rng.random((1, NY, NX)) < 0.5, 1.0, 2.0).astype("f4")


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("mp", [8, 28, 10, 11, 40, 38, 900])
def test_handed_over_numbers(mp, bound):
    masses, numbers, air, aerosol, land = _handover(np.random.default_rng(mp), mp)
    old = {name: value.copy() for name, value in numbers.items()}
    shape = next(iter(masses.values())).shape
    more = dict(rimed=1, nwfa=aerosol if mp == 28 else None, xland=land, bound_thompson=bound)
    got = hn.close_numbers(mp, masses, numbers, air=air, **more)
    # callables send the closure through the statements the card runs
    want = hn.close_numbers(mp, masses, old, rho=lambda idx: air.density_at(idx, shape),
                            temperature=lambda idx: air.temperature_at(idx, shape), **more)
    assert got == want and got["cells_total"] > 1000
    assert all(_same(numbers[name], old[name]) for name in old)


def test_a_broken_moment_above_the_floor_refuses_the_child():
    masses, numbers, air, *_ = _handover(np.random.default_rng(6), 8)
    masses["qr"][3, 3, 3], numbers["nr"][3, 3, 3], air.theta[3, 3, 3] = 1e-4, 0.0, np.nan
    air.pressure[3, 3, 3] = np.nan
    with pytest.raises(FloatingPointError, match="nr closure produced a non-finite"):
        hn.close_numbers(8, masses, numbers, air=air)


def test_whole_blocks_and_a_grids_span():
    rng = np.random.default_rng(7)
    a = np.asfortranarray(rng.random((9, 30, 41)))
    b = a.copy(order="F")
    assert host_arrays.same_bytes(a, b)
    b[8, 29, 40] = np.nextafter(b[8, 29, 40], 2)
    assert not host_arrays.same_bytes(a, b)
    for value in (a, a[:, :, 3], np.arange(7, dtype=np.int16), np.ones((0, 3)), np.float32(3.0), a[::2]):
        copy = host_arrays.duplicate(value)
        assert _same(copy, np.array(value, copy=True, order="K")) and copy.strides == np.array(value, copy=True, order="K").strides
        assert not np.shares_memory(copy, value)
    f = rng.random((50, 60)).astype("f4")
    gone = f.copy()
    gone[1, 1] = np.nan
    assert host_arrays.same_values(f, f.copy()) and not host_arrays.same_values(gone, gone)
    assert host_arrays.same_values(np.zeros(3), -np.zeros(3)) and not host_arrays.same_values(f, f[:-1])
    lat, lon = rng.uniform(-80, 80, (50, 60)).astype("f4"), rng.uniform(150, 210, (50, 60)).astype("f4")
    lon = np.where(lon > 180, lon - 360, lon).astype("f4")
    y, x = lat.astype(np.float64), lon.astype(np.float64)
    x = (x - float(x.flat[0]) + 180.0) % 360.0 - 180.0 + float(x.flat[0])
    assert host_arrays.coordinate_span(lat, lon) == (y.min(), y.max(), x.min(), x.max())


@pytest.mark.parametrize("levels", [2, 3, 41])
def test_the_base_geopotential_the_card_takes(levels):
    rng = np.random.default_rng(8)
    phb = np.cumsum(rng.uniform(300, 4000, (levels, 30, 40)), axis=0)
    stored, residual, snapshot, least = host_arrays.geopotential_parts(phb, c.G)
    want = phb.astype(np.float32)
    assert _same(stored, want) and _same(snapshot, phb) and snapshot is not phb
    assert _same(residual, (np.diff(phb, axis=0) - np.diff(want, axis=0).astype(np.float64)).astype(np.float32))
    half = 0.5 * (phb[:-1] + phb[1:]) / c.G
    assert least == (float(np.diff(half, axis=0).min()) if levels > 2 else None)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("planes", [(False, False), (True, False), (False, True), (True, True)])
def test_a_masked_surface_field_on_a_childs_columns(dtype, planes):
    from gpuwm.core.nest_interp import interp_mask_field, mask_donor_index
    rng = np.random.default_rng(9)
    parent = np.where(rng.random((24, 31)) < 0.35, 17, 5)
    parent[:7] = 17
    child = np.where(rng.random((45, 54)) < 0.4, 17, 9).astype(np.float32)
    land, lake = planes
    masks = {"child_land": rng.random(child.shape) < 0.5, "parent_land": rng.random(parent.shape) < 0.7} if land else {}
    if lake:
        masks |= {"child_lake": rng.random(child.shape) < 0.2, "parent_water": rng.random(parent.shape) < 0.5}
    where = dict(nri=3, nrj=3, i_parent_start=4, j_parent_start=5)
    ci, dx = mask_donor_index(54, 3, 4)
    cj, dy = mask_donor_index(45, 3, 5)
    for field in (rng.normal(285, 9, (4, 24, 31)).astype(dtype), rng.normal(285, 9, (24, 31)).astype(dtype)):
        got = interp_mask_field(field, child_landuse=child, parent_landuse=parent, flag_category=17, **where, **masks)
        want = ref.interp_mask_columns(field, ci, dx, cj, dy, parent, child, 17, **masks)
        assert _same(got[0], want[0]) and got[1] == want[1]
        assert min(got[1].values()) > 0
    window = (slice(0, 9), slice(3, 40))
    part = interp_mask_field(field, child_landuse=child, parent_landuse=parent, flag_category=17, window=window, **where,
                             **masks)
    assert _same(part[0], got[0][window])


def test_sums_of_host_fields():
    rng = np.random.default_rng(10)
    a, b = rng.normal(300, 9, (12, 40, 50)).astype("f4"), rng.normal(0, 9, (12, 40, 50)).astype("f4")
    three = np.float32(300.0)
    for got, want in ((host_arrays.plus(a, b), a + b), (host_arrays.less(a, b), a - b),
                      (host_arrays.plus(a, three), a + three), (host_arrays.less(a, three), a - three)):
        assert _same(got, want)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("names", [("Z", "SOILGEO"), ("HGT", "SOILHGT"), ("HGT", None)])
def test_the_winds_of_a_decoded_forcing(dtype, names):
    from datetime import datetime, timedelta
    from gpuwm.terrain_clock import SnapshotWinds
    rng = np.random.default_rng(11)
    levels = np.array([500, 1000, 850, 700, 925, 300], dtype=float)
    lat, lon = np.linspace(55, 25, 61), np.linspace(230, 300, 141)
    ground = np.clip(rng.normal(600, 900, (61, 141)), 0, None)
    metres = np.sort(rng.uniform(100, 11000, (6, 61, 141)), axis=0)[np.argsort(np.argsort(-levels))]
    scale = 9.81 if names[0] == "Z" else 1.0
    snapshots = []
    for hour in (0, 3):
        fields = {"U": rng.normal(0, 20, metres.shape), "V": rng.normal(0, 20, metres.shape), names[0]: metres * scale}
        if names[1]:
            fields[names[1]] = ground * scale
        snapshots.append(SimpleNamespace(
            fields={name: value.astype(dtype) for name, value in fields.items()}, latitude=lat, longitude=lon,
            levels_hpa=levels, valid_time=datetime(2024, 5, 21) + timedelta(hours=hour), projection=None))
    y, x = np.meshgrid(np.linspace(38, 44, 47), np.linspace(-98, -88, 59), indexing="ij")
    winds = SnapshotWinds("test", tuple(snapshots), y, x, datetime(2024, 5, 21))
    tops = rng.uniform(0, 6000, y.shape)
    assert _same(winds.column_band(tops), ref.forcing_column_band(winds, tops))
    for crest in (0.0, 3000.0, 1e9):
        got = winds.strongest(crest)
        assert got == ref.forcing_strongest(winds, crest) and got[0] > 20


# ------------------------------------------------------ category fractions, donors, RUC's cold start

def _fractions(rng, levels, shape, dtype=np.float64):
    raw = rng.random((levels, *shape)) ** 6
    return (raw / raw.sum(axis=0)).astype(dtype)


def test_the_nearest_donor_of_every_cell():
    rng = np.random.default_rng(12)
    for shape, share in (((41, 57), 0.01), ((30, 22), 0.5), ((1, 40), 0.1), ((40, 1), 0.1)):
        valid = rng.random(shape) < share
        valid[0, 0] = True
        for got, want in zip(host_arrays.nearest_donors(valid), ref.nearest_donors(valid)):
            assert _same(got, want)
    assert host_arrays.nearest_donors(np.zeros((3, 4), bool)) is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_land_mask_and_land_index(dtype):
    from gpuwm.static.build import dominant_category, landmask_from_landusef, lu_index_from_landusef
    rng = np.random.default_rng(13)
    luf = _fractions(rng, 21, (44, 51), dtype)
    luf[:, :9] = 0
    luf[16, :9], luf[20, :9] = rng.random((2, 9, 51)).astype(dtype)
    luf[16, 0, :5], luf[20, 0, :5] = 0.5, 0.5
    luf[3, 20, 7], luf[:, 30, 8] = np.nan, 0
    for lake in (21, None):
        mask = landmask_from_landusef(luf, 17, lake)
        assert _same(mask, ref.landmask_from_landusef(luf, 17, lake)) and 0 < mask.mean() < 1
        assert _same(lu_index_from_landusef(luf, mask, 17, lake), ref.lu_index_from_landusef(luf, mask, 17, lake))
    assert _same(dominant_category(luf), ref.dominant_category(luf))


def test_soil_fractions_on_land():
    rng = np.random.default_rng(14)
    shape = (64, 71)
    fractions, landmask = _fractions(rng, 16, shape), (rng.random(shape) < 0.7).astype(float)
    fractions[:, rng.random(shape) < 0.05] = np.nan
    fractions[:, rng.random(shape) < 0.05] = 0
    wet = rng.random(shape) < 0.2
    fractions[:, wet], fractions[13, wet] = 0.01, 0.9
    fallback, mine, theirs = _fractions(rng, 16, shape), fractions.copy(), fractions.copy()
    fallback[:, :20], fallback[13, :20] = 0, 1
    missing = host_arrays.soil_columns_missing(mine, landmask != 0, 13)
    dominant, filled = host_arrays.soil_columns_finish(mine, landmask != 0, 13, missing, fallback)
    want = ref.soil_on_land(theirs, landmask, fallback)
    assert _same(missing, want[0]) and filled == want[1] > 100 and missing.sum() > 100
    assert _same(dominant, want[2]) and _same(mine, theirs)


@pytest.mark.parametrize("fractional", [True, False])
def test_real_exes_edits_of_category_fractions(fractional):
    from gpuwm.core.noah_mosaic import real_exe_landusef
    rng = np.random.default_rng(15)
    shape = (40, 52)
    luf = _fractions(rng, 21, shape, np.float32)
    luf[:, :12], one = 0, np.float32(1) / np.float32(7)
    sevenths = rng.integers(0, 8, (12, 52)).astype(np.float32)
    luf[16, :12], luf[20, :12] = sevenths * one, (np.float32(7) - sevenths) * one
    land, ice = rng.random(shape).astype("f4"), (rng.random(shape) * (rng.random(shape) < 0.4)).astype("f4")
    for lake in (21, -1):
        names = dict(landmask=land, xice=ice, iswater=17, islake=lake, isice=15, fractional_seaice=fractional)
        got = real_exe_landusef(luf, **names)
        assert _same(got, ref.real_exe_landusef(luf, **names)) and not np.array_equal(got, luf)
    assert host_arrays.real_fractions(luf[:9], land, ice, frozen=16, least=0.5) is None


def test_the_checks_of_prepared_statics():
    from gpuwm.native_wrf_contract import require_land_terrain
    rng = np.random.default_rng(16)
    for dtype in (np.float32, np.float64):
        fractions = _fractions(rng, 21, (30, 40), dtype)
        far = host_arrays.fraction_sums_off(fractions)
        assert far == np.abs(fractions.sum(axis=0) - 1.0, dtype=np.float64).max() < 2e-6
        fractions[4, 7, 7] += 0.01
        assert 0.0099 < host_arrays.fraction_sums_off(fractions) < 0.0101
        fractions[4, 7, 7] = np.nan
        assert host_arrays.fraction_sums_off(fractions) == np.inf
    land, height = np.zeros((9, 9)), np.zeros((9, 9))
    land[2:4, 2:4] = 1
    assert host_arrays.land_heights(height, land) == (4, 0, 0)
    require_land_terrain(height, land)
    land[5:8, 5:8] = 1
    assert host_arrays.land_heights(height, land) == (13, 0, 1)
    with pytest.raises(ValueError, match="1 of its 13 land cell"):
        require_land_terrain(height, land)
    height[2, 2] = 5
    require_land_terrain(height, land)


# ---------------------------------------------------------------------- a child on its own ladder

def _ladders(rng, shape, ns, nd):
    mass = rng.uniform(5.2e4, 9.6e4, shape)
    def edges(layers, shared=()):
        inner = np.unique(np.concatenate([np.sort(rng.uniform(0.02, 0.98, layers - 1 - len(shared))), shared]))
        return mass[None] * np.concatenate([[1.0], inner[::-1], [0.0]]).reshape((-1,) + (1,) * len(shape))
    source = edges(ns)
    return source, edges(nd, (source / mass)[(3, 7, 8), 0, 0]), mass


@pytest.mark.parametrize("sizes", [(20, 47), (47, 20), (20, 20), (2, 9)])
def test_a_field_moved_between_two_ladders(sizes):
    from gpuwm import vertical_remap as vr
    rng = np.random.default_rng(17)
    ns, nd = sizes
    source, target, _ = _ladders(rng, (13, 17), max(ns, 9), nd) if ns > 2 else (
        *(np.broadcast_to(np.linspace(9e4, 0, n + 1)[:, None, None], (n + 1, 13, 17)).copy() for n in sizes), None)
    ns, nd = source.shape[0] - 1, target.shape[0] - 1
    layers, faces = rng.normal(0, 20, (ns, 13, 17)), rng.normal(0, 2, (ns + 1, 13, 17))
    layers[1:3, 4] = 7.0
    for linear in (False, True):
        for to in (target, source):
            got = vr.remap_layer_means(source, layers, to, linear=linear)
            assert _same(got, ref.remap_layer_means(source, layers, to, linear=linear))
    assert _same(vr.remap_interface_values(source, faces, target), ref.remap_interface_values(source, faces, target))
    assert vr.remap_receipt("t", source, layers, target, got := vr.remap_layer_means(source, layers, target)) \
        == ref.remap_receipt("t", source, layers, target, got)
    phi = np.cumsum(rng.uniform(100, 900, (ns + 1, 13, 17)), axis=0)
    alt = vr.geopotential_thickness_per_mass(phi, source)
    assert _same(alt, ref.geopotential_thickness_per_mass(phi, source))
    assert _same(vr.rebuild_geopotential(phi[0], alt, source), ref.rebuild_geopotential(phi[0], alt, source))


@pytest.mark.parametrize("hypsometric", [1, 2])
@pytest.mark.parametrize("moist", [True, False])
def test_the_geopotential_of_a_child_on_its_own_ladder(hypsometric, moist):
    from gpuwm.offline_child import _balanced_child_geopotential
    rng = np.random.default_rng(18)
    shape, parent, child = (15, 21), np.linspace(1, 0, 31) ** 1.2, np.linspace(1, 0, 46) ** 1.3
    def side(n):
        return (290 + np.sort(rng.uniform(0, 160, (n, *shape)), axis=0), rng.uniform(0, 0.02, (n, *shape)),
                rng.uniform(0, 0.03, (n, *shape)))
    (tp, qp, wp), (tc, qc, wc) = side(30), side(45)
    phi = np.concatenate([np.full((1, *shape), 900.0), 900 + np.cumsum(rng.uniform(3000, 6000, (30, *shape)), axis=0)])
    names = dict(mu=rng.uniform(6e4, 9.4e4, shape), parent_znw=parent, child_znw=child, theta_parent=tp, theta_child=tc,
                 qv_parent=0.0 if moist else qp, qv_child=0.0 if moist else qc, water_parent=wp, water_child=wc,
                 hybrid_opt=2, etac=0.2, p_top=5000.0, hypsometric_opt=hypsometric)
    for got, want in zip(_balanced_child_geopotential(phi, **names), ref._balanced_child_geopotential(phi, **names)):
        assert np.isfinite(got).all()
        if _numpy_has_its_own_logarithm():
            np.testing.assert_allclose(got, want, rtol=1e-12)
        else:
            assert _same(got, want)


def test_the_small_f64_steps_of_a_ladder():
    from gpuwm.core.grid import compute_hybrid_coeffs
    rng = np.random.default_rng(19)
    a, b, mass = rng.normal(0, 1, 9), rng.normal(0, 99, 9), rng.uniform(5e4, 9e4, (12, 13))
    field, q = rng.normal(300, 9, (9, 12, 13)), rng.uniform(0, 0.02, (9, 12, 13))
    weight = a[:, None, None] * mass[None] + b[:, None, None]
    got, thinnest = host_arrays.ladder(a, b, mass)
    assert _same(got, weight) and thinnest == (weight[:-1] - weight[1:]).min()
    assert _same(host_arrays.ladder(a, b, mass, top=5000.0)[0], weight + 5000.0)
    assert _same(host_arrays.weigh(field, a, b, mass), field * weight)
    assert _same(host_arrays.weigh(field, a, b, mass, divide=True), field / weight)
    assert _same(host_arrays.plus(field, q), field + q) and _same(host_arrays.less(field, 300.0), field - 300.0)
    assert _same(host_arrays.dry_theta(field, q, 1.6), field / (1.0 + 1.6 * q) - 300.0)
