"""Moving nests from WRF's own files: the ground they reach (gpuwm.static.wrf_ground) and its option."""
from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import ConfigurationRefused
from gpuwm.static import wrf_ground as wg
from gpuwm.static.lambert import LambertGrid

TABLE = {"MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "ISWATER": 17, "ISLAKE": 21, "ISICE": 15, "ISOILWATER": 14}
RATIO, PNX, PNY, NX, NY, START_I, START_J = 3, 30, 28, 27, 24, 9, 10


def _ground(nx, ny, *, shift=0.0, water=()):
    """geogrid's fields on ``ny`` x ``nx`` cells: rolling land, a water block, monthly plants."""
    y, x = np.mgrid[0:ny, 0:nx].astype(float)
    use = 1.0 + (3 * x + 5 * y) % 12
    for rows, columns in water:
        use[rows, columns] = 17.0
    land = (use != 17.0).astype(float)
    shares = np.zeros((21, ny, nx))
    np.put_along_axis(shares, use.astype(int)[None] - 1, 1.0, axis=0)
    soil = np.where(land > 0, 1.0 + (x + y) % 12, 14.0)
    soils = np.zeros((16, ny, nx))
    np.put_along_axis(soils, soil.astype(int)[None] - 1, 1.0, axis=0)
    months = np.arange(12.0)[:, None, None]
    green = np.where(land > 0, 0.2 + 0.02 * months + 0.001 * x, 0.0)
    return {"HGT_M": 300.0 + shift + 2.0 * x + 3.0 * y, "LU_INDEX": use, "LANDMASK": land,
            "LAKEMASK": np.zeros((ny, nx)), "SCT_DOM": soil, "SCB_DOM": soil, "LANDUSEF": shares, "SOILCTOP": soils,
            "SOILCBOT": soils, "GREENFRAC": green, "LAI12M": 10.0 * green, "ALBEDO12M": 10.0 + green,
            "SNOALB": 60.0 + x, "SOILTEMP": np.where(land > 0, 288.0, 0.0), "TMN": 286.0 + 0.1 * x}


def _domain(grid_id, parent_id, i, j, ratio, nx, ny, dx):
    return SimpleNamespace(
        grid_id=grid_id, parent_id=parent_id, i_parent_start=i, j_parent_start=j, parent_grid_ratio=ratio,
        blend_width=3, follow=None, spawn=None,
        run=SimpleNamespace(nx=nx, ny=ny, dx=dx, dt=15.0, spec_bdy_width=5, use_adaptive_time_step=False))


def _experiment(moves=((300.0, 1, 0), (600.0, 1, 1), (900.0, 0, 1))):
    rows = tuple(SimpleNamespace(at_seconds=at, di_parent_cells=di, dj_parent_cells=dj) for at, di, dj in moves)
    relocation = SimpleNamespace(enabled=bool(rows), grid_id=2 if rows else None, follow=None, moves=rows,
                                 containment=None, max_move_parent_cells=1)
    domains = (_domain(1, 0, 1, 1, 1, PNX, PNY, 3000.0), _domain(2, 1, START_I, START_J, RATIO, NX, NY, 1000.0))
    return SimpleNamespace(domains=domains, run_seconds=1200.0, relocation=relocation, root=domains[0],
                           start_time=datetime(2023, 3, 31, 19))


def _parent():
    return _ground(PNX, PNY, water=((slice(8, 13), slice(16, 23)),))


def _nest():
    """The nest's own file: finer ground than the parent's, 40 m higher."""
    return _ground(NX, NY, shift=40.0, water=((slice(3, 6), slice(4, 9)),))


def _corridor(fine=None, parent=None, own=None):
    moving = wg.MovingGround(_experiment(), fine=fine)
    parent, own = parent or _parent(), own or _nest()
    own = {**own, "HGT_M": moving.start_terrain(2, own["HGT_M"], parent["HGT_M"])}
    corridors, receipt = moving.corridors({1: parent, 2: own}, {1: TABLE, 2: TABLE})
    return moving, own, corridors[2], receipt


def _on(parent, x0=0, y0=0, nx=PNX * RATIO, ny=PNY * RATIO):
    return wg.on_child_cells(parent, ratio=RATIO, x0=x0, y0=y0, nx=nx, ny=ny, landuse=TABLE)


def test_new_ground_is_the_parents_with_the_registrys_interpolators():
    parent = _parent()
    got = _on(parent)
    cells = np.ix_(np.arange(PNY).repeat(RATIO), np.arange(PNX).repeat(RATIO))
    for name in ("LU_INDEX", "LANDMASK", "SCT_DOM", "LAKEMASK"):
        np.testing.assert_array_equal(got[name], parent[name][cells])
    # SINT follows a plane exactly where its stencil lies inside the parent.
    y, x = np.mgrid[0:PNY * RATIO, 0:PNX * RATIO]
    plane = 300.0 + 2.0 * ((x + 0.5) / RATIO - 0.5) + 3.0 * ((y + 0.5) / RATIO - 0.5)
    inner = (slice(9, -9), slice(9, -9))
    np.testing.assert_allclose(got["HGT_M"][inner], plane[inner], atol=1e-3)
    # Land keeps land's values beside water: nothing of the water's 0 K and 0 % comes across.
    dry = got["LANDMASK"] > 0.5
    assert got["SOILTEMP"][dry].min() > 287.9
    assert got["GREENFRAC"][:, dry].min() >= 0.2 - 1e-6
    for name in wg.SHARES:
        np.testing.assert_allclose(got[name].sum(axis=0), 1.0, atol=1e-12)
        assert got[name].min() >= 0.0


@pytest.mark.parametrize("x0, y0", [(6, 9), (7, 11), (0, 2)])
def test_a_cell_has_one_ground_whatever_window_it_is_asked_in(x0, y0):
    parent = _parent()
    whole, part = _on(parent), _on(parent, x0, y0, 31, 26)
    for name, value in part.items():
        np.testing.assert_array_equal(value, whole[name][..., y0:y0 + 26, x0:x0 + 31], err_msg=name)


def test_the_nest_starts_on_its_own_ground_and_moves_onto_the_parents():
    moving, own, corridor, receipt = _corridor()
    start = corridor.crop(START_I, START_J)
    for name, value in own.items():
        np.testing.assert_array_equal(start[name], value, err_msg=name)
    moved = corridor.crop(START_I + 2, START_J + 1)
    there = _on(_parent(), (START_I + 1) * RATIO, START_J * RATIO, NX, NY)
    di, dj = 2 * RATIO, RATIO
    for name in moved:
        # the ground both placements share is one ground ...
        np.testing.assert_array_equal(moved[name][..., :-dj, :-di], start[name][..., dj:, di:], err_msg=name)
        # ... and what is new is the parent's.
        np.testing.assert_array_equal(moved[name][..., -di:], there[name][..., -di:], err_msg=name)
    assert receipt["d02"]["source"] == "parent" and receipt["d02"]["from"] == "d01"
    line, = moving.lines(receipt)
    assert line.startswith("d02 moves: new ground comes from d01, interpolated to the nest's cells as WRF does")


def test_the_old_rim_does_not_stand_as_a_step_in_the_moved_nest():
    """Without the blending the 40 m between the two grounds stood as a wall inside the nest after its first move."""
    _, own, corridor, _ = _corridor()
    height = corridor.crop(START_I + 2, START_J)["HGT_M"]
    assert np.abs(np.diff(height, axis=1)).max() < 20.0             # 40 m spread over blend_width cells
    # The inside of the nest keeps its file's ground.
    np.testing.assert_array_equal(own["HGT_M"][8:-8, 8:-8], _nest()["HGT_M"][8:-8, 8:-8])


def _fine(plan, x0, y0, nx, ny, **changes):
    fields = wg._finished({**_ground(nx, ny, shift=1000.0), **changes}, TABLE, datetime(2023, 3, 31, 19))
    return wg.FineGround("geo_em.d02.nc", x0, y0, fields)


def test_fine_ground_is_taken_where_it_reaches_and_the_parents_beyond():
    plan = wg.MovingGround(_experiment()).plans[2]
    wx, wy, wnx, wny = plan.window
    whole = _fine(plan, wx, wy, wnx, wny)
    moving, own, corridor, receipt = _corridor({2: whole})
    assert receipt["d02"]["source"] == "fine" and receipt["d02"]["fine_share"] == 1.0
    moved = corridor.crop(START_I + 2, START_J + 2)
    left, low = (START_I + 1) * RATIO - wx, (START_J + 1) * RATIO - wy
    for name in ("LU_INDEX", "SCT_DOM", "GREENFRAC", "HGT_M"):
        there = whole.fields[name][..., low:low + NY, left:left + NX]
        np.testing.assert_array_equal(moved[name][..., -3:, -3:], there[..., -3:, -3:], err_msg=name)
    assert "new ground is fine, from geo_em.d02.nc, on 100 %" in next(iter(moving.lines(receipt)))
    # A file that ends early: the parent's ground goes on behind it.
    _, _, part, receipt = _corridor({2: _fine(plan, wx, wy, wnx - 3, wny)})
    assert 0.8 < receipt["d02"]["fine_share"] < 1.0
    beyond = _on(_parent(), wx + wnx - 3, wy, 3, wny)
    np.testing.assert_array_equal(part.fields["LU_INDEX"][:, -3:], beyond["LU_INDEX"])
    np.testing.assert_array_equal(part.fields["HGT_M"][:, -3:], beyond["HGT_M"])


def test_the_maps_of_a_land_option_move_along():
    """A nest from met_em with Noah-MP's groundwater or crops lost its maps at the first move."""
    parent, own = _parent(), _nest()
    for fields in (parent, own):
        y, x = np.mgrid[0:fields["HGT_M"].shape[0], 0:fields["HGT_M"].shape[1]]
        fields.update(FDEPTH=np.where(fields["LANDMASK"] > 0, 100.0 + x, 0.0),
                      CROPTYPE=np.repeat(0.2 * fields["LANDMASK"][None], 5, 0), IRRIGATION=0.5 * x)
    _, _, corridor, _ = _corridor(parent=parent, own=own)
    moved = corridor.crop(START_I + 2, START_J)
    assert moved["CROPTYPE"].shape == (5, NY, NX)
    dry = moved["LANDMASK"][:, -6:] > 0.5
    assert moved["FDEPTH"][:, -6:][dry].min() >= 100.0
    assert np.isfinite(moved["IRRIGATION"]).all() and moved["IRRIGATION"][:, -6:].min() > 0.0


def test_a_field_the_parent_does_not_hold_is_named():
    own = {**_nest(), "FRC_URB2D": np.zeros((NY, NX))}
    with pytest.raises(ValueError, match=r"d02 moves and starts with \['FRC_URB2D'\], which d01's file does not hold"):
        _corridor(own=own)


def test_the_mean_vegetation_moves_along_and_is_no_reason_to_refuse():
    own, parent = ({**fields, "SHDAVG": np.full(np.shape(fields["HGT_M"]), value)}
                   for fields, value in ((_nest(), 31.0), (_parent(), 47.0)))
    fields = _corridor(own=own, parent=parent)[2].fields
    assert set(np.unique(fields["SHDAVG"])) == {31.0, 47.0}
    # An outer domain's file without it: the nest moves, and its frames keep the file's words.
    assert "SHDAVG" not in _corridor(own=own)[2].fields


def test_a_wrfinput_has_the_day_in_place_of_the_months():
    raw = {"HGT": np.full((4, 5), 7.0), "ISLTYP": np.ones((4, 5)), "VEGFRA": np.full((4, 5), 40.0),
           "LAI": np.full((4, 5), 2.0), "ALBBCK": np.full((4, 5), 0.18), "SNOALB": np.full((4, 5), 0.6),
           "TSLB": np.zeros((4, 4, 5))}
    ground = wg.wrfinput_ground(raw)
    assert sorted(ground) == ["ALBBCK", "HGT_M", "LAI", "SCT_DOM", "SNOALB", "VEGFRA"]
    months = wg.with_months(ground)
    assert months["GREENFRAC"].shape == months["ALBEDO12M"].shape == (12, 4, 5)
    np.testing.assert_allclose([months["GREENFRAC"][6, 0, 0], months["LAI12M"][0, 0, 0], months["ALBEDO12M"][11, 0, 0],
                                months["SNOALB"][0, 0]], [0.4, 2.0, 18.0, 60.0])


# ---- geo_em files and --nest-ground ----------------------------------------------------

GRID = LambertGrid(ref_lat=35.0, ref_lon=-92.0, truelat1=30.0, truelat2=60.0, stand_lon=-92.0, dx=3000.0, dy=3000.0,
                   e_we=PNX + 1, e_sn=PNY + 1)
NEST = GRID.nest(START_I, START_J, RATIO, NX + 1, NY + 1)


class _File:
    """What the reader of a geo_em or wrfinput file gives."""

    def __init__(self, variables, attributes):
        self.variables, self._attributes = variables, attributes

    __enter__ = lambda self: self                                     # noqa: E731
    __exit__ = lambda self, *_: None                                  # noqa: E731
    ncattrs = lambda self: list(self._attributes)                     # noqa: E731
    getncattr = lambda self, name: self._attributes[name]             # noqa: E731


@pytest.fixture()
def files(tmp_path, monkeypatch):
    """``files(name, west, south, nx, ny, **attributes)`` puts a geo_em file from that cell of the nest on."""
    from gpuwm import netcdf_bridge
    held = {}

    def put(name, west=0, south=0, nx=NX, ny=NY, **attributes):
        path = tmp_path / name
        path.write_bytes(b"")
        wide = GRID.nest(1, 1, RATIO, PNX * RATIO + 1, PNY * RATIO + 1)
        lat, lon = wide.latlon_mass()
        x, y = (START_I - 1) * RATIO + west, (START_J - 1) * RATIO + south
        cut = (slice(y, y + ny), slice(x, x + nx))
        fields = {**_ground(nx, ny, shift=1000.0), "XLAT_M": lat[cut], "XLONG_M": lon[cut]}
        held[path.name] = _File({key: np.asarray(value, dtype=np.float32)[None] for key, value in fields.items()},
                                {"DX": 1000.0, **TABLE, **attributes})
        return path

    monkeypatch.setattr(netcdf_bridge, "open_dataset", lambda path: held[path.name])
    return put


def _asked(choice, directory, own, experiment=None):
    moving = wg.MovingGround(experiment or _experiment())
    return wg.fine_grounds(moving, choice, directory=directory, grids=[GRID, NEST], files={1: own, 2: own})


def test_geo_em_beside_the_input_is_used_where_it_reaches_further(tmp_path, files):
    own = files("met_em.d02.nc")
    assert _asked(None, tmp_path, own) == {}
    files("geo_em.d02.nc")                                            # the nest's own footprint: nothing new
    assert _asked(None, tmp_path, own) == {}
    files("geo_em.d02.nc", west=-3, south=-3, nx=NX + 12, ny=NY + 12)
    ground = _asked(None, tmp_path, own)[2]
    plan = wg.MovingGround(_experiment()).plans[2]
    x, y = plan.geometry["reference_origin_child_cells"]
    # The nest's first cell is the file's (3, 3), and the corridor reads it there.
    assert ground.fields["HGT_M"][int(y) - ground.y0, int(x) - ground.x0] == 1300.0 + 2.0 * 3 + 3.0 * 3
    assert {"TMN", "VEGFRA", "SHDMIN", "LAI"} <= set(ground.fields)
    assert _asked("parent", tmp_path, own) == {}


@pytest.mark.parametrize("attributes, why", [
    ({"DX": 900.0}, "has 900 m cells and d02 has 1000 m"),
    ({"MMINLU": "USGS", "ISWATER": 16, "ISICE": 24}, "counts its land-use classes by another table")])
def test_a_geo_em_that_does_not_fit_is_refused_with_the_reason(tmp_path, files, attributes, why):
    own = files("met_em.d02.nc")
    path = files("geo_em.d02.nc", west=-3, south=-3, nx=NX + 12, ny=NY + 12, **attributes)
    with pytest.raises(ConfigurationRefused, match=why):
        _asked(str(path), tmp_path, own)


def test_nest_ground_is_refused_where_it_would_do_nothing(tmp_path, files):
    own = files("met_em.d02.nc")
    with pytest.raises(ConfigurationRefused, match="no domain of this namelist.input moves"):
        _asked("geog", tmp_path, own, _experiment(moves=()))
    with pytest.raises(ConfigurationRefused, match="there is no such file or folder"):
        _asked(str(tmp_path / "nowhere"), tmp_path, own)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ConfigurationRefused, match="holds neither geo_em.dNN.nc files nor a WPS_GEOG tree"):
        _asked(str(empty), tmp_path, own)
    path = files("geo_em.d02.nc")
    with pytest.raises(ConfigurationRefused, match="reaches no further than d02 itself"):
        _asked(str(path), tmp_path, own)


def test_run_and_go_take_the_option():
    from gpuwm import cli
    parser = cli.build_parser()
    assert parser.parse_args(["run", "--met-em", "m", "--nest-ground", "geog"]).nest_ground == "geog"
    assert parser.parse_args(["run", "--wrfinput", "w"]).nest_ground is None


def test_the_met_em_worker_is_given_the_ground(monkeypatch):
    from gpuwm import metem_forecast, provenance_gate
    seen = []
    monkeypatch.setattr(provenance_gate, "announce", lambda *a: None)
    monkeypatch.setattr(metem_forecast, "run_metem_forecast", lambda *a, **kw: seen.append(kw) or 0)
    assert metem_forecast.main(["--met-em", "m", "--outdir", "o", "--nest-ground", "geog"]) == 0
    assert seen[-1]["nest_ground"] == "geog"
    assert metem_forecast.main(["--met-em", "m", "--outdir", "o"]) == 0
    assert seen[-1].get("nest_ground") is None


def _nest_file(terrain, *, warm=False):
    """A nest's wrfinput as the base state reads it, on the grid of ``_place``; ``warm``: a restart file's words."""
    from gpuwm.core.grid import make_vertical_coord
    from gpuwm.ingest.wrfinput import wrf_start_base_state

    coord = make_vertical_coord(6)
    raw = {name.upper(): np.asarray(getattr(coord, name), np.float32) for name in (
        "znw", "znu", "dnw", "rdnw", "dn", "rdn", "fnp", "fnm", "c1f", "c2f", "c3f", "c4f", "c1h", "c2h", "c3h", "c4h")}
    raw.update(P_TOP=np.float32(5000.0), P00=np.float32(1.0e5), T00=np.float32(290.0), TLP=np.float32(50.0),
               TISO=np.float32(200.0), TLP_STRAT=np.float32(0.0), P_STRAT=np.float32(0.0),
               HGT=np.asarray(terrain, np.float32))
    raw.update(wrf_start_base_state(raw, 2))
    if warm:
        # Another compiler's WRF: every word one step beside ours.
        raw.update({name: np.nextafter(raw[name], np.float32(np.inf)) for name in ("MUB", "PB", "ALB", "PHB")})
        x, y = np.meshgrid(np.arange(1.0, NX + 1), np.arange(1.0, NY + 1))
        raw["XLAT"], raw["XLONG"] = _place(0, 0).ij_to_latlon(x, y)
    return SimpleNamespace(raw=raw, warm_start=object() if warm else None,
                           global_attributes={"HYBRID_OPT": 0, "ETAC": 0.2, "HYPSOMETRIC_OPT": 2})


def _place(di, dj):
    grid = LambertGrid(ref_lat=35.0, ref_lon=-92.0, truelat1=30.0, truelat2=60.0, stand_lon=-92.0, dx=1000.0, dy=1000.0,
                       e_we=NX + 1, e_sn=NY + 1)
    return SimpleNamespace(ij_to_latlon=lambda x, y: grid.ij_to_latlon(np.asarray(x) + di, np.asarray(y) + dj))


def _bits(base, name):
    return np.asarray(getattr(base, name), np.float32).view(np.uint32)


BASE = ("pb", "alb", "thb", "phb", "mub")


def test_a_moved_nest_has_the_base_its_file_starts_it_with():
    """Shared ground, shared words: a move that built the base another way stopped the run at its first move."""
    from gpuwm.ingest.wrfinput import wrf_base_at, wrf_coordinate_and_base
    from gpuwm.static.corridor import corridor_footprint_statics_builder
    from dataclasses import replace

    _, own, corridor, _ = _corridor()
    file = _nest_file(own["HGT_M"])
    corridor = replace(corridor, base_at=wrf_base_at(file, 2))
    build = corridor_footprint_statics_builder(corridor)
    start_coord, start = wrf_coordinate_and_base(file, 2)
    moved = build(None, SimpleNamespace(i_parent_start=START_I + 1, j_parent_start=START_J + 2))
    coord, base = build.base_at(moved["HGT_M"])
    assert np.array_equal(coord.c3h, start_coord.c3h) and np.array_equal(coord.znw, start_coord.znw)
    dj, di = 2 * RATIO, RATIO
    for name in BASE:
        assert np.array_equal(_bits(start, name)[..., dj:, di:], _bits(base, name)[..., :-dj, :-di]), name
    # The words follow the ground, they are not simply the file's again.
    assert not np.array_equal(_bits(start, "mub"), _bits(base, "mub"))


def test_the_engines_own_ground_brings_no_base():
    from gpuwm.static.corridor import corridor_footprint_statics_builder
    assert corridor_footprint_statics_builder(_corridor()[2]).base_at is None


@pytest.mark.parametrize("di, dj", [(0, 0), (3, 6), (-3, 6), (-6, -3), (3, -3)])
def test_a_restarted_nest_keeps_the_words_of_its_restart_file(di, dj):
    from gpuwm.ingest.wrfinput import wrf_base_at, wrf_start_base_state

    y, x = np.mgrid[-10:NY + 10, -10:NX + 10].astype(np.float32)
    ground = 300.0 + 2.0 * x + 3.0 * y
    at = lambda i, j: ground[10 + j:10 + j + NY, 10 + i:10 + i + NX]
    file = _nest_file(at(0, 0), warm=True)
    terrain = at(di, dj).copy()
    rows, columns = slice(max(0, -dj), min(NY, NY - dj)), slice(max(0, -di), min(NX, NX - di))
    terrain[rows, columns][4, 5] += 1.0         # one shared cell stands on other ground now
    _, base = wrf_base_at(file, 2)(terrain, _place(di, dj), None)
    formula = wrf_start_base_state({**file.raw, "HGT": terrain}, 2)
    expected = formula["MUB"].copy()
    shared = expected[rows, columns]
    of_file = file.raw["MUB"][rows.start + dj:rows.stop + dj, columns.start + di:columns.stop + di]
    keep = np.ones(shared.shape, bool); keep[4, 5] = False
    shared[keep] = of_file[keep]
    assert np.array_equal(_bits(base, "mub"), expected.view(np.uint32))
    # A slab of a nest computed in tiles has the same words.
    _, slab = wrf_base_at(file, 2)(terrain[8:16], _place(di, dj), (slice(8, 16), slice(0, NX)))
    for name in BASE:
        assert np.array_equal(_bits(slab, name), _bits(base, name)[..., 8:16, :]), name


def _with_a_late_d03(moves, minutes, *, follow=None):
    from datetime import timedelta
    experiment = _experiment(moves=moves)
    late = _domain(3, 2, 5, 5, 3, 12, 12, 1000.0 / 3)
    start = {1: experiment.start_time, 2: experiment.start_time, 3: experiment.start_time + timedelta(minutes=minutes)}
    for domain in (*experiment.domains, late):
        domain.start_time, domain.follow, domain.spawn = start[domain.grid_id], None, None
    experiment.domains[1].follow = follow
    experiment.domains += (late,)
    experiment.domain_start_time = start.__getitem__
    return experiment


def test_a_nest_that_starts_after_the_one_around_it_moved_is_left_behind(monkeypatch):
    """Its file holds another place's weather and ground; the run laid them down where the nest stood by then."""
    monkeypatch.setattr("gpuwm.experiment.delayed_domain_ids", lambda exp: tuple(
        dc.grid_id for dc in exp.domains if exp.domain_start_time(dc.grid_id) > exp.start_time))
    left = wg.late_nests_left_behind
    assert left(_with_a_late_d03(((300.0, 1, 0),), 6)) == left(_with_a_late_d03(((300.0, 1, 0),), 5)) == {3: 2}
    assert left(_with_a_late_d03((), 6, follow=SimpleNamespace(moves=(SimpleNamespace(at_seconds=120.0),)))) == {3: 2}
    assert left(_with_a_late_d03((), 6, follow=SimpleNamespace(moves=()))) == {3: 2}    # a storm, from the start on
    assert left(_with_a_late_d03((), 6)) == {}
    assert left(_with_a_late_d03((), 6), moved=(2,)) == {3: 2}      # WRF's restart files have it elsewhere already


def test_a_move_after_the_nests_start_and_the_nests_own_moves_leave_it_its_file(monkeypatch):
    monkeypatch.setattr("gpuwm.experiment.delayed_domain_ids", lambda exp: tuple(
        dc.grid_id for dc in exp.domains if exp.domain_start_time(dc.grid_id) > exp.start_time))
    itself = _with_a_late_d03((), 6)
    itself.domains[2].follow = SimpleNamespace(moves=(SimpleNamespace(at_seconds=60.0),))
    for experiment in (_with_a_late_d03(((600.0, 1, 0),), 6), itself, _with_a_late_d03(((300.0, 1, 0),), 0)):
        assert wg.late_nests_left_behind(experiment) == {}
        assert wg.born_where_the_parent_stands(experiment, "as it was", "wrfinput") == (experiment, "as it was")


def _tree(*, moves):
    """A run of three domains as a WRF folder gives it: d03 starts ten minutes after the others."""
    row = "[[domain]]\ngrid_id = {0}\nparent_id = {1}\nstart_time = {2}\ni_parent_start = {3}\nj_parent_start = {3}\n" \
          "parent_grid_ratio = {4}\nparent_time_step_ratio = {4}\nnx = {5}\nny = {5}\nhistory_interval_s = 300.0\n"
    begin = "2023-03-31T19:00:00"
    return ("[experiment]\nname = \"late\"\nstart_time = " + begin + "\nrun_seconds = 1500.0\nrestart_interval_s = 600.0\n\n[projection]\nmap_proj = \"lambert\"\n"
            "ref_lat = 37.0\nref_lon = -88.0\ntruelat1 = 38.0\ntruelat2 = 39.0\nstand_lon = -97.5\n\n[shared]\nnz = 20\nztop = 20000.0\n\n"
            + row.format(1, 0, begin, 1, 1, 90) + "dx = 3000.0\ntime_step = 15\nspecified = true\n\n"
            + row.format(2, 1, begin, 20, 3, 90) + "nested = true\n" + moves + "\n"
            + row.format(3, 2, "2023-03-31T19:10:00", 25, 3, 60) + "nested = true\n")


def test_a_nest_left_behind_is_born_from_its_parent_and_the_text_says_so(capsys):
    """Everything behind the door reads the text: it has to name the birth as the experiment does."""
    import tomllib
    from datetime import datetime

    from gpuwm.experiment import build_experiment, delayed_domain_ids, dormant_domain_ids
    text = _tree(moves="moves = [ { at_seconds = 240.0, di_parent_cells = 1, dj_parent_cells = 0 } ]\n")
    experiment = build_experiment(tomllib.loads(text), source="x")
    assert delayed_domain_ids(experiment) == (3,)
    born, said = wg.born_where_the_parent_stands(experiment, text, "wrfinput")
    assert said == text.replace("start_time = 2023-03-31T19:10:00", 'spawn = { trigger = "time", at_s = 600.0 }')
    assert born == build_experiment(tomllib.loads(said), source="x")
    assert (dormant_domain_ids(born), delayed_domain_ids(born)) == ((3,), ())
    assert [wg.planned_start(born, gid).minute for gid in (1, 2, 3)] == [0, 0, 10]
    assert wg.planned_start(experiment, 3) == wg.planned_start(born, 3) == datetime(2023, 3, 31, 19, 10)
    line = " ".join(capsys.readouterr().err.split())
    assert "d03 starts at 2023-03-31 19:10:00 inside d02, which has moved by then: it is born from d02" in line
    # One that WRF's restart files have running already goes on from its own.
    assert wg.born_where_the_parent_stands(experiment, text, "wrfrst", running=(1, 2, 3)) == (experiment, text)
    later = _tree(moves="moves = [ { at_seconds = 900.0, di_parent_cells = 1, dj_parent_cells = 0 } ]\n")
    experiment = build_experiment(tomllib.loads(later), source="x")
    assert wg.born_where_the_parent_stands(experiment, later, "wrfinput") == (experiment, later)


@pytest.mark.parametrize("at, bounded", [(240.0, True), (900.0, False)])
def test_the_ground_of_a_nest_born_inside_a_moved_one_ends_where_its_moves_end(at, bounded):
    """Only there: one born inside a nest that stands still until then keeps the ground it had."""
    import tomllib

    from gpuwm.experiment import build_experiment
    from gpuwm.static.corridor import planned_corridor
    text = _tree(moves=f"moves = [ {{ at_seconds = {at}, di_parent_cells = 1, dj_parent_cells = 0 }} ]\n")
    head, inner = text.replace("start_time = 2023-03-31T19:10:00", 'spawn = { trigger = "time", at_s = 600.0 }').rsplit("[[domain]]\n", 1)
    own = "moves = [ { at_seconds = 900.0, di_parent_cells = 2, dj_parent_cells = 0 } ]\n"
    experiment = build_experiment(tomllib.loads(head + "[[domain]]\n" + inner.rstrip("\n") + "\n" + own), source="x")
    today, plan = planned_corridor(experiment, experiment.domain(3)), wg.MovingGround(experiment).plans[3]
    assert not today.reach["whole_frame"]   # its birth has a time, so its ground has an end in either case
    if not bounded:
        assert plan == today
        return
    d02, d03 = experiment.domain(2), experiment.domain(3)
    ratio = d03.parent_grid_ratio
    # Its own size, what its two cells of d02 add and what d02's one cell of d01 adds.
    assert plan.window[2:] == (d03.run.nx + 2 * ratio + d02.parent_grid_ratio * ratio, d03.run.ny)
    assert plan.geometry["reference_origin_child_cells"] == today.geometry["reference_origin_child_cells"]


def test_a_nest_born_from_its_parent_does_not_write_the_parents_file_fields():
    """The parent's cell areas and spacing went into the nest's history: refused by its writer, or wrong where the two have one size."""
    from gpuwm.runtime import PreparedTreeSpawnChildPreparer
    parent = SimpleNamespace(wrf_file_grid={"AREA2D": np.ones((4, 4), np.float32), "RDX": np.float32(1e-3)}, static_fields={})
    preparer = PreparedTreeSpawnChildPreparer(exp=None, model=SimpleNamespace(_prepared_by_grid_id={2: parent}))
    preparer.publish(SimpleNamespace(static_fields={"HGT_M": np.zeros((4, 4))}), SimpleNamespace(grid_id=3),
                     SimpleNamespace(cfg=SimpleNamespace(grid_id=2)))
    assert dict(preparer.prepared_by_grid_id[3].wrf_file_grid) == {}
