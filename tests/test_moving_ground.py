"""A child near the edge of a moving parent runs on the parent's own ground, never on its blended edge rows.

A nest's outer rows carry its parent's coarse terrain and blend into its own over the next ones (WRF
``blend_terrain``), so after a move the same ground has another height.  ``gpuwm downscale --follow`` compared those
rows in the margin it cuts round the child, which the child does not read, and over hills it ended with "disagree on
HGT by 29.48 over the same ground".
"""

from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from gpuwm import moving_downscale as moving
from gpuwm.core import constants as c
from gpuwm.core.grid import finalize_vertical_coord, make_vertical_coord
from gpuwm.core.nest_interp import blend_terrain
from gpuwm.moving_downscale import Footprint, MovingDownscaleRefusal, crop_segment, plan_segments
from gpuwm.moving_ground import CHILD_READS, Blend, blended_rows, deepest, rows_from_edge

START = datetime(2011, 4, 27, 23, 27)
WIDTH, BLEND, ROWS = 7, 5, 12           # a 333 m nest in a 1 km run: spec_bdy_width 7
WIDE = WIDTH + 9                        # the same with blend_width 9: the child has to read some of these
NZ, TOP = 24, 5000.0
LADDER = np.tanh(2.0 * (1.0 - np.arange(NZ + 1) / NZ)) / np.tanh(2.0)
COORD = make_vertical_coord(NZ, hybrid_opt=2, etac=0.2, eta_levels=np.float64(np.float32(LADDER)))
finalize_vertical_coord(COORD, TOP)
C3F, C4F = (np.asarray(value, np.float64)[:, None, None] for value in (COORD.c3f, COORD.c4f))


# --- one atmosphere, given by height alone, and the nest that moves through it over a hilly country ---

HEIGHTS = np.linspace(0.0, 25000.0, 25001)
THETA = 301.0 + 0.001 * HEIGHTS + 1.75 * np.log1p(np.exp(HEIGHTS / 500.0 - 3.0))     # mixed air below 1500 m
VAPOUR = 0.014 * np.exp(-HEIGHTS / 2500.0)


def _atmosphere():
    pressure, dry = np.empty_like(HEIGHTS), np.empty_like(HEIGHTS)
    pressure[0] = dry[0] = 1.0e5
    for k in range(len(HEIGHTS) - 1):
        density = lambda p, k: p / (c.RD * THETA[k] * (1.0 + c.RVOVRD * VAPOUR[k]) * (p / c.P0) ** (c.RD / c.CP))
        first = density(pressure[k], k)
        second = density(pressure[k] - 1.0 * c.G * first * (1.0 + VAPOUR[k]), k + 1)
        mean, q = 0.5 * (first + second), 0.5 * (VAPOUR[k] + VAPOUR[k + 1])
        pressure[k + 1] = pressure[k] - c.G * mean * (1.0 + q)
        dry[k + 1] = dry[k] - c.G * mean
    return pressure, dry


PRESSURE, DRY = _atmosphere()


def _own(i, j):
    return 320.0 + 70.0 * np.sin(i / 4.0) * np.cos(j / 5.0)


def _columns(height):
    """The model's columns of the atmosphere over ``height`` (ny, nx), as the model holds them."""
    from gpuwm.ingest import host_arrays
    from gpuwm.ingest.real import _make_real_base_uncached

    base = _make_real_base_uncached(COORD, height, TOP, 290.0, 2, column_workers=1)
    mass = np.interp(height, HEIGHTS, DRY) - TOP
    edges = C3F * mass + C4F + TOP
    middle = np.interp(-0.5 * (edges[:-1] + edges[1:]), -DRY, HEIGHTS)
    theta, vapour = np.interp(middle, HEIGHTS, THETA), np.interp(middle, HEIGHTS, VAPOUR)
    pressure = np.interp(middle, HEIGHTS, PRESSURE) + 40.0 * np.exp(-middle / 3000.0)     # a storm's own, no weight
    volume = c.RD / c.P0 * theta * (1.0 + c.RVOVRD * vapour) * (pressure / c.P0) ** (-c.CV / c.CP)
    ph = host_arrays.geopotential_split(base.phb, COORD, mass, volume, TOP, 2)
    return {"MUB": base.mub, "MU": mass - base.mub, "PB": base.pb, "P": pressure - base.pb, "PHB": base.phb,
            "PH": ph, "T": theta - 300.0, "QVAPOR": vapour, "HGT": height, "speed": middle,
            "PSFC": np.interp(height, HEIGHTS, PRESSURE), "TSK": 300.0 - 0.0065 * height}


def _frame(path, when, *, origin, nx, ny, own=_own, blend=BLEND, coarse=320.0):
    """A history frame of the nest at ``origin``, its edge rows blended by the engine's own rule."""
    j, i = np.mgrid[0:ny, 0:nx]
    height = own(i + origin[0], j + origin[1]).astype(np.float64)
    if blend is not None:
        blend_terrain(np.full((ny, nx), coarse), height, spec_bdy_width=WIDTH, blend_width=blend)
    height = np.float64(np.float32(height))
    fields = _columns(height)
    speed = fields.pop("speed") * 0.002
    u, v = (np.pad(speed, [(0, 0)] * axis + [(1, 1)] + [(0, 0)] * (2 - axis), mode="edge") for axis in (2, 1))
    at = {"u": 0.5 * (u[..., 1:] + u[..., :-1]), "v": 0.5 * (v[:, 1:] + v[:, :-1])}
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w") as ds:
        for name, size in (("Time", None), ("DateStrLen", 19), ("west_east", nx), ("south_north", ny),
                           ("bottom_top", NZ), ("west_east_stag", nx + 1), ("south_north_stag", ny + 1),
                           ("bottom_top_stag", NZ + 1), ("soil_layers_stag", 2)):
            ds.createDimension(name, size)
        ds.setncatts({"WEST-EAST_GRID_DIMENSION": np.int32(nx + 1), "SOUTH-NORTH_GRID_DIMENSION": np.int32(ny + 1),
                      "DX": np.float32(333.3333), "HYBRID_OPT": np.int32(2), "ETAC": np.float32(0.2)})
        ds.createVariable("Times", "S1", ("Time", "DateStrLen"))[0] = np.frombuffer(
            f"{when:%Y-%m-%d_%H:%M:%S}".encode(), "S1")
        level, face = ("Time", "bottom_top"), ("Time", "bottom_top_stag")
        plane = ("south_north", "west_east")

        def put(name, dims, value):
            ds.createVariable(name, "f4", dims)[0] = value

        put("ZNW", face, LADDER)
        ds.createVariable("P_TOP", "f4", ("Time",))[0] = TOP
        put("U", (*level, "south_north", "west_east_stag"), at["u"])
        put("V", (*level, "south_north_stag", "west_east"), at["v"])
        put("W", (*face, *plane), np.zeros((NZ + 1, ny, nx)))
        put("QRAIN", (*level, *plane), np.zeros((NZ, ny, nx)))
        for name, value in fields.items():
            put(name, ({NZ: level, NZ + 1: face}[len(value)] if np.ndim(value) == 3 else ("Time",)) + plane, value)
        put("TSLB", ("Time", "soil_layers_stag", *plane), np.stack([fields["TSK"] - 5.0] * 2))
        put("XLAND", ("Time", *plane), np.where(j < ny // 2, 1.0, 2.0))
        put("RAINNC", ("Time", *plane), np.random.default_rng(3).random((ny, nx)))
        put("XLAT", ("Time", *plane), 30.0 + 0.003 * (j + origin[1]))
        put("XLONG", ("Time", *plane), -88.0 + 0.003 * (i + origin[0]))
        put("MAPFAC_M", ("Time", *plane), np.ones((ny, nx)))
    return Footprint(path=path, valid_time=when, origin_i=origin[0], origin_j=origin[1], nx=nx, ny=ny)


def _name(minute):
    return f"wrfout_d02_{START + timedelta(minutes=minute):%Y-%m-%d_%H_%M_%S}"


def _nest(folder, origins, *, nx=64, ny=64, **how):
    return [_frame(folder / _name(k), START + timedelta(minutes=k), origin=origin, nx=nx, ny=ny, **how)
            for k, origin in enumerate(origins)]


class _Grid:
    ref_lat, ref_lon, known_x, known_y = 30.0, -88.0, 1.0, 1.0

    def ij_to_latlon(self, x, y):
        return 30.0 + 0.003 * (float(y) - 1.0), -88.0 + 0.003 * (float(x) - 1.0)

    def latlon_to_ij(self, lat, lon):
        return (float(lon) + 88.0) / 0.003 + 1.0, (float(lat) - 30.0) / 0.003 + 1.0


def _plan(frames, at, *, span=20, blend=Blend(ROWS), minutes=None):
    minutes = len(frames) - 1 if minutes is None else minutes
    return plan_segments(frames, [at] * len(frames), span_i=span, span_j=span, start=frames[0].valid_time,
                         seconds=60.0 * (len(frames) - 1), every=60.0 * minutes, edge=WIDTH + 1, blend=blend)


def _read(folder, name, frame):
    with netCDF4.Dataset(folder / frame.path.name) as cut:
        return np.asarray(cut[name][0], np.float64)


MOVES = ((0, 0), (0, 0), (9, 5))


def _places(nx, ny):
    return [Footprint(Path(_name(k)), START + timedelta(minutes=k), *origin, nx, ny)
            for k, origin in enumerate(MOVES)]


# --- the plan ---

def _read_cells(segment):
    """The lattice cells a child reads: ``(i0, j0, ni, nj)``."""
    return (segment.child_i - CHILD_READS, segment.child_j - CHILD_READS,
            segment.span_i + 2 * CHILD_READS, segment.span_j + 2 * CHILD_READS)


def test_a_child_reads_two_parent_cells_beyond_itself():
    from gpuwm.offline_child import OfflineChildPlacement

    for ratio in range(1, 8):
        place = OfflineChildPlacement(parent_nx=60, parent_ny=60, child_nx=20 * ratio, child_ny=20 * ratio,
                                      parent_grid_ratio=ratio, i_parent_start=21, j_parent_start=21)
        assert place.start_range("i") == place.start_range("j") == (1 + CHILD_READS, 60 - 20 - CHILD_READS + 1)


@pytest.mark.parametrize("rows", [ROWS, WIDE])
def test_the_child_keeps_clear_of_the_blended_rows_of_every_frame(rows):
    frames = _places(90, 80)
    segment, = _plan(frames, (5.0, 70.0), blend=Blend(rows))
    assert segment.clamped and deepest(segment) is None
    i0, j0, ni, nj = _read_cells(segment)
    for frame in frames:
        assert rows_from_edge(frame, i0=i0, j0=j0, ni=ni, nj=nj).min() >= rows
    # Its place is the nearest one that does: it reads the first row behind them.
    assert i0 == 9 + rows and j0 + nj == 80 - rows


def test_a_child_pushed_against_the_edge_keeps_the_place_it_always_had():
    frames = _places(90, 80)
    for wanted in ((5.0, 40.0), (90.0, 40.0), (47.0, 0.0), (47.0, 90.0), (0.0, 0.0), (90.0, 90.0), (0.0, 90.0)):
        before, = _plan(frames, wanted, blend=None)
        after, = _plan(frames, wanted)
        assert before.clamped and replace(after, blend=None) == before


def test_a_child_away_from_the_edge_stays_where_it_was():
    frames = _places(90, 80)
    before, = _plan(frames, (47.0, 43.0), blend=None)
    after, = _plan(frames, (47.0, 43.0))
    assert not before.clamped and replace(after, blend=None) == before


def test_a_parent_without_that_room_still_takes_the_child_and_touches_as_little_as_it_can():
    # 64 - 9 cells in common, 32 blended rows, 4 cells read beyond the child: 19 parent cells keep clear, 27 fit.
    frames = _places(64, 80)
    for span, touched in ((19, 0), (20, 1), (23, 4), (27, 8)):
        for wanted in (0.0, 35.0, 90.0):
            segment, = _plan(frames, (wanted, 42.0), span=span, blend=Blend(WIDE))
            i0, _, ni, _ = _read_cells(segment)
            assert max(9 + WIDE - i0, 0) + max(i0 + ni - (64 - WIDE), 0) == touched
            assert (deepest(segment) is None) == (touched == 0)
            assert deepest(_plan(frames, (wanted, 42.0), span=span)[0]) is None      # WRF's own five rows
            assert segment.window_i >= 9 + WIDTH + 1 and segment.window_i + segment.window_nx <= 64 - WIDTH - 1
    with pytest.raises(MovingDownscaleRefusal, match="never leaves room"):
        _plan(frames, (35.0, 42.0), span=28)


# --- what the frames say of their edge rows ---

def test_the_blended_rows_are_read_off_the_frames(tmp_path):
    hills = _nest(tmp_path / "hills", MOVES)
    assert blended_rows(hills, ROWS) == ROWS
    # A wider blend than the checkpoint says.
    assert blended_rows(_nest(tmp_path / "wide", MOVES, blend=9), ROWS) == WIDTH + 9
    # One ground in every frame: the parent runs on its own parent's terrain, on the sea, or stands still.
    assert blended_rows(_nest(tmp_path / "parents", MOVES, blend=None), ROWS) == 0
    assert blended_rows(_nest(tmp_path / "sea", MOVES, own=lambda i, j: 0.0 * i, coarse=0.0), ROWS) == 0
    assert blended_rows(hills[:2], ROWS) == 0


# --- the cut ---

def test_a_child_pushed_against_the_edge_over_hills_runs(tmp_path):
    frames = _nest(tmp_path / "parent", ((0, 0), (3, 2), (6, 4)), nx=90, ny=80)
    old, = _plan(frames, (75.0, 5.0), blend=None)
    with pytest.raises(MovingDownscaleRefusal, match="disagree on HGT"):
        crop_segment(old, tmp_path / "old", _Grid())
    new, = _plan(frames, (75.0, 5.0), blend=Blend(blended_rows(frames, ROWS)))
    assert replace(new, blend=None) == old
    cut = crop_segment(new, tmp_path / "new", _Grid())
    assert cut["geometry_disagreement"]["HGT"] == 0.0
    i0, j0, ni, nj = _read_cells(new)
    j, i = np.mgrid[j0:j0 + nj, i0:i0 + ni]
    read = slice(j0 - new.window_j, j0 - new.window_j + nj), slice(i0 - new.window_i, i0 - new.window_i + ni)
    for frame in frames:
        # The parent's own ground, and every column as the parent's file has it.
        assert np.array_equal(np.float32(_read(tmp_path / "new", "HGT", frame))[read], np.float32(_own(i, j)))
        there = (..., slice(j0 - frame.origin_j, j0 - frame.origin_j + nj),
                 slice(i0 - frame.origin_i, i0 - frame.origin_i + ni))
        for name in ("HGT", "P", "PB", "PH", "PHB", "MU", "MUB", "T", "QVAPOR", "PSFC", "TSK"):
            assert np.array_equal(_read(frame.path.parent, name, frame)[there],
                                  _read(tmp_path / "new", name, frame)[(..., *read)]), name


def test_a_window_on_the_parents_own_ground_is_cut_word_for_word_as_before(tmp_path):
    frames = _nest(tmp_path / "parent", ((0, 0), (3, 2), (6, 4)), nx=90, ny=80)
    for blend in (None, Blend(ROWS)):
        segment, = _plan(frames, (47.0, 42.0), blend=blend)
        crop_segment(segment, tmp_path / str(blend), _Grid())
    for frame in frames:
        assert (tmp_path / "None" / frame.path.name).read_bytes() == (
            tmp_path / str(Blend(ROWS)) / frame.path.name).read_bytes()


def _against(tmp_path, moves, wanted, **how):
    """A window whose child has to read blended rows, cut, beside the same air built on its ground."""
    frames = _nest(tmp_path / "parent", moves, blend=WIDE - WIDTH, **how)
    segment, = _plan(frames, wanted, span=27, blend=Blend(blended_rows(frames, WIDE)))
    donor, rows = deepest(segment)
    cut = crop_segment(segment, tmp_path / "cut", _Grid())
    return segment, frames, donor, rows, cut


@pytest.mark.parametrize("wanted", [(0.0, 34.0), (90.0, 34.0)])
def test_every_frame_stands_on_the_ground_of_the_deepest_with_its_air_where_it_was(tmp_path, wanted):
    segment, frames, donor, rows, cut = _against(tmp_path, MOVES, wanted)
    box = slice(None), slice(segment.window_j, None), slice(segment.window_i, None)
    heights = [_read(tmp_path / "cut", "HGT", frame) for frame in frames]
    assert all(np.array_equal(heights[0], height) for height in heights)

    # The ground is the one of the frame a cell lies deepest in.
    for k, frame in enumerate(frames):
        window = (slice(segment.window_j - frame.origin_j, segment.window_j - frame.origin_j + segment.window_ny),
                  slice(segment.window_i - frame.origin_i, segment.window_i - frame.origin_i + segment.window_nx))
        there = _read(frame.path.parent, "HGT", frame)[window]
        assert np.array_equal(heights[0][donor == k], there[donor == k])

    truth = _columns(heights[0])
    moved = [row["on_shared_ground"] for row in cut["frames"]]
    assert max(row["columns"] for row in moved) > 50 and max(row.get("largest_rise_m", 0) for row in moved) > 20
    for frame in frames:
        got = {name: _read(tmp_path / "cut", name, frame) for name in (*truth, "TSLB", "U", "V") if name != "speed"}
        window = (slice(segment.window_j - frame.origin_j, segment.window_j - frame.origin_j + segment.window_ny),
                  slice(segment.window_i - frame.origin_i, segment.window_i - frame.origin_i + segment.window_nx))
        # How far the ground went down (m): there is no air of the frame there, and the lowest layer's goes on.
        down = np.maximum(_read(frame.path.parent, "HGT", frame)[window] - heights[0], 0.0)

        def off(name, there):
            """The greatest error, less ``there`` for every metre the ground went down."""
            return (np.abs(got[name] - truth[name]) - there * down).max()

        assert np.abs(got["P"] + got["PB"] - truth["P"] - truth["PB"]).max() < 1.5
        assert np.abs(got["PSFC"] - truth["PSFC"]).max() < 1.5
        assert off("T", 0.0012) < 0.02
        assert off("QVAPOR", 0.014 / 2500.0) < 2e-5
        assert np.abs(got["PH"] + got["PHB"] - truth["PH"] - truth["PHB"]).max() < 0.5 * c.G
        for name in ("MUB", "PB", "PHB"):
            assert np.array_equal(got[name], np.float64(np.float32(truth[name]))), name
        assert np.abs(got["MU"] - truth["MU"]).max() < 1.5
        # The wind here is a function of height alone, 0.002 /s.
        for name, axis in (("U", 2), ("V", 1)):
            wind = np.moveaxis(got[name], axis, 0)[1:-1]
            speed = np.moveaxis(truth["speed"], axis, 0)
            low = np.moveaxis(np.broadcast_to(down, truth["speed"].shape), axis, 0)
            error = np.abs(wind - 0.001 * (speed[1:] + speed[:-1]))
            assert (error - 0.002 * np.maximum(low[1:], low[:-1])).max() < 0.05


def test_the_state_the_model_reads_from_it_is_in_the_parents_balance(tmp_path):
    """The model's own pressure of a column that was put on another ground is the pressure that was written."""
    segment, frames, _, rows, _ = _against(tmp_path, MOVES, (90.0, 34.0))
    for frame in frames:
        got = {name: _read(tmp_path / "cut", name, frame)
               for name in ("PH", "PHB", "MU", "MUB", "P", "PB", "T", "QVAPOR")}
        mass = got["MUB"] + got["MU"]
        c3h, c4h = (np.asarray(value)[:, None, None] for value in (COORD.c3h, COORD.c4h))
        full, half = C3F * mass + C4F + TOP, c3h * mass + c4h + TOP
        volume = np.diff(got["PH"] + got["PHB"], axis=0) / half / np.log(full[:-1] / full[1:])
        pressure = c.P0 * (c.RD * (got["T"] + 300.0) * (1.0 + c.RVOVRD * got["QVAPOR"]) / (
            c.P0 * volume)) ** (c.CP / c.CV)
        assert np.abs(pressure - got["P"] - got["PB"])[:18].max() < 2.5     # what PH holds in single precision


def test_the_columns_on_their_own_ground_keep_every_word(tmp_path):
    segment, frames, donor, rows, _ = _against(tmp_path, MOVES, (0.0, 34.0))
    for k, frame in enumerate(frames):
        window = (slice(segment.window_j - frame.origin_j, segment.window_j - frame.origin_j + segment.window_ny),
                  slice(segment.window_i - frame.origin_i, segment.window_i - frame.origin_i + segment.window_nx))
        same = (rows[k] == WIDE) | (donor == k)
        assert same.any() and not same.all() or k < 2
        for name in ("P", "PH", "PHB", "PB", "MU", "MUB", "T", "QVAPOR", "PSFC", "TSK", "TSLB", "RAINNC"):
            there, cut = _read(frame.path.parent, name, frame)[(..., *window)], _read(tmp_path / "cut", name, frame)
            assert np.array_equal(there[..., same], cut[..., same]), name
        # Rain and the sea do not know the height of the ground.
        there = {name: _read(frame.path.parent, name, frame)[window] for name in ("RAINNC", "TSK")}
        cut = {name: _read(tmp_path / "cut", name, frame) for name in ("RAINNC", "TSK", "XLAND", "HGT")}
        sea = cut["XLAND"] > 1.5
        assert np.array_equal(there["RAINNC"], cut["RAINNC"])
        assert np.array_equal(there["TSK"][sea], cut["TSK"][sea])
        assert np.abs(cut["TSK"] - (300.0 - 0.0065 * cut["HGT"]))[~sea].max() < 1e-4


# --- the check that stays ---

def test_frames_of_two_runs_in_one_folder_are_named_with_what_to_do(tmp_path):
    frames = _nest(tmp_path / "parent", ((0, 0), (3, 2), (6, 4)), nx=90, ny=80)
    stray = _frame(frames[1].path, frames[1].valid_time, origin=(3, 2), nx=90, ny=80,
                   own=lambda i, j: _own(i, j) + 45.0 * np.sin(i / 9.0))
    frames[1] = stray
    for wanted in ((47.0, 42.0), (0.0, 0.0)):
        segment, = _plan(frames, wanted, blend=Blend(ROWS))
        with pytest.raises(MovingDownscaleRefusal, match="not frames of one run.*for wrfout files another run left"):
            crop_segment(segment, tmp_path / "cut", _Grid())


# --- a chain begun before the blended rows were counted ---

def _chain(tmp_path, monkeypatch):
    from test_downscale_carry_on import Chain

    class Moving(Chain):
        """A parent that moves ten cells every ten minutes, the path five cells inside its edge."""

        def footprints(self, frames):
            rows = [Footprint(Path(f), moving._frame_time(Path(f)), 0, 0, 200, 200) for f in frames]
            first = rows[0].valid_time
            return [replace(row, origin_i=10 * int((row.valid_time - first).total_seconds() // 600))
                    for row in rows], _Lattice()

    class _Lattice:
        def latlon_to_ij(self, lat, lon):
            return float(lon) + 1.0, float(lat) + 1.0

    return Moving(tmp_path, monkeypatch).frames()


def test_a_chain_begun_before_goes_on_at_its_places_and_then_by_todays_rule(tmp_path, monkeypatch):
    import json

    chain = _chain(tmp_path, monkeypatch)
    out, whole = tmp_path / "child", tmp_path / "whole"
    chain.path.write_text("valid_time,lat,lon\n" + "".join(
        f"{when:%Y-%m-%d_%H:%M:%S},100,20\n" for when in (_first(chain), _first(chain) + timedelta(hours=4))))

    monkeypatch.setattr(moving, "blended_rows", lambda footprints, configured: 0)     # as the version before
    chain.stopped(out, 2, 1)
    text = (out / moving.MOVING_CHILD_RECORD).read_text()
    record = json.loads(text)
    for row in record["segments"]:
        del row["parent_blended_rows"]
    (out / moving.MOVING_CHILD_RECORD).write_text(json.dumps(record))
    begun = [row["window_lattice_start"][0] for row in record["segments"]]
    assert len(begun) == 2

    seen = []
    # Four rows more than WRF's: the child has to stand four cells deeper.
    monkeypatch.setattr(moving, "blended_rows", lambda footprints, configured: seen.append(configured) or configured + 4)
    assert chain.call(whole) == 0
    today = json.loads((whole / moving.MOVING_CHILD_RECORD).read_text())["segments"]
    assert [row["window_lattice_start"][0] - old for row, old in zip(today, begun)] == [4, 4]

    chain.stopped(out, 3, 1, words=("--carry-on",))
    assert chain.call(out, "--carry-on") == 0
    done = json.loads((out / moving.MOVING_CHILD_RECORD).read_text())["segments"]
    assert [row["window_lattice_start"][0] for row in done[:2]] == begun
    assert [row["window_lattice_start"] for row in done[2:]] == [row["window_lattice_start"] for row in today[2:]]
    assert [row["parent_blended_rows"] if "parent_blended_rows" in row else None for row in done] == [
        None, None, *[14] * (len(done) - 2)]
    assert set(seen) == {10}


def _first(chain):
    return moving._frame_time(sorted(chain.parent.glob("wrfout_d02_*"))[0])


def test_the_parents_blend_width_is_taken_from_its_checkpoint(tmp_path, monkeypatch):
    chain = _chain(tmp_path, monkeypatch)
    monkeypatch.setattr("gpuwm.io.restart.read_restart_header",
                        lambda path: {"config": {"spec_bdy_width": 7}, "blend_width": 8})
    seen = []
    monkeypatch.setattr(moving, "blended_rows", lambda footprints, configured: seen.append(configured) or configured)
    assert chain.call(tmp_path / "child") == 0
    assert seen == [15]


def test_a_kept_cut_on_shared_ground_is_still_the_parents_frame(tmp_path):
    frames = _nest(tmp_path / "parent", MOVES, blend=WIDE - WIDTH)
    segment, = _plan(frames, (0.0, 34.0), span=27, blend=Blend(WIDE))
    assert deepest(segment) is not None
    crop_segment(segment, tmp_path / "child" / moving.SEGMENTS_DIR / "s00-parent", _Grid())
    moving._same_parent(tmp_path / "child", segment)
    with netCDF4.Dataset(frames[-1].path, "a") as again:
        again["PSFC"][0, 28, 30] += 5.0
    with pytest.raises(MovingDownscaleRefusal, match="the parent was run again"):
        moving._same_parent(tmp_path / "child", segment)


def test_a_nest_trees_checkpoint_says_a_blend_width_that_is_not_the_usual_one(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from test_model import _model

    from gpuwm.io import restart

    _exp, model = _model()
    headers = []
    monkeypatch.setattr(restart, "write_restart", lambda path, state, cfg, **how: (
        path.write_bytes(b"fixture"), headers.append(how["tree_header"]), path)[-1])
    for minute, width in enumerate((5, 8)):
        model._declared_experiment = SimpleNamespace(blend_width=width)
        restart.write_tree_restart(tmp_path, model, datetime(1982, 5, 20, 0, minute))
    assert [header.get("blend_width") for header in headers] == [None, None, 8, 8]
