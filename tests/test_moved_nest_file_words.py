"""The fixed words of a nest that moved in a run from WRF's own files (gpuwm.io.history_layout.wrf_file_words_at)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.io import history_layout as layout
from gpuwm.runtime import PreparedTreeRelocationChildPreparer
from gpuwm.static.lambert import LambertGrid

NX, NY, RATIO, DX = 30, 24, 3, 3000.0


def _outer():
    return LambertGrid(ref_lat=35.0, ref_lon=-97.0, truelat1=30.0, truelat2=60.0, stand_lon=-97.0, dx=DX, dy=DX,
                       e_we=61, e_sn=51)


def _nest(i, j):
    return _outer().nest(i, j, RATIO, NX + 1, NY + 1)


def _static(value):
    return {name: np.full((NY, NX), value) for name in ("HGT_M", "LANDMASK", "LU_INDEX", "SHDMAX", "SHDMIN", "SHDAVG")}


def _file(grid):
    """The words of an input file for ``grid``: another program's last digits, and what belongs to no place."""
    made = layout.metadata_history_fields(grid, _static(0.0))
    words = {name: np.nextafter(np.asarray(made[name], np.float32), np.float32(1e9))
             for name in layout.WRF_FILE_PROJECTION_FIELDS}
    words.update({name: np.full((NY, NX), 7.0, np.float32) for name in ("SHDMAX", "SHDMIN", "SHDAVG")})
    return {**words, "PCB": np.zeros((NY, NX), np.float32), "ZNW": np.linspace(1, 0, 5, dtype=np.float32),
            "RDX": np.array(1e-3, np.float32)}


@pytest.fixture
def moved():
    """``move(i, j)`` moves the nest through the preparer of a run from input files and gives its frame's words."""
    file_words = _file(_nest(10, 9))
    case = SimpleNamespace(static_fields=_static(7.0), geog_selection=None, wrf_file_grid=file_words)
    frames = []

    def refresh(grid_id, *, grid, static_fields):
        frames.append({**layout.metadata_history_fields(grid, static_fields), **case.wrf_file_grid})

    preparer = PreparedTreeRelocationChildPreparer(
        exp=None, model=SimpleNamespace(_prepared_by_grid_id={2: case}))
    preparer._recouple_moved_cumulus = lambda node: None
    preparer.writers = SimpleNamespace(refresh_domain=refresh)

    def move(i, j, ground=20.0):
        preparer._pending_refresh = (2, _nest(i, j), _static(ground))
        preparer.after_move(None)
        return frames[-1]

    return move, file_words


def test_the_coordinates_are_those_of_the_place_the_nest_stands_on(moved):
    move, _ = moved
    outer = layout.metadata_history_fields(_outer(), {name: None for name in ("HGT_M", "LANDMASK", "LU_INDEX")})
    for i, j in ((13, 12), (14, 12), (9, 8)):
        frame, here = move(i, j), layout.metadata_history_fields(_nest(i, j), _static(20.0))
        for name in layout.WRF_FILE_PROJECTION_FIELDS:
            assert np.array_equal(frame[name], here[name]), name
        # The middle cell of three lies on the outer domain's cell, whose words no move touches.
        under = (slice(j - 1, j - 1 + NY // RATIO), slice(i - 1, i - 1 + NX // RATIO))
        for name in ("XLAT", "XLONG", "MAPFAC_M", "F", "E", "SINALPHA", "CLAT"):
            np.testing.assert_allclose(np.asarray(frame[name])[1::RATIO, 1::RATIO], np.asarray(outer[name])[under],
                                       rtol=0, atol=2e-5, err_msg=name)


def test_the_vegetation_bounds_are_the_new_grounds_and_what_has_no_place_stays(moved):
    move, file_words = moved
    frame = move(13, 12, ground=33.0)
    for name in ("SHDMAX", "SHDMIN", "SHDAVG"):
        assert frame[name].dtype == np.float32 and np.all(frame[name] == 33.0), name
    for name in ("PCB", "ZNW", "RDX"):
        assert frame[name] is file_words[name]


def test_back_on_its_first_place_the_nest_has_the_files_words_again(moved):
    move, file_words = moved
    move(13, 12)
    frame = move(10, 9)
    for name, value in file_words.items():
        assert np.array_equal(frame[name], value), name
    assert not np.array_equal(move(11, 9)["XLAT"], file_words["XLAT"])


def test_every_map_of_the_file_that_the_projection_gives_is_named():
    made = layout.metadata_history_fields(_nest(10, 9), _static(0.0))
    of_the_file = {*layout.WRF_FILE_GRID_HISTORY_FIELDS, *layout.WRF_FILE_STATIC_HISTORY_FIELDS,
                   *layout.WRF_INPUT_HISTORY_ROWS}
    assert set(layout.WRF_FILE_PROJECTION_FIELDS) == set(made) & of_the_file
