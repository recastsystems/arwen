"""A downscaled child's history states the child's own centre."""

from datetime import datetime, timedelta
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from conftest import requires_netcdf_bridge
from gpuwm.offline_child import (OfflineChildContractError,
                                 validate_parent_history)
from gpuwm.offline_child_run import _own_centre
from gpuwm.static.projection import projection_class
from test_offline_child import _history

_CODES = {"lambert": 1, "polar": 2, "mercator": 3}


def _child(kind, *, ref, dx, nx, ny):
    """An off-centre grid of a projection, and the attributes of its parent."""
    attrs = {"MAP_PROJ": _CODES[kind], "TRUELAT1": 30.0, "TRUELAT2": 60.0,
             "STAND_LON": -97.0, "MOAD_CEN_LAT": 38.0,
             "CEN_LAT": 38.0, "CEN_LON": -97.0}
    grid = projection_class(kind)(
        ref_lat=ref[0], ref_lon=ref[1], truelat1=30.0, truelat2=60.0,
        stand_lon=-97.0, dx=dx, dy=dx, e_we=nx + 1, e_sn=ny + 1)
    return grid.latlon_mass(), attrs


@pytest.mark.parametrize("kind", sorted(_CODES))
@pytest.mark.parametrize("dx", [1000.0, 9000.0, 27000.0])
@pytest.mark.parametrize("nx,ny", [(40, 30), (41, 31), (40, 31), (41, 30)])
@pytest.mark.parametrize("ref", [(44.5, -110.0), (25.0, -80.5), (52.0, 179.98)])
def test_the_centre_is_the_projections(kind, dx, nx, ny, ref):
    (lat, lon), attrs = _child(kind, ref=ref, dx=dx, nx=nx, ny=ny)
    centre_lat, centre_lon = _own_centre(lat, lon, attrs, dx, dx)
    assert abs(centre_lat - ref[0]) < 1e-6
    assert abs((centre_lon - ref[1] + 180.0) % 360.0 - 180.0) < 1e-6
    assert -180.0 <= centre_lon < 180.0


def test_a_parent_without_a_projection_still_gives_a_centre():
    lat, lon = np.meshgrid(np.arange(4.0), np.array([179.0, 179.5, -180.0, -179.5]),
                           indexing="ij")
    assert _own_centre(lat, lon, {}, 1.0, 1.0) == pytest.approx((1.5, 179.75))


def test_a_childs_frame_states_its_own_centre(monkeypatch, tmp_path):
    import gpuwm.io.wrfout as wrfout
    import gpuwm.offline_child_run as run

    seen = {}

    class Writer:
        def __init__(self, path, **kwargs):
            seen.update(kwargs["global_attrs"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def write_frame(self, *args):
            pass

    monkeypatch.setattr(wrfout, "WrfoutWriter", Writer)
    monkeypatch.setattr(run, "_output_fields", lambda *a, **k: {})
    monkeypatch.setattr(run, "soil_layer_count", lambda cfg: 4)
    (lat, lon), attrs = _child("lambert", ref=(41.25, -102.5), dx=3000.0,
                               nx=40, ny=30)
    run._write_frame(
        tmp_path / "wrfout_d02", None,
        SimpleNamespace(grid_id=2, dt=6.0, hybrid_opt=2, etac=0.2, nx=40,
                        ny=30, nz=10, dx=3000.0, dy=3000.0),
        SimpleNamespace(valid_time=datetime(2026, 5, 1),
                        fields={"XLAT": lat, "XLONG": lon}),
        datetime(2026, 5, 1), attrs,
        SimpleNamespace(i_parent_start=7, j_parent_start=7,
                        parent_grid_ratio=3))
    assert seen["CEN_LAT"] == np.float32(41.25)
    assert seen["CEN_LON"] == np.float32(-102.5)
    assert seen["MOAD_CEN_LAT"] == 38.0
    assert seen["STAND_LON"] == -97.0
    assert attrs["CEN_LAT"] == 38.0


def _observed(path, *, centre, bend=0.0, child=True):
    """A child's history with the columns an observation grid is made of."""
    (lat, lon), attrs = _child("lambert", ref=(41.25, -102.5), dx=4000.0,
                               nx=12, ny=10)
    with netCDF4.Dataset(path, "w") as dataset:
        for name, size in (("Time", 1), ("bottom_top_stag", 3),
                           ("south_north", 10), ("west_east", 12)):
            dataset.createDimension(name, size)
        dataset.setncatts({**attrs, "DX": 4000.0, "DY": 4000.0,
                           "CEN_LAT": np.float32(centre[0]),
                           "CEN_LON": np.float32(centre[1])})
        if child:
            dataset.GPUWM_OFFLINE_CHILD = np.int32(1)
        plane = ("Time", "south_north", "west_east")
        for name, value in (("XLAT", lat + bend), ("XLONG", lon),
                            ("HGT", np.zeros_like(lat))):
            dataset.createVariable(name, "f4", plane)[0] = value
        column = ("Time", "bottom_top_stag", "south_north", "west_east")
        height = np.arange(3.0)[:, None, None] * 9810.0
        dataset.createVariable("PHB", "f4", column)[0] = height + 0.0 * lat
        dataset.createVariable("PH", "f4", column)[0] = 0.0 * height + 0.0 * lat
    return path


@requires_netcdf_bridge
def test_observations_are_placed_on_a_downscaled_child(tmp_path):
    from gpuwm.obs.target_grid import GridMismatchError, TargetGrid

    grid = TargetGrid.from_wrfout(_observed(
        tmp_path / "own", centre=(41.25, -102.5), bend=2.8e-5))
    assert grid.projection.cen_lat == pytest.approx(41.25, abs=1e-6)
    with pytest.raises(GridMismatchError, match="disagrees"):
        TargetGrid.from_wrfout(_observed(
            tmp_path / "parents", centre=(41.75, -101.5), bend=2.8e-5))
    with pytest.raises(GridMismatchError, match="disagrees"):
        TargetGrid.from_wrfout(_observed(
            tmp_path / "root", centre=(41.25, -102.5), bend=2.8e-5,
            child=False))


@requires_netcdf_bridge
def test_a_replay_target_is_not_built_over_the_parents_centre(tmp_path):
    from gpuwm.obs.replay_target_grid import build
    from gpuwm.static import rust_bridge

    if rust_bridge.route("observation replay target projection") is None:
        pytest.skip("the native projection is not built here")
    build(_observed(tmp_path / "own", centre=(41.25, -102.5), bend=2.8e-5),
          tmp_path / "target")
    with pytest.raises(ValueError, match="km from its own XLAT/XLONG"):
        build(_observed(tmp_path / "parents", centre=(41.75, -101.5)),
              tmp_path / "target-2")


def _two_frames(tmp_path, *, coordinates):
    """One unmoved grid whose second header states another centre."""
    start = datetime(1974, 4, 3, 12)
    paths = []
    for hour in range(2):
        path = tmp_path / f"wrfout_d02_1974-04-03_{12 + hour:02d}_00_00"
        _history(path, start + timedelta(hours=hour))
        with netCDF4.Dataset(path, "a") as dataset:
            if hour:
                dataset.CEN_LAT = np.float32(35.4)
                dataset.CEN_LON = np.float32(-96.7)
            if not coordinates:
                for name in ("XLAT", "XLONG"):
                    if name in dataset.variables:
                        dataset.renameVariable(name, "OLD_" + name)
        paths.append(path)
    return paths


@requires_netcdf_bridge
def test_a_child_resumed_over_the_change_is_one_grid(tmp_path):
    contract = validate_parent_history(
        _two_frames(tmp_path, coordinates=True),
        max_boundary_interval_seconds=3600.0)
    assert len(contract.frames) == 2


@requires_netcdf_bridge
def test_without_coordinates_the_centre_still_tells_grids_apart(tmp_path):
    with pytest.raises(OfflineChildContractError, match="geometry/static state"):
        validate_parent_history(_two_frames(tmp_path, coordinates=False),
                                max_boundary_interval_seconds=3600.0)
