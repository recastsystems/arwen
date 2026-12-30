"""A WRF folder whose nest starts later than d01, asked of the wrfinput door."""
from pathlib import Path

import pytest

from conftest import requires_netcdf_bridge
from test_namelist_compat import _write_pair

ROOT_START, CHILD_START = "2020-05-01_00:00:00", "2020-05-01_06:00:00"


def _wrfinput(path: Path, *, grid_id, nx, ny, nz, dx, times, start_date):
    netCDF4 = pytest.importorskip("netCDF4")
    child = grid_id > 1
    with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as ds:
        for name, size in (("Time", 1), ("DateStrLen", 19), ("west_east", nx),
                           ("west_east_stag", nx + 1), ("south_north", ny),
                           ("south_north_stag", ny + 1), ("bottom_top", nz),
                           ("bottom_top_stag", nz + 1), ("soil_layers_stag", 4)):
            ds.createDimension(name, size)
        for name, value in {
                "TITLE": " OUTPUT FROM REAL_EM V4.6.0 PREPROCESSOR", "START_DATE": start_date,
                "MAP_PROJ": 1, "DX": dx, "DY": dx, "CEN_LAT": 35., "CEN_LON": -97.,
                "TRUELAT1": 30., "TRUELAT2": 60., "STAND_LON": -97., "GRID_ID": grid_id,
                "PARENT_ID": 1 if child else 0, "I_PARENT_START": 20 if child else 1,
                "J_PARENT_START": 20 if child else 1, "PARENT_GRID_RATIO": 3 if child else 1,
                "MP_PHYSICS": 8, "SF_SURFACE_PHYSICS": 2, "USE_THETA_M": 0, "HYBRID_OPT": 2,
                "ETAC": .2, "MMINLU": "MODIFIED_IGBP_MODIS_NOAH", "NUM_LAND_CAT": 21}.items():
            ds.setncattr(name, value)
        ds.createVariable("Times", "S1", ("Time", "DateStrLen"))[0] = list(times)
        faces = [1. - k / nz for k in range(nz + 1)]
        ds.createVariable("ZNW", "f4", ("Time", "bottom_top_stag"))[0] = faces
        ds.createVariable("ZNU", "f4", ("Time", "bottom_top"))[0] = [
            (a + b) / 2 for a, b in zip(faces, faces[1:])]
        ds.createVariable("P_TOP", "f4", ("Time",))[0] = 5000.


def _folder(tmp_path, stamp):
    netCDF4 = pytest.importorskip("netCDF4")
    _, namelist = _write_pair(tmp_path, max_dom=2)
    text = namelist.read_text()
    assert " start_hour = 0, 0," in text
    namelist.write_text(text.replace(" start_hour = 0, 0,", " start_hour = 0, 6,"))
    _wrfinput(tmp_path / "wrfinput_d01", grid_id=1, nx=120, ny=100, nz=49, dx=12000.,
              times=ROOT_START, start_date=ROOT_START)
    _wrfinput(tmp_path / "wrfinput_d02", grid_id=2, nx=60, ny=60, nz=49, dx=4000.,
              times=CHILD_START, start_date=stamp)
    with netCDF4.Dataset(tmp_path / "wrfbdy_d01", "w", format="NETCDF3_CLASSIC") as ds:
        for name, size in (("Time", 2), ("DateStrLen", 19), ("bdy_width", 5)):
            ds.createDimension(name, size)
        ds.createVariable("Times", "S1", ("Time", "DateStrLen"))[:] = [
            list(ROOT_START), list(CHILD_START)]
    return tmp_path


@requires_netcdf_bridge
@pytest.mark.parametrize("stamp", [ROOT_START, CHILD_START])
def test_a_later_nest_starts_from_its_own_file(tmp_path, stamp):
    """THE BREAKAGE: the folder real.exe makes for such a nest was refused. START_DATE in its file is the nest's own
    start or, in a file written by gpuwm, the run's; its record time is what counts."""
    from datetime import datetime

    from gpuwm.wrfinput_door import resolve_wrfinput_run

    run = resolve_wrfinput_run(_folder(tmp_path, stamp), check_projection=False)
    assert run.experiment.start_time == datetime(2020, 5, 1)
    assert run.experiment.domain_start_time(2) == datetime(2020, 5, 1, 6)
    (nest,) = run.delayed_nests
    assert (nest.grid_id, nest.parent_id, nest.start_time) == (2, 1, datetime(2020, 5, 1, 6))
    assert "d02 starts at 2020-05-01 06:00:00 UTC, 6 h after d01, from wrfinput_d02" in nest.sentence(run.experiment.start_time)
    assert run.grid_ids == (1, 2)


@requires_netcdf_bridge
def test_a_shortened_run_still_has_to_reach_the_nest(tmp_path, monkeypatch):
    from gpuwm.ingest import preflight
    from gpuwm.wrfinput_door import resolve_wrfinput_run
    from gpuwm.wrfinput_forecast import wrfinput_window_seconds

    run = resolve_wrfinput_run(_folder(tmp_path, CHILD_START), check_projection=False)
    monkeypatch.setattr(preflight, "check_forcing_window", lambda seconds, **_: seconds)
    assert wrfinput_window_seconds(run, 7 * 3600.0) == 7 * 3600.0
    with pytest.raises(ValueError, match=r"before d02 starts \(2020-05-01 06:00:00"):
        wrfinput_window_seconds(run, 6 * 3600.0)


def _adapter(feedback, *, child_late, warm=False):
    """A WrfInitialization of d01 and d02 without a card."""
    from datetime import datetime
    from types import SimpleNamespace as NS

    from gpuwm.wrfinput_forecast import WrfInitialization

    starts = {1: datetime(2020, 5, 1), 2: datetime(2020, 5, 1, 1 if child_late else 0)}
    domains = (NS(grid_id=1, parent_id=0), NS(grid_id=2, parent_id=1))
    exp = NS(domains=domains, start_time=starts[1], feedback=feedback, domain_start_time=starts.__getitem__)
    start = NS(mu_press_adj=None)
    adapter = object.__new__(WrfInitialization)
    adapter.inputs = NS(experiment=exp, domains=(NS(grid_id=1, restored="parent file"),))
    adapter.live_born_children = (2,) if child_late else ()
    node = NS(cfg=domains[1], state="nest", parent="parent")
    return adapter, node, NS(nest_start=start)


@pytest.mark.parametrize("feedback", [0, 1])
@pytest.mark.parametrize("child_late", [False, True])
def test_the_end_of_a_nests_start_comes_once_and_at_its_time(monkeypatch, feedback, child_late):
    """A late nest's place is only held at the run's start; its mass is moved at its own start, and the parent, which has
    been running since, is not started again."""
    from gpuwm.ingest import wrfinput_nest_initial

    done = []
    monkeypatch.setattr(wrfinput_nest_initial, "apply_press_adj", lambda state, start: done.append(state))
    monkeypatch.setattr(wrfinput_nest_initial, "restart_parent_domain", lambda parent, restored: done.append(parent))
    adapter, node, bundle = _adapter(feedback, child_late=child_late)
    adapter.finish_nest_start(node, bundle)
    at_the_start = list(done)
    adapter.finish_nest_start(node, bundle, late=True)
    if child_late:
        assert (at_the_start, done) == ([], ["nest"])
    else:
        assert at_the_start == done == (["nest", "parent"] if feedback else ["nest"])


@pytest.mark.parametrize("child_late", [False, True])
def test_only_what_starts_the_run_gets_a_new_vertical_wind(monkeypatch, child_late):
    """THE BREAKAGE: the W of a late nest's file was replaced by the slope wind of its ground; start_em.F:1475 does that
    at the run's start only."""
    from types import SimpleNamespace as NS

    from gpuwm import wrfinput_forecast
    from gpuwm.ingest import lateral_bc, wrfinput

    said = {}
    def restore(restored, run, *, starts_the_run, **_):
        said[run.name] = starts_the_run
        return NS()
    monkeypatch.setattr(wrfinput, "restore_domain_state", restore)
    monkeypatch.setattr(wrfinput_forecast, "wrf_initial_result", lambda restored, state: state)
    monkeypatch.setattr(lateral_bc, "attach_lateral_boundaries", lambda *a, **k: None)
    adapter, _node, _bundle = _adapter(0, child_late=child_late)
    adapter.inputs.boundaries = None
    for gid, parent in ((1, 0), (2, 1)):
        domain = NS(grid_id=gid, parent_id=parent, run=NS(name=f"d{gid:02d}", dfi_opt=0))
        adapter.restore_domain(domain, None, NS(restored=None, landuse=None), start_time=None, scratch_arena=None,
                               dycore_state_workspace=None)
    assert said == {"d01": True, "d02": not child_late}


def test_a_nest_that_wrf_moved_before_its_restart_files_were_written_is_found(tmp_path):
    """The files say where it stands, the namelist where it began; no move of the rest of the run tells it."""
    from types import SimpleNamespace as NS

    from gpuwm.wrfinput_door import _moved_before
    namelist = tmp_path / "namelist.input"
    namelist.write_text("&domains\n i_parent_start = 1, 20, 15,\n j_parent_start = 1, 20, 15,\n/\n")
    stands = lambda *places: NS(domains=[NS(grid_id=gid, parent_id=gid - 1, i_parent_start=i, j_parent_start=j)     # noqa: E731
                                         for gid, (i, j) in enumerate(places, 1)])
    assert _moved_before(stands((1, 1), (20, 20), (15, 15)), namelist, (1, 2)) == ()
    assert _moved_before(stands((1, 1), (20, 23), (15, 15)), namelist, (1, 2)) == (2,)
    assert _moved_before(stands((1, 1), (20, 23), (15, 15)), namelist, ()) == ()        # no restart files
