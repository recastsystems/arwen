"""A followed nest goes on with the ground's vapour and the water on its leaves.

Every segment of a following child starts its land model anew.  QVG, QCG, SOILT1 and CANWAT come from the earlier segment's
checkpoint on shared ground and from the parent's file elsewhere; RUC's first step takes saturated ground where none is given.
"""
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from conftest import requires_netcdf_bridge
from gpuwm import offline_child_run, offline_child_warm as warm
from test_offline_child_ice_thickness import PLACE, WHEN, _parent

GIVEN = {"QVG": 0.0125, "QCG": 0.0, "SOILT1": 290.0, "CANWAT": 0.2}


def _with_ground(path):
    _parent(path)
    with netCDF4.Dataset(path, "a") as dataset:
        for name, value in GIVEN.items():
            dataset.createVariable(name, "f4", ("Time", "south_north", "west_east"))[:] = value
    return path


def _derived(path, **changes):
    from gpuwm.offline_child import derive_child_surface_from_parent
    return derive_child_surface_from_parent(path, placement=PLACE, num_soil_layers=4, **changes)


def _own_geography(path, **changes):
    from gpuwm.offline_child_geography import surface_on_child_geography
    flat = np.zeros((9, 12), np.float32)
    static = {"LU_INDEX": flat + 17, "LANDMASK": flat, "SCT_DOM": flat + 14, "TMN": flat + 271,
              "GREENFRAC": np.zeros((12, 9, 12), np.float32)}
    geography = SimpleNamespace(fields=static, landuse_attrs=dict(
        MMINLU="MODIFIED_IGBP_MODIS_NOAH", ISWATER=17, ISLAKE=21, ISICE=15))
    return surface_on_child_geography(path, placement=PLACE, geography=geography, num_soil_layers=4, valid_time=WHEN,
                                      terrain_child=flat, **changes)


@requires_netcdf_bridge
@pytest.mark.parametrize("surface", (_derived, _own_geography))
def test_a_followed_nest_reads_the_parents_ground(tmp_path, surface):
    path = _with_ground(tmp_path / "wrfout_d01_2025-12-22_12_00_00")
    fields = surface(path, ground_water=True).fields
    for name, value in GIVEN.items():
        np.testing.assert_allclose(fields[name], value, rtol=1e-6)
    plain = surface(path)                                       # any other child: the fields and the receipt of before
    assert not set(GIVEN) & (set(plain.fields) | set(plain.receipt["carried_fields"]))


@requires_netcdf_bridge
@pytest.mark.parametrize("surface", (_derived, _own_geography))
def test_a_parent_without_ground_vapour_starts_a_followed_nest_as_before(tmp_path, surface):
    path = _parent(tmp_path / "wrfout_d01_2025-12-22_12_00_00")
    assert set(surface(path, ground_water=True).fields) == set(surface(path).fields)


def test_the_land_model_starts_from_it():
    given = {name: np.full((2, 3), value, "f4") for name, value in {**GIVEN, "T2": 289.0}.items()}
    held = {name: np.zeros((2, 3), "f4") for name in ("qvg", "qcg", "soilt1", "canwat", "t2")}
    offline_child_run.seed_surface(held, given, np)
    assert {name: float(value[0, 0]) for name, value in held.items()} == {
        "qvg": np.float32(0.0125), "qcg": 0.0, "soilt1": 290.0, "canwat": np.float32(0.2), "t2": 289.0}
    noah = {"canwat": np.zeros((2, 3), "f4")}
    offline_child_run.seed_surface(noah, given, np)
    assert set(noah) == {"canwat"} and (noah["canwat"] == np.float32(0.2)).all()


@pytest.mark.parametrize("args, land, exact, taken", [
    (dict(moving_child=True), 3, False, True), (dict(moving_child=True), 3, True, False),
    (dict(moving_child=True), 2, False, False), (dict(), 3, False, False)])
def test_only_a_followed_nest_with_ruc_takes_it(monkeypatch, args, land, exact, taken):
    from gpuwm import wrf_exact
    monkeypatch.setattr(wrf_exact, "ENABLED", exact)
    assert offline_child_run.takes_parent_ground(
        SimpleNamespace(**args), SimpleNamespace(sf_surface_physics=land)) is taken


def test_a_move_carries_it_over_the_shared_ground():
    assert {"qvg", "qcg", "soilt1"} <= set(warm.GROUND_FIELDS)
    from gpuwm.core.nest_relocation import Placement, plan_relocation
    plan = plan_relocation(placement_from=Placement(grid_id=2, i_parent_start=4, j_parent_start=4),
                           placement_to=Placement(grid_id=2, i_parent_start=6, j_parent_start=4),
                           parent_grid_ratio=1, child_nx=12, child_ny=9)
    old, new = np.full((9, 12), 0.011, "f4"), np.full((9, 12), 0.015, "f4")
    fields = {"qvg": new.copy(), "canwat": new.copy()}
    stored = {"fields/qvg": old, "fields/canwat": old}
    stamped = warm.carry_ground(fields, stored, plan, ("qvg", "qcg", "canwat"), None, "c")
    assert stamped == {"qvg": 90, "canwat": 90}
    np.testing.assert_array_equal(fields["qvg"][:, :10], old[:, :10])
    np.testing.assert_array_equal(fields["qvg"][:, 10:], new[:, 10:])       # new ground: the parent's, not 0


@pytest.mark.parametrize("ground", (True, False))
def test_a_warm_start_carries_it_for_a_followed_nest_alone(tmp_path, monkeypatch, ground):
    """``--warm-from`` is a door of its own: a child started there without ``--follow`` starts its ground as before."""
    from gpuwm.core import diagnostics
    from gpuwm.ingest import nest_init
    names = ("qvg", "qcg", "soilt1", "canwat")
    fields = {name: np.zeros((9, 12), "f4") for name in names}
    stored = {f"fields/{name}": np.full((9, 12), 2.0, "f4") for name in names}
    monkeypatch.setattr(warm, "_load", lambda path: ({}, stored))
    monkeypatch.setattr(diagnostics, "update_diagnostics", lambda *args: None)
    monkeypatch.setattr(nest_init, "seed_rk_time_t_copies", lambda child: [])
    cfg = SimpleNamespace(grid_id=2, nx=12, ny=9, nz=8, dx=320, dy=320, sf_surface_physics=3, sf_surface_mosaic=0)
    warm.apply_warm_start(SimpleNamespace(), cfg, SimpleNamespace(fields=fields), checkpoint=tmp_path / "earlier.npz",
                          shift=(2, 0), **(dict(ground=True) if ground else {}))
    assert (fields["canwat"][:, :10] == 2).all()                # carried for every child, as before
    assert all(bool(fields[name].any()) is ground for name in names[:3])
