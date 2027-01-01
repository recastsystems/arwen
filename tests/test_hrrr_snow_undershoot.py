"""Projected HRRR snow uses the same four-point support for water and depth."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from gpuwm.ingest.hrrr import _ProjectedCpuPlan, interpolate_hrrr_to_lambert
from test_hrrr_island_donor import _HostBackend, _nest_grid, _window_snapshot


pytestmark = pytest.mark.requires_capability("masked_stencil_bridge")


def _map(snapshot, landmask=None):
    if landmask is None:
        # Isolate the inland operator from coastal matching.
        fields = dict(snapshot.fields)
        fields["LANDSEA"] = np.ones((snapshot.ny, snapshot.nx), dtype=np.float32)
        snapshot = replace(snapshot, fields=fields)
        landmask = np.ones((216, 222))
    return interpolate_hrrr_to_lambert(
        snapshot, _nest_grid(), target_landmask=landmask,
        surface_fallback_radius=8, backend=_HostBackend(),
        target_name="domain 2")


def test_mixed_density_snow_keeps_its_depth_and_bare_patches():
    base = _window_snapshot()
    fields = dict(base.fields)
    # Across the two thin columns the old parabola at the midpoint maps
    # [10, 2, 2, 10] kg/m2 to 1 kg/m2 but [.1, .005, .005, .1] m below
    # zero. Clipping only depth forced Noah to replace it at 200 kg/m3.
    # Include bare ground to exercise partial and wholly bare footprints.
    for name, deep, thin in (("SNOW", 10.0, 2.0), ("SNOWH", 0.1, 0.005)):
        values = np.full_like(fields[name], deep)
        values[:, 1::8] = values[:, 2::8] = thin
        values[::8, :] = values[1::8, :] = 0.0
        fields[name] = values
    mapped = _map(replace(base, fields=fields))
    lat, lon = _nest_grid().latlon_mass()
    plan = _ProjectedCpuPlan(base, lat, lon, _HostBackend())
    old_water = plan.apply(fields["SNOW"], method="parabolic")
    old_depth = plan.apply(fields["SNOWH"], method="parabolic")
    assert np.any((old_water > 0) & (old_depth < 0))

    for name in ("SNOW", "SNOWH"):
        expected = plan._apply_numpy(fields[name], method="bilinear")
        np.testing.assert_array_equal(mapped.fields[name], expected)
        assert mapped.horizontal_operators[name] == "bilinear;coastal-matching:four_pt+average_4pt"
    water, depth = mapped.fields["SNOW"], mapped.fields["SNOWH"]
    assert np.any(water == 0) and np.any(water > 0)
    np.testing.assert_array_equal(water == 0, depth == 0)
    covered = depth > 0
    density = water[covered] / depth[covered]
    assert density.min() >= 100.0 - 1e-4
    assert density.max() <= 400.0 + 1e-4


def test_snow_at_the_coast_takes_land_donors_and_fills_water_with_zero():
    base = _window_snapshot()
    fields = dict(base.fields)
    lat, lon = _nest_grid().latlon_mass()
    plan = _ProjectedCpuPlan(base, lat, lon, _HostBackend())
    land = plan.apply(fields["LANDSEA"], method="nearest")
    assert land.any() and not land.all()
    for name, value in (("SNOW", 16.0), ("SNOWH", 0.125)):
        fields[name] = value * fields["LANDSEA"]
    mapped = _map(replace(base, fields=fields), land)
    for name, value in (("SNOW", 16.0), ("SNOWH", 0.125)):
        np.testing.assert_array_equal(mapped.fields[name], value * land)


def test_a_negative_source_is_left_for_the_snow_admission():
    base = _window_snapshot()
    fields = dict(base.fields)
    # Place the bad donor inside the target footprint, away from the halo.
    snow = fields["SNOW"].copy()
    i, j = base.nx // 2, base.ny // 2
    snow[j:j + 2, i:i + 2] = -9999.0
    fields["SNOW"] = snow
    mapped = _map(replace(base, fields=fields))
    assert np.min(mapped.fields["SNOW"]) < 0.0


def test_registered_crop_does_not_seed_bare_cells_across_the_snow_line():
    from gpuwm.ingest.hrrr import hrrr_source_grid
    from gpuwm.static.lambert import LambertGrid

    base = _window_snapshot()
    fields = dict(base.fields)
    fields["LANDSEA"] = np.ones_like(fields["LANDSEA"])
    fields["SNOW"] = np.zeros_like(fields["SNOW"])
    fields["SNOW"][:, ::2] = 10.0
    # The southern row of the old stencil has a bare pair. The product
    # of its two 1e-20 sentinels is subnormal in FP32. Its row result
    # becomes zero, so the north-south pass drops even a deep pack.
    fields["SNOW"][38:42, 38:42] = [
        [0., 0., 57.125, 59.625],
        [0., 0., 0., 58.1875],
        [0., 0., 184.5, 186.34375],
        [0., 0., 76.75, 111.71875],
    ]
    fields["SNOWH"] = fields["SNOW"] * np.float32(.005)
    fields["SNOWH"][40, 40] = 1.322
    # A true native crop whose reference coordinates have sub-metre
    # rounding, like a 3 km domain cut from the static-source grid.
    source = hrrr_source_grid()
    lat, lon = source.ij_to_latlon(base.i_start + 21 - 0.00007,
                                 base.j_start + 21 - 0.00001)
    grid = LambertGrid(ref_lat=float(lat), ref_lon=float(lon),
                       truelat1=source.truelat1, truelat2=source.truelat2,
                       stand_lon=source.stand_lon, dx=source.dx, dy=source.dy,
                       known_x=1., known_y=1., e_we=51, e_sn=51)
    plan = _ProjectedCpuPlan(base, *grid.latlon_mass(), _HostBackend())
    previous = plan.apply(fields["SNOW"], method="parabolic")
    assert previous[20, 20] == 0.0 and fields["SNOW"][40, 40] == 184.5
    mapped = interpolate_hrrr_to_lambert(
        replace(base, fields=fields), grid, target_landmask=np.ones((50, 50)),
        surface_fallback_radius=8, backend=_HostBackend())
    for key in ("SNOW", "SNOWH"):
        np.testing.assert_array_equal(mapped.fields[key], fields[key][20:70, 20:70])
