"""Sub-source-cell downscaling of the initial LAND soil state.

Why this module exists
======================

A forcing model delivers its soil state on its own mesh -- 0.25 degree for
GFS and ERA5 -- and the horizontal stage carries it to the model grid with
WPS's ``sixteen_pt`` overlapping-parabolic interpolant.  That interpolation
is correct: it is a faithful transcription of ``geogrid/src/interp_module.F``
and it is what WPS metgrid does.  What it CANNOT do is invent information
below the source spacing, so every interpolated soil field is a smooth
surface fitted inside each source cell, joined to its neighbours with a
curvature break on the cell boundary.

Nothing downstream fixes that, in WPS/WRF or (until this module) here.  The
consequence is measurable and visible.  On a 3 km European domain forced by
GFS 0.25 degree, a 16-term bicubic fitted inside each source cell explains
``SMOIS`` layer 4 at R2 = 0.99972 and ``TSLB`` layer 4 at 0.99978: those
fields hold essentially ZERO information below 0.25 degrees.  Terrain
(``HGT``, 0.90691) and land use (``LU_INDEX``, 0.51153) measured the same way
DO hold sub-cell information, so the instrument is not simply reporting
smoothness.  ``SMOIS`` never relaxes -- it is a prognostic reservoir -- so the
source mesh stays in the forecast, and it reaches the screen: soil moisture
controls the latent heat flux, the latent heat flux controls 2 m humidity, and
the 2 m dewpoint over land ends up quilted into rectangles 0.25 degrees on a
side (16.8 km by 27.6 km at 53 N).  Correlation between block-scale dewpoint
and block-scale soil moisture reaches +0.41 through the first five forecast
hours, tracking the latent heat flux (+0.415) and collapsing after sunset,
which is the fingerprint of an evaporative pathway rather than a plotting
artifact.

Deliberate divergence from WRF
==============================

**What WRF does.**  ``real.exe`` takes metgrid's interpolated ``SM``/``ST``
layers and uses them as-is.  ``module_initialize_real.F`` adjusts soil
TEMPERATURE for terrain (``adjust_soil_temp_new``, ``module_soil_pre.F``
:993-1073) and floors pathological soil MOISTURE at a constant 0.005
(``account_for_zero_soil_moisture`` :3363-3395), but at no point does it
consult the target grid's own soil texture, and it never rescales moisture.
The soil texture WRF hands Noah (``ISLTYP`` from geogrid's 30 arc-second
STATSGO/FAO dataset) and the soil moisture it hands Noah are therefore
INCONSISTENT with each other by construction: a cell whose 30 arc-second
texture is sand receives the volumetric water content of a 0.25 degree cell
that was mostly clay, which for the same physical wetness is a different
number.  Stock WRF quilts soil moisture exactly like this.

**What gpuwm does.**  Volumetric water content is not the quantity the two
grids share; the dimensionless wetness of the soil is.  So the moisture is
carried across the resolution change as Noah's own degree-of-saturation
ratio and reconstituted against the target grid's texture::

    SRATIO  = (SMC - SMCDRY) / (SMCMAX - SMCDRY)     source-cell texture
    SMC_new = SMCDRY_t + SRATIO * (SMCMAX_t - SMCDRY_t)     target texture

``SMCDRY`` (``SOILPARM.TBL`` DRYSMC) and ``SMCMAX`` (MAXSMC) are the same
air-dry and saturation constants Noah itself uses, and ``SRATIO`` is
literally Noah's direct-evaporation variable (``module_sf_noahlsm.F``:1214).
The source-cell texture is the area mean of the target grid's own texture
parameters over one source cell, because the same 30 arc-second database
describes both meshes and its cell mean is what a 0.25 degree cell can
represent.  Nothing new is fetched and no new dataset is introduced.

**Why this is better and not merely different.**  Three reasons.

1.  It is the only operation available that puts REAL sub-source-cell
    structure into ``SMOIS``.  Smoothing the interpolated field (WPS's
    ``smooth_option``) removes the curvature break and the visible facet
    edges but leaves the block-scale amplitude untouched, because it adds no
    information -- it is cosmetic, and this module is deliberately not that.
2.  It makes soil moisture and soil texture mutually consistent, which is
    what Noah's own hydrology assumes.  Handing Noah a wetness the texture
    cannot support is how a sandy cell starts the forecast at an impossible
    saturation.
3.  It conserves water.  Because the reconstitution is affine in ``SRATIO``
    and the source-cell texture is the cell MEAN of the target texture, the
    source-cell mean of the result equals the source value it came from,
    exactly, whenever ``SRATIO`` is uniform in the cell -- and to within a
    fraction of a percent in practice.  See ``soil_water_change_pct`` on the
    receipt, which every run reports.

**How to reproduce stock WRF.**  Declare, in the experiment TOML::

    [ingest]
    soil_texture_downscale = false

That restores the byte-exact previous behaviour for WRF-comparison work,
and the run receipt records that it was declared.

The deep soil temperature analogue
==================================

``TSLB`` carries the same imprint, and for GFS it is worse than for ERA5:
the four GFS slabs coincide with Noah's four layers, so the layer-form
mapping in :func:`gpuwm.ingest.soil.preprocess_noah_soil` copies them
straight through and the target grid's own deep-soil climatology (``TMN``,
geogrid ``SOILTEMP`` adjusted to the model terrain) never enters the column
at all.  WRF's own ERA5-style path does not have that hole: ``init_soil_2_real``
(``module_soil_pre.F``:1591-1608) brackets the profile with ``TSK`` at 0 m and
``TMN`` at 3 m, so every layer is anchored on the target's deep temperature in
proportion to its depth.

:func:`downscale_deep_soil_temperature` applies exactly that anchoring, and
only to the part of ``TMN`` the source mesh cannot represent::

    TSLB_k += (midpoint_k / 3 m) * (TMN - cellmean(TMN))

The weight is WRF's own linear-in-depth blend toward the 3 m boundary
condition.  Subtracting the source-cell mean means the source keeps every
scale it actually resolves and contributes nothing at the scales it does
not, so the source-cell mean of ``TSLB`` is unchanged, exactly.  Layer 1 is
weighted 0.017 and layer 4 is weighted 0.5, so this is a deep-layer
correction by construction.

One decision per source and resolution
======================================

Whether to downscale, and over how wide a window, is a property of the
pair (source, domain resolution), not of where a domain is drawn.  When
both ends declare a metric grid spacing -- every projected source mapping
(HRRR, RRFS, RAP) and the native HRRR grid on one side, every WPS domain
on the other -- the footprint is the declared source spacing over the
declared domain spacing, each taken to an angle on its own sphere
(:meth:`SoilMeshPlan.from_nominal_spacing`).  So 3 km HRRR onto any 3 km
domain is 0.9998 source cells per target cell (off) and onto any 1 km
domain 2.9994 (on).  Measuring it at each domain's centre instead let the
same HRRR cell get different soil moisture by box placement.  A
latitude/longitude source (GFS, ECMWF, ICON, ERA5) declares degrees, not
metres, and keeps the centre measurement of :meth:`SoilMeshPlan.from_grids`.

Resolution advisory
===================

A domain whose grid spacing is much finer than the forcing mesh is asking
the source for detail it does not have.  :func:`source_mesh_receipt` records
the source spacing on every run and warns once when ``dx`` is finer than
about a fifth of it -- the regime where the imprint is large enough to see.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from collections.abc import Mapping
from pathlib import PurePath

import numpy as np

from gpuwm.config_authority import read_config_tables
from gpuwm.config_keys import KeyRow, key_rows


#: Report the forcing mesh whenever the model resolves more than this many
#: grid cells across one source cell.  Five is where a 0.25 degree quilt
#: first becomes visible in a rendered 2 m field; below it the source cell
#: is only a few grid cells wide and the interpolant's facets are
#: indistinguishable from ordinary gradients.
SOURCE_MESH_ADVISORY_RATIO = 5.0

#: WRF's boundary depth for the deep-soil temperature (``TMN``), the
#: denominator of ``init_soil_2_real``'s linear blend
#: (``module_soil_pre.F``:1591-1608).
DEEP_SOIL_BOUNDARY_DEPTH_M = 3.0

_WRF_REFERENCE_MOISTURE = {
    "wrf_behaviour": (
        "real.exe consumes metgrid's interpolated SM layers unchanged; no "
        "stage consults the target grid's own soil texture, so SMOIS "
        "carries the forcing mesh permanently "
        "(dyn_em/module_initialize_real.F, share/module_soil_pre.F)"),
    "gpuwm_behaviour": (
        "soil moisture crosses the resolution change as Noah's own "
        "degree-of-saturation SRATIO = (SMC-SMCDRY)/(SMCMAX-SMCDRY) "
        "(phys/module_sf_noahlsm.F:1214) and is reconstituted against the "
        "target grid's 30 arc-second texture"),
    "reproduce_wrf": "[ingest] soil_texture_downscale = false",
}

_WRF_REFERENCE_TEMPERATURE = {
    "wrf_behaviour": (
        "init_soil_2_real (share/module_soil_pre.F:1591-1608) anchors the "
        "soil column on TMN at 3 m for level-form sources, but a layer-form "
        "source whose layers already match Noah's is copied straight "
        "through and never sees the target grid's deep-soil climatology"),
    "gpuwm_behaviour": (
        "WRF's own linear-in-depth blend toward TMN is applied to the part "
        "of TMN the source mesh cannot represent, leaving the source-cell "
        "mean of every layer exactly unchanged"),
    "reproduce_wrf": "[ingest] soil_texture_downscale = false",
}


@dataclass(frozen=True)
class SoilMeshPlan:
    """The forcing mesh measured against the target grid.

    ``enabled`` is the case's declaration, not a capability check: a plan
    that knows both spacings but was told ``soil_texture_downscale = false``
    still rides the receipt so the reader can see the defect was left in
    deliberately.
    """

    source_spacing_deg_lat: float
    source_spacing_deg_lon: float
    target_spacing_deg_lat: float
    target_spacing_deg_lon: float
    enabled: bool = True
    spacing_metric: str = "coordinate-components"
    #: The declared spacings a :meth:`from_nominal_spacing` plan was fixed
    #: from, ``((dx, dy, earth radius) of the source, (dx, dy, earth
    #: radius) of the target)`` in metres; ``None`` on a measured plan.
    nominal_spacing_m: tuple | None = None
    #: The moisture was rebuilt on the target grid's own texture already
    #: (gpuwm/ingest/land_state.py, a source with a soil class map), so the
    #: moisture step leaves it as it is; the deep temperature step still runs.
    moisture_on_target_texture: bool = False
    #: The ``(latitude, longitude)`` step of a latitude/longitude source whose
    #: spacings above were measured along the axes of a turned grid.
    source_axes_deg: tuple | None = None

    def __post_init__(self) -> None:
        for name in ("source_spacing_deg_lat", "source_spacing_deg_lon",
                     "target_spacing_deg_lat", "target_spacing_deg_lon"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive finite spacing")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "enabled", bool(self.enabled))
        if self.spacing_metric not in {"coordinate-components",
                                       "great-circle-angle",
                                       "nominal-grid-spacing"}:
            raise ValueError("unknown source mesh spacing metric")
        if (self.nominal_spacing_m is None) != (
                self.spacing_metric != "nominal-grid-spacing"):
            raise ValueError("a nominal-grid-spacing plan carries its "
                             "declared spacings, and only it does")

    @property
    def source_axis_spacing_deg(self) -> tuple[float, float] | None:
        """The source's ``(latitude, longitude)`` step on its own axes, for a
        latitude/longitude source; ``None`` for a projected one."""
        if self.source_axes_deg is not None:
            return self.source_axes_deg
        if self.spacing_metric != "coordinate-components":
            return None
        return self.source_spacing_deg_lat, self.source_spacing_deg_lon

    @property
    def footprint_cells(self) -> tuple[float, float]:
        """One source cell measured in target cells, ``(x, y)``."""
        return (self.source_spacing_deg_lon / self.target_spacing_deg_lon,
                self.source_spacing_deg_lat / self.target_spacing_deg_lat)

    @property
    def resolution_ratio(self) -> float:
        """Target cells across the NARROWER side of one source cell."""
        return float(min(self.footprint_cells))

    @property
    def advisory(self) -> bool:
        """Is the model resolving detail the forcing mesh cannot supply?"""
        return self.resolution_ratio > SOURCE_MESH_ADVISORY_RATIO

    @classmethod
    def from_grids(cls, source_latitude, source_longitude,
                   target_lat, target_lon, *, enabled=True):
        """Measure both meshes from their coordinates.

        ``source_latitude``/``source_longitude`` are the regular source axes
        the horizontal stage interpolated from; ``target_lat``/``target_lon``
        are the two-dimensional mass-point coordinates of the model grid.
        The target spacing is taken at the domain centre, where a Lambert
        grid's degrees-per-cell is representative of the whole domain to
        well inside the accuracy a low-pass footprint needs.
        """
        source_lat = np.asarray(source_latitude, dtype=np.float64)
        source_lon = np.asarray(source_longitude, dtype=np.float64)
        lat = np.asarray(target_lat, dtype=np.float64)
        lon = np.asarray(target_lon, dtype=np.float64)
        if source_lat.ndim != 1 or source_lon.ndim != 1:
            raise ValueError("source axes must be 1-D")
        if source_lat.size < 2 or source_lon.size < 2:
            raise ValueError("source axes must each contain two points")
        if lat.ndim != 2 or lat.shape != lon.shape:
            raise ValueError("target coordinates must be matching 2-D arrays")
        if lat.shape[0] < 3 or lat.shape[1] < 3:
            raise ValueError("target grid is too small to measure spacing")
        jc, ic = lat.shape[0] // 2, lat.shape[1] // 2

        def turned(step):
            # Two longitudes on either side of 180 degrees are neighbours.
            return np.where(np.abs(step) > 180.0, 360.0 - np.abs(step),
                            np.abs(step))

        source_step = (float(np.abs(np.diff(source_lat)).mean()),
                       float(turned(np.diff(source_lon)).mean()))
        along_axes = _source_cell_along_turned_axes(lat, lon, *source_step)
        if along_axes is not None:
            (source_y, source_x), (target_y, target_x) = along_axes
            return cls(
                source_spacing_deg_lat=source_y,
                source_spacing_deg_lon=source_x,
                target_spacing_deg_lat=target_y,
                target_spacing_deg_lon=target_x, enabled=enabled,
                spacing_metric="great-circle-angle",
                source_axes_deg=source_step)
        return cls(
            source_spacing_deg_lat=source_step[0],
            source_spacing_deg_lon=source_step[1],
            target_spacing_deg_lat=float(
                abs(lat[jc + 1, ic] - lat[jc - 1, ic]) / 2.0),
            target_spacing_deg_lon=float(
                turned(lon[jc, ic + 1] - lon[jc, ic - 1]) / 2.0),
            enabled=enabled)


    @classmethod
    def from_projected_grid(cls, source_grid, target_lat, target_lon, *, enabled=True):
        """Measure a reversible source grid at the target centre.

        Only a five-point stencil is transformed; no full source coordinate
        arrays are allocated. Both footprints use great-circle angular length
        (equivalent degrees on the same sphere), so projection rotation and a
        longitude seam cannot turn metres into apparent degrees or zero width.
        The existing regular-axis path retains its coordinate-degree contract.
        """
        lat = np.asarray(target_lat, dtype=np.float64)
        lon = np.asarray(target_lon, dtype=np.float64)
        if lat.ndim != 2 or lat.shape != lon.shape:
            raise ValueError("target coordinates must be matching 2-D arrays")
        if min(lat.shape) < 3:
            raise ValueError("target grid is too small to measure spacing")
        jc, ic = lat.shape[0] // 2, lat.shape[1] // 2
        x, y = source_grid.latlon_to_ij(lat[jc, ic], lon[jc, ic])
        source_lat, source_lon = source_grid.ij_to_latlon(
            np.array([x - 1, x + 1, x, x], dtype=np.float64),
            np.array([y, y, y - 1, y + 1], dtype=np.float64))

        def spacing(lat0, lon0, lat1, lon1):
            dlat = np.deg2rad(lat1 - lat0)
            dlon = np.deg2rad((lon1 - lon0 + 180.0) % 360.0 - 180.0)
            from gpuwm.core import portable_math as pm

            hav = (pm.sin(dlat / 2.0) ** 2 + pm.cos(np.deg2rad(lat0))
                   * pm.cos(np.deg2rad(lat1)) * pm.sin(dlon / 2.0) ** 2)
            return float(np.rad2deg(pm.arcsin(np.sqrt(np.clip(hav, 0, 1)))))

        return cls(
            source_spacing_deg_lat=spacing(source_lat[2], source_lon[2],
                                           source_lat[3], source_lon[3]),
            source_spacing_deg_lon=spacing(source_lat[0], source_lon[0],
                                           source_lat[1], source_lon[1]),
            target_spacing_deg_lat=spacing(lat[jc - 1, ic], lon[jc - 1, ic],
                                           lat[jc + 1, ic], lon[jc + 1, ic]),
            target_spacing_deg_lon=spacing(lat[jc, ic - 1], lon[jc, ic - 1],
                                           lat[jc, ic + 1], lon[jc, ic + 1]),
            enabled=enabled, spacing_metric="great-circle-angle")

    @classmethod
    def from_nominal_spacing(cls, source_spacing_m, target_spacing_m, *,
                             source_earth_radius_m, target_earth_radius_m,
                             enabled=True):
        """Fix the footprint from both grids' DECLARED spacings.

        ``source_spacing_m`` and ``target_spacing_m`` are ``(dx, dy)`` in
        metres on each grid's own sphere; each is carried to an angle on
        its own radius, so a GRIB-sphere source and a WPS-sphere domain are
        compared as the same Earth.  Nothing here depends on where the
        domain sits, so one source at one resolution gets one window and
        one on/off decision everywhere: 3 km HRRR onto a 3 km domain is
        0.9998 source cells per target cell at every placement (off), and
        onto a 1 km domain 2.9994 (on).
        """
        source_dx, source_dy = (float(value) for value in source_spacing_m)
        target_dx, target_dy = (float(value) for value in target_spacing_m)
        source_radius = float(source_earth_radius_m)
        target_radius = float(target_earth_radius_m)
        for name, value in (("source_earth_radius_m", source_radius),
                            ("target_earth_radius_m", target_radius)):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be a positive finite radius")

        def degrees(metres, radius):
            return float(np.rad2deg(metres / radius))

        return cls(
            source_spacing_deg_lat=degrees(source_dy, source_radius),
            source_spacing_deg_lon=degrees(source_dx, source_radius),
            target_spacing_deg_lat=degrees(target_dy, target_radius),
            target_spacing_deg_lon=degrees(target_dx, target_radius),
            enabled=enabled, spacing_metric="nominal-grid-spacing",
            nominal_spacing_m=((source_dx, source_dy, source_radius),
                               (target_dx, target_dy, target_radius)))


def _source_cell_along_turned_axes(lat, lon, step_lat, step_lon):
    """One source cell and one grid cell along the rows and columns of a turned grid.

    ``((source y, source x), (target y, target x))`` in degrees of arc at the
    domain centre, or ``None`` for a grid whose columns run within 30 degrees
    of the meridians: there the latitude step along a column and the longitude
    step along a row are the spacing.  THE BREAKAGE THIS PREVENTS: on a grid
    turned 90 degrees (a polar stereographic domain far from its STAND_LON)
    both steps go to zero, and one source cell came out many times wider than
    the domain; on a domain centred on the pole they are zero, and the
    preparation stopped on "must be a positive finite spacing".  Within two
    cells of the pole every direction occurs, and the source's latitude step
    is the width both ways.
    """
    jc, ic = lat.shape[0] // 2, lat.shape[1] // 2
    rows, columns = np.array([jc, jc + 1, jc - 1, jc, jc]), np.array(
        [ic, ic, ic, ic + 1, ic - 1])
    phi, lam = np.deg2rad(lat[rows, columns]), np.deg2rad(lon[rows, columns])
    points = np.stack([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam),
                       np.sin(phi)], axis=1)
    along_y, along_x = ((points[1] - points[2]) / 2.0,
                        (points[3] - points[4]) / 2.0)
    target = tuple(float(np.rad2deg(np.linalg.norm(step)))
                   for step in (along_y, along_x))
    if not np.isfinite(target).all() or min(target) <= 0.0:
        return None
    if 90.0 - abs(float(lat[jc, ic])) < 2.0 * max(target):
        return (step_lat, step_lat), target
    east = np.array([-np.sin(lam[0]), np.cos(lam[0]), 0.0])
    sine = min(abs(float(along_y @ east)) / float(np.linalg.norm(along_y)), 1.0)
    if sine <= 0.5:
        return None
    cosine = float(np.sqrt(1.0 - sine * sine))
    step_east = step_lon * float(np.cos(phi[0]))
    return (float(np.hypot(step_lat * cosine, step_east * sine)),
            float(np.hypot(step_lat * sine, step_east * cosine))), target


def _declared_metric_spacing_m(grid):
    """``(dx, dy)`` in metres of a grid on a metric WPS projection.

    ``None`` for anything else -- an explicit coordinate pair, a stand-in
    without a projection -- whose footprint can only be measured.
    """
    from gpuwm.static.projection import WRF_MAP_PROJ_CODES

    if getattr(grid, "map_proj", None) not in WRF_MAP_PROJ_CODES:
        return None
    try:
        spacing = (float(grid.dx), float(grid.dy))
    except (AttributeError, TypeError, ValueError):
        return None
    if not all(np.isfinite(value) and value > 0.0 for value in spacing):
        return None
    return spacing


def source_mesh_receipt(plan: SoilMeshPlan, *, announce: bool = True) -> dict:
    """Record the forcing mesh on the run receipt, and warn when it is coarse.

    Always returns a receipt: the soil-state source resolution belongs on
    every run's provenance whether or not it triggered anything.  The
    advisory print fires only when the model is resolving more than
    :data:`SOURCE_MESH_ADVISORY_RATIO` cells across the narrow side of a
    source cell, which is the regime where the quilt is visible.
    """
    footprint_x, footprint_y = plan.footprint_cells
    receipt = {
        "source_spacing_deg": {
            "lat": plan.source_spacing_deg_lat,
            "lon": plan.source_spacing_deg_lon,
        },
        "target_spacing_deg": {
            "lat": plan.target_spacing_deg_lat,
            "lon": plan.target_spacing_deg_lon,
        },
        "source_cell_in_target_cells": {
            "x": footprint_x, "y": footprint_y},
        "resolution_ratio": plan.resolution_ratio,
        "advisory_ratio": SOURCE_MESH_ADVISORY_RATIO,
        "advisory": plan.advisory,
        "downscale_enabled": plan.enabled,
    }
    if plan.spacing_metric != "coordinate-components":
        receipt["spacing_metric"] = plan.spacing_metric
    if plan.nominal_spacing_m is not None:
        receipt["nominal_spacing_m"] = {
            end: {"x": dx, "y": dy, "earth_radius_m": radius}
            for end, (dx, dy, radius) in zip(("source", "target"),
                                             plan.nominal_spacing_m)}
    if announce and plan.advisory:
        print(
            "soil-state source resolution: the forcing mesh is "
            f"{plan.source_spacing_deg_lat:.4g} x "
            f"{plan.source_spacing_deg_lon:.4g} degrees (lat x lon), which "
            f"is {footprint_y:.1f} rows by {footprint_x:.1f} columns of "
            f"this grid, so the "
            "soil state carries no information below "
            f"{plan.resolution_ratio:.1f} grid cells"
            + (" -- texture downscaling is reconstituting the sub-cell "
               "structure from the target grid's own 30 arc-second soil "
               "texture" if plan.enabled else
               " -- texture downscaling is DISABLED by declaration, so the "
               "source mesh will remain visible in SMOIS and in any field "
               "it drives (2 m dewpoint, latent heat flux)"),
            file=sys.stderr)
    return receipt


def _frac_box_mean(values, valid, width_x, width_y):
    """Separable running mean over a FRACTIONAL window, ignoring invalid cells.

    The window is exactly ``width`` cells wide: the two cells straddling the
    edge enter with the fractional weight left over from the integer core.
    A source cell is 5.5 by 9.1 grid cells on the domain this was built for,
    and rounding that to 5 by 9 biases the low-pass by ten percent, which
    lands directly in the reconstituted moisture.

    A running mean is locked to the TARGET grid, not to the source mesh, so
    it can introduce no phase structure of its own -- which is the whole
    point: this operator estimates what a source cell can represent without
    stamping the source mesh anywhere.  ``NaN`` is returned where the window
    contains no valid cell.
    """
    from gpuwm.ingest import host_arrays

    return host_arrays.box_mean(values, valid, width_x, width_y)


def soil_texture_bounds(soil_type, params):
    """``(SMCDRY, SMCMAX, usable)`` for every cell, from ``SOILPARM.TBL``.

    ``usable`` excludes categories outside the table and the WATER row,
    whose ``DRYSMC``/``MAXSMC`` pair (0.0, 1.0) describes no soil.  Land
    cells can legitimately carry that category: geogrid's landmask and its
    dominant soil category are independent fields and disagree along every
    coastline.
    """
    from gpuwm.core.noah import SOIL_COLS

    from gpuwm.ingest.field_formula import compute

    categories = compute("float64(category)", category=soil_type)
    in_table = compute("isfinite(category) & (category == floor(category)) & (category >= 1) & (category <= most)",
                       category=categories, most=int(params.slcats))
    rows = compute("where(known, category, 1.0) - 1", known=in_table, category=categories, dtype=np.int64)
    smcdry, smcmax = (compute("take(table, row)", table=params.soil[:, SOIL_COLS.index(name)], row=rows)
                      for name in ("smcdry", "smcmax"))
    return smcdry, smcmax, compute("known & (dry > 0.0) & (full > dry)", known=in_table, dry=smcdry, full=smcmax)


def downscale_soil_moisture(soil_moisture, *, soil_type, terrestrial,
                            params, plan: SoilMeshPlan,
                            layer_thickness_m=None, announce: bool = True):
    """Reconstitute ``SMOIS`` against the target grid's own soil texture.

    See the module docstring for what WRF does, what this does instead, and
    why.  Returns ``(soil_moisture, receipt)``.  When the plan is disabled,
    when no land cell has a usable texture, or when the target grid is not
    finer than the source mesh, the INPUT ARRAY is returned untouched (same
    object) beside a receipt that says which of those it was, so a
    WRF-comparison run is byte-identical and says so.

    The result is bounded by ``[SMCDRY_t, SMCMAX_t]`` cell by cell, by
    construction: ``SRATIO`` is clipped to ``[0, 1]`` before reconstitution.
    Water, sea ice, and land cells whose soil category is water are left
    exactly as they arrived.
    """
    values = np.asarray(soil_moisture, dtype=np.float64)
    land = np.asarray(terrestrial, dtype=bool)
    if values.ndim != 3 or values.shape[1:] != land.shape:
        raise ValueError(
            "soil_moisture must be (layers, ny, nx) matching the landmask")
    receipt = dict(source_mesh_receipt(plan, announce=announce))
    receipt["wrf_reference"] = dict(_WRF_REFERENCE_MOISTURE)
    if not plan.enabled:
        receipt["applied"] = False
        receipt["reason"] = "declined by [ingest] soil_texture_downscale"
        return soil_moisture, receipt
    if plan.moisture_on_target_texture:
        receipt["applied"] = False
        receipt["reason"] = (
            "the soil-moisture conversion already rebuilt it on the target "
            "grid's own texture (gpuwm/data/soil/land-state.v1.json)")
        return soil_moisture, receipt
    footprint_x, footprint_y = plan.footprint_cells
    if footprint_x <= 1.0 and footprint_y <= 1.0:
        receipt["applied"] = False
        receipt["reason"] = (
            "target grid is not finer than the forcing mesh, so there is no "
            "sub-source-cell scale to reconstitute")
        return soil_moisture, receipt

    smcdry, smcmax, texture = soil_texture_bounds(soil_type, params)
    if smcdry.shape != land.shape:
        raise ValueError("soil_type shape differs from the landmask")
    usable = land & texture
    receipt["land_cells"] = int(np.count_nonzero(land))
    receipt["land_without_texture"] = int(np.count_nonzero(land & ~texture))
    if not usable.any():
        receipt["applied"] = False
        receipt["reason"] = "no land cell carries a usable soil category"
        return soil_moisture, receipt

    # The source cell's effective texture: the area mean of the target
    # grid's own parameters over one source cell, computed over land with a
    # usable category so a coastline cannot pull ocean's (0.0, 1.0) pair
    # into a land cell's denominator.
    smcdry_cell = _frac_box_mean(smcdry, usable, footprint_x, footprint_y)
    smcmax_cell = _frac_box_mean(smcmax, usable, footprint_x, footprint_y)
    span_cell = smcmax_cell - smcdry_cell
    active = usable & np.isfinite(span_cell) & (span_cell > 1e-6)
    receipt["downscaled_cells"] = int(np.count_nonzero(active))
    if not active.any():
        receipt["applied"] = False
        receipt["reason"] = "no land cell has a usable source-cell texture"
        return soil_moisture, receipt

    from gpuwm.ingest import host_arrays

    thickness = (NOAH_DEFAULT_LAYER_THICKNESS_M if layer_thickness_m is None
                 else np.asarray(layer_thickness_m, dtype=np.float64))
    weighed = thickness.size == values.shape[0]
    result, figures, water = host_arrays.texture_downscale(
        values, active, smcdry, smcmax, smcdry_cell, smcmax_cell, thickness=thickness if weighed else None)
    per_layer = {
        f"SMOIS_L{layer + 1}": {
            "mean_abs_change": float(mean), "max_abs_change": float(most), "sratio_mean": float(place),
            "sratio_clipped_dry": int(dry), "sratio_clipped_saturated": int(wet)}
        for layer, (mean, most, place, dry, wet) in enumerate(figures)}
    clipped_dry, clipped_wet = (int(figures[:, column].sum()) for column in (3, 4))
    receipt.update({
        "applied": True,
        "fields": per_layer,
        "sratio_clipped_dry": clipped_dry,
        "sratio_clipped_saturated": clipped_wet,
        "sratio_samples": int(np.count_nonzero(active)) * values.shape[0],
    })
    # The soil-water budget needs the column geometry these layers sit on.
    # A caller whose layers are NOT the ones it passed -- the RUC route,
    # whose source profiles are on the source's own depths and whose layer
    # count varies by geometry arm -- gets no budget rather than one
    # weighted by the wrong column, and NEVER a NaN: the receipt is
    # canonicalized with ``allow_nan=False`` on its way into proof.json,
    # so a NaN here would refuse the whole preparation at the very end.
    change = None
    if weighed and values.shape[0] > 0:
        cells = max(int(np.count_nonzero(active)), 1)
        before, after = (float(value) for value in water)
        change = 100.0 * (after - before) / max(abs(before), 1e-30)
        receipt["soil_water_kg_m2"] = {
            "before": before * 1000.0 / cells,
            "after": after * 1000.0 / cells,
        }
        receipt["soil_water_change_pct"] = change
    if announce:
        budget = ("domain soil water moved "
                  f"{change:+.3f}%; " if change is not None else "")
        print(
            "soil texture downscaling: SMOIS reconstituted on "
            f"{receipt['downscaled_cells']} land cell(s) as Noah's SRATIO "
            "against the target grid's own 30 arc-second soil texture "
            f"(one source cell spans {footprint_y:.1f} rows by "
            f"{footprint_x:.1f} columns of this grid); {budget}"
            f"{clipped_dry} value(s) clipped at air-dry and {clipped_wet} at "
            "saturation.  Stock WRF leaves the forcing mesh in SMOIS; "
            "declare [ingest] soil_texture_downscale = false to reproduce it",
            file=sys.stderr)
    return result, receipt


#: Noah's four layer thicknesses, repeated here so this module can weigh a
#: soil-water budget without importing the soil preprocessor it is called
#: FROM.  :mod:`gpuwm.ingest.soil` owns the authoritative copy and passes
#: its own array in; a drift between the two is refused at import.
NOAH_DEFAULT_LAYER_THICKNESS_M = np.array([0.10, 0.30, 0.60, 1.00],
                                          dtype=np.float64)

#: Noah's four layer midpoints, same discipline as the thicknesses above.
NOAH_DEFAULT_LAYER_MIDPOINTS_M = np.array([0.05, 0.25, 0.70, 1.50],
                                          dtype=np.float64)


def _refuse_soil_geometry_drift() -> None:
    """Refuse at import if this module's fallback geometry has drifted.

    :mod:`gpuwm.ingest.soil` owns Noah's layer geometry and passes its own
    arrays in on every production call; the copies above exist only so a
    caller that omits them still gets a correct budget and a correct depth
    weight.  A silent disagreement between the two would produce a
    plausible wrong number in a receipt and a plausible wrong weight on
    the deep layers, which is exactly the failure mode this project
    refuses to ship.  The import is local because :mod:`gpuwm.ingest.soil`
    imports THIS module.
    """
    from gpuwm.ingest import soil

    for label, here, there in (
            ("thicknesses", NOAH_DEFAULT_LAYER_THICKNESS_M,
             soil.NOAH_LAYER_THICKNESS_M),
            ("midpoints", NOAH_DEFAULT_LAYER_MIDPOINTS_M,
             soil.NOAH_LAYER_MIDPOINTS_M)):
        if not np.array_equal(here, np.asarray(there, dtype=np.float64)):
            raise AssertionError(
                f"gpuwm.ingest.soil_downscale's fallback Noah layer {label} "
                f"{here.tolist()} disagree with gpuwm.ingest.soil's "
                f"{np.asarray(there).tolist()}")


def downscale_deep_soil_temperature(soil_temperature, *,
                                    deep_soil_temperature, terrestrial,
                                    plan: SoilMeshPlan,
                                    layer_midpoints_m=None,
                                    announce: bool = True):
    """Anchor ``TSLB`` on the sub-source-cell part of the target's ``TMN``.

    WRF's ``init_soil_2_real`` blends every soil layer linearly between
    ``TSK`` at 0 m and ``TMN`` at 3 m.  A layer-form source whose layers
    already match Noah's skips that blend entirely, so the target grid's own
    deep-soil climatology never reaches the column.  This applies WRF's own
    weight to the part of ``TMN`` the forcing mesh cannot represent::

        TSLB_k += (midpoint_k / 3 m) * (TMN - cellmean(TMN))

    Subtracting the source-cell mean is what makes this a downscaling rather
    than a nudge: the source keeps every scale it resolves, and the
    source-cell mean of each layer is unchanged.  Returns
    ``(soil_temperature, receipt)``; the input array is returned untouched
    when the plan is disabled or there is no sub-source-cell scale.
    """
    values = np.asarray(soil_temperature, dtype=np.float64)
    deep = np.asarray(deep_soil_temperature, dtype=np.float64)
    land = np.asarray(terrestrial, dtype=bool)
    if values.ndim != 3 or values.shape[1:] != land.shape:
        raise ValueError(
            "soil_temperature must be (layers, ny, nx) matching the landmask")
    if deep.shape != land.shape:
        raise ValueError("deep_soil_temperature shape differs from the "
                         "landmask")
    midpoints = (NOAH_DEFAULT_LAYER_MIDPOINTS_M if layer_midpoints_m is None
                 else np.asarray(layer_midpoints_m, dtype=np.float64))
    if midpoints.size != values.shape[0]:
        raise ValueError("layer_midpoints_m does not match the layer count")
    receipt = {"wrf_reference": dict(_WRF_REFERENCE_TEMPERATURE),
               "downscale_enabled": plan.enabled}
    if not plan.enabled:
        receipt["applied"] = False
        receipt["reason"] = "declined by [ingest] soil_texture_downscale"
        return soil_temperature, receipt
    footprint_x, footprint_y = plan.footprint_cells
    if footprint_x <= 1.0 and footprint_y <= 1.0:
        receipt["applied"] = False
        receipt["reason"] = (
            "target grid is not finer than the forcing mesh, so there is no "
            "sub-source-cell scale to reconstitute")
        return soil_temperature, receipt
    cell_mean = _frac_box_mean(deep, land, footprint_x, footprint_y)
    active = land & np.isfinite(cell_mean)
    if not active.any():
        receipt["applied"] = False
        receipt["reason"] = "no land cell has a usable deep-temperature mean"
        return soil_temperature, receipt
    from gpuwm.ingest import host_arrays

    weights = [float(midpoint) / DEEP_SOIL_BOUNDARY_DEPTH_M for midpoint in midpoints]
    result, figures, spread = host_arrays.deep_soil_downscale(values, active, deep, cell_mean, np.asarray(weights))
    per_layer = {
        f"TSLB_L{layer + 1}": {"weight": weight, "rms_change_k": float(rms), "max_abs_change_k": float(most)}
        for layer, (weight, (rms, most)) in enumerate(zip(weights, figures))}
    receipt.update({
        "applied": True,
        "cells": int(np.count_nonzero(active)),
        "deep_anomaly_std_k": spread,
        "fields": per_layer,
        "boundary_depth_m": DEEP_SOIL_BOUNDARY_DEPTH_M,
    })
    if announce:
        deepest = per_layer[f"TSLB_L{values.shape[0]}"]
        print(
            "deep soil temperature downscaling: TSLB anchored on the "
            f"sub-source-cell part of TMN across {receipt['cells']} land "
            f"cell(s) with WRF's own linear-in-depth weight; layer "
            f"{values.shape[0]} moved {deepest['rms_change_k']:.4f} K rms "
            f"(max {deepest['max_abs_change_k']:.4f} K).  Each layer's "
            "source-cell mean is unchanged",
            file=sys.stderr)
    return result, receipt


__all__ = [
    "DEEP_SOIL_BOUNDARY_DEPTH_M",
    "NOAH_DEFAULT_LAYER_MIDPOINTS_M",
    "NOAH_DEFAULT_LAYER_THICKNESS_M",
    "SOURCE_MESH_ADVISORY_RATIO",
    "SoilMeshPlan",
    "INGEST_TABLE_KEYS",
    "INGEST_TABLE_ROWS",
    "declared_soil_texture_downscale",
    "downscale_deep_soil_temperature",
    "downscale_soil_moisture",
    "parse_ingest_table",
    "soil_mesh_plan_from_case",
    "soil_texture_bounds",
    "source_mesh_receipt",
]


#: The ``[ingest]`` table of an experiment TOML: ingest POLICY, owned by
#: this module the way ``[fetch]`` is owned by :mod:`gpuwm.fetch` and
#: ``[static]`` by :mod:`gpuwm.static.highres_production`.
#:
#: It is a table of its own rather than a ``[case_data]`` key because
#: ``[case_data]`` selects the ERA5 config-driven route and declares that
#: route's inputs; a policy every route honours must not drag a routing
#: decision along with it.  A `gpuwm go` config carries no ``[case_data]``
#: at all, and that is the door most users come through -- a switch they
#: cannot reach from it is not shipped.
#:
#: Each key is one declared row (:mod:`gpuwm.config_keys`), and the key
#: list is read off the rows, so the table and its types cannot drift.
INGEST_TABLE_ROWS = key_rows(
    KeyRow("soil_texture_downscale", "boolean", True,
           "downscale the initial land soil state below the forcing's "
           "mesh; false keeps WPS's plain interpolation"),
    # The GFS route's three preparation choices (gpuwm.case_data.
    # gfs_preparation_policy); gfs_snow_convention acts on every route whose
    # snow water is NCEP's.  They lived only in [case_data], which a
    # `gpuwm domain` / `gpuwm go` GFS config does not carry and cannot
    # carry without declaring the ERA5 route's forcing, Vtable and the rest,
    # so on the prepared GFS route the switches could not be set at all
    # (door item 7, 2026-11-12).  [case_data] still accepts them.
    KeyRow("cloud_fields", "string", "source",
           "cloud water, cloud ice, rain, snow and graupel of a start and its "
           "edges: source takes what the source publishes; wrf takes only what "
           "its WPS Vtable reads, so a GFS, ERA5 or ECMWF start is clear, and is "
           "the default under strict numerics and wrf_compat"),
    KeyRow("gfs_lake_ice", "string", "observed",
           "the name lake_ice had while the GFS route alone read it; still read"),
    KeyRow("gfs_lake_skin", "string", "air_temperature",
           "GFS route lake skin temperature: air_temperature gives a lake with "
           "no GFS water near it the day's mean 2 m air; wps takes the nearest "
           "GFS water however far, and is the default under strict numerics "
           "and wrf_compat"),
    KeyRow("gfs_snow_convention", "string", "wps",
           "snow water of NCEP's global files, read or borrowed: wps doubles "
           "WEASD, as WPS does; raw keeps the published WEASD and SNOD"),
    KeyRow("lake_ice", "string", "observed",
           "lake ice of a start: observed freezes the lakes the daily IMS "
           "analysis sees frozen; wps keeps the source's own ice and fetches "
           "nothing. Unset, a source with lake ice of its own keeps it, and so "
           "does every source but GFS under strict numerics and wrf_compat"),
    KeyRow("snow_depth", "string", "source",
           "snow depth of a start: source takes the depth or density the "
           "source or its lender publishes; wrf lays GFS's, ERA5's and a "
           "lent snow water at real.exe's 200 kg/m3, and is the default "
           "under water_temperature_policy = wrf_compat"),
)
INGEST_TABLE_KEYS = tuple(INGEST_TABLE_ROWS)

#: The values a string row of ``[ingest]`` takes; the first is the row's
#: default.  Kept equal to the [case_data] spellings (gpuwm.case_data
#: GFS_LAKE_ICE_CHOICES / GFS_LAKE_SKIN_CHOICES, tests/test_lake_ice.py).
INGEST_TABLE_CHOICES = {
    "cloud_fields": ("source", "wrf"),
    "gfs_lake_ice": ("observed", "wps"),
    "gfs_lake_skin": ("air_temperature", "wps"),
    "gfs_snow_convention": ("wps", "raw"),
    "lake_ice": ("observed", "wps"),
    "snow_depth": ("source", "wrf"),
}


def parse_ingest_table(table, *, source: str) -> dict:
    """Validate an experiment TOML's ``[ingest]`` table, fail-loud."""
    if not isinstance(table, dict):
        raise ValueError(f"[ingest] of {source} must be a table")
    unknown = sorted(set(table) - set(INGEST_TABLE_KEYS))
    if unknown:
        raise ValueError(
            f"[ingest] of {source} has unknown key(s): {unknown}; known "
            f"keys are {list(INGEST_TABLE_KEYS)}")
    # ``None`` when absent, not the row's default: callers tell a
    # declaration from silence (declared_soil_texture_downscale).
    parsed = {key: (row.check(table[key], where=f"[ingest] of {source}")
                    if key in table else None)
              for key, row in INGEST_TABLE_ROWS.items()}
    for key, choices in INGEST_TABLE_CHOICES.items():
        if parsed[key] is not None and parsed[key] not in choices:
            raise ValueError(
                f"{key} in [ingest] of {source} must be one of "
                + ", ".join(repr(value) for value in choices)
                + f", got {parsed[key]!r}.")
    return parsed


def declared_soil_texture_downscale(source=None) -> bool:
    """Is the reconstitution enabled?  Silence means YES.

    ``source`` is whatever the calling route has: a path to an experiment
    TOML, its parsed table mapping, an object carrying a
    ``soil_texture_downscale`` attribute, or ``None``.  Only an explicit ``[ingest] soil_texture_downscale = false``
    turns it off, because this is a correctness remedy rather than an
    experiment: a bare default run must stop showing the defect, and the
    declaration exists so WRF-comparison work can put it back on purpose.

    A config that cannot be read at all is NOT silently treated as a
    refusal: the reconstitution stays on and the config's real problem is
    reported by whichever loader owns it.
    """
    if source is None:
        return True
    declared = getattr(source, "soil_texture_downscale", None)
    if isinstance(source, Mapping) and source.get("ingest") is not None:
        declared = parse_ingest_table(
            source["ingest"], source="parsed configuration")["soil_texture_downscale"]
    if declared is None and isinstance(source, (str, bytes, PurePath)):
        import tomllib

        try:
            raw = read_config_tables(os.fsdecode(source))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            return True
        table = raw.get("ingest")
        if table is not None:
            declared = parse_ingest_table(
                table, source=str(source))["soil_texture_downscale"]
    row = INGEST_TABLE_ROWS["soil_texture_downscale"]
    if declared is None:
        return row.default
    return row.check(declared, where="[ingest]")


def soil_mesh_plan_from_case(source_snapshot, target, case_data=None, *,
                             enabled=None, source_grid=None):
    """The plan a route hands to the soil preprocessor, or ``None``.

    Both ends are taken as OBJECTS rather than as coordinate arrays, and
    this function owns both guards, because "there is nothing to measure"
    is an answer it has to be able to give: not every source exposes a
    mesh, and a stand-in snapshot or
    grid in a test has neither axes nor mass coordinates.  Reaching into
    ``.latitude`` or ``.latlon_mass()`` at the call site instead turned
    that answer into an ``AttributeError`` at every front door -- twice,
    once per end.

    ``source_snapshot`` is the forcing snapshot the soil came off.
    ``source_grid`` optionally supplies its reversible index/latitude geometry
    when the snapshot has no regular axes. It takes precedence over axes.
    ``target`` is either the model grid (anything with ``latlon_mass()``)
    or an explicit ``(latitude, longitude)`` pair of two-dimensional mass
    coordinates.

    ``None`` is not silent: :func:`gpuwm.ingest.soil.preprocess_noah_soil`
    announces once per process that the route declared no source mesh.

    ``enabled`` overrides the declaration for a caller that has already
    resolved it -- ``prepare_real_case`` takes it as a parameter, because
    its caller holds the config and it does not.

    A ``target`` grid on a metric projection paired with a source that
    declares its metric spacing (a projected snapshot, or ``source_grid``
    on a gpuwm projection) gets the fixed nominal plan; only a source or a
    target with no declared spacing is measured at the domain centre.
    """
    mass_latlon = getattr(target, "latlon_mass", None)
    if mass_latlon is not None:
        target_lat, target_lon = mass_latlon()
    else:
        try:
            target_lat, target_lon = target
        except (TypeError, ValueError):
            return None
    if (getattr(target_lat, "shape", None) is None
            or getattr(target_lon, "shape", None) is None):
        return None
    resolved_enabled = (declared_soil_texture_downscale(case_data)
                        if enabled is None else bool(enabled))
    # A source and a domain that both DECLARE a metric spacing are compared
    # on those declarations, never on a measurement at the domain centre.
    # Measured, 3 km HRRR onto 3 km domains on HRRR's own cone came out
    # 0.99984, 1.00136, 1.012 or 1.0355 source cells per target cell by
    # placement, so the downscale switched itself on or off with where the
    # box was drawn and the same HRRR cell got different soil moisture
    # (national-lattice prep study, 2026-10-08).
    from gpuwm.static.projection import EARTH_RADIUS_M

    target_spacing_m = _declared_metric_spacing_m(target)
    if source_grid is not None:
        source_spacing_m = _declared_metric_spacing_m(source_grid)
        if source_spacing_m is not None and target_spacing_m is not None:
            # gpuwm's own projection classes are all on the WPS sphere.
            return SoilMeshPlan.from_nominal_spacing(
                source_spacing_m, target_spacing_m,
                source_earth_radius_m=EARTH_RADIUS_M,
                target_earth_radius_m=EARTH_RADIUS_M,
                enabled=resolved_enabled)
        return SoilMeshPlan.from_projected_grid(
            source_grid, target_lat, target_lon, enabled=resolved_enabled)
    latitude = getattr(source_snapshot, "latitude", None)
    longitude = getattr(source_snapshot, "longitude", None)
    if latitude is None or longitude is None:
        return None
    latitude = np.asarray(latitude, dtype=np.float64)
    longitude = np.asarray(longitude, dtype=np.float64)
    if latitude.ndim != 1 or longitude.ndim != 1:
        return None
    projection = getattr(source_snapshot, "projection", None)
    if projection is not None and target_spacing_m is not None:
        # A projected source declares its spacing and the sphere it is
        # measured on (mapping.grid.parameters, required on every
        # projected mapping).
        from gpuwm.source_coverage import source_sphere_radius_m

        parameters = projection["parameters"]
        return SoilMeshPlan.from_nominal_spacing(
            (parameters["dx_m"], parameters["dy_m"]), target_spacing_m,
            source_earth_radius_m=source_sphere_radius_m(
                parameters["earth_radius_m"], parameters["shape_of_earth"]),
            target_earth_radius_m=EARTH_RADIUS_M,
            enabled=resolved_enabled)
    if projection is not None:
        # Projected axes carry metres in `axis_unit_m` units; the mesh
        # plan compares spacings in degrees, so convert the source mesh to
        # equivalent degrees of latitude (1 degree = 111,195 m on the WPS
        # sphere) rather than comparing metres against degrees silently.
        unit_m = float(projection["parameters"]["axis_unit_m"])
        metres_per_degree = 111_195.0
        latitude = latitude * (unit_m / metres_per_degree)
        longitude = longitude * (unit_m / metres_per_degree)
    return SoilMeshPlan.from_grids(
        latitude, longitude, target_lat, target_lon,
        enabled=resolved_enabled)
