"""Where a source's native grid reaches, computed from declared table data.

A REGIONAL source is one whose native grid stops somewhere: ICON-EU ends at
the edge of Europe, RAP at the edge of North America, HRRR and RRFS at the
edge of the CONUS Lambert.  Every front door that plans against a source --
the ``gpuwm domain`` wizard's fitted root, ``gpuwm fetch``'s ``--area``
gate -- has to be able to ask "does this source reach my target", and the
answer must be the SAME answer in both places or the wizard emits a plan the
fetch refuses (the field defect that retired the hand-held CONUS box).

The answer is table data.  A row in :mod:`gpuwm.source_adapters` declares
the source's grid with the numbers a GRIB grid-definition section already
carries; this module turns that declaration into the two things a front door
asks for.  Adding a regional model is therefore a row, not a function -- the
arbitrary acceptance test applied to coverage.

The two questions, and why they are not the same question:

``envelope()``
    The ``(south, west, north, east)`` lat/lon bounding box, for clamping and
    formatting an ``--area`` hint.  For a wide Lambert grid the bounding box
    is LOOSER than the grid (grid 221's top row swings past 85 N), so it is
    the right shape for a box to be clamped into and the wrong shape for a
    refusal -- it would accept ground the grid does not carry.

``outside()`` / ``locate()``
    Exact membership in the source's OWN index space, which is the test the
    preparation stage performs on real bytes.  A refusal is built on this
    one, so the wizard refuses exactly what the preparation would refuse and
    can name the offending point in the source's coordinates.

Four declared families cover every regional product gpuwm ships a profile
for, and neither is a per-model code path:

``RegularLatLonWindow``
    The product is published on a regular lat/lon window, so the window IS
    the grid (DWD's ICON-EU: the four numbers DWD publishes as the grid
    description).

``LambertGridWindow``
    The product is published on a Lambert conformal grid, so membership and
    envelope both come from walking the declared mass grid through the same
    projection transcription WPS uses (:mod:`gpuwm.static.lambert`).  The
    envelope is exact rather than sampled: the projected pole lies outside
    the grid rectangle, latitude is monotone in projected distance from the
    pole point and longitude in angle around it, so every lat/lon extreme
    over the convex rectangle is attained on its boundary.

``PolarStereographicWindow`` and ``MercatorWindow``
    The RRFS Alaska (GRIB2 GDT 3.20) and Hawaii / Puerto Rico (GDT 3.10)
    grids: the same exact membership, walked through the WPS
    transcriptions of those projections (:mod:`gpuwm.static.projection`).
    Their envelope is the boundary ring's, widened to a pole the grid holds.

A source with no window declared is GLOBAL -- it reaches every target, and
the front doors apply no coverage bound at all.

``config_source_coverage_refusal()`` asks the same question of a written
config's root, for plan review and the ``gpuwm prep`` door.  It lives here,
beside the windows it reads, because the RW-WPS preprocessing wheel ships
this module and not the domain wizard.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gpuwm.ingest.host_arrays import flagged, scan


#: GRIB2 shape-of-earth code 6, the spherical radius NCEP and DWD stamp on
#: the regional products this module describes.  Declared because a window
#: that does not say which sphere its metres were measured on cannot be
#: reprojected without guessing.
GRIB_SPHERICAL_EARTH_RADIUS_M = 6371229.0


def source_sphere_radius_m(declared_m: float, shape_of_earth: int = 6) -> float:
    """The radius of the sphere a declared source's points lie on.

    ``declared_m`` is that radius, ``shape_of_earth`` the GRIB header's
    code.  They differ for a WRF model's own grid: HRRR's cells lie on
    WPS's 6,370 km while its header names shape 6, 6,371.229 km
    (:func:`gpuwm.ingest.hrrr.hrrr_source_grid`).  ``GPUWM_WRF_EXACT=1``
    takes the header's, as WPS does.
    """
    from gpuwm.wrf_exact import ENABLED as wrf_exact

    if wrf_exact and int(shape_of_earth) == 6:
        return GRIB_SPHERICAL_EARTH_RADIUS_M
    return float(declared_m)



def _off_the_grid(x, y, nx, ny) -> np.ndarray:
    """Which one-based places lie off a grid of ``nx`` by ``ny`` points; one that is no number does."""
    from gpuwm.ingest.field_formula import compute

    return compute("~((x >= 1.0) & (x <= last_x) & (y >= 1.0) & (y <= last_y))",
                   x=x, y=y, last_x=float(nx), last_y=float(ny))


@dataclass(frozen=True)
class RegularLatLonWindow:
    """A regular lat/lon product's published window, in signed degrees.

    ``nx``/``ny`` are the grid's point counts, declared so a refusal can
    name the source index a target maps to -- the coordinates the
    preparation stage refuses in.  They are optional: a window with no
    counts still answers membership, in degrees.
    """

    south: float
    west: float
    north: float
    east: float
    nx: int | None = None
    ny: int | None = None

    def __post_init__(self) -> None:
        if not (self.south < self.north and self.west < self.east):
            raise ValueError(
                "a regular lat/lon coverage window must run south-to-north "
                "and west-to-east in signed degrees; got "
                f"lat {self.south}..{self.north}, lon {self.west}..{self.east}")

    def envelope(self) -> tuple[float, float, float, float]:
        return (float(self.south), float(self.west),
                float(self.north), float(self.east))

    def _shift(self, longitude):
        """LONGITUDE on the branch this window is written on."""

        centre = 0.5 * (float(self.west) + float(self.east))
        from gpuwm.ingest.field_formula import compute

        return compute("centre + ((lon - centre + 180.0) % 360.0) - 180.0",
                       lon=np.asarray(longitude, dtype=np.float64), centre=centre)

    def outside(self, latitude, longitude) -> np.ndarray:
        from gpuwm.ingest.field_formula import compute

        return compute("(lat < south) | (lat > north) | (lon < west) | (lon > east)",
                       lat=np.asarray(latitude, dtype=np.float64), lon=self._shift(longitude),
                       south=float(self.south), north=float(self.north), west=float(self.west), east=float(self.east))

    def locate(self, latitude: float, longitude: float) -> str:
        shifted = float(self._shift(longitude))
        if self.nx and self.ny:
            x = ((shifted - self.west)
                 * (self.nx - 1) / (self.east - self.west))
            y = ((float(latitude) - self.south)
                 * (self.ny - 1) / (self.north - self.south))
            return (f"maps to source index x={x:.3f} y={y:.3f}, and the "
                    f"source covers x=0..{self.nx - 1} "
                    f"(lon {self.west:g}..{self.east:g}) "
                    f"y=0..{self.ny - 1} "
                    f"(lat {self.south:g}..{self.north:g})")
        return (f"lies outside the source window lat "
                f"{self.south:g}..{self.north:g}, "
                f"lon {self.west:g}..{self.east:g}")

    def centre(self) -> tuple[float, float]:
        return (0.5 * (float(self.south) + float(self.north)),
                0.5 * (float(self.west) + float(self.east)))

    def describe(self) -> str:
        return (f"regular lat/lon window lat {self.south:g}..{self.north:g}, "
                f"lon {self.west:g}..{self.east:g}")


@dataclass(frozen=True)
class LambertGridWindow:
    """A Lambert conformal product's grid, as its GRIB section declares it.

    ``lat1``/``lon1`` are the FIRST grid point (the south-west mass point
    for the scanning mode every shipped product uses), ``nx``/``ny`` the
    mass-grid counts, ``dx_m`` the grid spacing on the sphere named by
    ``earth_radius_m``.  The spacing is rescaled onto WPS's fixed 6,370 km
    sphere before the projection is walked, which makes the WPS
    transcription geometrically identical to the GRIB shape-of-earth the
    bytes were encoded on -- the same reconciliation
    :data:`gpuwm.ingest.hrrr.HRRR_WPS_EQUIVALENT_DX_M` performs for the
    certified HRRR route.
    """

    nx: int
    ny: int
    lat1: float
    lon1: float
    dx_m: float
    truelat1: float
    truelat2: float
    stand_lon: float
    earth_radius_m: float = GRIB_SPHERICAL_EARTH_RADIUS_M

    def __post_init__(self) -> None:
        if self.nx < 2 or self.ny < 2:
            raise ValueError(
                "a Lambert coverage window needs at least a 2x2 mass grid; "
                f"got {self.nx}x{self.ny}")
        if not self.dx_m > 0.0 or not self.earth_radius_m > 0.0:
            raise ValueError(
                "a Lambert coverage window needs a positive grid spacing "
                "and earth radius; got "
                f"dx {self.dx_m} m on radius {self.earth_radius_m} m")

    def grid(self):
        """The declared grid as a :class:`~gpuwm.static.lambert.LambertGrid`.

        Deferred import: the source registry reads this module, and a base
        install imports the registry long before any projection work.
        """

        from gpuwm.static.lambert import LambertGrid
        from gpuwm.static.projection import EARTH_RADIUS_M

        scaled = (float(self.dx_m) * EARTH_RADIUS_M
                  / source_sphere_radius_m(self.earth_radius_m))
        return LambertGrid(
            ref_lat=float(self.lat1), ref_lon=float(self.lon1),
            truelat1=float(self.truelat1), truelat2=float(self.truelat2),
            stand_lon=float(self.stand_lon),
            dx=scaled, dy=scaled,
            e_we=int(self.nx) + 1, e_sn=int(self.ny) + 1,
            known_x=1.0, known_y=1.0)

    def envelope(self) -> tuple[float, float, float, float]:
        grid = self.grid()
        # One-based mass coordinates, as LambertGrid registers them.
        i = np.arange(1, int(self.nx) + 1, dtype=np.float64)
        j = np.arange(1, int(self.ny) + 1, dtype=np.float64)
        ring_x = np.concatenate((i, i, np.full(j.size, 1.0),
                                 np.full(j.size, float(self.nx))))
        ring_y = np.concatenate((np.full(i.size, 1.0),
                                 np.full(i.size, float(self.ny)), j, j))
        latitude, longitude = grid.ij_to_latlon(ring_x, ring_y)
        lat, lon = scan(latitude), scan(longitude)
        if lat.non_finite or lon.non_finite:
            raise ValueError(
                f"the declared {self.nx}x{self.ny} Lambert coverage window "
                "produced a non-finite envelope")
        return lat.least, lon.least, lat.greatest, lon.greatest

    def _ij(self, latitude, longitude):
        x, y = self.grid().latlon_to_ij(
            np.asarray(latitude, dtype=np.float64),
            np.asarray(longitude, dtype=np.float64))
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def outside(self, latitude, longitude) -> np.ndarray:
        return _off_the_grid(*self._ij(latitude, longitude), self.nx, self.ny)

    def locate(self, latitude: float, longitude: float) -> str:
        x, y = self._ij(float(latitude), float(longitude))
        # Reported zero-based, the convention the preparation stage's own
        # out-of-grid refusal prints.
        return (f"maps to source index x={float(x) - 1.0:.3f} "
                f"y={float(y) - 1.0:.3f}, and the source covers "
                f"x=0..{self.nx - 1} y=0..{self.ny - 1} "
                f"({self.describe()})")

    def centre(self) -> tuple[float, float]:
        latitude, longitude = self.grid().ij_to_latlon(
            0.5 * (1.0 + float(self.nx)), 0.5 * (1.0 + float(self.ny)))
        return (float(latitude), float(((float(longitude) + 180.0) % 360.0)
                                       - 180.0))

    def describe(self) -> str:
        return (f"{self.nx}x{self.ny} Lambert grid at {self.dx_m:g} m, "
                f"truelat {self.truelat1:g}/{self.truelat2:g}, "
                f"stand_lon {self.stand_lon:g}")


class _DeclaredProjectedWindow:
    """Membership, envelope and wording shared by the polar, Mercator and
    rotated lat-lon windows: each is a declared mass grid walked through its
    projection's transcription (:mod:`gpuwm.static.projection`, or
    :mod:`gpuwm.static.rotated_latlon`), one-based, first point at (1, 1),
    exactly as :class:`LambertGridWindow`.
    """

    def _ij(self, latitude, longitude):
        x, y = self.grid().latlon_to_ij(
            np.asarray(latitude, dtype=np.float64),
            np.asarray(longitude, dtype=np.float64))
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def outside(self, latitude, longitude) -> np.ndarray:
        return _off_the_grid(*self._ij(latitude, longitude), self.nx, self.ny)

    def _ring(self):
        i = np.arange(1, int(self.nx) + 1, dtype=np.float64)
        j = np.arange(1, int(self.ny) + 1, dtype=np.float64)
        ring_x = np.concatenate((i, i, np.full(j.size, 1.0),
                                 np.full(j.size, float(self.nx))))
        ring_y = np.concatenate((np.full(i.size, 1.0),
                                 np.full(i.size, float(self.ny)), j, j))
        return self.grid().ij_to_latlon(ring_x, ring_y)

    def envelope(self) -> tuple[float, float, float, float]:
        latitude, longitude = self._ring()
        lat, lon = scan(latitude), scan(longitude)
        if lat.non_finite or lon.non_finite:
            raise ValueError(
                f"the declared {self.nx}x{self.ny} {self.family_words} coverage "
                "window produced a non-finite envelope")
        south, north = lat.least, lat.greatest
        # A grid that holds its pole reaches it: the boundary ring alone
        # would stop short of it.  (Mercator's poles lie at infinity.)
        for pole in self._poles():
            if not bool(self.outside(pole, 0.0)):
                south, north = min(south, pole), max(north, pole)
        return south, lon.least, north, lon.greatest

    def locate(self, latitude: float, longitude: float) -> str:
        x, y = self._ij(float(latitude), float(longitude))
        return (f"maps to source index x={float(x) - 1.0:.3f} "
                f"y={float(y) - 1.0:.3f}, and the source covers "
                f"x=0..{self.nx - 1} y=0..{self.ny - 1} "
                f"({self.describe()})")

    def centre(self) -> tuple[float, float]:
        latitude, longitude = self.grid().ij_to_latlon(
            0.5 * (1.0 + float(self.nx)), 0.5 * (1.0 + float(self.ny)))
        return (float(latitude), float(((float(longitude) + 180.0) % 360.0)
                                       - 180.0))

    def _check(self) -> None:
        if self.nx < 2 or self.ny < 2:
            raise ValueError(
                f"a {self.family_words} coverage window needs at least a 2x2 "
                f"mass grid; got {self.nx}x{self.ny}")
        if not self.dx_m > 0.0 or not self.earth_radius_m > 0.0:
            raise ValueError(
                f"a {self.family_words} coverage window needs a positive grid "
                f"spacing and earth radius; got dx {self.dx_m} m on radius "
                f"{self.earth_radius_m} m")


def _signed(longitude: float) -> float:
    return ((float(longitude) + 180.0) % 360.0) - 180.0


@dataclass(frozen=True)
class PolarStereographicWindow(_DeclaredProjectedWindow):
    """A polar-stereographic product's grid (GRIB2 GDT 3.20), as its
    Section 3 declares it: ``lat1``/``lon1`` the first grid point,
    ``nx``/``ny`` the mass counts, ``dx_m`` the spacing true at ``lad``
    (LaD), ``lov`` the longitude parallel to +y (LoV).  The hemisphere is the
    sign of ``lad``.  The spacing is rescaled onto WPS's 6,370 km sphere, as
    :class:`LambertGridWindow` does, which leaves the geometry the GRIB
    sphere's.  RRFS Alaska (1649 x 1105 at 2976 m, LaD 60N, LoV 210E).
    """

    nx: int
    ny: int
    lat1: float
    lon1: float
    dx_m: float
    lad: float
    lov: float
    earth_radius_m: float = GRIB_SPHERICAL_EARTH_RADIUS_M

    family_words = "polar-stereographic"

    def _poles(self) -> tuple[float, ...]:
        return (90.0 if self.lad > 0.0 else -90.0,)

    def __post_init__(self) -> None:
        self._check()
        if self.lad == 0.0 or abs(self.lad) > 90.0:
            raise ValueError(
                "a polar-stereographic coverage window needs its true latitude "
                f"(LaD) off the equator; got {self.lad}")

    def grid(self):
        from gpuwm.static.projection import EARTH_RADIUS_M, PolarStereoGrid

        scaled = float(self.dx_m) * EARTH_RADIUS_M / float(self.earth_radius_m)
        return PolarStereoGrid(
            ref_lat=float(self.lat1), ref_lon=_signed(self.lon1),
            truelat1=float(self.lad), truelat2=float(self.lad),
            stand_lon=_signed(self.lov), dx=scaled, dy=scaled,
            e_we=int(self.nx) + 1, e_sn=int(self.ny) + 1,
            known_x=1.0, known_y=1.0)

    def describe(self) -> str:
        return (f"{self.nx}x{self.ny} polar-stereographic grid at "
                f"{self.dx_m:g} m, true at {self.lad:g}, LoV {self.lov:g}")


@dataclass(frozen=True)
class MercatorWindow(_DeclaredProjectedWindow):
    """A Mercator product's grid (GRIB2 GDT 3.10), as its Section 3 declares
    it: ``lat1``/``lon1`` the first grid point, ``nx``/``ny`` the mass
    counts, ``dx_m`` the spacing (Di = Dj) true at ``lad`` (LaD).  The grid's
    orientation is 0 (i along the equator), the only one the WPS
    transcription draws.  RRFS Hawaii (321 x 225) and Puerto Rico
    (544 x 310), both 2.5 km true at 20N.
    """

    nx: int
    ny: int
    lat1: float
    lon1: float
    dx_m: float
    lad: float
    earth_radius_m: float = GRIB_SPHERICAL_EARTH_RADIUS_M

    family_words = "Mercator"

    def _poles(self) -> tuple[float, ...]:
        return ()

    def __post_init__(self) -> None:
        self._check()
        if not abs(self.lad) < 90.0:
            raise ValueError(
                f"a Mercator coverage window needs its true latitude (LaD) "
                f"off the poles; got {self.lad}")

    def grid(self):
        from gpuwm.static.projection import EARTH_RADIUS_M, MercatorGrid

        scaled = float(self.dx_m) * EARTH_RADIUS_M / float(self.earth_radius_m)
        return MercatorGrid(
            ref_lat=float(self.lat1), ref_lon=_signed(self.lon1),
            truelat1=float(self.lad), truelat2=float(self.lad),
            stand_lon=_signed(self.lon1), dx=scaled, dy=scaled,
            e_we=int(self.nx) + 1, e_sn=int(self.ny) + 1,
            known_x=1.0, known_y=1.0)

    def describe(self) -> str:
        return (f"{self.nx}x{self.ny} Mercator grid at {self.dx_m:g} m, "
                f"true at {self.lad:g}")


@dataclass(frozen=True)
class RotatedLatLonWindow(_DeclaredProjectedWindow):
    """A rotated latitude/longitude product's grid (GRIB2 GDT 3.1, and NCEP's
    local 3.32769, which grib-core restates in GDT 3.1's terms): ``lat1``/
    ``lon1`` the first grid point in ROTATED degrees, ``dlat_deg``/
    ``dlon_deg`` the increments, ``nx``/``ny`` the mass counts and
    ``south_pole_lat``/``south_pole_lon`` the rotated frame's southern pole
    in geographic degrees: the numbers the packaged mapping declares.  RAP's
    full domain (953 x 834 at 0.121833 degree, centred 54N 106W).
    """

    nx: int
    ny: int
    lat1: float
    lon1: float
    dlat_deg: float
    dlon_deg: float
    south_pole_lat: float
    south_pole_lon: float
    rotation_angle: float = 0.0

    family_words = "rotated lat-lon"

    def _poles(self) -> tuple[float, ...]:
        return (90.0, -90.0)

    def __post_init__(self) -> None:
        if self.nx < 2 or self.ny < 2:
            raise ValueError(
                f"a {self.family_words} coverage window needs at least a 2x2 "
                f"mass grid; got {self.nx}x{self.ny}")
        if not self.dlat_deg > 0.0 or not self.dlon_deg > 0.0:
            raise ValueError(
                f"a {self.family_words} coverage window needs positive "
                f"increments; got {self.dlat_deg} x {self.dlon_deg} degrees")
        if abs(self.south_pole_lat) > 90.0:
            raise ValueError(
                f"a {self.family_words} coverage window needs its southern "
                f"pole on the sphere; got latitude {self.south_pole_lat}")

    def grid(self):
        from gpuwm.static.rotated_latlon import RotatedLatLonGrid

        return RotatedLatLonGrid(
            lat1=float(self.lat1), lon1=float(self.lon1),
            dlat_deg=float(self.dlat_deg), dlon_deg=float(self.dlon_deg),
            nx=int(self.nx), ny=int(self.ny),
            south_pole_lat=float(self.south_pole_lat),
            south_pole_lon=float(self.south_pole_lon),
            rotation_angle=float(self.rotation_angle))

    def describe(self) -> str:
        return (f"{self.nx}x{self.ny} rotated lat-lon grid at "
                f"{self.dlon_deg:g} degree, southern pole "
                f"{self.south_pole_lat:g}/{self.south_pole_lon:g}")


#: Every declared coverage-window family.  A registry row may name one of
#: these or nothing at all; the registry refuses anything else BY TYPE at
#: import, rather than discovering it at plan time.
COVERAGE_WINDOW_TYPES = (RegularLatLonWindow, LambertGridWindow,
                         PolarStereographicWindow, MercatorWindow,
                         RotatedLatLonWindow)

CoverageWindow = (RegularLatLonWindow | LambertGridWindow
                  | PolarStereographicWindow | MercatorWindow
                  | RotatedLatLonWindow)


def window_envelope(window: CoverageWindow | None
                    ) -> tuple[float, float, float, float] | None:
    """``(south, west, north, east)`` for WINDOW, or ``None`` when global."""

    if window is None:
        return None
    return window.envelope()


def window_centre(window: CoverageWindow | None
                  ) -> tuple[float, float] | None:
    """``(lat, lon)`` at the middle of WINDOW's grid, or ``None`` if global.

    The one place a refusal can accurately point at: "this source's grid is
    centred here".  Taken from the GRID rather than from the bounding box,
    because a wide Lambert grid's bounding-box centre can lie off the grid
    entirely (AWIPS 221's box spans nearly every meridian).
    """

    if window is None:
        return None
    return window.centre()


def points_outside(window: CoverageWindow | None,
                   latitude, longitude) -> np.ndarray:
    """Boolean mask of the LATITUDE/LONGITUDE points WINDOW does not cover.

    A global window covers everything, which is what the all-false mask
    says -- so a caller never has to branch on regional-versus-global.
    """

    latitude = np.asarray(latitude, dtype=np.float64)
    if window is None:
        return np.zeros(latitude.shape, dtype=bool)
    return np.asarray(window.outside(latitude, longitude), dtype=bool)


def _root_grid(projection: dict, nx: int, ny: int, root_dx_m: float):
    """The WRF root grid a PROJECTION table and an NX x NY mass count describe.

    ``projection`` carries the namelist's six projection entries by name
    (``map_proj``, ``ref_lat``, ``ref_lon``, ``truelat1``, ``truelat2``,
    ``stand_lon``); the grid is centred on ``ref_lat``/``ref_lon`` the way
    WPS places a root.  The wizard's fit and every coverage refusal walk
    this same grid, so they place the same footprint.

    Deferred import, for the reason :meth:`LambertGridWindow.grid` gives.
    """

    from gpuwm.static.projection import projection_class

    cls = projection_class(projection["map_proj"])
    return cls(
        ref_lat=projection["ref_lat"], ref_lon=projection["ref_lon"],
        truelat1=projection["truelat1"], truelat2=projection["truelat2"],
        stand_lon=projection["stand_lon"],
        dx=float(root_dx_m), dy=float(root_dx_m),
        e_we=nx + 1, e_sn=ny + 1)


def _root_is_window_grid(window, root) -> bool:
    """Whether the ROOT grid is a declared Lambert WINDOW's own grid.

    The same test the preparation's pairing makes
    (:func:`gpuwm.ingest.source_coverage.lattice_identity`): the root's
    mass dimensions are the window's and every mass point sits on its own
    window cell.  Only a :class:`LambertGridWindow` declares a lattice.
    """

    if not isinstance(window, LambertGridWindow):
        return False
    e_we, e_sn = getattr(root, "e_we", None), getattr(root, "e_sn", None)
    if e_we is None or e_sn is None or (int(e_we) - 1, int(e_sn) - 1) \
            != (int(window.nx), int(window.ny)):
        return False
    from gpuwm.ingest.source_coverage import lattice_identity
    from gpuwm.static.projection import EARTH_RADIUS_M

    latitude, longitude = root.latlon_mass()
    x, y = window._ij(latitude, longitude)
    return lattice_identity(
        y - 1.0, x - 1.0, nx=int(window.nx), ny=int(window.ny),
        sphere_scale=source_sphere_radius_m(window.earth_radius_m)
        / EARTH_RADIUS_M) is not None


def _root_coverage_gap(projection: dict, nx: int, ny: int, *, source: str,
                       root_dx_m: float) -> str | None:
    """The first root cell corner SOURCE's declared window does not carry.

    The corners bound every mass point, so a root whose corners the window
    carries is carried whole.  ``None`` when the source is global or its
    window carries every corner.  Otherwise the facts both coverage
    refusals state: the point, where it lands in the source's own index
    space, the window the source covers, how many corners fall outside,
    and where the source's grid is centred.  Shared so the wizard's fit
    and plan review of a written config refuse exactly the same domains
    in the same words.
    """

    from gpuwm.source_adapters import get_source_adapter, source_coverage_window
    from gpuwm.static.projection import _wrap180

    window = source_coverage_window(source)
    if window is None:
        return None
    root = _root_grid(projection, nx, ny, root_dx_m)
    if get_source_adapter(source).same_grid_pairing == "identity" \
            and _root_is_window_grid(window, root):
        # The root IS the source's grid: its cell corners are the grid's
        # own cell boundaries, half a cell past its outermost points, and
        # nothing is interpolated there -- the preparation copies every
        # mass point from its own cell (horiz.source_coordinate_transform).
        return None
    latitude, longitude = root.latlon_c()
    outside = points_outside(window, latitude, longitude)
    if not flagged(outside):
        return None
    index = int(np.argmax(outside))
    bad_lat = float(np.asarray(latitude).reshape(-1)[index])
    bad_lon = float(np.asarray(longitude).reshape(-1)[index])
    centre_lat, centre_lon = window_centre(window)
    return (
        f"the {nx}x{ny} root's point at lat/lon ({bad_lat:.4f}, "
        f"{_wrap180(bad_lon):.4f}) {window.locate(bad_lat, bad_lon)}; "
        f"{int(outside.sum())} of the root's {outside.size} cell corners "
        f"are outside it.  {source}'s grid is centred at "
        f"({centre_lat:.2f}, {centre_lon:.2f})")


def soil_lender_lead_refusal(experiment, source, *, now=None) -> str | None:
    """Why RUC cannot start this late in SOURCE's forecast, or ``None``.

    ECCC's GEM sources publish one soil layer and borrow the ones below it
    from GFS, which is read to a declared lead
    (:mod:`gpuwm.ingest.deep_soil_donor`).  RUC cannot start from the one
    layer.  Breakage it prevents: a GDPS start past that lead was
    refused by its preparation, after the whole window was downloaded.
    """

    from datetime import datetime, timedelta, timezone

    from gpuwm.ingest.deep_soil_donor import DEEP_DONOR_KEY, donor_candidates, has_deep_donor

    start = getattr(experiment, "start_time", None)
    if start is None or not any(
            int(getattr(domain.run, "sf_surface_physics", 0) or 0) == 3
            for domain in getattr(experiment, "domains", None) or ()):
        return None
    from gpuwm.physics_menu import _source_soil_contract
    from gpuwm.source_adapters import get_source_adapter

    try:
        contract = _source_soil_contract(get_source_adapter(source).source_id)
    except ValueError:  # an unknown source is refused by name elsewhere
        return None
    if not has_deep_donor(contract) or len(contract["source_layers"]) > 1:
        return None
    donor = contract[DEEP_DONOR_KEY]
    now = datetime.now(timezone.utc) if now is None else now
    if start.tzinfo is not None:
        start = start.astimezone(timezone.utc).replace(tzinfo=None)
    # A start off the hour is not this question's: the hour it falls in is.
    start = start.replace(minute=0, second=0, microsecond=0)
    try:
        donor_candidates(donor, start, now)
        return None
    except ValueError as error:
        reason = str(error)
    step, reach = int(donor["cycle_hours"]), int(donor["max_lead_hours"])
    newest = now.replace(hour=now.hour // step * step, minute=0, second=0, microsecond=0)
    # The cycle before the newest, which may not be posted yet.
    latest = newest + timedelta(hours=reach - step)
    return (f"the RUC land surface (sf_surface_physics = 3) cannot start from {source} at "
            f"{start:%Y-%m-%d %H}Z: {source} publishes one soil layer and borrows the ones below it, "
            f"and they are not there ({reason}).  Left to the preparation, it is refused only "
            "after the whole window is downloaded.  Next: start at or before "
            f"{latest:%Y-%m-%d %H}Z, or set sf_surface_physics = 2 (Noah), "
            "or start from another source, such as gfs")


def config_source_coverage_refusal(experiment, source,
                                   *, source_option: str = "[fetch] source"
                                   ) -> str | None:
    """Why SOURCE cannot force a written config's root, or ``None``.

    Plan review's form of
    :func:`gpuwm.domain_wizard.source_coverage_refusal`, asked of a config
    the wizard did not fit: one written by hand or by a batch driver, or
    one whose source was changed after it was emitted.  The coverage is a
    table fact (the source row's declared window) and the geometry is the
    wizard's own (:func:`_root_grid`, which the wizard imports from here),
    so every door that reviews a config before its download refuses
    exactly what the fitted door refuses.

    It lives here rather than in :mod:`gpuwm.domain_wizard` because
    ``gpuwm prep --experiment-config`` asks it on every regional source,
    and the RW-WPS preprocessing wheel does not ship the wizard: imported
    from there, the question raised ModuleNotFoundError before the config
    was read.

    Breakage it prevents: a domain outside a regional source's grid was
    refused only at the root forcing stage of its preparation, after the
    whole cycle had been downloaded and decoded (three runs of a batch
    sweep, each about 40 s of decode and statics after the download,
    ending in "target points fall outside the source grid").

    ``None`` for a global source (no declared window), a name the source
    registry does not know (the source validators own that sentence), and
    an idealized config (no projection, so no footprint to place).
    ``source_option`` is how the door the reader typed names the source.
    """

    from gpuwm.source_adapters import source_coverage_window

    projection = getattr(experiment, "projection", None)
    if projection is None or not isinstance(source, str) or not source.strip():
        return None
    lead_refusal = soil_lender_lead_refusal(experiment, source)
    if lead_refusal is not None:
        return lead_refusal
    try:
        window = source_coverage_window(source)
    except ValueError:
        return None
    if window is None:
        return None
    root = experiment.root.run
    gap = _root_coverage_gap(
        {"map_proj": projection.map_proj, "ref_lat": projection.ref_lat,
         "ref_lon": projection.ref_lon, "truelat1": projection.truelat1,
         "truelat2": projection.truelat2,
         "stand_lon": projection.stand_lon},
        int(root.nx), int(root.ny), source=source, root_dx_m=float(root.dx))
    if gap is None:
        return None
    return (
        f"{source_option} {source} does not cover this domain: {gap}.  "
        "Left to the preparation, it is refused only at the root forcing "
        "stage, after the whole cycle is downloaded and decoded.  Next: "
        "move [projection] ref_lat and ref_lon inside that grid, or set "
        f"{source_option} to a source whose coverage includes this domain "
        "(gpuwm sources lists them)")
