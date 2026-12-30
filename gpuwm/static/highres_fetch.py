"""Tiled, cached, provenance-recorded fetch for high-resolution geography.

This module turns one model-domain footprint (plus the geogrid processing
halo) into the concrete source artifacts :mod:`gpuwm.static.highres`
consumes: terrain tiles (USGS 3DEP, Copernicus DEM, SRTM), one land-cover
raster (CGLC-MODIS-LCZ by default, or one Annual NLCD year), and SoilGrids
v2 sand/silt/clay windows.  It is deliberately footprint-parametric --
nothing in here knows about any particular case or place; every
geographic number arrives from the caller's grid.

Contract:

- Sources that publish whole artifacts are fetched whole.  Terrain is
  fetched as complete 1x1-degree GeoTIFF tiles and CGLC-MODIS-LCZ as its
  one global GeoTIFF (pinned by size, MD5 and SHA-256) where a domain
  cannot read its own blocks of it (:mod:`gpuwm.static.landcover_blocks`).
  Annual NLCD comes by window from the publisher's map service
  (:mod:`gpuwm.static.landcover_service`); the complete published CONUS
  year bundle is fetched when it is asked for or is the smaller download.
  SoilGrids is read from ISRIC's file server: each layer's
  VRT (its tile index) is cached whole and only the rows of the tiles
  the window covers are range-read; the WCS windowing service, the
  pilot's route, stays as the second source (:data:`SOILGRIDS_SOURCES`).
  A copy of ISRIC's published layers named by ``GPUWM_SOILGRIDS_MIRROR``
  is asked before both, its whole tiles checked against ISRIC's SHA-256
  (:func:`soilgrids_sources`).
- Land-cover sources are table rows (:data:`LANDCOVER_SOURCES`): the
  fetch kind, the crosswalk into WRF's MODIS 21 categories, the water
  rule and the reference years are data, so another collection is a row,
  not a code path.
- Every fetched byte is hashed (SHA-256) at fetch time and the digest is
  recorded in a JSON sidecar next to the cached payload; receipts carry
  those digests.  Arbitrary user windows cannot be pre-pinned, so recorded
  provenance -- not a pinned manifest -- is the contract.
- A cache hit is a payload whose byte count and SHA-256 match its
  sidecar. Anything else is refetched (process-owned resumable staging,
  fsync and atomic rename), by one writer at a time per cached file; a
  preparation that finds another downloading the file waits for as long
  as that download keeps growing.
- Incomplete tile coverage refuses loudly, naming the missing tiles
  (:class:`CoverageError`).  A transient network fault is asked again
  with a bounded backoff, resuming the staged bytes; a network failure
  that outlasts it is :class:`HighresFetchRefusal`.  Transport failures
  are infrastructure faults, not coverage facts, and must never be
  converted into a silent fallback. The former ``fallback-30s`` option
  is retired; an all-water footprint succeeds without a fallback.
"""
from __future__ import annotations

# One remedy string for the whole geography stack; see geog_stack.
from .geog_stack import geog_unavailable_detail

import hashlib
import http.client
import json
import math
import os
import posixpath
import queue
import re
import secrets
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from contextlib import contextmanager
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np

from gpuwm import fetch_endpoints, fetch_guard, offline
from . import kept_connections
from gpuwm.ingest.source_coverage import PreparationRefusal

from .highres import (CGLC_MODIS_LCZ_TO_MODIS21, NLCD_TO_MODIS21_INLAND,
                      WATER_FROM_SOURCE, WATER_RULES,
                      WATER_SPLIT_BY_BASELINE, sha256_file)
from .highres_refusal import HighresRefusal
from .projection import _wrap180

#: Read/stream chunk for downloads and hashing.
_CHUNK = 8 * 1024 * 1024

#: USGS 3DEP seamless 1/3 arc-second staged products (whole 1x1-degree
#: GeoTIFF tiles, public domain).
THREE_DEP_TILE_URL = ("https://prd-tnm.s3.amazonaws.com/StagedProducts/"
                      "Elevation/13/TIFF/current/{tile}/USGS_13_{tile}.tif")
THREE_DEP_SOURCE_URL = "https://www.usgs.gov/3d-elevation-program"
THREE_DEP_LICENSE = ("US-PD",
                     "https://www.usgs.gov/information-policies-and-"
                     "instructions/copyrights-and-credits")

#: Annual NLCD Collection 1 land cover, one whole published CONUS year
#: bundle per fetch (public domain).
ANNUAL_NLCD_URL = ("https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/"
                   "data-bundles/Annual_NLCD_LndCov_{year}_CU_C1V1.zip")
ANNUAL_NLCD_SOURCE_URL = "https://www.mrlc.gov/data"
ANNUAL_NLCD_LICENSE = ("US-PD", "https://www.mrlc.gov/data")
#: Collection 1.2 added 2025.  Its earlier years are the files of 1.1 (the
#: checksums in both bundles of 1985, 2000, 2011, 2020, 2023 and 2024 are
#: the same), so bundles in a cache stay good.
ANNUAL_NLCD_LATER_URLS = {
    2025: ("https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/data-bundles/"
           "Annual_NLCD_LndCov_{year}_CU_C1V2.zip")}
#: Years the Annual NLCD collection publishes.  Cases before the first
#: year take the earliest map and the receipt names the anachronism.
ANNUAL_NLCD_FIRST_YEAR = 1985
ANNUAL_NLCD_LAST_YEAR = 2025
#: The same maps by window, from the publisher's map service (WCS 1.0.0; its
#: capabilities state fees NONE and access constraints NONE).
ANNUAL_NLCD_SERVICE_URL = (
    "https://www.mrlc.gov/geoserver/mrlc_Land-Cover-Native_conus_year_data/wcs"
    "?service=WCS&version=1.0.0&request=GetCoverage"
    "&coverage=Land-Cover-Native_conus_year_data&crs=EPSG:5070"
    "&bbox={west},{south},{east},{north}&width={width}&height={height}"
    "&time={year}-01-01T00:00:00.000Z&format=GeoTIFF")

#: CGLC-MODIS-LCZ, the hybrid 100 m global land cover WRF and WPS ship
#: from version 4.5 as tiled WPS data: the Copernicus Global Land Service
#: LC100 v3 map of 2018 in the MODIS IGBP legend, with the global Local
#: Climate Zone map's urban classes.  One GeoTIFF on the same grid as the WPS tiles,
#: fetched whole (anonymous HTTPS, resumable) and pinned.
CGLC_MODIS_LCZ_URL = ("https://zenodo.org/records/7670653/files/"
                      "CGLC_MODIS_LCZ.tif?download=1")
CGLC_MODIS_LCZ_SOURCE_URL = "https://doi.org/10.5281/zenodo.7670653"
CGLC_MODIS_LCZ_LICENSE = ("CC-BY-4.0",
                          "https://creativecommons.org/licenses/by/4.0/")
CGLC_MODIS_LCZ_ATTRIBUTION = (
    "CGLC-MODIS-LCZ, Demuzere M., He C., Martilli A. and Zonato A. (2023), "
    "doi:10.5281/zenodo.7670653, CC BY 4.0; built from the Copernicus "
    "Global Land Service LC100 v3 (Buchhorn et al. 2020) and the global "
    "Local Climate Zone map (Demuzere et al. 2022, Earth Syst. Sci. Data "
    "14, 3835).")
CGLC_MODIS_LCZ_BYTES = 2_281_913_068
CGLC_MODIS_LCZ_MD5 = "a757712949c23e5a3967aec69529a19e"
CGLC_MODIS_LCZ_SHA256 = (
    "4f8ea602a84ffc45ce82ee61d55970da22323618f9e8ece3b15c91de91942b01")
#: The map represents 2018 everywhere.
CGLC_MODIS_LCZ_YEAR = 2018

#: SoilGrids v2 250 m WCS (ISRIC; CC-BY-4.0).  The pilot-proven route.
SOILGRIDS_WCS_URL = (
    "https://maps.isric.org/mapserv?map=/map/{component}.map"
    "&SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage"
    "&COVERAGEID={component}_{depth}_Q0.5&FORMAT=GEOTIFF_INT16"
    "&SUBSET=X({x0:.0f},{x1:.0f})&SUBSET=Y({y0:.0f},{y1:.0f})"
    "&SUBSETTINGCRS=http://www.opengis.net/def/crs/EPSG/0/152160"
    "&OUTPUTCRS=http://www.opengis.net/def/crs/EPSG/0/152160")
SOILGRIDS_SOURCE_URL = "https://www.isric.org/explore/soilgrids"
SOILGRIDS_LICENSE = ("CC-BY-4.0",
                     "https://creativecommons.org/licenses/by/4.0/")
#: Interrupted Goode Homolosine, SoilGrids' native grid ("EPSG" 152160 is
#: ISRIC's own registry entry, outside the GeoTIFF registry, so the
#: delivered tile cannot name it: until 2026-10-14 it carried no CRS keys
#: at all, and since 2026-10-15 it carries user-defined keys (GTModelType
#: 32767, an ESRI PE string naming Goode_Homolosine). Either way this
#: override, recorded on every bound raster, is the CRS of record).
SOILGRIDS_CRS = "+proj=igh +lat_0=0 +lon_0=0 +datum=WGS84 +units=m +no_defs"
SOILGRIDS_COMPONENTS = ("clay", "sand", "silt")
SOILGRIDS_DEPTHS = ("0-5cm", "5-15cm", "15-30cm", "30-60cm", "60-100cm")
#: SoilGrids raw units are g/kg; the USDA triangle wants percent.
SOILGRIDS_SCALE = 0.1
#: The WCS delivers masked (water/ice/urban-core) pixels as 0 g/kg, which
#: is not a physical soil composition; treat it as the nodata sentinel.
SOILGRIDS_NODATA = 0.0
#: SoilGrids v2 on ISRIC's file server: one GDAL VRT per layer over
#: GeoTIFF tiles of at most 450 x 450 pixels on the same 250 m IGH grid
#: (the rasters the WCS serves; CC-BY-4.0).  The VRT is the layer's tile
#: index and is cached whole (about 5.9 MB a layer, once); the tiles are
#: read with HTTP range requests for the window's rows only.
SOILGRIDS_FILES_VRT_URL = ("https://files.isric.org/soilgrids/latest/data/"
                           "{component}/{component}_{depth}_Q0.5.vrt")
#: The file server's VRTs mark unmapped pixels -32768; the WCS wrote 0
#: there.  Windows are written in the WCS convention, so a window from
#: either source holds the same values (:data:`SOILGRIDS_NODATA`).
SOILGRIDS_FILES_NODATA = -32768.0


@dataclass(frozen=True)
class SoilgridsSource:
    """One place the SoilGrids windows are published, as a table row.

    ``fetch`` is how it is read: ``vrt-ranges`` (a layer VRT, then HTTP
    range reads of the tiles it names) or ``wcs-window`` (one WCS
    GetCoverage per layer).  Both deliver the same native 250 m pixels of
    the same rasters; the receipt names the row that answered.
    """

    source_id: str
    fetch: str
    url: str
    label: str


#: Asked in this order, per preparation.  The WCS first: it cuts the window
#: itself, 16 MB for 47, in 97 and 117 s for 158 and 270 (a domain of 207 x
#: 270 km, 28 Dec 2026), and ISRIC names it as the way to a subset.  On
#: 2026-11-29 and 30 it answered HTTP 400 to every request (answering again
#: by 2026-11-30 08:20Z), so the file server stands behind it, and it is
#: asked only until something goes wrong
#: (:mod:`gpuwm.static.soilgrids_service`).  A row that refuses is not asked
#: again for the other layers of the same preparation, the WCS not again in
#: the same run.
SOILGRIDS_SOURCES: tuple[SoilgridsSource, ...] = (
    SoilgridsSource("isric-wcs", "wcs-window", SOILGRIDS_WCS_URL,
                    "ISRIC WCS (GetCoverage windows)"),
    SoilgridsSource("isric-files", "vrt-ranges", SOILGRIDS_FILES_VRT_URL,
                    "ISRIC file server (layer VRT, ranged GeoTIFF tile "
                    "reads)"),
)

#: A copy of ISRIC's published SoilGrids layers, named by this environment
#: variable: a local folder, an ``https://`` prefix, or
#: ``s3://bucket/prefix`` (read with this machine's own AWS credentials
#: through boto3).  The copy keeps ISRIC's file-server layout under that
#: root: ``<component>/<component>_<depth>_Q0.5.vrt`` and the tile folders
#: the VRT names, each folder with ISRIC's own ``checksum.sha256.txt``.
#: When it is set the copy is the first SoilGrids row
#: (:func:`soilgrids_sources`): a window is painted from the copy's whole
#: tiles by the same Rust plan and painter as the file-server row, every
#: tile checked against ISRIC's SHA-256 before it is used, and a window the
#: copy cannot give goes to ISRIC's own rows, with a log line saying so.
#: The breakage it prevents: a grid at 600 m or finer reads fifteen
#: SoilGrids windows while the run waits, and ISRIC's servers are its only
#: source.  On 2026-11-19 the WCS timed out and one 0.5 km grid's static
#: step took 499 s against about 50; on 2026-11-29 and 30 it answered HTTP
#: 400 to every request; and with both ISRIC hosts unreachable every such
#: grid stops at preparation.  A copy kept beside the machines that
#: prepare does not depend on ISRIC's servers being up.
SOILGRIDS_COPY_ENV = "GPUWM_SOILGRIDS_MIRROR"
#: How a window or index read from the copy is recorded: the ISRIC file it
#: is a copy of, never the copy's own root.
_SOILGRIDS_COPY_RECORD = "copy of "


def soilgrids_sources() -> tuple[SoilgridsSource, ...]:
    """The SoilGrids rows a preparation asks, in order:
    :data:`SOILGRIDS_SOURCES`, behind the copy :data:`SOILGRIDS_COPY_ENV`
    names when it is set."""
    root = os.environ.get(SOILGRIDS_COPY_ENV, "").strip().rstrip("/")
    if not root:
        return SOILGRIDS_SOURCES
    return (SoilgridsSource(
        "copy", "copy-tiles", root,
        f"copy of ISRIC's published layers ({SOILGRIDS_COPY_ENV}; whole "
        "tiles checked against ISRIC's SHA-256)"),) + SOILGRIDS_SOURCES


#: Fetch margin around the model footprint, metres on the IGH plane.
_SOILGRIDS_MARGIN_M = 2000.0
#: Snap WCS windows to whole kilometres so repeated preparations of the
#: same domain hit the cache instead of minting near-duplicate windows.
_SOILGRIDS_SNAP_M = 1000.0
#: The published raster's pixel, metres on the IGH plane.
SOILGRIDS_PIXEL_M = 250.0


#: Copernicus DEM GLO-30 (COG GeoTIFF, ~30 m, near-global), AWS Open Data.
#: Anonymous HTTP GET; no account, no token, no signing.  Tile ids name the
#: SOUTH-WEST corner: ``N39_00_W105_00`` spans 39..40 N, 105..104 W.
COPERNICUS_DEM_TILE_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_{tile}_DEM/Copernicus_DSM_COG_10_{tile}_DEM.tif")
COPERNICUS_DEM_SOURCE_URL = (
    "https://registry.opendata.aws/copernicus-dem/")
COPERNICUS_DEM_LICENSE = (
    "Copernicus-DEM-EULA-free-open",
    "https://spacedata.copernicus.eu/documents/20123/121286/"
    "CSCDA_ESA_Mission-specific+Annex.pdf")
COPERNICUS_DEM_ATTRIBUTION = (
    "produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) "
    "Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by "
    "the European Union and ESA; all rights reserved")
#: Published tile labels run S90..N83 (south-west corners), so the product
#: reaches 84 N and 90 S -- not the whole globe.  Verified against the
#: bucket's own tileList.txt, not assumed.
COPERNICUS_DEM_LAT_MAX = 84.0
COPERNICUS_DEM_LAT_MIN = -90.0
#: Latitude spacing is 1/3600 degree everywhere.  LONGITUDE spacing is
#: latitude-banded (verified against the published tiles): 3600 columns
#: below 50 deg, 2400 in 50-60, 1800 in 60-70, and coarser toward the
#: poles.  A mosaic therefore has to declare its own output resolution
#: instead of inheriting the first tile's.
COPERNICUS_DEM_LAT_STEP_DEG = 1.0 / 3600.0
#: Elevations are metres above the EGM2008 geoid -- the same vertical sense
#: as WPS terrain, so no datum shift is applied or needed.
COPERNICUS_DEM_VERTICAL_DATUM = "EGM2008 geoid (orthometric metres)"

#: SRTM 1 arc-second (SRTMGL1 v3).  Wired as a named alternative because
#: users ask for it by name.  NASA's own LP DAAC distribution needs an
#: Earthdata login, which this program will not require of anyone; the
#: OpenTopography S3-compatible mirror serves the same raw v3 tiles
#: anonymously and is what is fetched here.  Tile ids name the south-west
#: corner, 3601x3601 int16, nodata -32768, 1/3600 degree in BOTH axes at
#: every latitude (unlike Copernicus).
SRTM_GL1_TILE_URL = ("https://opentopography.s3.sdsc.edu/raster/SRTM_GL1/"
                     "SRTM_GL1_srtm/{tile}.tif")
SRTM_GL1_SOURCE_URL = "https://portal.opentopography.org/raster?opentopoID=OTSRTM.082015.4326.1"
SRTM_GL1_LICENSE = ("US-PD", "https://lpdaac.usgs.gov/data/data-citation-"
                             "and-policies/")
SRTM_GL1_ATTRIBUTION = (
    "NASA Shuttle Radar Topography Mission Global 1 arc second "
    "(SRTMGL1 v3), NASA JPL 2013, doi:10.5067/MEaSUREs/SRTM/SRTMGL1.003; "
    "distributed by OpenTopography, doi:10.5069/G9445JDF")
SRTM_GL1_STEP_DEG = 1.0 / 3600.0
SRTM_GL1_NODATA = -32768.0
#: SRTM heights are metres above the EGM96 geoid; Copernicus uses EGM2008.
#: The two differ by up to a few metres regionally, which is why a run
#: names its terrain source in the receipt instead of calling them
#: interchangeable.
SRTM_GL1_VERTICAL_DATUM = "EGM96 geoid (orthometric metres)"


class CoverageError(RuntimeError):
    """A source does not cover the requested footprint; names what is
    missing."""


# ---------------------------------------------------------------------------
# The Rust seam (fixed-means-default).  This module is the network
# DRIVER -- URL loops, resumable staging, sha256 sidecars, cache
# admission -- and that stays Python: the bytes it moves are opaque
# payloads written to disk verbatim.  What is NOT orchestration is the
# derivation of a cached window from those payloads (decode, mosaic,
# void fill, clip, re-emit) and the projection of a footprint onto a
# source CRS.  Both route to the static-fields cdylib by default; the
# rasterio/pyproj bodies stay as the parity reference and the reported
# fallback (GPUWM_STATIC_PYTHON=1 or an unloadable library).
# ---------------------------------------------------------------------------

def _static_rust(operation: str):
    """The loaded bridge module, or None with the workaround reported."""
    from . import rust_bridge

    return rust_bridge.route(operation)


@dataclass(frozen=True)
class FootprintBBox:
    """Geographic bounding box of one model domain plus processing halo."""

    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    def __post_init__(self):
        if not (math.isfinite(self.lat_min) and math.isfinite(self.lat_max)
                and math.isfinite(self.lon_min)
                and math.isfinite(self.lon_max)):
            raise ValueError(f"footprint bbox is not finite: {self}")
        if self.lat_min >= self.lat_max or self.lon_min >= self.lon_max:
            raise ValueError(f"footprint bbox is degenerate: {self}")

    def padded(self, degrees: float) -> "FootprintBBox":
        return FootprintBBox(self.lat_min - degrees, self.lat_max + degrees,
                             self.lon_min - degrees, self.lon_max + degrees)

    def contains(self, other: "FootprintBBox") -> bool:
        return (self.lat_min <= other.lat_min
                and self.lat_max >= other.lat_max
                and self.lon_min <= other.lon_min
                and self.lon_max >= other.lon_max)

    def intersects(self, other: "FootprintBBox") -> bool:
        return (self.lat_min < other.lat_max
                and other.lat_min < self.lat_max
                and self.lon_min < other.lon_max
                and other.lon_min < self.lon_max)

    def as_dict(self) -> dict[str, float]:
        return {"lat_min": self.lat_min, "lat_max": self.lat_max,
                "lon_min": self.lon_min, "lon_max": self.lon_max}


@dataclass(frozen=True)
class SourceCoverage:
    """Where one named source is published, and under what terms.

    Coverage is a property of the source, not of the program: each source
    declares its own envelope and a footprint is checked against the source
    actually selected, so a refusal can say *which* dataset does not reach
    *where*.  ``global_lon`` marks sources published for every longitude,
    which is the normal case outside the US collections.
    """

    source_id: str
    role: str
    envelope: FootprintBBox
    nominal_resolution: str
    source_url: str
    license_id: str
    license_url: str
    attribution: str = ""
    note: str = ""
    #: The source is published for EVERY longitude, so no footprint can
    #: leave it east or west.  Without this a dateline footprint, whose
    #: longitude range is continued past 180 by a fraction of a degree
    #: (see :func:`domain_footprint`), would be reported as leaving an
    #: envelope that in truth wraps around and meets itself.
    global_lon: bool = False

    def outside(self, bbox: FootprintBBox) -> dict[str, float]:
        """Per-edge overshoot in degrees; empty when fully covered."""
        env, out = self.envelope, {}
        if bbox.lat_min < env.lat_min:
            out["south_by_deg"] = round(env.lat_min - bbox.lat_min, 6)
        if bbox.lat_max > env.lat_max:
            out["north_by_deg"] = round(bbox.lat_max - env.lat_max, 6)
        if not self.global_lon:
            if bbox.lon_min < env.lon_min:
                out["west_by_deg"] = round(env.lon_min - bbox.lon_min, 6)
            if bbox.lon_max > env.lon_max:
                out["east_by_deg"] = round(bbox.lon_max - env.lon_max, 6)
        return out

    def reaches(self, bbox: FootprintBBox) -> bool:
        """True when any part of ``bbox`` lies inside the envelope.

        A footprint that only partly overlaps is built: the cells the
        source does not cover take the 30-arc-second baseline
        (:mod:`gpuwm.static.highres`).  Only a footprint wholly outside
        has nothing to take from the source.
        """
        env = self.envelope
        if not (bbox.lat_min < env.lat_max and env.lat_min < bbox.lat_max):
            return False
        if self.global_lon:
            return True
        return bbox.lon_min < env.lon_max and env.lon_min < bbox.lon_max

    def require_reach(self, bbox: FootprintBBox) -> None:
        """Raise :class:`CoverageError` when ``bbox`` lies wholly outside."""
        if self.reaches(bbox):
            return
        raise CoverageError(
            f"source {self.source_id!r} ({self.role}, "
            f"{self.nominal_resolution}) is published over "
            f"{self.envelope.as_dict()}; the domain+halo footprint "
            f"{bbox.as_dict()} lies wholly outside it (by "
            f"{self.outside(bbox)}), so it has no cell of this domain to "
            "supply. "
            + (f"{self.note} " if self.note else "")
            + f"Publication terms: {self.source_url}")

    def check(self, bbox: FootprintBBox) -> None:
        """Raise :class:`CoverageError` naming source, footprint, overshoot."""
        overshoot = self.outside(bbox)
        if not overshoot:
            return
        raise CoverageError(
            f"source {self.source_id!r} ({self.role}, "
            f"{self.nominal_resolution}) is published over "
            f"{self.envelope.as_dict()}; the domain+halo footprint "
            f"{bbox.as_dict()} leaves it by {overshoot}. "
            + (f"{self.note} " if self.note else "")
            + f"Publication terms: {self.source_url}")

    def echo(self) -> dict[str, object]:
        return {"source_id": self.source_id, "role": self.role,
                "envelope": self.envelope.as_dict(),
                "nominal_resolution": self.nominal_resolution,
                "source_url": self.source_url,
                "license_id": self.license_id,
                "license_url": self.license_url,
                "attribution": self.attribution, "note": self.note,
                "global_lon": self.global_lon}


#: Envelope where the two US collections are JOINTLY published: 3DEP staged
#: 1/3 arc-second tiles and the Annual NLCD conterminous-US collection.
_US_ENVELOPE = FootprintBBox(lat_min=24.0, lat_max=49.5,
                             lon_min=-125.0, lon_max=-66.5)
#: Copernicus GLO-30's published extent.  Individual tiles can still be
#: absent (the product does not publish all-water tiles); that is a
#: tile-level fact checked at fetch time, not an envelope fact.
_COPERNICUS_ENVELOPE = FootprintBBox(
    lat_min=COPERNICUS_DEM_LAT_MIN, lat_max=COPERNICUS_DEM_LAT_MAX,
    lon_min=-180.0, lon_max=180.0)

#: Terrain sources, keyed by the id users write in ``terrain_source``.
TERRAIN_SOURCES: dict[str, SourceCoverage] = {
    "usgs-3dep-13as": SourceCoverage(
        source_id="usgs-3dep-13as", role="terrain",
        envelope=_US_ENVELOPE,
        nominal_resolution="1/3 arc-second (~10 m)",
        source_url=THREE_DEP_SOURCE_URL,
        license_id=THREE_DEP_LICENSE[0], license_url=THREE_DEP_LICENSE[1],
        attribution="USGS 3D Elevation Program (public domain).",
        note="3DEP staged 1/3 arc-second tiles are a United States "
             "collection; outside the US use terrain_source = "
             "\"copernicus-dem-glo30\"."),
    "copernicus-dem-glo30": SourceCoverage(
        source_id="copernicus-dem-glo30", role="terrain",
        envelope=_COPERNICUS_ENVELOPE,
        nominal_resolution="1 arc-second latitude (~30 m)",
        source_url=COPERNICUS_DEM_SOURCE_URL,
        license_id=COPERNICUS_DEM_LICENSE[0],
        license_url=COPERNICUS_DEM_LICENSE[1],
        attribution=COPERNICUS_DEM_ATTRIBUTION,
        note="Published south-west tile labels run S90..N83, so the "
             "product reaches 84 N and 90 S.  All-water tiles are not "
             "published, which this path treats as sea level only where "
             "the domain's own baseline land mask already says water.",
        global_lon=True),
    "srtm-gl1": SourceCoverage(
        source_id="srtm-gl1", role="terrain",
        envelope=FootprintBBox(lat_min=-56.0, lat_max=60.0,
                               lon_min=-180.0, lon_max=180.0),
        nominal_resolution="1 arc-second (~30 m)",
        source_url=SRTM_GL1_SOURCE_URL,
        license_id=SRTM_GL1_LICENSE[0], license_url=SRTM_GL1_LICENSE[1],
        attribution=SRTM_GL1_ATTRIBUTION,
        note="SRTM stops at 60 N / 56 S: it does not reach Canada, "
             "Scandinavia, Alaska or most of Russia.  Fetched from the "
             "anonymous OpenTopography mirror because NASA's own "
             "distribution requires an Earthdata login.",
        global_lon=True),
}

#: Land-cover fetch kinds.  Each is a way a collection is PUBLISHED, not a
#: collection: another source published the same way is a table row.
#: ``yearly-zip-bundle``: one zip per year around one GeoTIFF (``{year}``
#: in the URL).  ``whole-geotiff``: one GeoTIFF fetched whole, pinned by
#: size, MD5 and SHA-256.
LANDCOVER_FETCH_KINDS = ("yearly-zip-bundle", "whole-geotiff")


@dataclass(frozen=True)
class WindowService:
    """A map service that sends any window of a yearly land-cover map.

    ``url`` takes the window in the service's coordinates, which are the
    map's own to within a fraction of a cell; the rest is the published
    file's grid, projection and coordinate tags, so that a window is placed
    by the published file and not by the service's answer.
    """

    url: str
    west: float
    north: float
    cell_m: float
    columns: int
    rows: int
    nodata: float
    #: Albers equal-area on the published ellipsoid.
    standard_parallels: tuple[float, float]
    origin_lat: float
    origin_lon: float
    semi_major_m: float
    inverse_flattening: float
    #: The published GeoTIFF's tags 34735, 34736 and 34737.
    geo_keys: tuple[int, ...]
    geo_doubles: tuple[float, ...]
    geo_text: str


#: The grid and coordinate tags of the published Annual NLCD GeoTIFFs.
ANNUAL_NLCD_SERVICE = WindowService(
    url=ANNUAL_NLCD_SERVICE_URL, west=-2415585.0, north=3314805.0,
    cell_m=30.0, columns=160000, rows=105000, nodata=250.0,
    standard_parallels=(29.5, 45.5), origin_lat=23.0, origin_lon=-96.0,
    semi_major_m=6378137.0, inverse_flattening=298.257223563,
    geo_keys=(1, 1, 0, 18, 1024, 0, 1, 1, 1025, 0, 1, 1, 1026, 34737, 17, 0,
              2048, 0, 1, 4326, 2049, 34737, 7, 17, 2054, 0, 1, 9102,
              2057, 34736, 1, 7, 2059, 34736, 1, 6, 3072, 0, 1, 32767,
              3074, 0, 1, 32767, 3075, 0, 1, 11, 3076, 0, 1, 9001,
              3078, 34736, 1, 0, 3079, 34736, 1, 1, 3080, 34736, 1, 3,
              3081, 34736, 1, 2, 3082, 34736, 1, 4, 3083, 34736, 1, 5),
    geo_doubles=(29.5, 45.5, 23.0, -96.0, 0.0, 0.0, 298.257223563, 6378137.0),
    geo_text="AEA        WGS84|WGS 84|")


@dataclass(frozen=True)
class LandcoverSource:
    """One land-cover collection, as data the production path reads.

    Where it is published and under what terms (``coverage``), how it is
    fetched, how its raw classes reach WRF's MODIS 21 categories
    (``crosswalk``), how its water reaches WRF ocean and lake (``water``,
    one of :data:`gpuwm.static.highres.WATER_RULES`) and which years it
    represents.  A case outside ``first_year..last_year`` takes the nearest
    year, and the receipt names the anachronism.
    """

    coverage: SourceCoverage
    fetch: str
    url: str
    cache_dir: str
    crosswalk: Mapping[int, int]
    water: str
    first_year: int
    last_year: int
    #: Local file name of a ``whole-geotiff`` payload.
    file_name: str = ""
    pinned_bytes: int | None = None
    pinned_md5: str | None = None
    pinned_sha256: str | None = None
    #: Short name used in console lines and anachronism statements.
    label: str = ""
    #: The raw class list a reader can check the crosswalk against.
    legend: str = ""
    #: Raw value that marks an unclassified pixel when the file carries no
    #: nodata tag of its own.  Such pixels reach no model cell, so the
    #: cells they cover take the 30-arc-second baseline.
    nodata: float | None = None
    #: The WPS ``geog_data_res`` tokens (GEOGRID.TBL ``rel_path`` keys)
    #: that select this same collection in WPS.  A namelist.wps naming
    #: one is honoured through ``[static.highres]`` with this row as its
    #: ``landcover_source``: ``gpuwm import-namelist`` writes that block,
    #: and the static builder admits the token where the block selects
    #: this row (:class:`gpuwm.static.build.GeogSelection`).  Empty for a
    #: collection WPS has no token for.  Not part of :meth:`echo`: it says
    #: how a WPS namelist names the collection, not what is built.
    wps_geog_tokens: tuple[str, ...] = ()
    #: Bundles of the years that ``url`` does not name.
    later_urls: Mapping[int, str] = field(default_factory=dict)
    #: The publisher's service for one window of the map, asked before the
    #: whole of it is (:mod:`gpuwm.static.landcover_service`).
    window_service: WindowService | None = None
    #: The year the user named (``landcover_year``); None is the year nearest
    #: the case.
    named_year: int | None = None

    def __post_init__(self):
        if self.fetch not in LANDCOVER_FETCH_KINDS:
            raise ValueError(
                f"land-cover source {self.source_id!r}: fetch kind "
                f"{self.fetch!r} is not one of {list(LANDCOVER_FETCH_KINDS)}")
        if self.water not in WATER_RULES:
            raise ValueError(
                f"land-cover source {self.source_id!r}: water rule "
                f"{self.water!r} is not one of {list(WATER_RULES)}")
        if self.fetch == "whole-geotiff" and not self.file_name:
            raise ValueError(
                f"land-cover source {self.source_id!r} is fetched whole "
                "and names no file")
        if self.first_year > self.last_year:
            raise ValueError(
                f"land-cover source {self.source_id!r}: first year "
                f"{self.first_year} is after last year {self.last_year}")

    @property
    def source_id(self) -> str:
        return self.coverage.source_id

    def year_for(self, case_date: date) -> tuple[int, int]:
        """(the year the user named, else the represented year nearest the
        case date; anachronism in years)."""
        year = self.named_year
        if year is None:
            year = min(max(int(case_date.year), self.first_year),
                       self.last_year)
        return year, abs(int(case_date.year) - year)

    def url_of(self, year: int) -> str:
        """Where the whole map of ``year`` is published."""
        return self.later_urls.get(int(year), self.url).format(year=int(year))

    def bound_id(self, year: int) -> str:
        """The source id a bound raster and the receipt carry."""
        return f"{self.source_id}-{int(year)}"

    def echo(self) -> dict[str, object]:
        return {**self.coverage.echo(), "fetch": self.fetch,
                "url": self.url, "water": self.water,
                "years": [self.first_year, self.last_year],
                "pinned_bytes": self.pinned_bytes,
                "pinned_md5": self.pinned_md5,
                "pinned_sha256": self.pinned_sha256,
                "legend": self.legend, "nodata": self.nodata,
                "crosswalk": {str(raw): int(target) for raw, target
                              in sorted(self.crosswalk.items())},
                **({} if self.window_service is None
                   else {"window_service": self.window_service.url}),
                **({} if self.named_year is None
                   else {"named_year": int(self.named_year)})}


#: CGLC-MODIS-LCZ's published extent: the GeoTIFF runs from 78 N to 60 S
#: at every longitude.  WRF's tiled dataset fills poleward of that from
#: MODIS; here the 30-arc-second MODIS baseline does the same through the
#: coverage fallback.
_CGLC_ENVELOPE = FootprintBBox(lat_min=-60.0, lat_max=78.0,
                               lon_min=-180.0, lon_max=180.0)

#: Land-cover sources, keyed by the id users write in ``landcover_source``.
LANDCOVER_SOURCES: dict[str, LandcoverSource] = {
    "cglc-modis-lcz": LandcoverSource(
        coverage=SourceCoverage(
            source_id="cglc-modis-lcz", role="landcover",
            envelope=_CGLC_ENVELOPE,
            nominal_resolution="100 m (0.000898 degree)",
            source_url=CGLC_MODIS_LCZ_SOURCE_URL,
            license_id=CGLC_MODIS_LCZ_LICENSE[0],
            license_url=CGLC_MODIS_LCZ_LICENSE[1],
            attribution=CGLC_MODIS_LCZ_ATTRIBUTION,
            note="CGLC-MODIS-LCZ is published from 60 S to 78 N at every "
                 "longitude; poleward of that the land-use fields take the "
                 "30-arc-second MODIS baseline.",
            global_lon=True),
        fetch="whole-geotiff", url=CGLC_MODIS_LCZ_URL,
        cache_dir="cglc_modis_lcz", file_name="CGLC_MODIS_LCZ.tif",
        pinned_bytes=CGLC_MODIS_LCZ_BYTES, pinned_md5=CGLC_MODIS_LCZ_MD5,
        pinned_sha256=CGLC_MODIS_LCZ_SHA256,
        crosswalk=CGLC_MODIS_LCZ_TO_MODIS21, water=WATER_FROM_SOURCE,
        first_year=CGLC_MODIS_LCZ_YEAR, last_year=CGLC_MODIS_LCZ_YEAR,
        label="CGLC-MODIS-LCZ",
        legend="MODIS IGBP 1-20, 17 sea, 21 inland water, 51-61 Local "
               "Climate Zones LCZ 1-10 and LCZ E, 0 unclassified (the "
               "open sea past the collection's coastal zone)",
        nodata=0.0,
        # WPS v4.6.0 geogrid/GEOGRID.TBL.ARW_LCZ: a priority-2 LANDUSEF
        # entry "rel_path = cglc_modis_lcz:CGLC_MODIS_LCZ_global/" (the
        # same Zenodo 7670653 collection, tiled for geogrid) over the
        # priority-1 MODIS entry, which fills where it has no data.
        wps_geog_tokens=("cglc_modis_lcz",)),
    "annual-nlcd": LandcoverSource(
        coverage=SourceCoverage(
            source_id="annual-nlcd", role="landcover",
            envelope=_US_ENVELOPE, nominal_resolution="30 m",
            source_url=ANNUAL_NLCD_SOURCE_URL,
            license_id=ANNUAL_NLCD_LICENSE[0],
            license_url=ANNUAL_NLCD_LICENSE[1],
            attribution="Annual NLCD Collection 1, MRLC (public domain).",
            note="Annual NLCD is a conterminous-United-States collection; "
                 "for a domain outside it use landcover_source = "
                 "\"cglc-modis-lcz\" (the default)."),
        fetch="yearly-zip-bundle", url=ANNUAL_NLCD_URL,
        cache_dir="annual_nlcd", crosswalk=NLCD_TO_MODIS21_INLAND,
        water=WATER_SPLIT_BY_BASELINE,
        first_year=ANNUAL_NLCD_FIRST_YEAR, last_year=ANNUAL_NLCD_LAST_YEAR,
        label="Annual NLCD",
        legend="NLCD Anderson classes 11-95",
        later_urls=ANNUAL_NLCD_LATER_URLS, window_service=ANNUAL_NLCD_SERVICE),
}

#: What ``landcover_source = "auto"`` selects: the global collection,
#: everywhere.  Annual NLCD stays selectable by name inside the US.
DEFAULT_LANDCOVER_SOURCE = "cglc-modis-lcz"


def landcover_source(source_id: str) -> LandcoverSource:
    """Look up one land-cover source (``auto`` is the default), refusing
    an unknown id by name."""
    if source_id == "auto":
        source_id = DEFAULT_LANDCOVER_SOURCE
    try:
        return LANDCOVER_SOURCES[source_id]
    except KeyError:
        raise CoverageError(
            f"unknown land-cover source {source_id!r}; known sources are "
            f"{sorted(LANDCOVER_SOURCES)}") from None


def landcover_source_ids_by_wps_token() -> dict[str, str]:
    """``{WPS geog_data_res token: landcover_source id}`` for every row of
    :data:`LANDCOVER_SOURCES` that WPS names (``wps_geog_tokens``).

    Tokens are matched lower-case, the way
    :meth:`gpuwm.static.build.GeogSelection.from_tokens` normalizes them.
    A collection reaches this map by its table row, never by a code path.
    """
    return {token.lower(): source_id
            for source_id, row in LANDCOVER_SOURCES.items()
            for token in row.wps_geog_tokens}


def terrain_source_coverage(source_id: str) -> SourceCoverage:
    """Look up one terrain source, refusing an unknown id by name."""
    try:
        return TERRAIN_SOURCES[source_id]
    except KeyError:
        raise CoverageError(
            f"unknown terrain source {source_id!r}; known sources are "
            f"{sorted(TERRAIN_SOURCES)}") from None


def _continued_longitude_range(lon) -> tuple[float, float]:
    """(lon_min, lon_max) of a corner mesh, continued across the dateline.

    ``ij_to_latlon`` returns longitudes cut into (-180, 180], so a domain
    straddling 180 degrees comes back bimodal against a gap and a plain
    min/max collapses to the whole planet.  Each longitude is re-expressed
    as the shortest signed offset from one member of the mesh
    (:func:`gpuwm.static.projection._wrap180`, the existing helper for that
    arithmetic), which recovers the true range exactly for any footprint
    narrower than 180 degrees, and the range is then shifted so ``lon_min``
    lands in (-180, 180].  A dateline domain therefore reports a CONTINUED
    range such as 179.28 .. 180.72 rather than -180 .. 180.

    A footprint genuinely 180 degrees or wider in longitude (a domain that
    encloses a projection pole is the realistic case) has no continued
    representation at all, and is reported as the full longitude band so
    the per-source coverage check sees what it really is.
    """
    from gpuwm.ingest import field_formula

    anchor = float(np.asarray(lon).flat[0])
    continued = dict(anchor=anchor, off=_wrap180(field_formula.compute("float64(lon) - anchor", lon=lon, anchor=anchor)))
    lon_min = field_formula.smallest("anchor + off", **continued)
    lon_max = field_formula.greatest("anchor + off", **continued)
    if lon_max - lon_min >= 180.0:
        return -180.0, 180.0
    while lon_min <= -180.0:
        lon_min, lon_max = lon_min + 360.0, lon_max + 360.0
    while lon_min > 180.0:
        lon_min, lon_max = lon_min - 360.0, lon_max - 360.0
    return lon_min, lon_max


def domain_footprint(grid, halo: int, margin_deg: float = 0.03
                     ) -> FootprintBBox:
    """Geographic bbox of the grid extended by ``halo`` cells + margin.

    Uses the cell-corner mesh of the extended grid (the same support the
    static builder samples) so the fetched sources cover every source pixel
    any halo cell can accumulate.

    The longitude range is CONTINUED across the dateline
    (:func:`_continued_longitude_range`): a domain on 180 degrees reports
    the degree and a half it actually occupies, and ``lon_max`` may exceed
    180.  Every consumer -- the coverage envelopes, the one-degree tile
    enumerators, the window mosaic -- reads the same continued frame.
    """
    if halo < 0:
        raise ValueError("halo must be non-negative")
    nx, ny = grid.e_we - 1, grid.e_sn - 1
    from gpuwm.ingest import field_formula, host_arrays

    xc, yc = host_arrays.mesh(0.5 - halo, 0.5 - halo, ny + 2 * halo + 1, nx + 2 * halo + 1)
    lat, lon = grid.ij_to_latlon(xc, yc)
    lon_min, lon_max = _continued_longitude_range(lon)
    return FootprintBBox(
        field_formula.smallest("lat", lat=lat), field_formula.greatest("lat", lat=lat),
        lon_min, lon_max).padded(margin_deg)


@dataclass(frozen=True)
class FetchedFile:
    """One cached payload with fetch-time provenance."""

    path: Path
    url: str
    sha256: str
    bytes: int
    fetched_utc: str
    cache_hit: bool

    def receipt(self) -> dict[str, object]:
        return {
            "path": str(Path(self.path).resolve()),
            "url": self.url,
            "sha256": self.sha256,
            "bytes": int(self.bytes),
            "fetched_utc": self.fetched_utc,
            "cache_hit": bool(self.cache_hit),
        }


class SourceAbsent(RuntimeError):
    """The source authoritatively reports the artifact does not exist."""


class RangeExhausted(RuntimeError):
    """A resume offset sits at/after the payload end (HTTP 416)."""


#: What to do about :class:`HighresFetchRefusal` when nothing more
#: specific is known. Network outages remain infrastructure failures;
#: the former coverage fallback is retired (see the module contract).
HIGHRES_FETCH_REMEDY = (
    "remedy: check this computer's connection to the host named above and "
    "prepare again; the high-resolution files already downloaded stay in "
    "their cache and a partly downloaded file resumes where it stopped.  "
    "To prepare without them, leave [static.highres] disabled and run on "
    "the 30-arc-second baseline.")


class HighresFetchRefusal(PreparationRefusal):
    """A high-resolution geography file could not be downloaded.

    The concrete breakage it replaces: one TLS connection reset from the
    terrain tile host ended whole preparations as a raw ``URLError``
    traceback at exit 1.  A preparation door owns this class (two
    lines, the message and the remedy), and it is deliberately not a
    :class:`HighresRefusal`: a transport failure must not be represented
    as a source-coverage fact or silently replaced by baseline terrain.
    """

    remedy = HIGHRES_FETCH_REMEDY


def soilgrids_fetch_remedy(cache: Path) -> str:
    """What to do when no SoilGrids source answers, with the cache named.

    The breakage it replaces (gpuwm 3.0.6, a 1 km -> 333 m downscale,
    2026-11-29): the refusal ended at "HTTP 400" and the remedy, about this
    computer's connection, was not the cause; the two ways on that need no
    SoilGrids at all (``--parent-terrain`` on the downscale door, and the
    30-arc-second baseline) and the way to prepare with no network (windows
    already in the cache are read from it) were each said nowhere.
    """
    return (
        "remedy: neither SoilGrids source named above gave the soil a grid "
        "at 600 m or finer is built with (an HTTP status is the host's "
        "answer; a host not reached can be this computer's connection).  "
        "Prepare again later: the soil windows "
        f"already downloaded stay in {cache} and are read from there.  To "
        "prepare with no network, copy that soilgrids_v2 folder from a "
        "computer that prepared the same area (each .tif with its "
        ".sha256.json beside it) into the same place here.  To go on now "
        "without SoilGrids: `gpuwm downscale ... --parent-terrain` runs the "
        "child on its parent's terrain, land use and soil; a forecast "
        "configuration can set enabled = false in [static.highres] to run "
        "on the 30-arc-second baseline.")


#: Transfers of one file before a network fault ends the preparation:
#: the schedule every source's fetch shares
#: (:data:`gpuwm.fetch_endpoints.TRANSIENT_ATTEMPTS`, 2, 4, 8 and 16 s
#: apart).  A preparation fetches dozens of tiles back to back, and losing
#: any one of them ends the whole preparation, so it never takes fewer
#: tries than a source fetch does.
FETCH_ATTEMPTS = fetch_endpoints.TRANSIENT_ATTEMPTS
#: The seconds a host may stand still at first (:class:`_Patience`), and those
#: a request for a whole file always had; one for a part has
#: :data:`gpuwm.static.kept_connections.TIMEOUT_S`.
QUICK_S = (15.0, 40.0)
WHOLE_FILE_S = 120.0

#: The longest ``Retry-After`` a host may ask for and still be waited out.
FETCH_RETRY_WAIT_LIMIT_S = fetch_endpoints.TRANSIENT_WAIT_LIMIT_S

#: The pause between attempts.  A module attribute so a test records the
#: backoff instead of sleeping through it.
_sleep = time.sleep

#: Failures that are the network's, as opposed to this computer's (a full
#: disk or an unwritable cache is an ``OSError`` too, and propagates).
_NETWORK_FAULTS = (urllib.error.URLError, http.client.HTTPException,
                   ConnectionError, TimeoutError)

#: The ``fetch_guard`` lock kind that makes one process the writer of one
#: cached file.
_FETCH_LOCK_KIND = "highres-fetch"


def _network_reason(error: BaseException) -> str:
    """One line naming what the network did."""
    if isinstance(error, http.client.IncompleteRead):
        missing = getattr(error, "expected", None)
        return ("the response ended early" if not missing else
                f"the response ended {missing} bytes early")
    reason = fetch_endpoints.fault_reason(error)
    if reason is not None:
        return reason
    if isinstance(error, urllib.error.HTTPError):
        return f"HTTP {error.code}"
    return f"{type(error).__name__}: {error}"


class _NoAnswer(ConnectionError):
    """A host that stood still through every limit is not asked again."""


class _Patience:
    """An opener whose requests know together how long a host stands still.

    THE BREAKAGE (29 Dec 2026): every request waited 120 s, five times over,
    so a line that never answers held one domain's terrain for 10.5 minutes.
    A host that stands still has :data:`QUICK_S` first, then the time such a
    request always had, and one that lets this pass too is not asked again.  A host
    that answers late keeps the patience it needed, and one that has answered
    is never given up here: how often it is asked stays with the caller,
    which does not count a try that was cut short (``error.hurried``).
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._step: dict[str, int] = {}
        self._answered: set[str] = set()

    def __call__(self, url: str, offset: int, length: int | None = None):
        if length is None:
            return self._ask(url, WHOLE_FILE_S, lambda limit: _default_urlopen(url, offset, timeout=limit))
        return self._ask(url, kept_connections.TIMEOUT_S,
                         lambda limit: _kept_urlopen(url, offset, length, timeout=limit))

    def head(self, url: str):
        while True:
            try:
                return self._ask(url, kept_connections.TIMEOUT_S, lambda limit: _kept_head(url, timeout=limit))
            except _NETWORK_FAULTS as error:
                if not hurried(error):
                    raise

    def _ask(self, url: str, patient: float, open_within):
        host = urllib.parse.urlsplit(url).netloc
        with self._lock:
            step = self._step.get(host, 0)
        if step > len(QUICK_S):
            raise _NoAnswer(f"{host} did not answer within {patient:.0f} s")

        def failed(error):
            self._failed(host, step, patient, error)

        try:
            response = open_within(QUICK_S[step] if step < len(QUICK_S) else patient)
        except Exception as error:
            failed(error)
            raise
        with self._lock:
            self._answered.add(host)
        return _Watched(response, failed)

    def _failed(self, host: str, step: int, patient: float, error: BaseException) -> None:
        if not isinstance(getattr(error, "reason", error), TimeoutError):
            return
        error.hurried = step < len(QUICK_S)
        with self._lock:
            if self._step.get(host, 0) != step or (host in self._answered and not error.hurried):
                return
            self._step[host] = step + 1
        if step + 1 == len(QUICK_S):
            print(f"[static.highres] {host}: no answer within {QUICK_S[-1]:.0f} s; the line may be slow: "
                  f"waiting up to {patient:.0f} s before giving up", file=sys.stderr, flush=True)


class _Watched:
    """A response that says when its body stands still."""

    def __init__(self, response, failed):
        self._response, self._failed = response, failed

    def read(self, *size):
        try:
            return self._response.read(*size)
        except Exception as error:
            self._failed(error)
            raise

    def __getattr__(self, name):
        return getattr(self._response, name)

    def __enter__(self):
        self._response.__enter__()
        return self

    def __exit__(self, *exc):
        return self._response.__exit__(*exc)


def hurried(error: BaseException) -> bool:
    """Whether a try ended at a limit shorter than the one it always had."""
    return bool(getattr(error, "hurried", False))


def _pause_before(error: BaseException, attempt: int) -> float | None:
    """Seconds before the next try; None when there is no use in one."""
    return None if isinstance(error, _NoAnswer) else fetch_endpoints.retry_delay(
        error, attempt, wait_limit_s=FETCH_RETRY_WAIT_LIMIT_S)


def _staged_bytes(partial: Path) -> int:
    try:
        return partial.stat().st_size
    except OSError:
        return 0


def _default_urlopen(url: str, offset: int, length: int | None = None, *,
                     timeout: float = WHOLE_FILE_S):
    """GET ``url`` from ``offset`` to the end, or ``length`` bytes of it.

    An injected opener is called the same way: ``(url, offset)`` for a
    whole (resumable) file, ``(url, offset, length)`` for a range.
    """
    request = urllib.request.Request(url)
    if length is not None:
        request.add_header("Range", f"bytes={offset}-{offset + length - 1}")
    elif offset:
        request.add_header("Range", f"bytes={offset}-")
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        if error.code in (403, 404):
            # S3 buckets report absent keys as 403 without list permission;
            # both codes mean "this artifact is not published here".
            raise SourceAbsent(f"{url} -> HTTP {error.code}") from error
        if error.code == 416 and offset and length is None:
            match = re.fullmatch(r"bytes \*/(\d+)",
                                 error.headers.get("Content-Range", ""))
            if match and int(match.group(1)) == offset:
                raise RangeExhausted(
                    f"{url} -> HTTP 416 at complete offset {offset}") from error
        raise


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".sha256.json")


def _read_sidecar(path: Path) -> dict | None:
    sidecar = _sidecar(path)
    if not path.is_file() or not sidecar.is_file():
        return None
    from gpuwm.moving_publication import watch
    watch(path, sidecar)
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return None
        if payload.get("bytes") != path.stat().st_size:
            return None
        digest = payload.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            return None
        if _verified_digest(path, "sha256") != digest:
            return None
    except (OSError, ValueError):
        return None
    return payload


#: Digests this process already read, keyed on the file's identity
#: (resolved path, device, inode, size, mtime, ctime) and the algorithm. A cached
#: payload is checked against its sidecar on every cache hit, and the land
#: cover is a 2.28 GB GeoTIFF: one build of a sub-km grid read it in full
#: three times (sidecar SHA-256 twice, pinned MD5 once), 4.2 s of a 5.1 s
#: build as measured, and a domain tree builds each grid twice.  A file
#: replaced or rewritten gets a new identity and is read again.
_VERIFIED_DIGESTS: dict[tuple, str] = {}


def _digest_key(path, algorithm):
    info = path.stat()
    return (str(path.resolve()), info.st_dev, info.st_ino, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns, algorithm)


def _verified_digest(path: Path, algorithm: str) -> str:
    path = Path(path)
    from gpuwm.child_inputs import take_digest

    before = _digest_key(path, algorithm)
    digest = _VERIFIED_DIGESTS.get(before)
    if digest is None:
        digest = _begun_digest(before) or take_digest(path, algorithm)
        if digest is None:
            digest = (sha256_file(path) if algorithm == "sha256"
                      else _md5_stream(path))
        if _digest_key(path, algorithm) == before:
            _VERIFIED_DIGESTS[before] = digest
    return digest


#: Digests begun with the command: the key of :data:`_VERIFIED_DIGESTS` to their thread and its answer.
_DIGESTS_BEGUN: dict[tuple, tuple] = {}


def _cached_landcover(config, dx_m) -> tuple[Path, tuple[str, ...]] | None:
    """The whole land-cover file a domain at ``dx_m`` will read from the cache, and the digests asked of it."""
    from .highres_production import spacing_in_scope

    if (config is None or not getattr(config, "enabled", False) or not spacing_in_scope(config, dx_m)
            or config.fields == "terrain"):
        return None
    try:
        source = landcover_source(config.landcover_source)
        if source.fetch != "whole-geotiff":
            return None
        path = Path(config.cache_root) / source.cache_dir / source.file_name
        if not _sidecar(path).is_file() or not path.is_file():
            return None
    except (CoverageError, OSError):
        return None
    return path, ("md5", "sha256") if source.pinned_md5 else ("sha256",)


def _digest_beside(path, key, algorithm, answer) -> None:
    digest = hashlib.new(algorithm, usedforsecurity=False)
    try:
        with open(path, "rb") as stream:
            while block := stream.read(1 << 20):
                digest.update(block)
        if _digest_key(path, algorithm) == key:
            answer.append(digest.hexdigest())
    except (MemoryError, OSError):
        pass    # whoever asks reads the file itself and meets the error


def begin_landcover_digests(config, dx_m) -> None:
    """Begin, in a command's first second, the digests its land cover will be asked for. Fetches nothing.

    THE COST THIS REMOVES.  A computer that holds the whole 2.28 GB file reads it twice at every start of a nest at
    600 m or finer, and the start stood still for 1.9 s of it: the reading began only at the plan review.  The
    answer is taken where the file was always checked, so one that differs is refused there, in the same words.
    """
    found = _cached_landcover(config, dx_m)
    if found is None:
        return
    path, algorithms = found
    try:
        info = path.stat()
        if time.time_ns() - max(info.st_mtime_ns, info.st_ctime_ns) < 2_000_000_000:
            return      # written just now: a change within the clock's tick would not show
        for algorithm in algorithms:
            key = _digest_key(path, algorithm)
            if key in _DIGESTS_BEGUN or key in _VERIFIED_DIGESTS:
                continue
            answer = []
            thread = threading.Thread(target=_digest_beside, args=(path, key, algorithm, answer),
                                      name="land-cover-digest", daemon=True)
            thread.start()
            _DIGESTS_BEGUN[key] = (thread, answer)
    except (MemoryError, OSError, RuntimeError):
        pass            # read in its place, as before


def _begun_digest(key) -> str | None:
    """The digest begun for the file in this very state, waited for and taken once."""
    thread, answer = _DIGESTS_BEGUN.pop(key, (None, ()))
    if thread is not None:
        thread.join()
    return answer[0] if answer else None


def prefetch_landcover_digests(config, grid):
    """Read the cached raster beside plan review. Never fetch or publish here."""
    from gpuwm.child_inputs import start_digest

    found = _cached_landcover(config, grid.dx)
    if found is None:
        return
    path, algorithms = found
    # A chain of moving children can spend the whole next move reading
    # the same multi-GB map for a speculative hash nobody will consume.
    # Leave the actual sidecar and pinned-digest checks to their readers.
    from gpuwm.moving_publication import active
    moving = active()
    for algorithm in algorithms:
        try:
            key = _digest_key(path, algorithm)
            if key in _DIGESTS_BEGUN or moving and key in _VERIFIED_DIGESTS:
                continue
        except OSError:
            return
        start_digest(path, algorithm)


def _write_sidecar(path: Path, payload: dict) -> None:
    fetch_guard.atomic_write_text(
        _sidecar(path), json.dumps(payload, indent=2, sort_keys=True) + "\n",
        tag="sha256")


def _new_partial(path: Path) -> Path:
    """Exclusively claim a process-owned sibling of a cached payload."""
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        partial = path.with_name(
            f"{path.name}.partial-{os.getpid()}-{secrets.token_hex(6)}")
        try:
            with partial.open("xb"):
                pass
        except FileExistsError:
            continue
        return partial


def _partial_progress(path: Path) -> tuple:
    """Observe private staging files without opening or changing them."""
    try:
        stages = tuple(sorted(
            (partial.name, _staged_bytes(partial))
            for partial in path.parent.glob(path.name + ".partial-*")))
    except OSError:
        stages = ()
    return stages, _staged_bytes(path)


def _publish_partial(partial: Path, path: Path, *, url: str,
                     expected_bytes: int | None = None,
                     expected_sha256: str | None = None,
                     expected_md5: str | None = None) -> FetchedFile:
    """Validate and fsync private bytes before exposing a cached payload."""
    size = partial.stat().st_size
    consequence = ("; the staged payload was rejected before publication; "
                   "the next preparation fetches it again")
    if not size:
        raise ValueError(f"{path.name} received an empty payload" + consequence)
    if expected_bytes is not None and size != expected_bytes:
        raise ValueError(f"{path.name} is pinned at {expected_bytes} bytes "
                         f"and the staged payload holds {size}" + consequence)
    digest = sha256_file(partial)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"{path.name} is pinned at SHA-256 {expected_sha256} "
                         f"and the staged payload hashes to {digest}" + consequence)
    if expected_md5 is not None:
        observed_md5 = _md5_file(partial)
        if observed_md5 != expected_md5:
            raise ValueError(f"{path.name} is published with MD5 {expected_md5} "
                             f"and the staged payload hashes to {observed_md5}" + consequence)
    with partial.open("r+b") as stream:
        os.fsync(stream.fileno())
    os.replace(partial, path)
    fetch_guard._fsync_dir(path.parent)
    record = FetchedFile(
        path=path, url=url, sha256=digest, bytes=size,
        fetched_utc=datetime.now(timezone.utc).isoformat(), cache_hit=False)
    _write_sidecar(path, {
        "url": url, "sha256": digest, "bytes": size,
        "fetched_utc": record.fetched_utc})
    return record


@contextmanager
def _derivation_writer(path: Path):
    """Serialize a derived cache entry and own its unpublished staging file."""
    with _one_writer(path):
        partial = _new_partial(path)
        try:
            yield partial
        finally:
            partial.unlink(missing_ok=True)


def record_local_artifact(path: Path, *, url: str,
                          cache_hit: bool = False) -> FetchedFile:
    """Hash one locally produced payload and write its sidecar."""
    path = Path(path)
    digest = sha256_file(path)
    record = FetchedFile(
        path=path, url=url, sha256=digest, bytes=path.stat().st_size,
        fetched_utc=datetime.now(timezone.utc).isoformat(),
        cache_hit=cache_hit)
    _write_sidecar(path, {
        "url": url, "sha256": digest, "bytes": record.bytes,
        "fetched_utc": record.fetched_utc})
    return record


def _cache_hit(path: Path, url: str) -> FetchedFile | None:
    cached = _read_sidecar(path)
    if cached is None:
        return None
    return FetchedFile(
        path=path, url=str(cached.get("url", url)),
        sha256=cached["sha256"], bytes=int(cached["bytes"]),
        fetched_utc=str(cached.get("fetched_utc", "")), cache_hit=True)


def _declared_length(response) -> int | None:
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("Content-Length")
        return None if raw is None else int(raw)
    except (AttributeError, TypeError, ValueError):
        return None


#: A file this large is named with its size as its transfer starts, and
#: then every PROGRESS_EVERY_S.  The global land-cover GeoTIFF is one: a
#: preparation sat on it for nine minutes with nothing said.
PROGRESS_FROM_BYTES = 100_000_000
PROGRESS_EVERY_S = 15.0


class _Progress:
    """The lines a person waiting for one large file sees."""

    def __init__(self, name: str, url: str, total: int | None, have: int, *, tag: str = "[static.highres]",
                 always: bool = False, opening: bool = True):
        self.name, self.total, self.have, self.tag = name, total, have, tag
        self.quiet = total is None or (total < PROGRESS_FROM_BYTES and not always)
        self.small = always         # files of a few MB: a decimal, and kB/s on a slow line
        self.start = self.said = time.monotonic()
        self.first = have
        if opening and not self.quiet:
            host = urllib.parse.urlsplit(url).netloc
            self._say(f"downloading {total / 1e6:,.0f} MB from {host}"
                      + (f", {have / 1e6:,.0f} MB of it here already" if have else "")
                      + "; kept for later runs")

    def _say(self, text: str) -> None:
        print(f"{self.tag} {self.name}: {text}", file=sys.stderr, flush=True)

    def add(self, count: int) -> None:
        self.have += count
        now = time.monotonic()
        if self.quiet or now - self.said < PROGRESS_EVERY_S:
            return
        self.said = now
        rate = (self.have - self.first) / max(now - self.start, 1e-3)
        left = (self.total - self.have) / rate if rate else None
        digits = 1 if self.small and self.total < 1e7 else 0
        self._say(f"{self.have / 1e6:,.{digits}f} of {self.total / 1e6:,.{digits}f} MB"
                  + (", " + (f"{rate / 1e6:.1f} MB/s" if rate >= 1e5 or not self.small else f"{rate / 1e3:.0f} kB/s") + ", about "
                     + (f"{left / 60:.0f} min" if left >= 90 else f"{left:.0f} s") + " left"
                     if left is not None else ""))


def _transfer(opener, url: str, partial: Path, name: str = "") -> int:
    """One request, appended to what ``partial`` already holds.

    Returns once ``partial`` holds the whole payload.  A body shorter
    than the ``Content-Length`` the host declared raises
    :class:`http.client.IncompleteRead`: ``HTTPResponse.read(n)`` reports
    a connection closed mid-body as a quiet end of data, and a tile cut
    short that way used to be renamed into the cache and hashed as if it
    were whole.
    """
    offset = _staged_bytes(partial)
    try:
        response = opener(url, offset)
    except RangeExhausted:
        # The production opener accepts this only when the host's total
        # byte count equals our offset.
        return offset
    status = int(getattr(response, "status", 200) or 200)
    mode = "ab" if (offset and status == 206) else "wb"
    declared = _declared_length(response)
    total = declared if mode == "wb" else (
        None if declared is None else offset + declared)
    if status == 206:
        headers = getattr(response, "headers", {})
        content_range = headers.get("Content-Range", "")
        if content_range:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
            if (match is None or int(match.group(1)) != offset
                    or int(match.group(2)) + 1 != int(match.group(3))
                    or (declared is not None and
                        int(match.group(2)) - offset + 1 != declared)):
                response.close()
                raise http.client.HTTPException(
                    f"invalid Content-Range {content_range!r} at offset {offset}")
            total = int(match.group(3))
    received = 0
    progress = _Progress(name or partial.name, url, total, offset if mode == "ab" else 0)
    with response, partial.open(mode) as stream:
        while True:
            block = response.read(_CHUNK)
            if not block:
                break
            stream.write(block)
            received += len(block)
            progress.add(len(block))
        stream.flush()
        os.fsync(stream.fileno())
    if declared is not None and received != declared:
        if received < declared:
            raise http.client.IncompleteRead(b"", declared - received)
        raise http.client.HTTPException(
            f"response delivered {received} bytes, declared {declared}")
    size = partial.stat().st_size
    if total is not None and size != total:
        raise http.client.HTTPException(
            f"staged payload holds {size} bytes, response declared {total}")
    return size


def _resume_sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".resume.json")


def _remember_partial(path: Path, partial: Path, url: str) -> None:
    """Record a verified private partial for a later preparation to copy."""
    fetch_guard.atomic_write_text(_resume_sidecar(path), json.dumps({
        "url": url, "partial": partial.name,
        "bytes": _staged_bytes(partial), "sha256": sha256_file(partial),
    }, sort_keys=True) + "\n", tag="resume")


def _resume_partial(path: Path, partial: Path, url: str) -> None:
    """Copy abandoned bytes into this process's own staging file under lock."""
    resume = _resume_sidecar(path)
    try:
        saved = json.loads(resume.read_text(encoding="utf-8"))
        name = saved["partial"]
        if (saved.get("url") != url or not isinstance(name, str)
                or Path(name).name != name
                or not name.startswith(path.name + ".partial-")):
            return
        previous = path.parent / name
        if (previous == partial or previous.stat().st_size != saved["bytes"]
                or sha256_file(previous) != saved["sha256"]):
            return
    except (OSError, ValueError, KeyError, TypeError):
        # Missing or damaged abandoned staging is never published.
        return
    with previous.open("rb") as source, partial.open("wb") as target:
        shutil.copyfileobj(source, target, _CHUNK)
        target.flush()
        os.fsync(target.fileno())
    previous.unlink()
    resume.unlink(missing_ok=True)


def _fetch_refusal(path: Path, url: str, partial: Path, error: BaseException,
                   *, attempts: int, waited_s: float) -> HighresFetchRefusal:
    host = urllib.parse.urlsplit(url).netloc or url
    message = (f"[static.highres] could not download {path.name} from "
               f"{host}: {_network_reason(error)}")
    if attempts > 1:
        message += (f" (the last of {attempts} attempts, "
                    f"{waited_s:g} s apart in total)")
    kept = _staged_bytes(partial)
    remedy = (f"remedy: check this computer's connection to {host} and "
              f"prepare again; the files already downloaded stay in "
              f"{path.parent}")
    remedy += (f", and the {kept} verified staged bytes of {path.name} "
               "resume where they stopped" if kept else "")
    remedy += (".  To prepare without them, leave [static.highres] "
               "disabled and run on the 30-arc-second baseline.")
    return HighresFetchRefusal(message, remedy=remedy, folders=(path.parent,))


def _lock_refusal(path: Path,
                  busy: fetch_guard.FetchLockBusy) -> HighresFetchRefusal:
    """Another preparation holds ``path`` and this one stops waiting."""
    who = f"another preparation ({busy.holder or 'unidentified'})"
    if not busy.budget_s:
        state = (f"and {fetch_guard.LOCK_TIMEOUT_ENV} = 0 tells this one "
                 "not to wait for it")
    else:
        # The idle time is at least the budget; whole seconds, floored,
        # so the line never claims more than was measured.
        idle = int(busy.idle_s if busy.idle_s is not None
                   else busy.budget_s)
        waited = int(busy.waited_s if busy.waited_s is not None else idle)
        state = (f"and its download has not grown for {idle} s, with "
                 f"{sum(size for _, size in _partial_progress(path)[0])} "
                 "bytes staged; this one waited "
                 f"{waited} s for it")
    return HighresFetchRefusal(
        f"[static.highres] {who} is downloading {path.name} into "
        f"{path.parent}, {state}",
        remedy=("remedy: check that preparation and its connection; once "
                "it has finished or been stopped, prepare again (a "
                "finished file is read from the cache and a stopped "
                "download resumes from the bytes it received), or raise "
                f"{fetch_guard.LOCK_TIMEOUT_ENV} when that host is known "
                "to pause for longer"),
        folders=(path.parent,))


def _one_writer(path: Path):
    """The cross-process writer lock over one cached file.

    The concrete breakage it prevents: preparations sharing one cache
    (four at once in a multi-area build) staged the same uncached tile
    into one ``.partial``, both wrote into it, and the second rename
    failed with ``FileNotFoundError``; a resume read the other process's
    bytes as its own. The loser waits for the holder and then finds the
    file in the cache. Every writer owns an exclusively claimed staging
    name; a resumable failure records its bytes for the next writer to
    copy into a new private file only after acquiring the same lock.

    The waiter watches the holder's ``.partial`` (and the published
    file) grow, and the lock's wait budget runs from the last growth, so
    it waits out a slow but live download and refuses only a stalled
    one.  With the flat budget it had, any link slower than about
    3.8 MB/s ended parallel preparations on a fresh cache while the
    2.28 GB default land-cover file was still arriving.
    """
    return fetch_guard.hold(
        _FETCH_LOCK_KIND, path,
        progress=lambda line: print(f"[static.highres] {line}",
                                    file=sys.stderr, flush=True),
        holder_progress=lambda: _partial_progress(path))


def fetch_file(url: str, path: Path, *, urlopen=None,
               expected_bytes: int | None = None,
               expected_sha256: str | None = None,
               expected_md5: str | None = None) -> FetchedFile:
    """Fetch ``url`` to ``path`` (cached, resumable, hashed at fetch).

    A transient network fault (a reset connection, a timeout, a body cut
    short, HTTP 408/429/5xx) is asked again up to :data:`FETCH_ATTEMPTS`
    times with the tree's shared backoff
    (:func:`gpuwm.fetch_endpoints.retry_delay`), each attempt resuming
    the staged bytes.  A network failure that outlasts that, or one no
    retry can change, is :class:`HighresFetchRefusal`.  ``SourceAbsent``
    and failures on this computer propagate unchanged.
    """
    path = Path(path)
    def admitted(cached):
        return cached is not None and (
            expected_bytes is None or cached.bytes == expected_bytes) and (
            expected_sha256 is None or cached.sha256 == expected_sha256) and (
            expected_md5 is None or _md5_file(path) == expected_md5)

    cached = _cache_hit(path, url)
    if admitted(cached):
        return cached

    from gpuwm.moving_publication import foreground_only
    foreground_only()
    opener = _Patience() if urlopen is None else urlopen
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        writer = _one_writer(path).acquire()
    except fetch_guard.FetchLockBusy as error:
        raise _lock_refusal(path, error) from error
    partial = None
    keep_partial = False
    try:
        cached = _cache_hit(path, url)
        if admitted(cached):
            # Another preparation fetched it while this one waited.
            return cached
        partial = _new_partial(path)
        _resume_partial(path, partial, url)
        waited_s, attempt = 0.0, 0
        while True:
            attempt += 1
            try:
                total_bytes = _transfer(opener, url, partial, path.name)
                break
            except Exception as error:  # noqa: BLE001 - classified below
                delay = _pause_before(error, attempt)
                if delay is None and not isinstance(error, _NETWORK_FAULTS):
                    raise
                if delay is None or attempt == FETCH_ATTEMPTS:
                    if _staged_bytes(partial):
                        _remember_partial(path, partial, url)
                        keep_partial = True
                    raise _fetch_refusal(path, url, partial, error,
                                         attempts=attempt,
                                         waited_s=waited_s) from error
                kept = _staged_bytes(partial)
                print(f"[static.highres] {path.name}: "
                      f"{_network_reason(error)}; asking again in "
                      f"{delay:g} s (attempt {attempt + 1} of "
                      f"{FETCH_ATTEMPTS})"
                      + (f", resuming after {kept} bytes" if kept else ""),
                      file=sys.stderr, flush=True)
                _sleep(delay)
                waited_s += delay
                attempt -= hurried(error)
        record = _publish_partial(
            partial, path, url=url,
            expected_bytes=(total_bytes if expected_bytes is None
                            else expected_bytes),
            expected_sha256=expected_sha256, expected_md5=expected_md5)
        _resume_sidecar(path).unlink(missing_ok=True)
        return record
    finally:
        if partial is not None and not keep_partial:
            partial.unlink(missing_ok=True)
        writer.release()


# ---------------------------------------------------------------------------
# Whole-tile sets (terrain)
# ---------------------------------------------------------------------------

#: Tiles one terrain fetch downloads at once.  A public tile host serves
#: one stream at about 8-10 MB/s to a rented box, and Copernicus GLO-30
#: over a 1 km CONUS footprint is about 1,000 published tiles (40 GB): one
#: stream at a time took over an hour, and the 1 km preparation kit grew a
#: parallel prefill script to get around it.  Each tile has its own cache
#: entry, lock and staging file (:mod:`gpuwm.fetch_guard`), so concurrent
#: tiles never share a partial, and the result keeps the enumeration
#: order, so receipts and the mosaic read tiles in the same order as one
#: stream would.
#: Raised from 16 to 32 on 2026-10-21: one 1 km corridor over the
#: contiguous US (~1,000 GLO-30 tiles) still left every core and the card
#: waiting on the transfer (a rented box).
TILE_FETCH_WORKERS = 32


def absent_marker(path: Path) -> Path:
    """The file that remembers ``path``'s tile is not published."""
    path = Path(path)
    return path.with_name(path.name + ".absent.json")


def _remembered_absent(path: Path, url: str) -> bool:
    """True when an earlier fetch was told ``url`` is not published."""
    try:
        record = json.loads(absent_marker(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(record, dict) and record.get("url") == url


def _remember_absent(path: Path, url: str, reason: str) -> None:
    """Writes the marker (atomically; a marker that cannot be written only
    means the next run asks the host again)."""
    marker = absent_marker(path)
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        staging = marker.with_name(f"{marker.name}.{secrets.token_hex(4)}.tmp")
        staging.write_text(json.dumps({
            "url": url, "answer": reason,
            "asked_utc": datetime.now(timezone.utc).isoformat()},
            indent=1), encoding="utf-8")
        os.replace(staging, marker)
    except OSError:
        pass


def _fetch_tile_set(tiles, url_for, path_for, *, urlopen=None,
                    remember_absent: bool = False
                    ) -> tuple[tuple[FetchedFile, ...], tuple[str, ...]]:
    """Fetch ``tiles`` (``url_for(tile)`` into ``path_for(tile)``),
    :data:`TILE_FETCH_WORKERS` at a time; return ``(fetched, absent)`` in
    tile order.  The first failure (other than an unpublished tile) is
    raised after the tiles already being fetched finish; queued tiles are
    not started.

    ``remember_absent`` (sources whose tile set is a closed release): a tile
    the host answers as not published is remembered beside where it would
    be cached (:func:`absent_marker`), and a later fetch takes it as absent
    without asking the host again.  Breakage it closes: the all-sea tiles of
    a coastal domain were asked for at every preparation, so a domain whose
    published tiles were all cached still needed the internet, and a 1 km
    downscaled child prefetched hours earlier stopped at its start when the
    connection was down then.  Deleting the marker asks again."""
    order = list(tiles)
    opener = _Patience() if urlopen is None else urlopen     # one for all: they ask one host

    def one(tile):
        url, path = url_for(tile), path_for(tile)
        if remember_absent and not Path(path).is_file() \
                and _remembered_absent(path, url):
            return None
        try:
            return fetch_file(url, path, urlopen=opener)
        except SourceAbsent as error:
            # Only a 404 is the host's own "no such tile" (the Copernicus
            # bucket answers an unpublished tile so).  A 403 is also what a
            # proxy or a blocked address answers for every tile, and kept it
            # would leave this domain on the baseline terrain for good.
            if remember_absent and str(error).endswith("HTTP 404"):
                _remember_absent(path, url, str(error))
            return None

    workers = max(1, min(int(TILE_FETCH_WORKERS), len(order)))
    if workers == 1:
        results = [one(tile) for tile in order]
    else:
        with ThreadPoolExecutor(workers, thread_name_prefix="tile-fetch") as pool:
            futures = [pool.submit(one, tile) for tile in order]
            try:
                results = [future.result() for future in futures]
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    fetched = tuple(item for item in results if item is not None)
    absent = tuple(tile for tile, item in zip(order, results) if item is None)
    return fetched, absent


# ---------------------------------------------------------------------------
# USGS 3DEP terrain tiles
# ---------------------------------------------------------------------------

def three_dep_tile_ids(bbox: FootprintBBox) -> tuple[str, ...]:
    """1x1-degree staged-tile ids covering ``bbox`` (n..w.. naming).

    Tile ``n40w084`` covers latitudes [39, 40] x longitudes [-84, -83].
    Only the northern/western quadrant is enumerable because that is where
    the jointly declared sources exist; anything else must already have
    been refused by the coverage gate.
    """
    if bbox.lat_min < 0.0 or bbox.lon_max > 0.0:
        raise CoverageError(
            "3DEP staged 1/3 arc-second tiles are enumerated for the "
            f"northern/western quadrant only; footprint {bbox.as_dict()} "
            "leaves it")
    tiles = []
    for north in range(int(math.floor(bbox.lat_min)) + 1,
                       int(math.ceil(bbox.lat_max)) + 1):
        for west_edge in range(int(math.floor(bbox.lon_min)),
                               int(math.ceil(bbox.lon_max))):
            tiles.append(f"n{north:02d}w{-west_edge:03d}")
    return tuple(tiles)


def fetch_three_dep_tiles(bbox: FootprintBBox, cache_root: Path, *,
                          urlopen=None
                          ) -> tuple[tuple[FetchedFile, ...], tuple[str, ...]]:
    """Fetch every published whole 3DEP tile covering ``bbox``.

    Returns ``(fetched, absent)``, the same contract as
    :func:`fetch_copernicus_dem_tiles`.  3DEP stages no tile over open
    sea or wholly outside the United States, so an absent tile is a
    square this source does not cover: its cells take the 30-arc-second
    baseline terrain (:mod:`gpuwm.static.highres`), and the ids are
    named in the receipt.  ``fetched`` is empty when no tile is staged.
    """
    cache = Path(cache_root) / "usgs3dep_13as"
    return _fetch_tile_set(
        three_dep_tile_ids(bbox), lambda tile: THREE_DEP_TILE_URL.format(tile=tile),
        lambda tile: cache / f"USGS_13_{tile}.tif", urlopen=urlopen)


# ---------------------------------------------------------------------------
# Copernicus DEM GLO-30 terrain tiles (near-global)
# ---------------------------------------------------------------------------

def copernicus_dem_tile_ids(bbox: FootprintBBox) -> tuple[str, ...]:
    """1x1-degree GLO-30 tile ids covering ``bbox`` (south-west corner names).

    ``N39_00_W105_00`` spans 39..40 N and 105..104 W; ``S34_00_E018_00``
    spans 34..33 S and 18..19 E.  Unlike the US enumerator this one is
    valid in all four quadrants, which is the whole point of the source.

    A continued longitude range from :func:`domain_footprint` (a dateline
    domain reporting, say, 179.25 .. 180.75) enumerates correctly with no
    special case: the integer-degree loop names each tile through
    ``((lon_sw + 180) % 360) - 180``, so degree 180 comes out as
    ``W180_00`` and the two sides of the line are simply adjacent tiles.
    """
    lat_lo = max(-90, int(math.floor(bbox.lat_min)))
    lat_hi = min(90, int(math.ceil(bbox.lat_max)))
    lon_lo = int(math.floor(bbox.lon_min))
    lon_hi = int(math.ceil(bbox.lon_max))
    tiles: list[str] = []
    for lat_sw in range(lat_lo, lat_hi):
        ns = "N" if lat_sw >= 0 else "S"
        for lon_sw in range(lon_lo, lon_hi):
            wrapped = ((lon_sw + 180) % 360) - 180
            ew = "E" if wrapped >= 0 else "W"
            tiles.append(f"{ns}{abs(lat_sw):02d}_00_"
                         f"{ew}{abs(wrapped):03d}_00")
    if not tiles:
        raise CoverageError(
            f"footprint {bbox.as_dict()} enumerates no Copernicus DEM tile")
    return tuple(tiles)


def srtm_tile_ids(bbox: FootprintBBox) -> tuple[str, ...]:
    """SRTMGL1 tile ids covering ``bbox`` (``N39W105`` style, SW corner)."""
    return tuple(tile.replace("_00_", "").removesuffix("_00")
                 for tile in copernicus_dem_tile_ids(bbox))


def one_degree_tile_bbox(tile: str) -> FootprintBBox:
    """Geographic box of one 1x1-degree tile id, either naming style.

    Accepts ``N39_00_W105_00`` (Copernicus) and ``N39W105`` (SRTM); both
    name the south-west corner.
    """
    match = re.fullmatch(r"([NS])(\d{2})(?:_00)?_?([EW])(\d{3})(?:_00)?",
                         tile)
    if match is None:
        raise ValueError(
            f"tile id {tile!r} is not a 1x1-degree south-west-corner id "
            "(expected N39_00_W105_00 or N39W105)")
    lat = int(match.group(2)) * (1 if match.group(1) == "N" else -1)
    lon = int(match.group(4)) * (1 if match.group(3) == "E" else -1)
    return FootprintBBox(lat_min=float(lat), lat_max=float(lat + 1),
                         lon_min=float(lon), lon_max=float(lon + 1))


#: Backward-compatible alias.
copernicus_tile_bbox = one_degree_tile_bbox


def fetch_srtm_gl1_tiles(bbox: FootprintBBox, cache_root: Path, *,
                         urlopen=None
                         ) -> tuple[tuple[FetchedFile, ...], tuple[str, ...]]:
    """Fetch every published SRTMGL1 tile covering ``bbox``.

    Same ``(fetched, absent)`` contract as
    :func:`fetch_copernicus_dem_tiles`: SRTM publishes no all-water tiles
    either, so absence is handed back rather than being read as terrain.
    """
    cache = Path(cache_root) / "srtm_gl1"
    return _fetch_tile_set(
        srtm_tile_ids(bbox), lambda tile: SRTM_GL1_TILE_URL.format(tile=tile),
        lambda tile: cache / f"{tile}.tif", urlopen=urlopen,
        remember_absent=True)   # SRTMGL1 v3: a closed 2013 release


def fetch_copernicus_dem_tiles(bbox: FootprintBBox, cache_root: Path, *,
                               urlopen=None
                               ) -> tuple[tuple[FetchedFile, ...],
                                          tuple[str, ...]]:
    """Fetch every published GLO-30 tile covering ``bbox``.

    Returns ``(fetched, absent)``.  The product does not publish
    all-water tiles (nor a few withheld land tiles), so an absent tile
    is a square this source does not cover: the derived window keeps it
    as no data and its cells take the 30-arc-second baseline terrain
    (:mod:`gpuwm.static.highres`), whether the baseline calls them sea
    or land.  ``fetched`` is empty when every tile is absent.
    """
    cache = Path(cache_root) / "copernicus_dem_glo30"
    return _fetch_tile_set(
        copernicus_dem_tile_ids(bbox),
        lambda tile: COPERNICUS_DEM_TILE_URL.format(tile=tile),
        lambda tile: cache / f"Copernicus_DSM_COG_10_{tile}_DEM.tif",
        urlopen=urlopen,
        remember_absent=True)   # GLO-30: a fixed release; all-water tiles never appear


#: Second way out of :func:`_require_cut_frame_window`, valid for both
#: footprints it refuses: the 30-arc-second baseline is written in no
#: window at all and so has no cut frame to run past.
_BASELINE_WAY_OUT = ("or leave [static.highres] disabled and run on the "
                     "30-arc-second baseline, which has no such limit")


def _require_cut_frame_window(bbox: FootprintBBox) -> None:
    """One statement, every door: the mosaic frame is still cut.

    :func:`domain_footprint` continues a dateline domain's longitude range
    past 180 and the tile enumerators and per-source coverage envelopes
    read it in that frame.  The window writers below (Rust bridge and the
    rasterio parity body alike) still emit the derived GeoTIFF in the cut
    -180..180 frame, so a continued window is the one thing they cannot
    express.

    Two different footprints arrive here and they are told two different
    things, because the fact and the way out differ:

    - A domain ON the line has a narrow continued range (179.28 .. 180.72
      and the like).  The tiles either side of the line would be pasted a
      planet apart.  Static production never hands a writer this
      footprint: it builds it turned half a turn
      (:func:`dateline_rotation_deg`), where the cut frame holds it.
    - A domain whose corners span 180 degrees of longitude or more has no
      continued range at all: :func:`_continued_longitude_range` reports
      it as the full -180..180 band, which the footprint margin then
      pushes past both ends of the cut frame.  Such a footprint occupies
      every longitude, and a domain wrapped around its projection pole is
      what produces it (the polar-stereographic domain that encloses the
      pole, the conic domain whose corners fan more than half a turn
      about the cone apex).  There is no line here and nothing to move
      off it, so the way out is a smaller domain, or one further from the
      projection pole, until its corners span less than 180 degrees.

    The two are told apart by width: the band is 360 degrees wide or more
    once padded, and a continued range is by construction narrower than
    180.

    The whole-band footprint is refused at PLAN REVIEW:
    :func:`gpuwm.static.highres_production._apply` calls this on every
    footprint no turn holds, before one byte is requested.  Both window
    writers call it again as a backstop, so a caller that hands a writer
    a continued footprint directly gets this refusal rather than a
    shifted mosaic.
    """
    if not (bbox.lon_max > 180.0 or bbox.lon_min < -180.0):
        return
    if bbox.lon_max - bbox.lon_min >= 360.0:
        raise HighresRefusal(
            "dateline-window-unbuilt",
            f"the domain+halo footprint {bbox.as_dict()} occupies every "
            "longitude: its corners span 180 degrees or more, which has "
            "no continued range, so it reduces to the whole band.  A "
            "domain wrapped around its projection pole is what produces "
            "that, and the mosaic window is one rectangle in the cut "
            "-180..180 frame, so the only window covering this footprint "
            "is the whole planet at source resolution, thousands of "
            "tiles, rather than the domain.  Shrink the domain, or move "
            "it away from the projection pole, until its corners span "
            f"less than 180 degrees of longitude, {_BASELINE_WAY_OUT}")
    raise HighresRefusal(
        "dateline-window-unbuilt",
        f"the domain+halo footprint {bbox.as_dict()} is continued past "
        "180 degrees, and the mosaic window is still written in the "
        "cut -180..180 frame, so the tiles either side of the line "
        "would be pasted a whole planet apart and the terrain would "
        "arrive shifted.  Build it turned half a turn instead "
        "(rotate_footprint and rotate_tiles, with the grid turned by "
        "the same angle, as static production does), "
        f"{_BASELINE_WAY_OUT}")


# ---------------------------------------------------------------------------
# Dateline footprints: built in a frame turned half a turn about the pole
# ---------------------------------------------------------------------------
#
# A footprint continued past 180 degrees (176.7 .. 197.0 for a Central
# Pacific storm box) has no window in the cut -180..180 frame the writers
# and the warp read: the warp asks the grid for each cell's longitude, gets
# it cut into -180..180, and a window in the continued frame is then a
# planet away from every cell east of the line.  Every projection a grid is
# built on (Lambert, Mercator, polar) depends on longitude only through
# ``lon - lon_0``, so turning the source tiles and the grid by the same
# half turn changes no cell's terrain and puts the whole footprint in the
# middle of the cut frame (176.7 .. 197.0 becomes -3.3 .. 17.0), where the
# unchanged writers and warp build it as they build any other domain.
# THE BREAKAGE THIS REMOVES (WOOF gate, 2026-11-12, tag nam-021d): the
# cyclone run on the Central Pacific storm at 9.8 N 173.4 W refused in
# prepare with "dateline-window-unbuilt" on the staged and the live release
# alike, because its 1 km nest's statics corridor covers the whole 2,400 km
# parent, 176.7 E .. 163.0 W.

#: The turn a dateline footprint is built in.  Half a turn puts a
#: footprint narrower than 180 degrees that crosses 180 degrees wholly
#: inside -90 .. 90.
DATELINE_ROTATION_DEG = 180.0

_GEOTIFF_TIEPOINT_TAG = 33922
_GEOTIFF_TRANSFORMATION_TAG = 34264
_TIFF_DOUBLE = 12


def dateline_rotation_deg(bbox: FootprintBBox) -> float:
    """The longitude turn ``bbox`` is built in: 0 for a footprint the cut
    frame holds, :data:`DATELINE_ROTATION_DEG` for one continued past 180.

    A footprint that occupies every longitude (360 degrees wide once
    padded: a domain wrapped round its projection pole) has no turn that
    holds it and gets 0, so :func:`_require_cut_frame_window` still names
    it."""
    if not (bbox.lon_max > 180.0 or bbox.lon_min < -180.0):
        return 0.0
    if bbox.lon_max - bbox.lon_min >= 180.0:
        return 0.0
    return DATELINE_ROTATION_DEG


def rotate_footprint(bbox: FootprintBBox, degrees: float) -> FootprintBBox:
    """``bbox`` turned east by ``degrees``, its west edge in (-180, 180]."""
    lon_min = bbox.lon_min + degrees
    lon_max = bbox.lon_max + degrees
    while lon_min <= -180.0:
        lon_min, lon_max = lon_min + 360.0, lon_max + 360.0
    while lon_min > 180.0:
        lon_min, lon_max = lon_min - 360.0, lon_max - 360.0
    return FootprintBBox(bbox.lat_min, bbox.lat_max, lon_min, lon_max)


def _shift_geotiff_longitude(path: Path, delta: float) -> int:
    """Move a GeoTIFF east by ``delta`` degrees in place: the X of every
    tie point (ModelTiepointTag) and the X translation of a
    ModelTransformationTag, in every IFD that carries one.  Pixels,
    compression and every other tag are untouched.  Classic and BigTIFF,
    either byte order.  Returns the number of tags moved; raises
    ``ValueError`` when the file is not a TIFF or carries neither tag."""
    import struct

    moved = 0
    with open(path, "r+b") as stream:
        head = stream.read(16)
        if head[:2] == b"II":
            order = "<"
        elif head[:2] == b"MM":
            order = ">"
        else:
            raise ValueError(f"{path.name} is not a TIFF")
        magic = struct.unpack_from(order + "H", head, 2)[0]
        if magic == 42:
            big, ifd = False, struct.unpack_from(order + "I", head, 4)[0]
        elif magic == 43:
            big, ifd = True, struct.unpack_from(order + "Q", head, 8)[0]
        else:
            raise ValueError(f"{path.name} is not a TIFF (magic {magic})")
        count_fmt, entry_size, inline = (("Q", 20, 8) if big
                                         else ("I", 12, 4))
        seen: set[int] = set()
        while ifd and ifd not in seen:
            seen.add(ifd)
            stream.seek(ifd)
            if big:
                entries = struct.unpack(order + "Q", stream.read(8))[0]
            else:
                entries = struct.unpack(order + "H", stream.read(2))[0]
            table = stream.read(entries * entry_size)
            next_ifd = struct.unpack(order + count_fmt,
                                     stream.read(inline))[0]
            for index in range(entries):
                at = index * entry_size
                tag, kind = struct.unpack_from(order + "HH", table, at)
                if tag not in (_GEOTIFF_TIEPOINT_TAG,
                               _GEOTIFF_TRANSFORMATION_TAG):
                    continue
                count = struct.unpack_from(order + count_fmt, table, at + 4)[0]
                if kind != _TIFF_DOUBLE:
                    raise ValueError(
                        f"{path.name}: georeferencing tag {tag} is type "
                        f"{kind}, not DOUBLE")
                offset = struct.unpack_from(order + count_fmt, table,
                                            at + 4 + inline)[0]
                stream.seek(offset)
                values = list(struct.unpack(order + f"{count}d",
                                            stream.read(8 * count)))
                if tag == _GEOTIFF_TIEPOINT_TAG:
                    for point in range(count // 6):
                        values[6 * point + 3] += delta
                else:
                    values[3] += delta
                stream.seek(offset)
                stream.write(struct.pack(order + f"{count}d", *values))
                moved += 1
            ifd = next_ifd
    if not moved:
        raise ValueError(f"{path.name} carries no GeoTIFF tie point or "
                         "transformation to move")
    return moved


def rotate_tiles(tiles, degrees: float, cache_root: Path
                 ) -> tuple[FetchedFile, ...]:
    """Copies of one-degree source tiles turned east by ``degrees`` into
    the frame :func:`rotate_footprint` puts their footprint in: each tile
    moves by ``degrees`` or ``degrees - 360``, whichever lands its west
    edge in [-180, 180).  The bytes are the tile's own with only the
    georeferencing moved (:func:`_shift_geotiff_longitude`), cached beside
    the derived windows by the source tile's SHA-256 and the move."""
    out = []
    for tile in tiles:
        source = Path(tile.path)
        moved_west = _geotiff_west(source) + degrees
        delta = degrees
        while moved_west >= 180.0:
            moved_west, delta = moved_west - 360.0, delta - 360.0
        while moved_west < -180.0:
            moved_west, delta = moved_west + 360.0, delta + 360.0
        url = f"derived:longitude {delta:+g} deg of {tile.url}"
        target = (Path(cache_root) / "derived" / "dateline"
                  / f"{tile.sha256[:20]}_{delta:+.0f}" / source.name)
        cached = _cache_hit(target, url)
        if cached is not None:
            out.append(cached)
            continue
        with _derivation_writer(target) as partial:
            cached = _cache_hit(target, url)
            if cached is not None:
                out.append(cached)
                continue
            shutil.copyfile(source, partial)
            _shift_geotiff_longitude(partial, delta)
            out.append(_publish_partial(partial, target, url=url))
    return tuple(out)


def _geotiff_west(path: Path) -> float:
    """The west edge longitude of a GeoTIFF from its first tie point (or
    its transformation's X translation), read without a raster library."""
    import struct

    with open(path, "rb") as stream:
        head = stream.read(16)
        order = "<" if head[:2] == b"II" else ">"
        magic = struct.unpack_from(order + "H", head, 2)[0]
        big = magic == 43
        count_fmt, entry_size, inline = (("Q", 20, 8) if big
                                         else ("I", 12, 4))
        ifd = struct.unpack_from(order + ("Q" if big else "I"), head,
                                 8 if big else 4)[0]
        stream.seek(ifd)
        entries = struct.unpack(order + ("Q" if big else "H"),
                                stream.read(8 if big else 2))[0]
        table = stream.read(entries * entry_size)
        west = None
        for index in range(entries):
            at = index * entry_size
            tag, kind = struct.unpack_from(order + "HH", table, at)
            if tag not in (_GEOTIFF_TIEPOINT_TAG, _GEOTIFF_TRANSFORMATION_TAG):
                continue
            offset = struct.unpack_from(order + count_fmt, table,
                                        at + 4 + inline)[0]
            stream.seek(offset)
            values = struct.unpack(order + "4d", stream.read(32))
            west = values[3]
            if tag == _GEOTIFF_TIEPOINT_TAG:
                break
    if west is None:
        raise ValueError(f"{path.name} carries no GeoTIFF tie point")
    return float(west)


def derive_global_terrain_window(tiles, bbox: FootprintBBox,
                                 cache_root: Path, *,
                                 sea_level_fill: float | None = 0.0,
                                 source_nodata: float | None = None,
                                 resolution_deg: float
                                 = COPERNICUS_DEM_LAT_STEP_DEG
                                 ) -> tuple[FetchedFile, dict[str, object]]:
    """Mosaic GLO-30 tiles onto one uniform grid over the whole footprint.

    Two things differ from :func:`derive_terrain_window` and both are
    forced by the source:

    - GLO-30's longitude sampling is latitude-banded (3600 columns per
      degree below 50, 2400 in 50-60, 1800 in 60-70), so tiles from
      different bands do not share a resolution.  The output resolution is
      declared, not inherited, and the resampling is nearest so no
      elevation value is invented -- coarser bands are replicated, and the
      subsequent area-average to the model grid is what actually reduces
      them.
    - Unpublished tiles leave holes (and SRTM additionally carries an
      in-band void sentinel).  With ``sea_level_fill = None`` -- what the
      production overlay passes -- they stay no data (NaN), so the model
      cells under them take the 30-arc-second baseline terrain and are
      counted as outside the source's coverage.  A number fills them with
      that height instead (0 m on the EGM2008 geoid, the source's own
      vertical datum), and the filled pixel count is returned.

    The derivation itself -- decode, mosaic, void fill, re-emit -- runs
    in the Rust static-fields library by default; the rasterio body is
    the parity reference and the reported fallback.
    """
    tiles = list(tiles)
    if not tiles:
        raise ValueError("terrain window derivation requires >= 1 tile")
    _require_cut_frame_window(bbox)
    keep_holes = sea_level_fill is None
    identity = hashlib.sha256(json.dumps(
        {"tiles": sorted(item.sha256 for item in tiles),
         "bbox": bbox.as_dict(), "res": resolution_deg,
         "fill": sea_level_fill, "src_nodata": source_nodata,
         # v2: cut on the fixed lattice (_terrain_lattice), not at the
         # footprint's own edge, so a v1 window is never reused.
         "kind": "global-terrain-window-v2"},
        sort_keys=True).encode("utf-8")).hexdigest()[:20]
    out_dir = Path(cache_root) / "derived"
    out_path = out_dir / f"terrain_global_{identity}.tif"
    sidecar_path = out_dir / f"terrain_global_{identity}.audit.json"
    derivation_url = ("derived:mosaic+fill+clip of "
                      + ",".join(sorted(item.path.name for item in tiles)))
    with _derivation_writer(out_path) as partial:
        cached = _read_sidecar(out_path)
        if cached is not None and sidecar_path.is_file():
            return (FetchedFile(
                path=out_path, url=derivation_url, sha256=cached["sha256"],
                bytes=int(cached["bytes"]),
                fetched_utc=str(cached.get("fetched_utc", "")), cache_hit=True),
                json.loads(sidecar_path.read_text(encoding="utf-8")))

        out_dir.mkdir(parents=True, exist_ok=True)
        margin_deg = 0.01
        bounds = (bbox.lon_min - margin_deg, bbox.lat_min - margin_deg,
                  bbox.lon_max + margin_deg, bbox.lat_max + margin_deg)
        bridge = _static_rust("derive_global_terrain_window")
        if bridge is not None:
            request = {
                "kind": "global-terrain-window",
                "tiles": [str(item.path) for item in tiles],
                "bounds": list(bounds),
                "resolution_deg": float(resolution_deg),
                "source_nodata": (None if source_nodata is None
                                  else float(source_nodata)),
                "out_path": str(partial),
            }
            if keep_holes:
                request["keep_holes"] = True
            else:
                request["sea_level_fill"] = float(sea_level_fill)
            audit = bridge.highres_derive_window(request)
            artifact = _publish_partial(partial, out_path, url=derivation_url)
            holes = int(audit.get("hole_pixels",
                                  audit.get("sea_level_filled_pixels", 0)))
            audit = {
                "output_resolution_deg": float(resolution_deg),
                "output_shape": [int(v) for v in audit["output_shape"]],
                "sea_level_filled_pixels": 0 if keep_holes else holes,
                "no_data_pixels_outside_coverage": holes if keep_holes else 0,
                "total_pixels": int(audit["total_pixels"]),
                "sea_level_fill_m": (None if keep_holes
                                     else float(sea_level_fill)),
                "source_nodata": (None if source_nodata is None
                                  else float(source_nodata)),
                "resampling": str(audit["resampling"]),
                # The source's own vertical datum: provenance the crate has
                # no business asserting, because it is a fact about which
                # PRODUCT was fetched, not about the bytes.
                "vertical_datum": COPERNICUS_DEM_VERTICAL_DATUM,
            }
            fetch_guard.atomic_write_text(sidecar_path,
                json.dumps(audit, indent=2, sort_keys=True) + "\n")
            return artifact, audit

        try:
            import rasterio
            from rasterio.enums import Resampling
            from rasterio.merge import merge as rasterio_merge
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                geog_unavailable_detail()
            ) from exc
        datasets = [rasterio.open(item.path) for item in tiles]
        try:
            crs = datasets[0].crs
            bounds = _lattice_bounds(bounds, *_terrain_lattice(
                None, resolution_deg))
            mosaic, transform = rasterio_merge(
                datasets, bounds=bounds,
                res=(resolution_deg, resolution_deg),
                resampling=Resampling.nearest,
                nodata=np.nan, dtype="float32")
        finally:
            for dataset in datasets:
                dataset.close()
        values = np.asarray(mosaic[0], dtype=np.float32)
        holes = ~np.isfinite(values)
        if source_nodata is not None:
            # SRTM carries an in-band void sentinel; Copernicus carries none.
            holes |= values == np.float32(source_nodata)
        filled = int(np.count_nonzero(holes))
        values[holes] = (np.float32(np.nan) if keep_holes
                         else np.float32(sea_level_fill))
        with rasterio.open(
                partial, "w", driver="GTiff", height=values.shape[0],
                width=values.shape[1], count=1, dtype="float32", crs=crs,
                transform=transform, nodata=None, compress="deflate",
                predictor=3, tiled=True) as target:
            target.write(values, 1)
        artifact = _publish_partial(partial, out_path, url=derivation_url)
        audit = {
            "output_resolution_deg": float(resolution_deg),
            "output_shape": [int(values.shape[0]), int(values.shape[1])],
            "sea_level_filled_pixels": 0 if keep_holes else filled,
            "no_data_pixels_outside_coverage": filled if keep_holes else 0,
            "total_pixels": int(values.size),
            "sea_level_fill_m": (None if keep_holes
                                 else float(sea_level_fill)),
            "source_nodata": (None if source_nodata is None
                              else float(source_nodata)),
            "resampling": "nearest (latitude-banded source resolutions)",
            "vertical_datum": COPERNICUS_DEM_VERTICAL_DATUM,
        }
        fetch_guard.atomic_write_text(sidecar_path,
            json.dumps(audit, indent=2, sort_keys=True) + "\n")
        return artifact, audit


# ---------------------------------------------------------------------------
# Land cover (table-driven: LANDCOVER_SOURCES)
# ---------------------------------------------------------------------------

def nlcd_year_for(case_date: date) -> tuple[int, int]:
    """(published year nearest the case date, anachronism in years)."""
    return LANDCOVER_SOURCES["annual-nlcd"].year_for(case_date)


def fetch_landcover(source: LandcoverSource, year: int, cache_root: Path,
                    *, urlopen=None, bbox: FootprintBBox | None = None
                    ) -> tuple[tuple[FetchedFile, ...], FetchedFile]:
    """Fetch one land-cover source's raster for ``year``.

    Returns ``(downloaded, raster)``: the artifacts exactly as published
    (hashed at fetch time) and the GeoTIFF the window step decodes.  The
    fetch kind is the row's, so the dispatch below is over publication
    shapes, never over collections.

    With ``bbox`` one footprint is wanted, not the raster: where the source
    can be read by window (:mod:`gpuwm.static.landcover_blocks`,
    :mod:`gpuwm.static.landcover_service`) the second value is that window's
    ``LandcoverRead``, and nothing else is loaded.
    """
    if bbox is not None:
        from .landcover_blocks import read_landcover_window
        from .landcover_service import read_service_window
        read = read_landcover_window(source, bbox, cache_root, urlopen=urlopen)
        if read is None:
            read = read_service_window(source, year, bbox, cache_root, urlopen=urlopen)
        if read is not None:
            return (), read
    if source.fetch == "yearly-zip-bundle":
        bundle, raster = _fetch_yearly_zip_bundle(source, year, cache_root,
                                                  urlopen=urlopen)
        return (bundle,), raster
    if source.fetch == "whole-geotiff":
        raster = _fetch_whole_geotiff(source, cache_root, urlopen=urlopen)
        return (raster,), raster
    raise ValueError(  # pragma: no cover - __post_init__ refuses it first
        f"land-cover fetch kind {source.fetch!r} has no fetcher")


def _human_bytes(count: int) -> str:
    return (f"{count / 1e9:.2f} GB" if count >= 1e9
            else f"{count / 1e6:.0f} MB")


def _md5_file(path: Path) -> str:
    return _verified_digest(path, "md5")


def _md5_stream(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _pinned_row_of(source: LandcoverSource):
    """The land-cover source as a row of the one pinned-file fetcher.

    The mirrors of the table row with the same id are added only when the
    source is the published one (same first URL): a source whose URL was
    replaced names other bytes, and the mirrors serve the published ones.
    """
    from gpuwm import pinned_fetch
    sources = (pinned_fetch.Source(url=source.url),)
    table = pinned_fetch.pinned_files().get(source.source_id)
    if table is not None and table.sources and table.sources[0].url == source.url:
        sources = table.sources
    return pinned_fetch.PinnedFile(
        id=source.source_id, file_name=source.file_name,
        bytes=int(source.pinned_bytes), sha256=str(source.pinned_sha256),
        md5=source.pinned_md5, sources=sources)


def _fetch_pinned_geotiff(source: LandcoverSource, path: Path, *,
                          urlopen=None) -> FetchedFile:
    """A pinned whole GeoTIFF through :func:`gpuwm.pinned_fetch.fetch_pinned`.

    Every source the table knows for the file is tried, each over many
    ranged streams with resume; a file carried here by hand is checked
    against the pin and used.  The refusal names every source with what
    it answered and the one step that fixes it by hand.
    """
    from gpuwm import pinned_fetch

    def admitted(cached):
        return cached is not None and cached.bytes == source.pinned_bytes \
            and cached.sha256 == source.pinned_sha256 and (
                source.pinned_md5 is None
                or _md5_file(path) == source.pinned_md5)

    cached = _cache_hit(path, source.url)
    if admitted(cached):
        return cached
    from gpuwm.moving_publication import foreground_only
    foreground_only()
    row = _pinned_row_of(source)
    transport = None
    # Each source's answer, so a land cover that no source publishes is said
    # as a coverage fact (CoverageError, as the unpinned path says it), not
    # as a failed download.
    answers = {"tried": 0, "absent": 0}
    if urlopen is not None:
        def transport(item, pinned, dest):
            answers["tried"] += 1
            try:
                record = fetch_file(item.url, dest, urlopen=urlopen,
                                    expected_bytes=pinned.bytes,
                                    expected_sha256=pinned.sha256,
                                    expected_md5=pinned.md5)
            except SourceAbsent:
                answers["absent"] += 1
                raise
            return {"bytes": record.bytes, "sha256": record.sha256}
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        writer = _one_writer(path).acquire()
    except fetch_guard.FetchLockBusy as error:
        raise _lock_refusal(path, error) from error
    try:
        cached = _cache_hit(path, source.url)
        if admitted(cached):
            return cached
        try:
            result = pinned_fetch.fetch_pinned(
                row, path, transport=transport,
                progress=lambda line: print(f"[static.highres] {line}",
                                            file=sys.stderr, flush=True))
        except pinned_fetch.PinnedFetchError as error:
            if answers["tried"] and answers["absent"] == answers["tried"]:
                raise CoverageError(
                    f"land-cover source {source.source_id!r} is not published "
                    f"at {source.url}") from error
            raise HighresFetchRefusal(
                f"[static.highres] {error.message}",
                remedy="remedy: " + error.remedy,
                folders=(path.parent,)) from error
        if row.md5 is not None and _md5_file(path) != row.md5:
            raise ValueError(
                f"{path.name} is published with MD5 {row.md5} and the file "
                f"at {path} does not match it")
        print(f"[static.highres] {result.line(source.label or source.source_id)}",
              flush=True)
        record = FetchedFile(
            path=path, url=result.url, sha256=result.sha256,
            bytes=result.bytes,
            fetched_utc=datetime.now(timezone.utc).isoformat(),
            cache_hit=result.how != "fetched")
        _write_sidecar(path, {"url": record.url, "sha256": record.sha256,
                              "bytes": record.bytes,
                              "fetched_utc": record.fetched_utc})
        return record
    finally:
        writer.release()


def _fetch_whole_geotiff(source: LandcoverSource, cache_root: Path, *,
                         urlopen=None) -> FetchedFile:
    """Fetch a whole-GeoTIFF source once per cache root and hold it to
    its pins.

    The download is resumable (:func:`fetch_file` stages a ``.partial``
    and continues it with an HTTP range) and happens once per
    ``cache_root``.  A fresh payload must match the pinned size, MD5 and
    SHA-256; a cached one is held to the size and SHA-256 its sidecar
    recorded when it was fetched.
    """
    path = Path(cache_root) / source.cache_dir / source.file_name
    if _read_sidecar(path) is None:
        from gpuwm.moving_publication import foreground_only
        foreground_only()
        size = ("" if source.pinned_bytes is None
                else f" ({_human_bytes(source.pinned_bytes)})")
        print(f"[static.highres] fetching {source.label or source.source_id}"
              f"{size} once into {path.parent}; later preparations with "
              "this cache_root read it from there")
    if source.pinned_bytes is not None and source.pinned_sha256 is not None:
        return _fetch_pinned_geotiff(source, path, urlopen=urlopen)
    try:
        fetched = fetch_file(
            source.url, path, urlopen=urlopen,
            expected_bytes=source.pinned_bytes,
            expected_sha256=source.pinned_sha256,
            expected_md5=source.pinned_md5)
    except SourceAbsent as error:
        raise CoverageError(
            f"land-cover source {source.source_id!r} is not published at "
            f"{source.url}") from error
    return fetched


def fetch_annual_nlcd(year: int, cache_root: Path, *, urlopen=None
                      ) -> tuple[FetchedFile, FetchedFile]:
    """Fetch one whole Annual NLCD year bundle; return (zip, extracted tif)."""
    return _fetch_yearly_zip_bundle(LANDCOVER_SOURCES["annual-nlcd"], year,
                                    cache_root, urlopen=urlopen)


def yearly_bundle_path(source: LandcoverSource, year: int, cache_root: Path) -> Path:
    """Where the publisher's zip of one year is kept, and looked for."""
    return Path(cache_root) / source.cache_dir / Path(source.url_of(year)).name


def _take_bundle_put_here(bundle: Path, url: str) -> None:
    """A bundle copied into the cache by hand is used once its own checksum
    holds; the publisher states none."""
    if _sidecar(bundle).is_file() or not bundle.is_file():
        return
    with _one_writer(bundle):
        if _sidecar(bundle).is_file():
            return
        print(f"[static.highres] checking {bundle.name}, put into {bundle.parent} by hand",
              file=sys.stderr, flush=True)
        try:
            with zipfile.ZipFile(bundle) as archive:
                maps = [Path(name).stem for name in archive.namelist()
                        if name.lower().endswith(".tif")]
                wrong = (f"it holds {maps}" if maps != [bundle.stem] else
                         "it is damaged" if archive.testzip() is not None else "")
        except (zipfile.BadZipFile, zlib.error, EOFError):
            wrong = "it is not a whole zip file"
        if wrong:
            raise HighresFetchRefusal(
                f"[static.highres] {bundle} is not the publisher's file: {wrong}",
                remedy=f"remedy: put {url} there, or remove the file.", folders=(bundle.parent,))
        record_local_artifact(bundle, url=f"{url} (put here by hand)")


def _fetch_yearly_zip_bundle(source: LandcoverSource, year: int,
                             cache_root: Path, *, urlopen=None
                             ) -> tuple[FetchedFile, FetchedFile]:
    """Fetch one whole year bundle; return (zip, extracted tif).

    The published artifact is a zip around one GeoTIFF; both the bundle
    exactly as fetched and the extracted raster are hashed and
    sidecar-recorded, so the receipt can bind the raster actually decoded
    back to the bytes actually downloaded.
    """
    name = source.label or source.source_id
    if not (source.first_year <= int(year) <= source.last_year):
        raise CoverageError(
            f"{name} publishes {source.first_year}..{source.last_year}; "
            f"there is no year {year}")
    cache = Path(cache_root) / source.cache_dir
    url = source.url_of(year)
    _take_bundle_put_here(yearly_bundle_path(source, year, cache_root), url)
    try:
        bundle = fetch_file(url, yearly_bundle_path(source, year, cache_root), urlopen=urlopen)
    except SourceAbsent as error:
        raise CoverageError(
            f"{name} year {year} is not published at {url}") from error

    members: list[str] = []
    with zipfile.ZipFile(bundle.path) as archive:
        members = [member for member in archive.namelist()
                   if member.lower().endswith(".tif")]
        if len(members) != 1:
            raise ValueError(
                f"{name} bundle {bundle.path} contains {len(members)} .tif "
                f"members ({members}); expected one")
        raster_path = cache / Path(members[0]).name
        with _derivation_writer(raster_path) as partial:
            cached = _read_sidecar(raster_path)
            if cached is None:
                with archive.open(members[0]) as stream, \
                        partial.open("wb") as target:
                    while True:
                        block = stream.read(_CHUNK)
                        if not block:
                            break
                        target.write(block)
                    target.flush()
                    os.fsync(target.fileno())
                raster = _publish_partial(
                    partial, raster_path, url=f"{url}!{members[0]}",
                    expected_bytes=archive.getinfo(members[0]).file_size)
            else:
                raster = FetchedFile(
                    path=raster_path, url=str(cached.get("url", url)),
                    sha256=cached["sha256"], bytes=int(cached["bytes"]),
                    fetched_utc=str(cached.get("fetched_utc", "")),
                    cache_hit=True)
    return bundle, raster


# ---------------------------------------------------------------------------
# SoilGrids v2 WCS windows
# ---------------------------------------------------------------------------

def _soilgrids_window_m(bbox: FootprintBBox) -> tuple[float, float,
                                                      float, float]:
    """Snap the footprint to a whole-km window on SoilGrids' IGH plane.

    The projection of the perimeter mesh onto the Interrupted Goode
    Homolosine plane runs in the Rust static-fields library by default;
    the pyproj body below is the parity reference and the reported
    fallback.  Snapping and the margin are arithmetic on the four
    extrema and stay here.
    """
    lons = np.linspace(bbox.lon_min, bbox.lon_max, 25)
    lats = np.linspace(bbox.lat_min, bbox.lat_max, 25)
    grid_lon, grid_lat = np.meshgrid(lons, lats)
    bridge = _static_rust("soilgrids window transform")
    if bridge is not None:
        x, y = bridge.highres_transform_points(
            SOILGRIDS_CRS, grid_lon, grid_lat)
        return _snap_window_m(x, y)

    try:
        from pyproj import Transformer
    except ImportError as exc:  # pragma: no cover - exercised without extra
        raise RuntimeError(
            geog_unavailable_detail()
        ) from exc
    transformer = Transformer.from_crs("EPSG:4326", SOILGRIDS_CRS,
                                       always_xy=True)
    x, y = transformer.transform(grid_lon, grid_lat)
    return _snap_window_m(x, y)


def _snap_window_m(x, y) -> tuple[float, float, float, float]:
    """Margin then snap to whole kilometres, so re-preparing a domain
    hits the WCS cache instead of minting a near-duplicate window."""
    snap = _SOILGRIDS_SNAP_M
    x0 = math.floor((float(np.min(x)) - _SOILGRIDS_MARGIN_M) / snap) * snap
    x1 = math.ceil((float(np.max(x)) + _SOILGRIDS_MARGIN_M) / snap) * snap
    y0 = math.floor((float(np.min(y)) - _SOILGRIDS_MARGIN_M) / snap) * snap
    y1 = math.ceil((float(np.max(y)) + _SOILGRIDS_MARGIN_M) / snap) * snap
    return x0, x1, y0, y1


class SoilgridsWindows(dict):
    """``{(component, depth): FetchedFile}`` plus where each came from.

    ``sources`` maps ``"component_depth"`` to the
    :data:`SOILGRIDS_SOURCES` row that produced the window (``"cache"``
    rows name the source recorded in the cached window's sidecar);
    ``transfer`` is what moved over the network, per source;
    ``refusals`` is what each source that did not answer said.
    """

    def __init__(self):
        super().__init__()
        self.sources: dict[str, str] = {}
        self.transfer: dict[str, dict[str, int]] = {}
        self.refusals: dict[str, str] = {}
        self.indexes: dict[str, dict] = {}
        self.index_files: dict[str, FetchedFile] = {}
        #: The tiles being fetched for all layers (:class:`_SoilTiles`).
        self.tiles = None
        #: The window service, while it is asked (:class:`WindowService`).
        self.service = None
        #: The file server did not say what it holds: no layer asks again.
        self.no_headers = False
        self._lock = threading.Lock()

    def moved(self, source_id: str, *, requests: int = 0,
              bytes_: int = 0) -> None:
        with self._lock:
            row = self.transfer.setdefault(source_id,
                                           {"requests": 0, "bytes": 0})
            row["requests"] += int(requests)
            row["bytes"] += int(bytes_)

    @property
    def bytes_moved(self) -> int:
        return sum(row["bytes"] for row in self.transfer.values())

    def receipt(self) -> dict[str, object]:
        return {"sources": dict(sorted(self.sources.items())),
                "transfer": {key: dict(value) for key, value
                             in sorted(self.transfer.items())},
                "refusals": dict(sorted(self.refusals.items())),
                "layer_indexes": dict(sorted(self.indexes.items()))}


def _soilgrids_source_of(url: str) -> str:
    """The :data:`SOILGRIDS_SOURCES` row a recorded window URL names."""
    if str(url).startswith(_SOILGRIDS_COPY_RECORD):
        return "copy"
    host = urllib.parse.urlsplit(str(url)).netloc
    for row in SOILGRIDS_SOURCES:
        if urllib.parse.urlsplit(row.url).netloc == host:
            return row.source_id
    return host or "unknown"


def _range_body(opener, url: str, offset: int, length: int
                ) -> tuple[int, bytes, int]:
    """One ranged GET: ``(offset, body, total length of the file)``.

    A host that ignores ``Range`` and answers 200 delivers the whole
    file, which is accepted as such (offset 0).  A 206 whose
    ``Content-Range`` does not name exactly the delivered bytes is a
    transport fault.
    """
    response = opener(url, offset, length)
    status = int(getattr(response, "status", 200) or 200)
    headers = getattr(response, "headers", {}) or {}
    with response:
        body = response.read()
    if status == 200:
        declared = _declared_length(response)
        if declared is not None and declared != len(body):
            raise http.client.IncompleteRead(body, declared - len(body))
        return 0, body, len(body)
    if status != 206:
        raise http.client.HTTPException(
            f"HTTP {status} to a range request for bytes {offset}+{length}")
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                         headers.get("Content-Range", "") or "")
    if (match is None or int(match.group(1)) != offset
            or int(match.group(2)) - offset + 1 != len(body)):
        raise http.client.HTTPException(
            f"invalid Content-Range {headers.get('Content-Range')!r} for "
            f"{len(body)} bytes at offset {offset}")
    return offset, body, int(match.group(3))


def _range_get(opener, url: str, offset: int, length: int
               ) -> tuple[int, bytes, int]:
    """:func:`_range_body` under the shared transient-fault schedule
    (the one :func:`fetch_file` keeps); a fault that outlasts it is
    :class:`HighresFetchRefusal`, an absent file :class:`SourceAbsent`."""
    waited_s, attempt = 0.0, 0
    name = urllib.parse.urlsplit(url).path.rsplit("/", 1)[-1]
    while True:
        attempt += 1
        try:
            return _range_body(opener, url, offset, length)
        except SourceAbsent:
            raise
        except Exception as error:  # noqa: BLE001 - classified below
            delay = _pause_before(error, attempt)
            if delay is None and not isinstance(error, _NETWORK_FAULTS):
                raise
            if delay is None or attempt == FETCH_ATTEMPTS:
                host = urllib.parse.urlsplit(url).netloc or url
                message = (f"[static.highres] could not read bytes "
                           f"{offset}+{length} of {name} from {host}: "
                           f"{_network_reason(error)}")
                if attempt > 1:
                    message += (f" (the last of {attempt} attempts, "
                                f"{waited_s:g} s apart in total)")
                raise HighresFetchRefusal(
                    message, remedy=HIGHRES_FETCH_REMEDY) from error
            print(f"[static.highres] {name} bytes {offset}+{length}: "
                  f"{_network_reason(error)}; asking again in {delay:g} s "
                  f"(attempt {attempt + 1} of {FETCH_ATTEMPTS})",
                  file=sys.stderr, flush=True)
            _sleep(delay)
            waited_s += delay
            attempt -= hurried(error)


#: Rounds of "what does the replica still lack" before a tile is called
#: malformed: header, IFD, tag payloads, blocks.
_RANGED_ROUNDS = 6


@dataclass
class _Replica:
    """A partial local copy of the remote GeoTIFF ``url``, for a read of
    ``src_window``.  The Rust reader decides which bytes it still lacks
    (``tiff-ranged-missing``); the driver only moves them."""

    url: str
    path: Path
    src_window: tuple
    present: list = field(default_factory=list)
    total: int | None = None
    rounds: int = 0
    lock: object = field(default_factory=threading.Lock)

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_bytes(b"")

    def missing(self, bridge) -> list[tuple[int, int]]:
        ask = {"kind": "tiff-ranged-missing", "source": str(self.path),
               "present": self.present, "window": list(self.src_window)}
        if self.total is not None:
            ask["file_len"] = self.total
        missing = bridge.highres_derive_window(ask)["missing"]
        self.rounds += 1
        if missing and self.rounds > _RANGED_ROUNDS:
            raise ValueError(f"{self.url}: the replica still lacked bytes after "
                             f"{_RANGED_ROUNDS} rounds of range reads")
        return [(int(offset), int(length)) for offset, length in missing]

    def take(self, opener, offset: int, length: int) -> int:
        """Read one part into the copy; its bytes are returned."""
        start, body, size = _range_get(opener, self.url, offset, length)
        with self.lock:
            if self.total is None:
                self.total = size
                with self.path.open("r+b") as stream:
                    stream.truncate(size)
            elif size != self.total:
                raise http.client.HTTPException(
                    f"{self.url} changed length mid-read ({self.total} -> {size} "
                    "bytes)")
            with self.path.open("r+b") as stream:
                stream.seek(start)
                stream.write(body)
            self.present.append([start, len(body)])
        return len(body)


def _ranged_replica(bridge, opener, url: str, replica: Path,
                    src_window) -> tuple[int, int]:
    """Make ``replica`` a partial copy of the remote GeoTIFF ``url``
    holding every byte a read of ``src_window`` needs; return
    ``(requests, bytes)`` moved."""
    copy = _Replica(url, replica, tuple(src_window))
    copy.start()
    requests = moved = 0
    while missing := copy.missing(bridge):
        for offset, length in missing:
            moved += copy.take(opener, offset, length)
            requests += 1
    return requests, moved


#: Requests to the soil's file server at once, over all layers together.
#: Before 28 Dec 2026 it was up to 32, one layer after another.
SOIL_READS_AT_ONCE = 6
#: One request takes at most this much of a tile.  The tiles are not
#: compressed (405 kB for 450 x 450 pixels), and on a line that loses packets
#: a long answer slows to a tenth of its first speed
#: (:mod:`gpuwm.static.kept_connections`).
SOIL_PART_BYTES = 102_400


class _SoilTiles:
    """The tiles of every layer, a few requests at a time, first layer first.

    THE BREAKAGE (28 Dec 2026): the layers were read one after another, each
    as fast as its slowest tile, 191 s for the 480 requests of one domain.
    Here the requests of all layers stand in one line, so none of the few
    connections waits for a layer to end, and a layer is painted as soon as
    its own tiles are here: what an interrupted preparation had painted stays.

    A tile that cannot be had stops its own layer and those after it.  The
    layer that is asked for it raises the tile's own error, and the source is
    given up as before.
    """

    def __init__(self, bridge, opener, source: SoilgridsSource, windows, staging: Path):
        self.bridge, self.opener, self.source = bridge, opener, source
        self.windows, self.staging = windows, Path(staging)
        self._line: queue.PriorityQueue = queue.PriorityQueue()
        self._lock = threading.Lock()
        self._left: list[int] = []          # tiles each layer still lacks
        self._ready: list[threading.Event] = []
        self._copies: list[dict[str, _Replica]] = []
        self._numbers: dict[str, int] = {}
        self._waiting: dict[int, int] = {}  # parts asked for, by copy
        self._error: tuple[int, BaseException] | None = None
        self._ended = False
        self._count = 0
        self._workers: list[threading.Thread] = []

    def add(self, layer: str, vrt_url: str, reads) -> None:
        number = self._numbers[layer] = len(self._left)
        base = vrt_url.rsplit("/", 1)[0] + "/"
        copies = {}
        for position, read in enumerate(reads):
            url = (urllib.parse.urljoin(base, read["file"])
                   if read.get("relative", True) else read["file"])
            copies[read["file"]] = _Replica(
                url, self.staging / layer / f"{position:04d}.tif", tuple(read["src_window"]))
        self._copies.append(copies)
        self._left.append(len(copies))
        self._ready.append(threading.Event())
        if not copies:
            self._ready[number].set()
        for copy in copies.values():
            copy.start()
            self._ask(number, copy)

    def start(self) -> None:
        for _ in range(min(SOIL_READS_AT_ONCE, sum(self._left))):
            worker = threading.Thread(target=self._work, daemon=True, name="soil-tiles")
            worker.start()
            self._workers.append(worker)

    def take(self, layer: str) -> dict[str, str] | None:
        """``{tile: local copy}`` of ``layer`` once it is complete; None
        when it is not among these layers or was stopped with an earlier one."""
        number = self._numbers.get(layer)
        if number is None:
            return None
        self._ready[number].wait()
        with self._lock:
            error = self._error
            whole = self._left[number] == 0
        if whole:
            return {name: str(copy.path) for name, copy in self._copies[number].items()}
        if error is not None and error[0] == number:
            raise error[1]
        return None

    def close(self) -> None:
        with self._lock:
            self._ended = True
        for ready in self._ready:
            ready.set()
        for _ in self._workers:
            self._line.put((-1, 0, None, 0, 0))
        until = time.monotonic() + 5.0
        for worker in self._workers:
            worker.join(max(0.0, until - time.monotonic()))
        shutil.rmtree(self.staging, ignore_errors=True)

    def _ask(self, number: int, copy: _Replica) -> None:
        """Put what ``copy`` lacks in line; a complete one is counted off."""
        parts = []
        for offset, length in copy.missing(self.bridge):
            pieces = -(-length // SOIL_PART_BYTES)
            size = -(-length // pieces)
            parts += [(at, min(size, offset + length - at))
                      for at in range(offset, offset + length, size)]
        with self._lock:
            if not parts:
                self._left[number] -= 1
                if self._left[number] == 0:
                    self._ready[number].set()
                return
            self._waiting[id(copy)] = len(parts)
            for part in parts:
                self._count += 1
                self._line.put((number, self._count, copy, *part))

    def _work(self) -> None:
        while True:
            number, _, copy, offset, length = self._line.get()
            with self._lock:
                if self._ended:
                    return
                if self._error is not None and number >= self._error[0]:
                    continue
            try:
                moved = copy.take(self.opener, offset, length)
                self.windows.moved(self.source.source_id, requests=1, bytes_=moved)
                with self._lock:
                    self._waiting[id(copy)] -= 1
                    whole = self._waiting[id(copy)] == 0
                if whole:
                    self._ask(number, copy)
            except BaseException as error:  # noqa: BLE001 - raised by take()
                with self._lock:
                    if self._error is None or number < self._error[0]:
                        self._error = (number, error)
                for ready in self._ready[number:]:
                    ready.set()


#: Where ISRIC's tiles lie, for the fifteen layers read here.
SOILGRIDS_LAYOUT_PATH = (Path(__file__).resolve().parents[1] / "data"
                         / "static_sources" / "soilgrids-layout.v1.json")
_SOILGRIDS_LAYOUT_SCHEMA = "gpuwm-soilgrids-layout-v1"


@lru_cache(maxsize=1)
def _soilgrids_layout() -> dict:
    layout = json.loads(SOILGRIDS_LAYOUT_PATH.read_text(encoding="utf-8"))
    if layout.get("schema") != _SOILGRIDS_LAYOUT_SCHEMA:
        raise ValueError(f"{SOILGRIDS_LAYOUT_PATH}: schema is "
                         f"{layout.get('schema')!r}, expected {_SOILGRIDS_LAYOUT_SCHEMA!r}")
    return layout


def soilgrids_layer_index(layer: str) -> bytes:
    """ISRIC's VRT of ``layer`` ("clay_0-5cm"), byte for byte, out of the
    packaged layout.

    THE BREAKAGE (28 Dec 2026): the fifteen VRTs are 89 of the 159 MB and 302
    of the 494 s that the soil of a first domain took, and apart from the
    layer's name and a few notes they are one and the same table.
    """
    layout = _soilgrids_layout()
    row, name = layout["layers"][layer], f"{layer}_Q0.5"
    text = [layout["head"], "  <Metadata>\n", row["metadata"], "  </Metadata>\n",
            layout["after_metadata"]]
    for tile in layout["tiles"]:
        folder, part, x, y, *size = tile.split(" ")
        width, height = size[:2] if size else ("450", "450")
        wide, high = size[2:] if len(size) == 4 else (width, height)
        # GDAL's strips of a file that names none: 8 KiB, whole rows.
        strip = min(8192 // (2 * int(width)), int(height))
        text.append(
            "    <ComplexSource>\n"
            f'      <SourceFilename relativeToVRT="1">./{name}/tileSG-{folder}/tileSG-{folder}_{part}.tif'
            "</SourceFilename>\n"
            "      <SourceBand>1</SourceBand>\n"
            f'      <SourceProperties RasterXSize="{width}" RasterYSize="{height}" DataType="Int16" '
            f'BlockXSize="{width}" BlockYSize="{strip}" />\n'
            f'      <SrcRect xOff="0" yOff="0" xSize="{width}" ySize="{height}" />\n'
            f'      <DstRect xOff="{x}" yOff="{y}" xSize="{wide}" ySize="{high}" />\n'
            "      <NODATA>-32768</NODATA>\n"
            "    </ComplexSource>\n")
    text.append(layout["tail"])
    return "".join(text).encode("utf-8")


def _soilgrids_packaged_index(vrt_url: str, layer: str, path: Path, *, urlopen,
                              windows: SoilgridsWindows) -> FetchedFile | None:
    """The layer's VRT out of the package, when the server still holds the
    file it was taken from (same size, same date); None when the VRT is in
    the cache already, or has to be fetched."""
    head = getattr(urlopen, "head", None)
    component, _, depth = layer.partition("_")
    if head is None or windows.no_headers or path.is_file() \
            or vrt_url != SOILGRIDS_FILES_VRT_URL.format(component=component, depth=depth):
        return None
    try:
        row = _soilgrids_layout()["layers"][layer]
        try:
            with head(vrt_url) as answer:
                same = (int(answer.headers.get("Content-Length") or 0) == row["bytes"]
                        and answer.headers.get("Last-Modified") == row["last_modified"])
        except _NETWORK_FAULTS:
            windows.no_headers = True
            return None
        if not same:
            return None
        with _derivation_writer(path) as partial:
            cached = _cache_hit(path, vrt_url)
            if cached is not None:
                return cached
            partial.write_bytes(soilgrids_layer_index(layer))
            return _publish_partial(partial, path, url=vrt_url, expected_bytes=row["bytes"],
                                    expected_sha256=row["sha256"])
    except (SourceAbsent, KeyError, ValueError):
        return None     # the server's own copy, with its own words on a fault


def _soilgrids_index(source: SoilgridsSource, component: str, depth: str,
                     cache: Path, *, urlopen, windows: SoilgridsWindows
                     ) -> FetchedFile:
    """One layer's VRT (its tile index), cached once: out of the package
    when the server still holds that very file, else fetched whole."""
    layer = f"{component}_{depth}"
    index = windows.index_files.get(layer)
    if index is None:
        vrt_url = source.url.format(component=component, depth=depth)
        path = cache / "vrt" / Path(urllib.parse.urlsplit(vrt_url).path).name
        index = _soilgrids_packaged_index(vrt_url, layer, path, urlopen=urlopen, windows=windows)
        packaged = index is not None
        if index is None:
            index = fetch_file(vrt_url, path, urlopen=urlopen)
        windows.index_files[layer] = index
        if not index.cache_hit:
            windows.moved(source.source_id, requests=1,
                          bytes_=0 if packaged else index.bytes)
        windows.indexes[layer] = {**index.receipt(), **({
            "read": "packaged layout; the server's file has the size and date it was "
                    "taken at, and these bytes have its SHA-256"} if packaged else {})}
    return index


def _prefetch_soilgrids_indexes(source: SoilgridsSource, layers, cache: Path,
                                *, urlopen, windows: SoilgridsWindows) -> None:
    """The layers' VRTs side by side (about 5.9 MB each, once per cache):
    fetched one after another they were most of a first preparation's soil
    time.  A layer whose VRT fails here is asked again, and refused with
    its own words, by the layer's own fetch."""
    index = _SOILGRIDS_INDEXERS[source.fetch]

    def one(layer):
        component, depth = layer
        try:
            index(source, component, depth, cache,
                  urlopen=urlopen, windows=windows)
        except (HighresFetchRefusal, SourceAbsent, ValueError,
                http.client.HTTPException):
            pass

    layers = list(layers)
    if not layers:
        return
    with ThreadPoolExecutor(min(SOIL_READS_AT_ONCE, len(layers)),
                            thread_name_prefix="soil-index") as pool:
        list(pool.map(one, layers))


def _start_soilgrids_tiles(source: SoilgridsSource, layers, window_m, cache: Path,
                           *, urlopen, windows: SoilgridsWindows) -> _SoilTiles | None:
    """Put the tiles of all ``layers`` in one line.  A layer whose VRT or
    plan fails here is left to its own fetch, which says why."""
    bridge = _static_rust("SoilGrids file-server window")
    if bridge is None:
        return None
    x0, x1, y0, y1 = window_m
    tiles = _SoilTiles(
        bridge, _default_urlopen if urlopen is None else urlopen, source, windows,
        cache / f"tiles.partial-{os.getpid()}-{secrets.token_hex(6)}")
    for component, depth in layers:
        index = windows.index_files.get(f"{component}_{depth}")
        if index is None:
            continue
        try:
            plan = bridge.highres_derive_window({
                "kind": "vrt-plan", "source": str(index.path),
                "window_m": [x0, x1, y0, y1]})
        except ValueError:
            continue
        tiles.add(f"{component}_{depth}",
                  source.url.format(component=component, depth=depth), plan["reads"])
    tiles.start()
    return tiles


def _soilgrids_files_window(source: SoilgridsSource, component: str,
                            depth: str, window_m, path: Path,
                            cache: Path, *, urlopen, windows: SoilgridsWindows
                            ) -> FetchedFile:
    """One layer's window from the file server (``vrt-ranges`` rows).

    The VRT is fetched whole and cached; which tiles paint the window,
    which bytes of each tile the window's rows need, and the painting
    of the window itself run in the Rust static-fields library.  The
    window is written on the WCS window's grid (origin at the window
    corner, native 250 m pixels) with unmapped pixels as
    :data:`SOILGRIDS_NODATA`, so it holds the values the WCS delivered.
    Without the library the pure-Python body reads the same VRT through
    GDAL's ``/vsicurl/`` (reported as a workaround).
    """
    x0, x1, y0, y1 = window_m
    vrt_url = source.url.format(component=component, depth=depth)
    index = _soilgrids_index(source, component, depth, cache,
                             urlopen=urlopen, windows=windows)
    record_url = f"{vrt_url}#window=x{x0:.0f}_{x1:.0f}_y{y0:.0f}_{y1:.0f}"
    opener = _default_urlopen if urlopen is None else urlopen
    bridge = _static_rust("SoilGrids file-server window")
    with _derivation_writer(path) as partial:
        cached = _read_sidecar(path)
        if cached is not None:
            return FetchedFile(
                path=path, url=str(cached.get("url", record_url)),
                sha256=cached["sha256"], bytes=int(cached["bytes"]),
                fetched_utc=str(cached.get("fetched_utc", "")),
                cache_hit=True)
        if bridge is None:
            _soilgrids_files_window_python(vrt_url, window_m, partial)
            return _publish_partial(partial, path, url=record_url)

        def paint(replicas):
            bridge.highres_derive_window({
                "kind": "vrt-window", "source": str(index.path),
                "window_m": [x0, x1, y0, y1], "replicas": replicas,
                "nodata_as": SOILGRIDS_NODATA, "out_path": str(partial)})
            return _publish_partial(partial, path, url=record_url)

        here = (None if windows.tiles is None
                else windows.tiles.take(f"{component}_{depth}"))
        if here is not None:
            return paint(here)
        plan = bridge.highres_derive_window({
            "kind": "vrt-plan", "source": str(index.path),
            "window_m": [x0, x1, y0, y1]})
        base = vrt_url.rsplit("/", 1)[0] + "/"
        staging = partial.with_name(partial.name + ".tiles")
        try:
            def one(numbered):
                number, read = numbered
                url = (urllib.parse.urljoin(base, read["file"])
                       if read.get("relative", True) else read["file"])
                replica = staging / f"{number:04d}.tif"
                requests, moved = _ranged_replica(
                    bridge, opener, url, replica, read["src_window"])
                return read["file"], replica, requests, moved

            reads = list(enumerate(plan["reads"]))
            workers = max(1, min(SOIL_READS_AT_ONCE, len(reads)))
            with ThreadPoolExecutor(workers,
                                    thread_name_prefix="soil-ranges") as pool:
                results = list(pool.map(one, reads))
            replicas = {}
            for name, replica, requests, moved in results:
                replicas[name] = str(replica)
                windows.moved(source.source_id, requests=requests,
                              bytes_=moved)
            return paint(replicas)
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def _soilgrids_files_window_python(vrt_url: str, window_m, out_path: Path
                                   ) -> None:
    """The parity reference and reported fallback: GDAL reads the same
    VRT over ``/vsicurl/`` (its own range reads) and the window is
    written in the WCS convention."""
    try:
        import rasterio
        from rasterio.transform import from_origin
        from rasterio.windows import Window
    except ImportError as exc:  # pragma: no cover - exercised without extra
        raise RuntimeError(geog_unavailable_detail()) from exc
    x0, x1, y0, y1 = window_m
    with rasterio.open("/vsicurl/" + vrt_url) as source:
        transform = source.transform
        window = Window(round((x0 - transform.c) / transform.a),
                        round((y1 - transform.f) / transform.e),
                        round((x1 - x0) / transform.a),
                        round((y1 - y0) / -transform.e))
        nodata = (source.nodata if source.nodata is not None
                  else SOILGRIDS_FILES_NODATA)
        values = source.read(1, window=window, boundless=True,
                             fill_value=nodata)
    values = np.where(values == nodata, SOILGRIDS_NODATA, values).astype(
        np.int16)
    with rasterio.open(
            out_path, "w", driver="GTiff", height=values.shape[0],
            width=values.shape[1], count=1, dtype="int16",
            transform=from_origin(x0, y1, transform.a, -transform.e),
            compress="deflate", predictor=2, tiled=True) as target:
        target.write(values, 1)


def _soilgrids_wcs_window(source: SoilgridsSource, component: str,
                          depth: str, window_m, path: Path, cache: Path, *,
                          urlopen, windows: SoilgridsWindows) -> FetchedFile:
    """One layer's window from the WCS (``wcs-window`` rows), which loads
    the layers it is asked for side by side
    (:mod:`gpuwm.static.soilgrids_service`)."""
    return windows.service.take((component, depth))


class _S3Reply:
    """A boto3 ``get_object`` answer read the way :func:`_transfer` reads
    a urllib response (status, Content-Length, Content-Range, read)."""

    def __init__(self, reply: dict, ranged: bool):
        self.status = 206 if ranged else 200
        self.headers = {"Content-Length": str(reply["ContentLength"])}
        if ranged and reply.get("ContentRange"):
            self.headers["Content-Range"] = reply["ContentRange"]
        self._body = reply["Body"]

    def read(self, size: int = -1) -> bytes:
        return self._body.read(size if size is not None and size >= 0
                               else None)

    def close(self) -> None:
        self._body.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


#: One boto3 S3 client per process, made on first use.
_S3_CLIENTS: list = []


def _s3_urlopen(url: str, offset: int, length: int | None = None):
    """:func:`fetch_file`'s opener for ``s3://bucket/key``, with this
    machine's own AWS credentials; a missing key is :class:`SourceAbsent`."""
    offline.refuse(url)                          # boto3 opens connections of its own
    if not _S3_CLIENTS:
        try:
            import boto3
        except ImportError as exc:
            raise ValueError(f"{SOILGRIDS_COPY_ENV} names an s3:// copy and "
                             "boto3 is not installed here") from exc
        _S3_CLIENTS.append(boto3.session.Session().client("s3"))
    client = _S3_CLIENTS[0]
    bucket, _, key = url[len("s3://"):].partition("/")
    extra = {}
    if length is not None:
        extra["Range"] = f"bytes={offset}-{offset + length - 1}"
    elif offset:
        extra["Range"] = f"bytes={offset}-"
    try:
        reply = client.get_object(Bucket=bucket, Key=key, **extra)
    except client.exceptions.NoSuchKey as error:
        raise SourceAbsent(f"{url} -> NoSuchKey") from error
    return _S3Reply(reply, bool(extra))


@contextmanager
def _copy_faults():
    """Any failure reading the copy (an unreadable folder, a cloud error)
    is the copy row's refusal, so ISRIC's rows are asked next."""
    try:
        yield
    except (SourceAbsent, ValueError, HighresFetchRefusal,
            http.client.HTTPException):
        raise
    except Exception as error:  # noqa: BLE001 - said in the row's refusal
        raise ValueError(f"the copy could not be read: "
                         f"{type(error).__name__}: {error}") from error


def _soilgrids_copy_file(root: str, rel: str, cache: Path, *,
                         urlopen=None, expected_sha256: str | None = None
                         ) -> tuple[Path, int]:
    """``(path, bytes moved)`` of the file ``rel`` of the copy at ``root``.

    A local copy is read in place (checked when a digest is given); an
    s3:// or https:// copy is fetched whole into ``cache`` by
    :func:`fetch_file` (cached, resumable, checked).
    """
    if rel.startswith("/") or rel == ".." or rel.startswith("../"):
        raise ValueError(f"{rel} lies outside the copy")
    if root.startswith(("s3://", "https://", "http://")):
        item = fetch_file(f"{root}/{rel}", cache / rel,
                          expected_sha256=expected_sha256,
                          urlopen=(_s3_urlopen if root.startswith("s3://")
                                   else urlopen))
        return item.path, (0 if item.cache_hit else item.bytes)
    path = Path(root) / rel
    if not path.is_file():
        raise SourceAbsent(f"{rel} is not in the copy")
    if (expected_sha256 is not None
            and _verified_digest(path, "sha256") != expected_sha256):
        raise ValueError(f"{rel} in the copy does not hash to ISRIC's "
                         f"SHA-256 {expected_sha256}")
    return path, 0


def _soilgrids_copy_index(source: SoilgridsSource, component: str,
                          depth: str, cache: Path, *, urlopen,
                          windows: SoilgridsWindows) -> FetchedFile:
    """One layer's VRT from the copy, recorded as the ISRIC VRT it copies."""
    layer = f"{component}_{depth}"
    key = f"{source.source_id}:{layer}"
    index = windows.index_files.get(key)
    if index is None:
        with _copy_faults():
            path, moved = _soilgrids_copy_file(
                source.url, f"{component}/{component}_{depth}_Q0.5.vrt",
                cache / "copy", urlopen=urlopen)
            index = FetchedFile(
                path=path,
                url=_SOILGRIDS_COPY_RECORD + SOILGRIDS_FILES_VRT_URL.format(
                    component=component, depth=depth),
                sha256=_verified_digest(path, "sha256"),
                bytes=path.stat().st_size, fetched_utc="",
                cache_hit=not moved)
        windows.index_files[key] = index
        if moved:
            windows.moved(source.source_id, requests=1, bytes_=moved)
        windows.indexes.setdefault(layer, index.receipt())
    return index


def _soilgrids_copy_window(source: SoilgridsSource, component: str,
                           depth: str, window_m, path: Path, cache: Path, *,
                           urlopen, windows: SoilgridsWindows) -> FetchedFile:
    """One layer's window from the copy (``copy-tiles`` rows).

    The Rust static-fields library plans the window on the copy's VRT and
    paints it, as for the file-server row; here every tile the plan names
    is a whole file of the copy, checked against the SHA-256 ISRIC
    publishes beside it (``checksum.sha256.txt``) before it is read.  The
    window is written on the WCS window's grid with unmapped pixels as
    :data:`SOILGRIDS_NODATA`, so it holds what the other rows deliver.
    """
    x0, x1, y0, y1 = window_m
    record_url = (_SOILGRIDS_COPY_RECORD + SOILGRIDS_FILES_VRT_URL.format(
        component=component, depth=depth)
        + f"#window=x{x0:.0f}_{x1:.0f}_y{y0:.0f}_{y1:.0f}")
    bridge = _static_rust("SoilGrids copy window")
    if bridge is None:
        raise ValueError("the copy is painted by the Rust static-fields "
                         "library, which is not loadable here")
    index = _soilgrids_copy_index(source, component, depth, cache,
                                  urlopen=urlopen, windows=windows)
    files = cache / "copy"
    with _copy_faults(), _derivation_writer(path) as partial:
        cached = _read_sidecar(path)
        if cached is not None:
            return FetchedFile(
                path=path, url=str(cached.get("url", record_url)),
                sha256=cached["sha256"], bytes=int(cached["bytes"]),
                fetched_utc=str(cached.get("fetched_utc", "")),
                cache_hit=True)
        plan = bridge.highres_derive_window({
            "kind": "vrt-plan", "source": str(index.path),
            "window_m": [x0, x1, y0, y1]})
        tiles: dict[str, str] = {}
        for read in plan["reads"]:
            if not read.get("relative", True):
                raise ValueError(f"the copy's VRT names {read['file']} by "
                                 "an absolute path")
            tiles[read["file"]] = posixpath.normpath(
                posixpath.join(component, read["file"]))
        sums: dict[str, str] = {}
        for folder in sorted({posixpath.dirname(rel)
                              for rel in tiles.values()}):
            listing, moved = _soilgrids_copy_file(
                source.url, f"{folder}/checksum.sha256.txt", files,
                urlopen=urlopen)
            if moved:
                windows.moved(source.source_id, requests=1, bytes_=moved)
            for line in listing.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    digest, name = line.split(None, 1)
                    name = name.strip().lstrip("*")
                    sums[posixpath.normpath(posixpath.join(folder, name))] = (
                        digest.lower())

        def one(item):
            name, rel = item
            if rel not in sums:
                raise ValueError(f"ISRIC's checksum.sha256.txt beside {rel} "
                                 "names no SHA-256 for it")
            tile, moved = _soilgrids_copy_file(
                source.url, rel, files, urlopen=urlopen,
                expected_sha256=sums[rel])
            return name, tile, moved

        workers = max(1, min(int(TILE_FETCH_WORKERS), len(tiles)))
        with ThreadPoolExecutor(workers, thread_name_prefix="soil-copy") as pool:
            results = list(pool.map(one, tiles.items()))
        for _name, _tile, moved in results:
            if moved:
                windows.moved(source.source_id, requests=1, bytes_=moved)
        bridge.highres_derive_window({
            "kind": "vrt-window", "source": str(index.path),
            "window_m": [x0, x1, y0, y1],
            "replicas": {name: str(tile) for name, tile, _ in results},
            "nodata_as": SOILGRIDS_NODATA, "out_path": str(partial)})
        return _publish_partial(partial, path, url=record_url)


_SOILGRIDS_FETCHERS = {"vrt-ranges": _soilgrids_files_window,
                       "wcs-window": _soilgrids_wcs_window,
                       "copy-tiles": _soilgrids_copy_window}
#: The rows whose layer VRTs are fetched side by side before the windows.
_SOILGRIDS_INDEXERS = {"vrt-ranges": _soilgrids_index,
                       "copy-tiles": _soilgrids_copy_index}


def _kept_urlopen(url: str, offset: int, length: int, *, timeout: float = kept_connections.TIMEOUT_S):
    """:func:`_default_urlopen` for one part of a file, over connections
    that serve the next part too."""
    try:
        return kept_connections.open_range(
            url, offset, length, timeout=timeout, connect_timeout=min(timeout, kept_connections.CONNECT_TIMEOUT_S))
    except urllib.error.HTTPError as error:
        if error.code in (403, 404):
            raise SourceAbsent(f"{url} -> HTTP {error.code}") from error
        raise


def _kept_head(url: str, *, timeout: float = kept_connections.TIMEOUT_S):
    return kept_connections.open_range(
        url, 0, 0, method="HEAD", timeout=timeout, connect_timeout=min(timeout, kept_connections.CONNECT_TIMEOUT_S))


class _CountedResponse:
    """A reply whose bytes are counted as they are read."""

    def __init__(self, response, count):
        self._response, self._count = response, count

    def read(self, *args):
        block = self._response.read(*args)
        self._count(len(block))
        return block

    def __getattr__(self, name):
        return getattr(self._response, name)

    def __enter__(self):
        self._response.__enter__()
        return self

    def __exit__(self, *exc):
        return self._response.__exit__(*exc)


class _SoilProgress:
    """The lines a person waiting for the soil sees.

    THE BREAKAGE (28 Dec 2026): the first 300 m child on a computer printed
    ``0 to download (about 0 MB)`` for its terrain, then nothing for 162 s,
    then ``downloaded 35 MB``: the soil's indexes and tiles are small files,
    each below :data:`PROGRESS_FROM_BYTES`, so none of them said anything.
    One line says at the start what is fetched, and one every
    :data:`PROGRESS_EVERY_S` how far it is.  No total is promised: which
    bytes of which tiles a window needs is known only from the indexes this
    download starts with.
    """

    def __init__(self, layers, source: SoilgridsSource,
                 windows: SoilgridsWindows):
        self.layers, self.windows = tuple(layers), windows
        self.received = 0
        self.start = time.monotonic()
        self._lock = threading.Lock()
        self._ended = threading.Event()
        self._thread = threading.Thread(target=self._repeat, daemon=True,
                                        name="soil-progress")
        host = urllib.parse.urlsplit(source.url).netloc
        where = ("the copy " + SOILGRIDS_COPY_ENV + " names"
                 if source.source_id == "copy" else host or source.label)
        self._say(f"getting {len(self.layers)} soil layers for this domain from {where}"
                  "; size unknown until they are here; kept for later runs")

    def _say(self, text: str) -> None:
        print(f"[static.highres] soil: {text}", file=sys.stderr, flush=True)

    def _count(self, size: int) -> None:
        with self._lock:
            self.received += size

    def opener(self, urlopen):
        """``urlopen`` (or the module's own) with every byte counted."""
        ask = _Patience() if urlopen is None else urlopen

        def opened(url, offset, *length):
            return _CountedResponse(ask(url, offset, *length), self._count)

        opened.head = getattr(ask, "head", None)
        if urlopen is None:
            from .soilgrids_service import open_window
            opened.window = lambda url, on_open: _CountedResponse(
                open_window(url, on_open), self._count)
        return opened

    def _repeat(self) -> None:
        while not self._ended.wait(PROGRESS_EVERY_S):
            # An s3:// copy is read past the counter; its files are booked
            # whole as they land.
            received = max(self.received, self.windows.bytes_moved)
            ready = sum(layer in self.windows for layer in self.layers)
            self._say(f"{ready} of {len(self.layers)} layers ready, "
                      f"{received / 1e6:,.0f} MB in "
                      f"{time.monotonic() - self.start:.0f} s so far")

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._ended.set()
        self._thread.join()


#: Areas a caller will ask many windows in (:func:`soil_areas`).
_SOIL_AREAS: tuple[FootprintBBox, ...] = ()
#: What gives the places of a following child, and whether its forecast has
#: begun (:func:`soil_areas`).
_PLACES = None
_BEGUN = False

_SOILGRIDS_WINDOW_NAME = re.compile(
    r"_Q0\.5_x(-?\d+)_(-?\d+)_y(-?\d+)_(-?\d+)\.tif$")


def places_to_come() -> list[tuple[FootprintBBox, FootprintBBox]]:
    """Every place a following child will ask ground for: its footprint, and
    the same with the spare width its placement may take."""
    return [] if _PLACES is None else list(_PLACES())


def forecast_begun() -> bool:
    """Whether a segment of this call has run already: ground asked for now
    makes a forecast wait."""
    return _BEGUN


@contextmanager
def soil_areas(areas, *, places=None, begun: bool = False):
    """Say which areas the soil and land-cover windows asked inside this
    block lie in.

    The first window asked inside an area downloads the whole area, and
    every window after it is cut from that on disk.  Whether a grid reads
    SoilGrids at all, from where and into which cache stays the decision
    of its own preparation: an area nothing asks a window in is never
    downloaded.

    ``places`` (called when it is needed) gives :func:`places_to_come`, whose
    land-cover blocks the first window loads; ``begun`` is
    :func:`forecast_begun`.
    """
    global _SOIL_AREAS, _PLACES, _BEGUN
    before = _SOIL_AREAS, _PLACES, _BEGUN
    _SOIL_AREAS, _PLACES, _BEGUN = tuple(areas), places, bool(begun)
    try:
        yield
    finally:
        _SOIL_AREAS, _PLACES, _BEGUN = before


def _covering_soil_window(cache: Path, component: str, depth: str, window_m):
    """``(window_m, file)`` of the smallest cached window of this layer
    that holds ``window_m`` whole; None when none does."""
    x0, x1, y0, y1 = window_m
    found = []
    for path in cache.glob(f"{component}_{depth}_Q0.5_x*.tif"):
        match = _SOILGRIDS_WINDOW_NAME.search(path.name)
        if match is None:
            continue
        a, b, c, d = (float(edge) for edge in match.groups())
        if a <= x0 and x1 <= b and c <= y0 and y1 <= d:
            found.append(((b - a) * (d - c), path.name, (a, b, c, d), path))
    for _, _, edges, path in sorted(found):
        hit = _cache_hit(path, "")
        if hit is not None:
            return edges, hit
    return None


def _cut_soil_window(component: str, depth: str, window_m, path: Path, cache: Path) -> bool:
    """Write the window ``path`` names from a larger cached one, if one covers it.

    Windows are whole pixels of one published raster, so the cut holds the
    very words a download of it holds, in the same file.
    """
    covering = _covering_soil_window(cache, component, depth, window_m)
    bridge = None if covering is None else _static_rust("SoilGrids window cut")
    if bridge is None:
        return False
    (a, b, c, d), hit = covering
    x0, x1, y0, y1 = window_m
    with _derivation_writer(path) as partial:
        if _read_sidecar(path) is not None:
            return True
        try:
            _paint_from_window(bridge, hit.path, (a, b, c, d), window_m, partial)
        except (OSError, RuntimeError, ValueError) as error:
            from gpuwm.moving_publication import foreground_only
            foreground_only()
            print(f"[static.highres] SoilGrids: {path.name} could not be cut from {hit.path.name} "
                  f"({type(error).__name__}: {error}); it is downloaded", file=sys.stderr, flush=True)
            return False
        _publish_partial(partial, path, url=(
            f"{hit.url.split('#', 1)[0]}#window=x{x0:.0f}_{x1:.0f}_y{y0:.0f}_{y1:.0f}"))
        return True


def _paint_from_window(bridge, held: Path, edges, window_m, out_path: Path) -> dict:
    """Write ``window_m`` out of the GeoTIFF ``held``, whose pixels fill
    ``edges``; the audit of what was painted."""
    (a, b, c, d), (x0, x1, y0, y1) = edges, window_m
    pixel = SOILGRIDS_PIXEL_M
    width, height = round((b - a) / pixel), round((d - c) / pixel)
    rect = f'xOff="0" yOff="0" xSize="{width}" ySize="{height}"'
    index = (f'<VRTDataset rasterXSize="{width}" rasterYSize="{height}">'
             f"<GeoTransform>{a!r}, {pixel!r}, 0, {d!r}, 0, {-pixel!r}</GeoTransform>"
             f'<VRTRasterBand dataType="Int16" band="1"><NoDataValue>{SOILGRIDS_NODATA!r}</NoDataValue>'
             '<SimpleSource><SourceFilename relativeToVRT="0">window</SourceFilename><SourceBand>1</SourceBand>'
             f"<SrcRect {rect}/><DstRect {rect}/></SimpleSource></VRTRasterBand></VRTDataset>")
    source = out_path.with_name(out_path.name + ".vrt")
    try:
        source.write_text(index, encoding="utf-8")
        return bridge.highres_derive_window({
            "kind": "vrt-window", "source": str(source), "window_m": [x0, x1, y0, y1],
            "replicas": {"window": str(held)}, "nodata_as": SOILGRIDS_NODATA, "out_path": str(out_path)})
    finally:
        source.unlink(missing_ok=True)


def soil_is_here(bbox: FootprintBBox, cache_root: Path) -> bool:
    """Whether every SoilGrids window of ``bbox`` is in the cache, by itself
    or inside a larger one."""
    cache, window_m = Path(cache_root) / "soilgrids_v2", _soilgrids_window_m(bbox)
    return all(_covering_soil_window(cache, component, depth, window_m) is not None
               for component in SOILGRIDS_COMPONENTS for depth in SOILGRIDS_DEPTHS)


def _soil_area_first(bbox: FootprintBBox, window_m, cache_root: Path, *, urlopen, sources,
                     windows: SoilgridsWindows) -> None:
    """Download the announced area around ``bbox``, if there is one.

    An area that cannot be had is said and dropped: this place and each one
    after it asks for its own window, with its own refusal.
    """
    global _SOIL_AREAS
    around = sorted((area for area in _SOIL_AREAS if area.contains(bbox)),
                    key=lambda area: (area.lat_max - area.lat_min) * (area.lon_max - area.lon_min))
    if not around or _soilgrids_window_m(around[0]) == window_m:
        return
    area, announced = around[0], _SOIL_AREAS
    _SOIL_AREAS = ()
    try:
        print("[static.highres] SoilGrids: the ground of every position is downloaded once, "
              "before the first", file=sys.stderr, flush=True)
        whole = fetch_soilgrids(area, cache_root, urlopen=urlopen, sources=sources)
        for source_id, row in whole.transfer.items():
            windows.moved(source_id, requests=row["requests"], bytes_=row["bytes"])
    except (HighresFetchRefusal, CoverageError, OSError, ValueError) as error:
        announced = tuple(one for one in announced if one is not area)
        print(f"[static.highres] SoilGrids: the ground of all positions together could not be had ({error}); "
              "each position fetches its own", file=sys.stderr, flush=True)
    finally:
        _SOIL_AREAS = announced


def fetch_soilgrids(bbox: FootprintBBox, cache_root: Path, *, urlopen=None,
                    sources: tuple[SoilgridsSource, ...] | None = None
                    ) -> SoilgridsWindows:
    """Fetch SoilGrids Q0.5 windows for every component x depth.

    Each window is the snapped IGH window of :func:`_soilgrids_window_m`
    at native 250 m, cached under one name whichever source produced it
    (a window cached from the WCS before is the same pixels).  The rows
    of ``sources`` (:data:`SOILGRIDS_SOURCES`) are asked in order; one
    that refuses is not asked again in this call, and the WCS not again in
    this run (:mod:`gpuwm.static.soilgrids_service`).  When every row
    refuses a layer, the refusal names each row and what it answered: a
    :class:`CoverageError` when every row reported the file absent, else
    :class:`HighresFetchRefusal`.  There is no fall-back to the
    30-arc-second soil here.

    A window a larger cached one covers is cut from it, not downloaded
    (:func:`_cut_soil_window`), and inside :func:`soil_areas` the whole
    area comes first.
    """
    rows = soilgrids_sources() if sources is None else tuple(sources)
    window_m = _soilgrids_window_m(bbox)
    x0, x1, y0, y1 = window_m
    key = f"x{x0:.0f}_{x1:.0f}_y{y0:.0f}_{y1:.0f}"
    cache = Path(cache_root) / "soilgrids_v2"
    out = SoilgridsWindows()

    def missing():
        return [(component, depth) for component in SOILGRIDS_COMPONENTS
                for depth in SOILGRIDS_DEPTHS
                if _cache_hit(cache / f"{component}_{depth}_Q0.5_{key}.tif",
                              "") is None]

    def cut(layers):
        return [(component, depth) for component, depth in layers
                if not _cut_soil_window(component, depth, window_m,
                                        cache / f"{component}_{depth}_Q0.5_{key}.tif", cache)]

    uncached = cut(missing())
    if uncached:
        from gpuwm.moving_publication import foreground_only
        foreground_only()
    if uncached and _SOIL_AREAS:
        _soil_area_first(bbox, window_m, cache_root, urlopen=urlopen, sources=sources, windows=out)
        uncached = cut(uncached)
    if not (uncached and rows):
        return _soilgrids_layers(rows, window_m, key, cache, uncached, out,
                                 urlopen=urlopen)
    window = cache / f"window_{key}"
    try:
        with _SoilProgress(uncached, _first_asked(rows), out) as progress, fetch_guard.hold(
                _FETCH_LOCK_KIND, window,
                progress=lambda line: print(f"[static.highres] {line}",
                                            file=sys.stderr, flush=True),
                holder_progress=fetch_guard.DirectoryProgress(cache)):
            # Another preparation may have fetched them while this one waited.
            uncached = missing()
            return _soilgrids_layers(rows, window_m, key, cache, uncached, out,
                                     urlopen=progress.opener(urlopen))
    except fetch_guard.FetchLockBusy as busy:
        raise _lock_refusal(window, busy) from busy
    finally:
        if out.tiles is not None:
            out.tiles.close()
        if out.service is not None:
            out.service.close()


def _first_asked(rows) -> SoilgridsSource:
    """The row a preparation asks first: not a window service that refused
    this run already."""
    from .soilgrids_service import refused_this_run
    return next((row for row in rows if row.fetch != "wcs-window" or not refused_this_run(row)),
                rows[-1])


def _soilgrids_layers(rows, window_m, key: str, cache: Path, uncached,
                      out: SoilgridsWindows, *, urlopen) -> SoilgridsWindows:
    """:func:`fetch_soilgrids`, layer by layer."""
    refused: dict[str, str] = {}
    begun: set[str] = set()

    def path_of(layer):
        return cache / f"{layer[0]}_{layer[1]}_Q0.5_{key}.tif"

    def begin(number, row):
        """When ``row``'s turn comes: load what every layer still lacks
        side by side.  Not while a row before it still serves: then the one
        layer that row does not publish is asked for here, alone."""
        if row.fetch == "wcs-window" and out.service is None:
            from .soilgrids_service import WindowService
            then = next((urllib.parse.urlsplit(other.url).netloc for other in rows[number + 1:]), None)
            out.service = WindowService(row, window_m, path_of, opener=urlopen or _default_urlopen,
                                        windows=out, instead=then)
        if row.source_id in begun or any(other.source_id not in refused for other in rows[:number]):
            return
        begun.add(row.source_id)
        left = [layer for layer in uncached if layer not in out and not path_of(layer).is_file()
                and not (out.service is not None and out.service.gives(layer))]
        if row.fetch == "wcs-window":
            out.service.want(left)
        if row.fetch in _SOILGRIDS_INDEXERS:
            _prefetch_soilgrids_indexes(row, left, cache, urlopen=urlopen, windows=out)
        if row.fetch == "vrt-ranges":
            out.tiles = _start_soilgrids_tiles(row, left, window_m, cache,
                                               urlopen=urlopen, windows=out)

    for component in SOILGRIDS_COMPONENTS:
        for depth in SOILGRIDS_DEPTHS:
            layer = f"{component}_{depth}"
            path = path_of((component, depth))
            came = None if out.service is None else out.service.finished((component, depth))
            if came is not None:
                out[(component, depth)] = came
                out.sources[layer] = _soilgrids_source_of(came.url)
                continue
            hit = _cache_hit(path, "")
            if hit is not None:
                out[(component, depth)] = hit
                out.sources[layer] = _soilgrids_source_of(hit.url)
                continue
            answers: list[tuple[SoilgridsSource, str, bool]] = []
            for number, row in enumerate(rows):
                if row.source_id in refused:
                    answers.append((row, refused[row.source_id]
                                    + " (not asked again)", False))
                    continue
                fetcher = _SOILGRIDS_FETCHERS[row.fetch]
                begin(number, row)
                try:
                    item = fetcher(row, component, depth, window_m, path,
                                   cache, urlopen=urlopen, windows=out)
                except SourceAbsent as error:
                    answers.append((row, f"absent ({error})", True))
                    continue
                except (HighresFetchRefusal, ValueError,
                        http.client.HTTPException) as error:
                    text = (f"{type(error).__name__}: {error}"
                            if not isinstance(error, HighresFetchRefusal)
                            else str(error))
                    refused[row.source_id] = (f"refused {layer}: {text}")
                    out.refusals[row.source_id] = refused[row.source_id]
                    answers.append((row, text, False))
                    if row.source_id == "copy":
                        # Said where the preparation's log shows it: the
                        # copy is not asked again in this preparation, and
                        # ISRIC's rows serve the rest.
                        print(f"[static.highres] SoilGrids: the copy named "
                              f"by {SOILGRIDS_COPY_ENV} {refused['copy']}; "
                              "asking ISRIC for this and the remaining "
                              "layers", file=sys.stderr, flush=True)
                    continue
                out[(component, depth)] = item
                out.sources[layer] = (_soilgrids_source_of(item.url) if item.cache_hit
                                      else row.source_id)
                break
            else:
                said = "; ".join(
                    f"{row.source_id} ({urllib.parse.urlsplit(row.url).netloc}"
                    f"): {text}" for row, text, _ in answers)
                message = (f"SoilGrids {component} {depth} Q0.5 for window "
                           f"{key}: every source refused -- {said}")
                if answers and all(absent for _, _, absent in answers):
                    raise CoverageError(message)
                raise HighresFetchRefusal(
                    "[static.highres] " + message,
                    remedy=soilgrids_fetch_remedy(cache), folders=(cache,))
    if rows and rows[0].source_id == "copy":
        served = sorted(set(out.sources.values()))
        print(f"[static.highres] SoilGrids window {key}: "
              + ", ".join(f"{sum(1 for s in out.sources.values() if s == row)}"
                          f" from {row}" for row in served),
              file=sys.stderr, flush=True)
    return out


# ---------------------------------------------------------------------------
# Derived per-footprint windows (local derivations of fetched payloads)
# ---------------------------------------------------------------------------

#: Metres per degree of latitude on the mean sphere, for turning the
#: window margin into degrees on a geographic raster.
_METRES_PER_DEGREE = 111_320.0


def margin_degrees(lat_min: float, lat_max: float, margin_m: float
                   ) -> tuple[float, float]:
    """(longitude, latitude) margin in degrees for a metre margin.

    The window margin is stated in metres.  On a projected raster that is
    its own unit; on a geographic (EPSG:4326) raster the same number read
    as degrees turned a 2 km margin into 2000 degrees, so the window was
    the whole global raster.  The longitude margin is widened by the
    footprint's most poleward latitude (floored at cos 87 degrees), so it
    is at least ``margin_m`` everywhere in the footprint.  The Rust window
    step computes the same two numbers.
    """
    extreme = max(abs(float(lat_min)), abs(float(lat_max)))
    shrink = max(math.cos(math.radians(min(extreme, 90.0))),
                 math.cos(math.radians(87.0)))
    return (margin_m / (_METRES_PER_DEGREE * shrink),
            margin_m / _METRES_PER_DEGREE)


def _densified_bounds(bbox: FootprintBBox, dst_crs, margin_m: float
                      ) -> tuple[float, float, float, float]:
    """Footprint bounds in ``dst_crs``, sampled along the perimeter.

    ``margin_m`` is metres; a geographic ``dst_crs`` takes it in degrees
    through :func:`margin_degrees`.
    """
    try:
        from pyproj import CRS, Transformer
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            geog_unavailable_detail()
        ) from exc
    transformer = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    lons = np.linspace(bbox.lon_min, bbox.lon_max, 41)
    lats = np.linspace(bbox.lat_min, bbox.lat_max, 41)
    grid_lon, grid_lat = np.meshgrid(lons, lats)
    x, y = transformer.transform(grid_lon, grid_lat)
    margin_x = margin_y = margin_m
    if CRS.from_user_input(dst_crs).is_geographic:
        margin_x, margin_y = margin_degrees(bbox.lat_min, bbox.lat_max,
                                            margin_m)
    return (float(np.min(x)) - margin_x, float(np.min(y)) - margin_y,
            float(np.max(x)) + margin_x, float(np.max(y)) + margin_y)


def _terrain_lattice(transform, resolution_deg):
    """The fixed pixel lattice a terrain crop is cut on, as the native
    library chooses it: ``((res_x, res_y), (origin_x, origin_y))``.

    Every footprint cut from a source must sample the same source pixel
    for the same ground, or a moving nest's statics corridor disagrees
    with the nest's own statics and the move is refused.  An inherited
    resolution keeps the first tile's own lattice; a declared one puts
    pixel centres on whole multiples of the resolution, where the
    point-sampled DEMs put their samples.
    """
    if resolution_deg is not None:
        r = float(resolution_deg)
        return (r, r), (-0.5 * r, 0.5 * r)
    return ((float(transform.a), -float(transform.e)),
            (float(transform.c), float(transform.f)))


def _lattice_bounds(bounds, resolution, origin):
    """``bounds`` grown outward to whole pixels of the lattice."""
    west, south, east, north = bounds
    (rx, ry), (ox, oy) = resolution, origin
    return (ox + math.floor((west - ox) / rx) * rx,
            oy - math.ceil((oy - south) / ry) * ry,
            ox + math.ceil((east - ox) / rx) * rx,
            oy - math.floor((oy - north) / ry) * ry)


def derive_terrain_window(tiles, bbox: FootprintBBox,
                          cache_root: Path) -> FetchedFile:
    """Mosaic the fetched whole tiles and clip to the footprint.

    The derivation is cached by the SHA-256 of its inputs (tile digests +
    footprint), so re-preparing a domain reuses it byte-identically.

    Decode, mosaic and re-emit run in the Rust static-fields library by
    default; the rasterio body is the parity reference and the reported
    fallback.
    """
    tiles = list(tiles)
    if not tiles:
        raise ValueError("terrain window derivation requires >= 1 tile")
    _require_cut_frame_window(bbox)
    identity = hashlib.sha256(json.dumps(
        {"tiles": sorted(item.sha256 for item in tiles),
         # v2: cut on the source's own pixel lattice, not at the
         # footprint's own edge, so a v1 window is never reused.
         "bbox": bbox.as_dict(), "kind": "terrain-window-v2"},
        sort_keys=True).encode("utf-8")).hexdigest()[:20]
    out_dir = Path(cache_root) / "derived"
    out_path = out_dir / f"terrain_{identity}.tif"
    with _derivation_writer(out_path) as partial:
        cached = _read_sidecar(out_path)
        derivation_url = ("derived:mosaic+clip of "
                          + ",".join(sorted(item.path.name for item in tiles)))
        if cached is not None:
            return FetchedFile(
                path=out_path, url=derivation_url, sha256=cached["sha256"],
                bytes=int(cached["bytes"]),
                fetched_utc=str(cached.get("fetched_utc", "")), cache_hit=True)

        out_dir.mkdir(parents=True, exist_ok=True)
        margin_deg = 0.01
        bounds = (bbox.lon_min - margin_deg, bbox.lat_min - margin_deg,
                  bbox.lon_max + margin_deg, bbox.lat_max + margin_deg)
        bridge = _static_rust("derive_terrain_window")
        if bridge is not None:
            bridge.highres_derive_window({
                "kind": "terrain-window",
                "tiles": [str(item.path) for item in tiles],
                "bounds": list(bounds),
                "out_path": str(partial),
            })
            artifact = _publish_partial(partial, out_path, url=derivation_url)
            return artifact

        try:
            import rasterio
            from rasterio.merge import merge as rasterio_merge
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                geog_unavailable_detail()
            ) from exc
        datasets = [rasterio.open(item.path) for item in tiles]
        try:
            crs = datasets[0].crs
            bounds = _lattice_bounds(bounds, *_terrain_lattice(
                datasets[0].transform, None))
            mosaic, transform = rasterio_merge(datasets, bounds=bounds)
            nodata = datasets[0].nodata
        finally:
            for dataset in datasets:
                dataset.close()
        with rasterio.open(
                partial, "w", driver="GTiff", height=mosaic.shape[1],
                width=mosaic.shape[2], count=1, dtype=mosaic.dtype, crs=crs,
                transform=transform, nodata=nodata, compress="deflate",
                predictor=2 if np.issubdtype(mosaic.dtype, np.integer) else 3,
                tiled=True) as target:
            target.write(mosaic[0], 1)
        artifact = _publish_partial(partial, out_path, url=derivation_url)
        return artifact


def _landcover_audit_path(window_path: Path) -> Path:
    return Path(window_path).with_name(
        Path(window_path).stem + ".audit.json")


def landcover_window_audit(window: FetchedFile) -> dict | None:
    """The window step's audit (window, clip, raw category pixel counts),
    or None for a window derived before the audit was recorded."""
    path = _landcover_audit_path(window.path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def landcover_window_path(raster: FetchedFile, bbox: FootprintBBox,
                          cache_root: Path) -> Path:
    """Where :func:`derive_landcover_window` keeps ``bbox``'s window."""
    identity = hashlib.sha256(json.dumps(
        {"source": raster.sha256, "bbox": bbox.as_dict(),
         "kind": "landcover-window-v1"},
        sort_keys=True).encode("utf-8")).hexdigest()[:20]
    return Path(cache_root) / "derived" / f"landcover_{identity}.tif"


def _check_landcover_blocks(audit: dict, classes, read_by_blocks) -> None:
    """Hold a window cut from single blocks to the source's own classes,
    and write into its audit where the blocks came from.  A window cut from
    the whole pinned file (``read_by_blocks`` None) is left as it is."""
    if read_by_blocks is None:
        return
    strange = {int(value) for value in audit.get("category_pixels", {})} - set(classes)
    if strange:
        raise ValueError(f"the window holds the classes {sorted(strange)}, which "
                         "the source does not publish")
    place = read_by_blocks.get("window_cells")
    if place is not None:
        _count_from_the_map_corner(audit, place)
    audit["read_by_blocks"] = read_by_blocks


def _count_from_the_map_corner(audit: dict, place: dict) -> None:
    """Give the window cut from a service's answer as cells of the whole map,
    and refuse one the answer does not hold whole."""
    column, row, columns, rows = audit["requested_window"]
    for start, count, first, held, whole in (
            (column, columns, place["first_column"], place["columns"], place["map_columns"]),
            (row, rows, place["first_row"], place["rows"], place["map_rows"])):
        if (start < 0 < first) or (start + count > held and first + held < whole):
            raise ValueError("the answer of the map service ends inside the domain")
    for name in ("window", "requested_window"):
        audit[name] = [audit[name][0] + place["first_column"],
                       audit[name][1] + place["first_row"], *audit[name][2:]]


def derive_landcover_window(raster: FetchedFile, bbox: FootprintBBox,
                            cache_root: Path, *, read_by_blocks: dict | None = None,
                            classes=()) -> FetchedFile:
    """Clip a whole land-cover raster to the footprint (cached).

    Decode, the footprint densification into the raster's own CRS, the
    window arithmetic and the re-emit run in the Rust static-fields
    library by default; the rasterio body is the parity reference and
    the reported fallback.  The 2 km margin is metres on a projected
    raster and the same distance in degrees on a geographic one
    (:func:`margin_degrees`).  A footprint that runs past the raster's
    extent is clipped to it: the model cells beyond receive no source
    pixel and take the 30-arc-second baseline land use
    (:mod:`gpuwm.static.highres`).  A footprint wholly outside the
    raster is a :class:`CoverageError` (it crosses the seam as its own
    return code, so a decode fault stays a fault), which the production
    shell answers with the baseline land use on every cell.

    The step's audit, including the pixel count of every raw category in
    the window, is kept beside the window (:func:`landcover_window_audit`)
    and copied into the receipt.

    ``read_by_blocks`` (:mod:`gpuwm.static.landcover_blocks`) says that
    ``raster`` holds only the blocks this footprint needs, and where they
    came from; ``classes`` are then all the values they may hold.
    """
    out_path = landcover_window_path(raster, bbox, cache_root)
    out_dir = out_path.parent
    audit_path = _landcover_audit_path(out_path)
    derivation_url = f"derived:clip of {raster.path.name}"
    with _derivation_writer(out_path) as partial:
        cached = _read_sidecar(out_path)
        if cached is not None and audit_path.is_file():
            return FetchedFile(
                path=out_path, url=derivation_url, sha256=cached["sha256"],
                bytes=int(cached["bytes"]),
                fetched_utc=str(cached.get("fetched_utc", "")), cache_hit=True)

        out_dir.mkdir(parents=True, exist_ok=True)
        bridge = _static_rust("derive_landcover_window")
        if bridge is not None:
            from .rust_bridge import StaticCoverageRefusal
            try:
                audit = bridge.highres_derive_window({
                    "kind": "landcover-window",
                    "source": str(raster.path),
                    "bounds_lonlat": [bbox.lat_min, bbox.lat_max,
                                      bbox.lon_min, bbox.lon_max],
                    "margin_m": 2000.0,
                    "out_path": str(partial),
                })
            except StaticCoverageRefusal as refusal:
                partial.unlink(missing_ok=True)
                raise CoverageError(str(refusal)) from refusal
            _check_landcover_blocks(audit, classes, read_by_blocks)
            artifact = _publish_partial(partial, out_path, url=derivation_url)
            fetch_guard.atomic_write_text(audit_path, json.dumps(audit, indent=2, sort_keys=True)
                                  + "\n")
            return artifact

        try:
            import rasterio
            from rasterio.windows import from_bounds
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                geog_unavailable_detail()
            ) from exc
        with rasterio.open(raster.path) as source:
            left, bottom, right, top = _densified_bounds(
                bbox, source.crs, margin_m=2000.0)
            window = from_bounds(left, bottom, right, top,
                                 transform=source.transform)
            # Explicit outward rounding (rasterio's round_offsets/round_lengths
            # signatures drifted across 1.x releases; the arithmetic is fixed).
            col_off = math.floor(window.col_off)
            row_off = math.floor(window.row_off)
            window = rasterio.windows.Window(
                col_off, row_off,
                math.ceil(window.width + (window.col_off - col_off)),
                math.ceil(window.height + (window.row_off - row_off)))
            full = rasterio.windows.Window(0, 0, source.width, source.height)
            clipped = window.intersection(full)
            if clipped.width <= 0 or clipped.height <= 0:
                raise CoverageError(
                    f"footprint {bbox.as_dict()} lies outside the land-cover "
                    f"raster extent of {raster.path.name}")
            values = source.read(1, window=clipped)
            transform = source.window_transform(clipped)
            with rasterio.open(
                    partial, "w", driver="GTiff", height=values.shape[0],
                    width=values.shape[1], count=1, dtype=values.dtype,
                    crs=source.crs, transform=transform, nodata=source.nodata,
                    compress="deflate", predictor=2, tiled=True) as target:
                target.write(values, 1)
            categories, counts = np.unique(values, return_counts=True)
            audit = {
                "output_shape": [int(values.shape[0]), int(values.shape[1])],
                "window": [int(clipped.col_off), int(clipped.row_off),
                           int(clipped.width), int(clipped.height)],
                "requested_window": [int(window.col_off), int(window.row_off),
                                     int(window.width), int(window.height)],
                "clipped_to_raster": (int(clipped.width) != int(window.width)
                                      or int(clipped.height)
                                      != int(window.height)),
                "nodata": source.nodata,
                "category_pixels": {
                    str(int(category)): int(count)
                    for category, count in zip(categories, counts)
                    if np.isfinite(category)},
            }
        _check_landcover_blocks(audit, classes, read_by_blocks)
        artifact = _publish_partial(partial, out_path, url=derivation_url)
        fetch_guard.atomic_write_text(audit_path, json.dumps(audit, indent=2, sort_keys=True) + "\n")
        return artifact


__all__ = [
    "ANNUAL_NLCD_FIRST_YEAR", "ANNUAL_NLCD_LAST_YEAR", "ANNUAL_NLCD_URL",
    "CGLC_MODIS_LCZ_ATTRIBUTION", "CGLC_MODIS_LCZ_BYTES",
    "CGLC_MODIS_LCZ_LICENSE", "CGLC_MODIS_LCZ_MD5", "CGLC_MODIS_LCZ_SHA256",
    "CGLC_MODIS_LCZ_SOURCE_URL", "CGLC_MODIS_LCZ_URL", "CGLC_MODIS_LCZ_YEAR",
    "DEFAULT_LANDCOVER_SOURCE", "LANDCOVER_FETCH_KINDS", "LandcoverSource",
    "fetch_landcover", "landcover_source", "landcover_window_path",
    "landcover_source_ids_by_wps_token", "landcover_window_audit",
    "margin_degrees",
    "COPERNICUS_DEM_ATTRIBUTION", "COPERNICUS_DEM_LAT_STEP_DEG",
    "COPERNICUS_DEM_LICENSE", "COPERNICUS_DEM_SOURCE_URL",
    "COPERNICUS_DEM_TILE_URL", "COPERNICUS_DEM_VERTICAL_DATUM",
    "CoverageError", "FETCH_ATTEMPTS", "FetchedFile", "FootprintBBox",
    "HIGHRES_FETCH_REMEDY", "HighresFetchRefusal", "LANDCOVER_SOURCES",
    "SOILGRIDS_COMPONENTS", "SOILGRIDS_CRS", "SOILGRIDS_DEPTHS",
    "SOILGRIDS_COPY_ENV",
    "SOILGRIDS_FILES_NODATA", "SOILGRIDS_FILES_VRT_URL", "SOILGRIDS_NODATA",
    "SOILGRIDS_SCALE", "SOILGRIDS_SOURCES", "SoilgridsSource",
    "SoilgridsWindows", "soilgrids_layer_index", "SRTM_GL1_LICENSE",
    "SRTM_GL1_ATTRIBUTION", "SRTM_GL1_NODATA", "SRTM_GL1_SOURCE_URL",
    "SRTM_GL1_STEP_DEG", "SRTM_GL1_TILE_URL", "SRTM_GL1_VERTICAL_DATUM",
    "SourceAbsent", "SourceCoverage",
    "TERRAIN_SOURCES", "THREE_DEP_TILE_URL", "copernicus_dem_tile_ids",
    "copernicus_tile_bbox", "derive_global_terrain_window",
    "fetch_srtm_gl1_tiles", "one_degree_tile_bbox", "srtm_tile_ids",
    "derive_landcover_window", "derive_terrain_window", "domain_footprint",
    "fetch_annual_nlcd", "fetch_copernicus_dem_tiles", "fetch_file",
    "fetch_soilgrids", "fetch_three_dep_tiles", "nlcd_year_for",
    "record_local_artifact", "soilgrids_fetch_remedy", "soilgrids_sources",
    "terrain_source_coverage", "three_dep_tile_ids",
]
