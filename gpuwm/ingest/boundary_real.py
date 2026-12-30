"""REAL for later pressure-level frames that only supply lateral boundaries.

Keep the surface products on the full grid. Only the mapped columns that
will reach the boundary tables, including the wind donors of moved cloud
bands, need vertical interpolation, mass balance and state allocation.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field, replace

import numpy as np

from gpuwm.config import THOMPSON_AEROSOL_FAMILY, piece_of
from gpuwm.ingest.horiz import HorizontalSnapshot, _finish_plan_uploads
from gpuwm.ingest.lateral_bc import (
    CoupledBoundaryFrame, StateBoundaryFrames, _band_columns_for_shape, _coupled_device_fields,
    extract_lateral_side, ring_bands)


@dataclass(frozen=True)
class _BoundaryResult:
    state: CoupledBoundaryFrame


def boundary_column_indices(ny, nx, depth, *, stagger="mass"):
    """Row and column vectors for the paired boundary grids, in C order.

    Pass the mass shape and the number of mass cells to keep on each side,
    including any required interior donors. Stagger "u" adds one column,
    "v" one row. West/east come first, then south/north. Corners occur
    twice so each pair has its own complete rows. No interior mesh is made.
    """
    if stagger not in ("mass", "u", "v"):
        raise ValueError("stagger must be mass, u or v")
    if not 0 < depth or 2 * depth > min(ny, nx):
        raise ValueError("boundary depth must fit two nonoverlapping ends")
    height = ny + int(stagger == "v")
    width = nx + int(stagger == "u")
    cols = np.r_[0:depth, nx - depth:width]
    rows = np.r_[0:depth, ny - depth:height]
    return (np.concatenate((np.repeat(np.arange(height), len(cols)), np.repeat(rows, width))),
            np.concatenate((np.tile(cols, height), np.tile(np.arange(width), len(rows)))))


def _end_pair(value, axis, length, depth):
    """Keep both ends on one grid. Keep the extra face on a staggered axis."""
    faces = value.shape[axis] - length
    if faces not in (0, 1):
        raise ValueError("boundary input does not match the target grid")
    if axis == -1:
        ends = value[..., :depth], value[..., -depth - faces:]
    else:
        ends = value[..., :depth, :], value[..., -depth - faces:, :]
    if isinstance(value, np.ndarray):
        return np.concatenate(ends, axis=axis)
    import cupy as cp
    return cp.concatenate(ends, axis=axis)


def _mapped_state(initialize, met, cfg, coord, static, **options):
    result = initialize(
        met, cfg, coord, static["HGT_M"], landmask=static["LANDMASK"], **options)
    result.state.set_map_coriolis(
        static["MAPFAC_M"], static["MAPFAC_U"], static["MAPFAC_V"],
        static["F"], static["E"], sina=static["SINALPHA"], cosa=static["COSALPHA"])
    return result


def _layout(cfg, forcing, boundary_species):
    width, motion = forcing.spec_bdy_width, forcing.motion
    columns = (None if motion is None or not boundary_species else
               _band_columns_for_shape(cfg.ny, cfg.nx, motion, width))
    return width, motion, columns, (columns or width) + 1


_F32_MAX = float(np.finfo(np.float32).max)


def _within(value, lower=-_F32_MAX):
    """Cheap input guard only. A failure takes the original full-grid diagnostics."""
    if value is None:
        return True  # REAL owns the missing-field diagnostics.
    if isinstance(value, np.ndarray):
        from gpuwm.ingest import host_arrays
        return not host_arrays.outside(value, lower, _F32_MAX, workers=1)
    import cupy as cp
    return bool(((value >= lower) & (value <= _F32_MAX)).all())


def _surface_valid(met):
    # Surface fields always map in full. Test them after the masked land
    # and water searches have filled any missing source temperatures.
    top = np.float32(float(np.min(met.levels_hpa)) * 100.)
    above_top = float(np.nextafter(top, np.float32(np.inf)))
    return (_within(met.fields.get("PSFC"), above_top)
            and _within(met.fields.get("T2"), float(np.finfo(np.float32).tiny))
            and all(_within(met.fields.get(name)) for name in (
                "D2", "RH2", "U10", "V10", "PMSL", "SKINTEMP", "SOURCE_OROGRAPHY")))


def _can_pack(met, cfg, depth):
    # A pressure-level source needs no domain-wide PRES classification or
    # moisture fallback. The native model-level routes keep their own plans.
    if (getattr(met, "source_levels", None) == "model"
            or {"PRES", "SPFH", "Q2"}.intersection(met.fields)
            or cfg.chem_sets or cfg.tracer_opt or getattr(met, "boundary_tracers", None)):
        return False
    # On a small grid there can be more work in the two pairs than in the
    # domain. In particular the band for a moved ring may reach its centre.
    if 2 * depth * (cfg.nx + cfg.ny) >= cfg.nx * cfg.ny:
        return False
    # A bad input anywhere in the atmospheric volume takes the reference
    # mapper and initializer. Signed winds, heights and RH are legitimate.
    from gpuwm.ingest.analyzed_numbers import METGRID_NUMBER_FIELDS
    for name in (*(met.analyzed_species or ()), *METGRID_NUMBER_FIELDS):
        if any(not _within(met.fields.get(key), 0.) for key in (name, name + "_SFC")):
            return False
    for name in ("T", "TT", "GHT", "Z", "U", "V", "UU", "VV", "RH", "WW", "OMEGA"):
        lower = float(np.finfo(np.float32).tiny) if name in ("T", "TT") else -_F32_MAX
        if not _within(met.fields.get(name), lower):
            return False
    return not isinstance(met, HorizontalSnapshot) or _surface_valid(met)


@dataclass(frozen=True)
class _Targets:
    """One horizontal target list per staggering, ordered as REAL's two pairs."""
    ny: int
    nx: int
    depth: int

    @staticmethod
    def maps(name, value):
        return value.ndim == 3 and name in {
            "UU", "VV", "TT", "GHT", "RH", "QC", "QR", "QI", "QS", "QG",
            "OMEGA", "WW"}

    def pack(self, value):
        # Select from the domain's own projection, including rotation. A
        # newly centred strip would have different projected coordinates.
        stagger = {(self.ny, self.nx): "mass", (self.ny, self.nx + 1): "u",
                   (self.ny + 1, self.nx): "v"}[value.shape]
        index = boundary_column_indices(self.ny, self.nx, self.depth, stagger=stagger)
        return value[index][None, :]

    def unpack(self, value, name, axis):
        u, v = int(name == "UU"), int(name == "VV")
        ny, nx = self.ny + v, self.nx + u
        rows, cols = 2 * self.depth + v, 2 * self.depth + u
        first = ny * cols
        levels = value.shape[0]
        if axis == -1:
            return value[..., :first].reshape(levels, ny, cols)
        return value[..., first:].reshape(levels, rows, nx)

    def plans(self, engine, snapshot, coordinates, cache):
        # The plan cache belongs to this exact source/target axis pairing
        # and backend (horiz._horizontal_domain_setup).
        from gpuwm.ingest.preparation_setup import current_setup

        owner = current_setup()
        with owner.lock if owner is not None else nullcontext():
            if self not in cache:
                plans = tuple(engine.regular_plan(
                    snapshot.latitude, snapshot.longitude,
                    self.pack(y), self.pack(x)) for y, x in coordinates)
                if owner is not None:
                    _finish_plan_uploads(engine)
                cache[self] = plans
            return cache[self]

    def snapshot(self, **fields):
        return _MappedBoundary(**fields, boundary_targets=self)


@dataclass(frozen=True)
class _MappedBoundary(HorizontalSnapshot):
    """Full surface fields and a compact list of three-dimensional targets."""
    boundary_targets: _Targets = field(kw_only=True)


def map_direct_time(interpolate, source, grid, *, cfg, forcing, boundary_species,
                    compact, **options):
    """Narrow only pressure-level, boundary-only inputs with no other reader."""
    if compact and isinstance(forcing, StateBoundaryFrames):
        from gpuwm.ingest.atmospheric_window import WindowedAtmosphericSnapshot
        from gpuwm.ingest.grib import Era5Snapshot
        depth = _layout(cfg, forcing, boundary_species)[-1]
        if (type(source) in (Era5Snapshot, WindowedAtmosphericSnapshot) and _can_pack(source, cfg, depth)
                and getattr(options.get("water_temperature_statics"), "policy", None) != "wps_water"):
            mapped = interpolate(source, grid, boundary_targets=_Targets(cfg.ny, cfg.nx, depth),
                                 **options)
            if _surface_valid(mapped):
                return mapped
            del mapped
    return interpolate(source, grid, **options)


def initialize_direct_time(initialize, met, cfg, coord, static, *, forcing, grid,
                           need_whole, boundary_only, **options):
    """A normal REAL result, or just the coupled frame when that is all read."""
    if not boundary_only or need_whole or not isinstance(forcing, StateBoundaryFrames):
        return _mapped_state(initialize, met, cfg, coord, static,
                             grid=grid, boundary_only=boundary_only, **options)
    width, motion, columns, depth = _layout(cfg, forcing, options.get("boundary_species"))
    # The last wind in a moving band is the normal face at index columns;
    # it averages the masses at columns-1 and columns. Keep the extra donor
    # on both sides, so no output reads across the join of opposite ends.
    targets = getattr(met, "boundary_targets", None)
    if targets is not None:
        if targets != _Targets(cfg.ny, cfg.nx, depth):
            raise ValueError("the boundary mapping and initialization use different targets")
    elif not isinstance(met, HorizontalSnapshot) or not _can_pack(met, cfg, depth):
        return _mapped_state(initialize, met, cfg, coord, static,
                             grid=grid, boundary_only=True, **options)

    geodesy = None
    if cfg.mp_physics in THOMPSON_AEROSOL_FAMILY:
        from gpuwm.ingest.real import _wif_grid_latlon_from
        geodesy = _wif_grid_latlon_from(grid, None)
    frames, bands = {}, {}
    for axis, sides in ((-1, ("west", "east")), (-2, ("south", "north"))):
        # Both pairs retain the actual southwest column, hence REAL and the
        # optional WIF climatology make the same level-order decisions.
        length = cfg.nx if axis == -1 else cfg.ny

        def pair(field):
            return _end_pair(field, axis, length, depth)

        paired_cfg = (piece_of(cfg, nx=2 * depth) if axis == -1 else
                      piece_of(cfg, ny=2 * depth))
        fields = {
            name: (targets.unpack(value, name, axis)
                   if targets is not None and targets.maps(name, value) else pair(value))
            for name, value in met.fields.items()}
        paired_met = replace(met, fields=fields, soil_no_source_land=None)
        paired_static = {name: pair(static[name]) for name in (
            "HGT_M", "LANDMASK", "MAPFAC_M", "MAPFAC_U", "MAPFAC_V",
            "F", "E", "SINALPHA", "COSALPHA")}
        paired_grid = None if geodesy is None else tuple(map(pair, geodesy))
        paired_options = dict(options)
        if options.get("source_orography") is not None:
            paired_options["source_orography"] = pair(options["source_orography"])
        state = _mapped_state(
            initialize, paired_met, paired_cfg, coord, paired_static,
            grid=paired_grid, boundary_only=True, **paired_options).state
        coupled = _coupled_device_fields(state)
        for side in sides:
            frames[side] = extract_lateral_side(coupled, side, width)
        if columns is not None:
            bands.update(ring_bands(coupled, state, columns, motion.dx, sides) or {})
        del coupled, state, paired_met
    return _BoundaryResult(CoupledBoundaryFrame(frames, bands, width, motion))
