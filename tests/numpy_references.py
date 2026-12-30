"""The NumPy statements the preparation library's entries replaced, kept word for word as references.

Nothing in the package imports this file: tests compare the Rust entries with it, bit for bit.
"""
from __future__ import annotations

import math
import sys

import numpy as np

from gpuwm.core import constants as c, diagnostics, host_libm
from gpuwm.core.noahmp_libm import log1pf_array, powf_array
from gpuwm.core.state import DomainState
from gpuwm.ingest.hrrr import DEFAULT_SOIL_TARGET_NAME
from collections import deque
from collections.abc import Mapping
from functools import partial
from pathlib import Path

from gpuwm.core.landuse import (WATER_ALBEDO, LanduseInitialization, _host_input, _LAND_SOIL_FOR_WATER, _surface_field,
                                _top_soil_level, load_landuse_table)
from gpuwm.core.noah import load_tables
from gpuwm.ingest.lateral_bc import _ring_graupel_volume
from gpuwm.ingest.quantization import ClampReport, bound_tolerance
from gpuwm.ingest.ruc_soil import _bracket
from gpuwm.ingest.wif_climatology import monthly_interp_weights
from gpuwm.ingest.soil_downscale import (DEEP_SOIL_BOUNDARY_DEPTH_M, NOAH_DEFAULT_LAYER_MIDPOINTS_M,
                                         NOAH_DEFAULT_LAYER_THICKNESS_M, SoilMeshPlan, _WRF_REFERENCE_MOISTURE,
                                         _WRF_REFERENCE_TEMPERATURE, soil_texture_bounds, source_mesh_receipt)
from gpuwm.ingest.soil import _wrf_source_depths, _wrf_target_depths
from gpuwm.terrain_clock import _G
from gpuwm.core.grid import compute_hybrid_coeffs
from gpuwm.offline_child_geography import RebalancedColumns
from gpuwm.vertical_remap import (VerticalRemapReceipt, VerticalRemapRefusal, _column_shape, column_integral,
                                  layer_masses)
from gpuwm.core import portable_math as pm

_SINT_EP = float(np.float32(1.0e-10))


def _numpy_sint_donor(y1, y2, a):
    """WRF ``DONOR`` statement used by the host SINT implementation."""
    sign = np.copysign(1.0, a)
    return (y1 * np.maximum(0.0, sign)
            - y2 * np.minimum(0.0, sign)) * a


def _numpy_sint_tr4(ym1, y0, yp1, yp2, a):
    """WRF ``TR4`` statement used by the host SINT implementation."""
    one12 = 1.0 / 12.0
    one24 = 1.0 / 24.0
    return (a * one12 * (7.0 * (yp1 + y0) - (yp2 + ym1))
            - a * a * one24 * (15.0 * (yp1 - y0) - (yp2 - ym1))
            - a * a * a * one12 * ((yp1 + y0) - (yp2 + ym1))
            + a * a * a * a * one24
            * (3.0 * (yp1 - y0) - (yp2 - ym1)))


def _numpy_sint_pass(ym2, ym1, y0, yp1, yp2, a):
    """One WRF SINTB residual-advection pass, evaluated in FP32."""
    fl0 = _numpy_sint_donor(ym1, y0, a)
    fl1 = _numpy_sint_donor(y0, yp1, a)
    w = y0 - (fl1 - fl0)
    maximum = np.maximum(np.maximum(ym1, y0), np.maximum(yp1, w))
    minimum = np.minimum(np.minimum(ym1, y0), np.minimum(yp1, w))
    f0 = _numpy_sint_tr4(ym2, ym1, y0, yp1, a) - fl0
    f1 = _numpy_sint_tr4(ym1, y0, yp1, yp2, a) - fl1
    pp0, pn0 = np.maximum(0.0, f0), np.minimum(0.0, f0)
    pp1, pn1 = np.maximum(0.0, f1), np.minimum(0.0, f1)
    overshoot = (maximum - w) / (-pn1 + pp0 + _SINT_EP)
    undershoot = (w - minimum) / (pp1 - pn0 + _SINT_EP)
    c0 = (pp0 * np.minimum(1.0, overshoot)
          + pn0 * np.minimum(1.0, undershoot))
    c1 = (pp1 * np.minimum(1.0, undershoot)
          + pn1 * np.minimum(1.0, overshoot))
    return w - (c1 - c0)


def _numpy_sint(cfld, reg):
    """Host mirror of the FP32 ``nest_sint`` CUDA kernel.

    This implementation deliberately lives in the production core rather
    than ``gpuwm.verify``: parallel CPU hierarchy finalization is a public
    RW-WPS runtime path and must not depend on developer-only verification
    modules omitted from the standalone distribution.
    """
    parent = np.asarray(cfld, dtype=np.float32)
    squeeze = parent.ndim == 2
    if squeeze:
        parent = parent[None]
    if parent.ndim != 3:
        raise ValueError("parent field must be 2-D or 3-D")
    _, nyp, nxp = parent.shape
    ci = np.asarray(reg.ci, dtype=np.int64)
    cj = np.asarray(reg.cj, dtype=np.int64)
    if (ci.min() < 2 or ci.max() > nxp - 3
            or cj.min() < 2 or cj.max() > nyp - 3):
        raise ValueError("parent field too small for the +-2 SINT stencil "
                         "around the registered donor cells")
    ax = np.asarray(reg.xig, dtype=np.float32)[
        np.asarray(reg.ip, dtype=np.int64)][None, None, :]
    ay = np.asarray(reg.xjg, dtype=np.float32)[
        np.asarray(reg.jp, dtype=np.int64)][None, :, None]
    ii = ci[None, :]
    jj = cj[:, None]
    rows = []
    for joff in range(-2, 3):
        row = [parent[:, jj + joff, ii + ioff]
               for ioff in range(-2, 3)]
        rows.append(_numpy_sint_pass(*row, ax))
    result = _numpy_sint_pass(*rows, ay)
    return result[0] if squeeze else result


def blend_terrain(ter_interpolated, ter_input, *, spec_bdy_width=5, blend_width=5, domain_shape=None, origin=(0, 0)):
    ny, nx = ter_input.shape[-2:]
    domain_ny, domain_nx = (ny, nx) if domain_shape is None else domain_shape
    j0, i0 = origin
    coarse = np.asarray(ter_interpolated, dtype=np.float64)
    fine = np.asarray(ter_input, dtype=np.float64)
    if coarse.shape != fine.shape:
        raise ValueError("blend operands must have identical shapes")
    squeeze = fine.ndim == 2
    work_f = fine[None] if squeeze else fine
    work_c = coarse[None] if squeeze else coarse
    _, ny, nx = work_f.shape
    sbw, width = int(spec_bdy_width), int(blend_width)
    ide, jde = domain_nx + 1, domain_ny + 1
    i1 = np.arange(i0 + 1, i0 + nx + 1)[None, None, :]
    j1 = np.arange(j0 + 1, j0 + ny + 1)[None, :, None]
    reciprocal = 1.0 / (width + 1)
    blended_output = work_f.copy()
    for blend_cell in range(width, 0, -1):
        hit = (
            (i1 == sbw + blend_cell)
            | (j1 == sbw + blend_cell)
            | (i1 == ide - sbw - blend_cell)
            | (j1 == jde - sbw - blend_cell)
        )
        blended = (
            blend_cell * work_f
            + (width + 1 - blend_cell) * work_c
        ) * reciprocal
        blended_output = np.where(hit, blended, blended_output)
    specified = (
        (i1 <= sbw) | (j1 <= sbw)
        | (i1 >= ide - sbw) | (j1 >= jde - sbw)
    )
    blended_output = np.where(specified, work_c, blended_output)
    # Stored in the target's own dtype: an FP32 state array rounds
    # exactly as before, and a float64 target keeps the float64 blend
    # (the child base the EOS correction is built from, see
    # gpuwm.ingest.nest_init._blend_terrain_triple).
    ter_input[...] = blended_output[0] if squeeze else blended_output
    return ter_input


def adjust_tempqv(mub, save_mub, c3, c4, p_top, th, pp, qv, *, use_theta_m=0):
    mub64 = np.asarray(mub, dtype=np.float64)
    saved64 = np.asarray(save_mub, dtype=np.float64)
    c3_64 = np.asarray(c3, dtype=np.float64)[:, None, None]
    c4_64 = np.asarray(c4, dtype=np.float64)[:, None, None]
    th64 = np.asarray(th, dtype=np.float64)
    pp64 = np.asarray(pp, dtype=np.float64)
    qv64 = np.asarray(qv, dtype=np.float64)
    rvord = c.RVOVRD
    p_old = c4_64 + c3_64 * saved64[None] + float(p_top) + pp64
    if use_theta_m:
        tc = ((th64 + 300.0) * pm.power(p_old / 1.0e5, 2.0 / 7.0)
              / (1.0 + rvord * qv64) - 273.15)
    else:
        tc = ((th64 + 300.0) * pm.power(p_old / 1.0e5, 2.0 / 7.0)
              - 273.15)
    es = 610.78 * pm.exp(17.0809 * tc / (234.175 + tc))
    rh = (qv64 * p_old / (0.622 + qv64)) / es
    p_new = c4_64 + c3_64 * mub64[None] + float(p_top) + pp64
    if use_theta_m:
        thloc = (th64 + 300.0) / (1.0 + rvord * qv64)
    else:
        thloc = th64 + 300.0
    dth1 = (-191.86e-3 * thloc / (p_new + p_old)
            * (p_new - p_old))
    dth = (-191.86e-3 * (thloc + 0.5 * dth1) / (p_new + p_old)
           * (p_new - p_old))
    if use_theta_m == 1:
        adjusted_th = ((thloc + dth) * (1.0 + rvord * qv64)
                       - 300.0)
    else:
        adjusted_th = thloc + dth - 300.0
    tc = ((thloc + dth) * pm.power(p_new / 1.0e5, 2.0 / 7.0)
          - 273.15)
    es = 610.78 * pm.exp(17.0809 * tc / (234.175 + tc))
    vapor_pressure = rh * es
    adjusted_qv = 0.622 * vapor_pressure / (p_new - vapor_pressure)
    if use_theta_m == 2:
        adjusted_th = (thloc + dth) * (1.0 + rvord * adjusted_qv) - 300.0
    th[...] = np.asarray(adjusted_th, dtype=np.float32)
    qv[...] = np.asarray(adjusted_qv, dtype=np.float32)
    return th, qv


def nest_base(mub, c3h, c4h, p_top, base_temp):
    pb = c3h[:, None, None] * mub[None] + c4h[:, None, None] + float(p_top)
    if np.any(pb <= 0.0) or not np.all(np.diff(pb, axis=0) < 0.0):
        return None
    lapse = 50.0
    temperature = np.maximum(200.0, base_temp + lapse * pm.log(pb / c.P0))
    thb = temperature * pm.power(c.P0 / pb, c.RCP)
    alb = c.RD * thb * pm.power(pb / c.P0, c.RCP) / pb
    return pb, alb, thb


def snow_raster(raw, shape, slope, intercept, divisor, nodata):
    raw = np.frombuffer(raw, ">i2").reshape(shape)
    values = (raw.astype(np.float64) * slope + intercept) / divisor
    values[(raw == nodata) | (raw < 0)] = np.nan
    return values


def _update_diagnostics_numpy(state: DomainState,
                              hypsometric_opt: int,
                              window=None) -> None:
    """NumPy realization of ``calc_p_alpha`` for setup/export states.

    Operations stay FP32, matching the CUDA kernel's ``real`` arithmetic.
    This path is intentionally limited to preprocessing: forecast states
    continue to use the CUDA kernel above.  ``window`` slices the column
    rectangle exactly as the kernel's windowed launch does; the FP32
    arithmetic is per column, so the sliced compute equals the full
    compute on the window.
    """
    ny, nx = state.p.shape[-2:]
    j0, i0, nyw, nxw = diagnostics._validated_window(window, ny, nx)
    win = (slice(j0, j0 + nyw), slice(i0, i0 + nxw))
    kwin = (slice(None),) + win

    def col(value):
        """Window a per-column input; broadcastable inputs pass through."""
        value = np.asarray(value, dtype=np.float32)
        if value.ndim == 3:
            return value[kwin]
        if value.ndim == 2:
            return value[win]
        return value

    def prof(value):
        value = np.asarray(value, dtype=np.float32)
        return value[kwin] if value.ndim == 3 else value[:, None, None]

    f32 = np.float32
    mu = col(np.asarray(state.mub2d + state.mup, dtype=np.float32))
    theta = np.asarray(
        prof(state.thb) + col(state.thp), dtype=np.float32)
    if state.qv is not None and not getattr(state, "use_theta_m", 0):
        # WRF's qvf = 1.+rvovrd*moist(i,k,j,P_QV) (calc_p_rho_phi,
        # module_big_step_utilities_em.F:1064).  ``c.RVOVRD`` is the float32
        # quotient gfortran folds; ``f32(c.RV / c.RD)`` is a *double* divide
        # rounded once and lands one ULP away, which would also put this
        # preprocessing path one ULP off the CUDA kernel that reads the very
        # same constant through the ``#define`` preamble.
        theta = np.asarray(
            theta * (f32(1.0) + f32(c.RVOVRD) * col(state.qv)),
            dtype=np.float32)
    # Two exact subtractions plus the float64-minus-float32 residual of
    # the base thickness, exactly as the CUDA kernel spells it (see
    # gpuwm/core/kernels/diagnostics.cu's header for the cancellation
    # this replaces and gpuwm/core/state.py::set_base_geopotential for
    # where dphb_resid comes from).
    phb = prof(state.phb)
    php = col(state.php)
    dphb = np.asarray(np.asarray(phb[1:] - phb[:-1], dtype=np.float32)
                      + prof(state.dphb_resid), dtype=np.float32)
    dphi = np.asarray(dphb + np.asarray(php[1:] - php[:-1],
                                        dtype=np.float32),
                      dtype=np.float32)
    alb = prof(state.alb)
    if hypsometric_opt == 2:
        p_top = f32(state.p_top)
        c3f = np.asarray(state.c3f, dtype=np.float32)[:, None, None]
        c4f = np.asarray(state.c4f, dtype=np.float32)[:, None, None]
        c3h = np.asarray(state.c3h, dtype=np.float32)[:, None, None]
        c4h = np.asarray(state.c4h, dtype=np.float32)[:, None, None]
        dc3f = np.asarray(state.dc3f, dtype=np.float32)[:, None, None]
        dc4f = np.asarray(state.dc4f, dtype=np.float32)[:, None, None]
        pfu = np.asarray(c3f[1:] * mu + c4f[1:] + p_top,
                         dtype=np.float32)
        # pfd - pfu, with p_top cancelling identically.
        dpf = np.asarray(dc3f * mu + dc4f, dtype=np.float32)
        phm = np.asarray(c3h * mu + c4h + p_top, dtype=np.float32)
        # glibc 2.39's log1pf on every host (log1pf_array), not NumPy's
        # float32 log1p, which is the host's: NumPy 2.5's AVX-512 loop
        # rounds about a fifth of these ratios differently.
        al = np.asarray(
            dphi / phm / log1pf_array(np.asarray(dpf / pfu, dtype=np.float32))
            - alb, dtype=np.float32)
        alt = np.asarray(al + alb, dtype=np.float32)
    else:
        rdnw = np.asarray(state.rdnw, dtype=np.float32)[:, None, None]
        c1h = np.asarray(state.c1h, dtype=np.float32)[:, None, None]
        c2h = np.asarray(state.c2h, dtype=np.float32)[:, None, None]
        alt = np.asarray(
            -dphi * rdnw / (c1h * mu + c2h), dtype=np.float32)
        al = np.asarray(alt - alb, dtype=np.float32)
    pressure_base = np.asarray(
        (f32(c.RD) * theta) / (f32(c.P0) * alt), dtype=np.float32)
    # glibc's powf on every host (powf_array), not NumPy's float32 power,
    # which is the host's own: NumPy 2.5's AVX-512 loop rounded a fifth of
    # these powers differently, so a state prepared on an AVX-512 Linux
    # machine carried other pressure bits than the same state prepared
    # anywhere else.
    pressure = np.asarray(
        f32(c.P0) * powf_array(pressure_base, f32(c.GAMMA)),
        dtype=np.float32)
    state.p[kwin] = pressure
    state.al[kwin] = al
    state.alt[kwin] = alt


def clamp_bound_kissing(values, *, minimum=None, maximum=None):
    """Move only the cells that are AT a bound, and say how many.

    Returns ``(values, ClampReport)``.  Cells inside the range are
    untouched; cells outside it by more than the tolerance are ALSO
    untouched, so the caller's own refusal still sees them exactly as
    before and still refuses them.  The input array is never modified in
    place -- a copy is made only when there is something to clamp.
    """

    array = np.asarray(values)
    if minimum is None and maximum is None:
        return array, ClampReport(0, 0.0)
    low = -np.inf if minimum is None else float(minimum)
    high = np.inf if maximum is None else float(maximum)
    span = high - low
    if not np.isfinite(span):
        span = max(abs(low) if np.isfinite(low) else 0.0,
                   abs(high) if np.isfinite(high) else 0.0)

    finite = np.isfinite(array)
    clamps = 0
    worst = 0.0
    result = array
    for bound, outside in (
        (low, finite & (array < low)),
        (high, finite & (array > high)),
    ):
        if not np.isfinite(bound) or not outside.any():
            continue
        tolerance = bound_tolerance(bound, span)
        excursion = np.abs(array - bound)
        kissing = outside & (excursion <= tolerance)
        count = int(np.count_nonzero(kissing))
        if count == 0:
            continue
        if result is array:
            result = array.astype(np.float64, copy=True)
        result[kissing] = bound
        clamps += count
        worst = max(worst, float(np.max(excursion[kissing])))
    return result, ClampReport(clamps, worst)


def _record_soil_field_stats(report, name, source, candidate,
                             source_land, target_land, limits, *,
                             target_name=DEFAULT_SOIL_TARGET_NAME,
                             land_columns_rebuilt=False):
    """Record one mapped soil field's admission checks and land diagnostics.

    A target with NO land cells is a legitimate configuration, not a
    failure: every one of its soil cells is the target-water fill
    (SOILT = SKINTEMP, SOILW = 1) that the mapper already wrote, and no
    land donor is consulted to produce it.  The four specified-boundary
    strips are mapped independently, so a Pacific-coast domain's
    all-water west strip used to abort a preparation whose other three
    strips and whose interior were entirely ordinary -- and the message
    named neither the strip nor the domain.

    The land-window statistics below are exactly that: a comparison of
    the SOURCE land window against the TARGET land cells.  With no land
    on one side there is no comparison to make, so the diagnostics are
    recorded as absent with the reason, and the admission checks that do
    not need land -- finiteness and physical range over EVERY mapped
    cell -- still run.  Previously the empty-land raise came first, so a
    zero-land target skipped the range check entirely.

    The case that genuinely cannot be mapped is the opposite one: target
    land cells with no reachable HRRR land donor.  The stencil builder
    refuses that before this function is ever called, and it counts the
    unresolved points.

    ``land_columns_rebuilt`` is SOILT's: a target LAND column outside the
    limits is admitted and counted here, because the soil initializer
    rebuilds it TSK-to-TMN as real.exe does
    (:func:`gpuwm.ingest.soil.unreasonable_land_soil_columns`); a
    non-finite value, or one outside the limits off land, is still
    refused.
    """
    if hasattr(candidate, "get"):
        candidate = candidate.get()
    candidate = np.asarray(candidate).astype(np.float64, copy=False)
    source = np.asarray(source, dtype=np.float64)
    source_values = source[:, source_land]
    target_values = candidate[:, target_land]
    lower, upper = limits
    # Interpolation inherits the source's bound-kissing cells, so the
    # mapped output is admitted on the same terms the source was.
    candidate, _ = clamp_bound_kissing(candidate, minimum=lower, maximum=upper)
    outside = (candidate < lower) | (candidate > upper)
    rebuilt_land_columns = 0
    if land_columns_rebuilt:
        land_outside = np.any(outside, axis=0) & target_land
        rebuilt_land_columns = int(np.count_nonzero(land_outside))
        outside = outside & ~target_land[None, ...]
    if not np.isfinite(candidate).all() or np.any(outside):
        raise ValueError(
            f"mapped HRRR {name} for {target_name} is non-finite or outside "
            f"{lower}..{upper}")
    # Present only when a land column is left for the soil initializer's
    # rebuild, so a healthy cycle's report is unchanged.
    rebuilt_entry = (
        {"target_land_columns_outside_limits_rebuilt_tsk_to_tmn":
            rebuilt_land_columns} if rebuilt_land_columns else {})
    if source_values.shape[1] == 0 or target_values.shape[1] == 0:
        empty = "target" if target_values.shape[1] == 0 else "source window"
        report[name] = {
            "physical_limits": [lower, upper],
            "all_target_minimum": float(np.min(candidate)),
            "all_target_maximum": float(np.max(candidate)),
            "land_window_statistics": None,
            "land_window_statistics_absent_because": (
                f"{target_name} has no land cells in the {empty}; every "
                "soil cell here is the target-water fill and no land "
                "donor is consulted, so there is no source-to-target "
                "land comparison to report"),
            "source_land_cell_count": int(source_values.shape[1]),
            "target_land_cell_count": int(target_values.shape[1]),
            **rebuilt_entry,
        }
        return
    source_min = np.min(source_values, axis=1)
    source_max = np.max(source_values, axis=1)
    target_min = np.min(target_values, axis=1)
    target_max = np.max(target_values, axis=1)
    tolerance = 4.0 * np.finfo(np.float32).eps * np.maximum(
        1.0, np.maximum(np.abs(source_min), np.abs(source_max)))
    convex_violations = np.sum(
        (target_values < (source_min[:, None] - tolerance[:, None]))
        | (target_values > (source_max[:, None] + tolerance[:, None])),
        axis=1,
    )
    report[name] = {
        "physical_limits": [lower, upper],
        "all_target_minimum": float(np.min(candidate)),
        "all_target_maximum": float(np.max(candidate)),
        "source_land_minimum_by_depth": source_min.tolist(),
        "source_land_maximum_by_depth": source_max.tolist(),
        "target_land_minimum_by_depth": target_min.tolist(),
        "target_land_maximum_by_depth": target_max.tolist(),
        "source_window_land_mean_by_depth": np.mean(
            source_values, axis=1).tolist(),
        "target_land_mean_by_depth": np.mean(target_values, axis=1).tolist(),
        "target_minus_source_window_land_mean_by_depth": (
            np.mean(target_values, axis=1)
            - np.mean(source_values, axis=1)).tolist(),
        "convex_bound_violation_count_by_depth": convex_violations.tolist(),
        "convex_bounds_conserved": bool(np.count_nonzero(convex_violations) == 0),
        "mean_delta_note": (
            "Diagnostic only: source window and target land masks/areas differ; "
            "this is not an integral-conservation claim."),
        **rebuilt_entry,
    }


def _window_max(field: np.ndarray, radius: int) -> np.ndarray:
    from scipy.ndimage import maximum_filter

    if radius <= 0:
        return np.array(field, dtype=np.float64, copy=True)
    return maximum_filter(np.asarray(field, dtype=np.float64),
                          size=2 * int(radius) + 1, mode="nearest")


def start_column_band(start, tops: np.ndarray) -> np.ndarray:
    """A :class:`gpuwm.terrain_clock.StartWinds`' strongest crest-band wind
    per mass column, the band running up to ``tops`` there; NaN where a
    column carries none.  Level by level, as the shipped reading walks."""

    php = start.fields("php")
    phb = start.fields("phb")
    tops = np.asarray(tops, dtype=np.float64)
    best = np.full(tops.shape, -np.inf)
    previous = None
    u_all = start.fields("u")
    v_all = start.fields("v")
    for k in range(int(phb.shape[0]) - 1):
        z = 0.5 * ((np.asarray(phb[k], dtype=np.float64)
                    + np.asarray(php[k], dtype=np.float64))
                   + (np.asarray(phb[k + 1], dtype=np.float64)
                      + np.asarray(php[k + 1], dtype=np.float64))) / _G
        if previous is None:
            inside = np.ones(z.shape, dtype=bool)
        else:
            inside = previous < tops
            if not inside.any():
                break
        uk = np.asarray(u_all[k], dtype=np.float64)
        vk = np.asarray(v_all[k], dtype=np.float64)
        speed = np.hypot(0.5 * (uk[:, :-1] + uk[:, 1:]),
                         0.5 * (vk[:-1, :] + vk[1:, :]))
        take = inside & np.isfinite(speed)
        best = np.where(take, np.maximum(best, speed), best)
        previous = z
    return np.where(np.isfinite(best), best, np.nan)


def _band_heights(php, phb, crest_height):
    """Each band level's mass-point heights, NaN where a column is past it.

    Walks up one level at a time, so no 3-D height array is held, and
    stops at the first level every column has already climbed past.
    """

    levels = []
    previous = None
    for k in range(int(phb.shape[0]) - 1):
        z = 0.5 * ((np.asarray(phb[k], dtype=np.float64)
                    + np.asarray(php[k], dtype=np.float64))
                   + (np.asarray(phb[k + 1], dtype=np.float64)
                      + np.asarray(php[k + 1], dtype=np.float64))) / _G
        if previous is None:
            inside = np.ones(z.shape, dtype=bool)
        else:
            inside = previous < float(crest_height)
            if not inside.any():
                break
        levels.append(np.where(inside, z, np.nan))
        previous = z
    return levels


def _strongest_over_levels(u, v, levels):
    """``(speed, height)`` of the strongest wind on the band levels."""

    best = None
    for k, heights in enumerate(levels):
        uk = np.asarray(u[k], dtype=np.float64)
        vk = np.asarray(v[k], dtype=np.float64)
        speed = np.hypot(0.5 * (uk[:, :-1] + uk[:, 1:]),
                         0.5 * (vk[:-1, :] + vk[1:, :]))
        masked = np.where(np.isfinite(heights) & np.isfinite(speed), speed,
                          -np.inf)
        index = int(np.argmax(masked))
        value = float(masked.flat[index])
        if math.isfinite(value) and (best is None or value > best[0]):
            best = (value, float(heights.flat[index]))
    return best


def jet(self):
    """The largest ``|u| + |v|`` on any level (m/s)."""
    u, v = self.fields("u"), self.fields("v")
    best = 0.0
    for k in range(int(u.shape[0])):
        uk, vk = np.abs(np.asarray(u[k])), np.abs(np.asarray(v[k]))
        both = np.maximum(uk[:, :-1], uk[:, 1:]) + np.maximum(vk[:-1, :], vk[1:, :])
        best = max(best, float(np.max(both, where=np.isfinite(both), initial=0.0)))
    return best


def _ease_edge(row, lat, lon, covered, open_land, old, new, rim=None):
    """The analysis's correction, faded out over the source's snow beyond the analysis's edge.

    THE BREAKAGE THIS PREVENTS: a step in the snow along the Canadian border, the analysis on one side and the source on
    the other.  A cell the analysis does not reach, where the source has snow, takes the mean correction of the 16 nearest
    cells at the edge, whole beside it and none ``edge_km`` away, up to ``edge_most`` times the source's snow (a dusting
    beside a deep pack stays thin); ground the source has bare stays bare.  ``old`` and ``new`` are (water, depth);
    ``rim`` names the cells at the edge, found on the grid when it is None.  Returns ``(water, depth, cells changed)``.
    """

    reach = float((row.get("carry") or {}).get("edge_km", 0.0)) * 1000.0
    asked = open_land & (old[0] > 0.0)
    if reach <= 0.0 or not asked.any() or not covered.any():
        return new[0], new[1], 0
    from scipy.spatial import cKDTree

    def points(where):
        p, q = np.radians(lat[where]), np.radians(lon[where])
        return 6371000.0 * np.stack([np.cos(p) * np.cos(q), np.cos(p) * np.sin(q), np.sin(p)], axis=-1)

    if rim is None:
        from scipy.ndimage import binary_dilation

        rim = covered & binary_dilation(~covered, iterations=4)
    count = min(16, int(np.count_nonzero(rim)))
    if count == 0:
        return new[0], new[1], 0
    away, which = cKDTree(points(rim)).query(points(asked), k=count, distance_upper_bound=reach)
    away, which = away.reshape(-1, count), which.reshape(-1, count)
    near = np.isfinite(away)
    share = np.clip(1.0 - away[:, 0] / reach, 0.0, 1.0)
    out = []
    for before, after in zip(old, new):
        correction = np.append((after - before)[rim], 0.0)[np.where(near, which, int(np.count_nonzero(rim)))]
        mean = correction.sum(axis=1) / np.maximum(near.sum(axis=1), 1)
        eased = np.array(after, dtype=np.float64, copy=True)
        eased[asked] = np.clip(before[asked] + np.where(near[:, 0], share, 0.0) * mean,
                               0.0, float(row["carry"]["edge_most"]) * before[asked])
        out.append(eased)
    light, heavy = (float(value) for value in row["carry"]["density_kg_m3"])
    depth = out[1]
    moved = asked & (out[0] != old[0])
    depth[moved] = np.clip(depth[moved], out[0][moved] / heavy, out[0][moved] / light)
    return out[0], depth, int(np.count_nonzero(moved))


def _clear_of_glaciers(index, beside, clear, shape, positions):
    """The source points ``index`` with each one ``beside`` a glacier replaced by the nearest ``clear`` land point."""

    from scipy.spatial import cKDTree

    candidates = np.flatnonzero(clear)
    wanted, back = np.unique(index[beside], return_inverse=True)
    nearest = cKDTree(positions(*np.unravel_index(candidates, shape))).query(
        positions(*np.unravel_index(wanted, shape)))[1]
    moved = index.copy()
    moved[beside] = candidates[nearest][back.reshape(-1)]
    return moved


def _sample_land(values, donor_land, x, y, radius: int):
    """Land-only bilinear, then nearest donor land within ``radius`` cells."""

    levels, ny, nx = values.shape
    inside = (x >= 0.0) & (x <= nx - 1) & (y >= 0.0) & (y <= ny - 1)
    i0 = np.floor(np.where(inside, x, 0.0)).astype(np.int64)
    j0 = np.floor(np.where(inside, y, 0.0)).astype(np.int64)
    fx = np.where(inside, x - i0, 0.0)
    fy = np.where(inside, y - j0, 0.0)
    total = np.zeros((levels,) + x.shape)
    weight = np.zeros(x.shape)
    for dj, di, w in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)),
                      (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
        jj = np.clip(j0 + dj, 0, ny - 1)
        ii = np.clip(i0 + di, 0, nx - 1)
        ok = inside & donor_land[jj, ii] & (w > 0.0)
        ww = np.where(ok, w, 0.0)
        total += values[:, jj, ii] * ww
        weight += ww
    found = weight > 0.0
    out = np.where(found, total / np.where(found, weight, 1.0), np.nan)
    need = inside & ~found
    if need.any() and radius > 0:
        ci = np.rint(x).astype(np.int64)
        cj = np.rint(y).astype(np.int64)
        offsets = sorted(((dj, di) for dj in range(-radius, radius + 1)
                          for di in range(-radius, radius + 1)),
                         key=lambda o: o[0] * o[0] + o[1] * o[1])
        for dj, di in offsets:
            if not need.any():
                break
            jj = np.clip(cj + dj, 0, ny - 1)
            ii = np.clip(ci + di, 0, nx - 1)
            hit = need & donor_land[jj, ii]
            if hit.any():
                out[:, hit] = values[:, jj[hit], ii[hit]]
                need &= ~hit
                found |= hit
    return out.astype(np.float32), found


def _index_remap(theta, cells, source, target):
    """``theta_t = WP_t + SMI (FC_t - WP_t)``, bounded; the one formula.

    With the source's saturation, water above field capacity keeps its place
    between field capacity and saturation instead of running on along the
    same line, which passed the target's saturation at an index of 1.5 to 2.
    """

    wp_s, fc_s, sat_s = source
    wp_t, fc_t, dry_t, sat_t = target
    smi = (theta - wp_s) / np.where(cells, fc_s - wp_s, 1.0)
    raw = wp_t + smi * (fc_t - wp_t)
    if sat_s is not None:
        room = np.where(cells & (sat_s > fc_s), sat_s - fc_s, 1.0)
        wetness = np.minimum((theta - fc_s) / room, 1.0)
        raw = np.where(theta > fc_s, fc_t + wetness * (sat_t - fc_t), raw)
    bounded = np.clip(raw, dry_t, sat_t)
    mask = np.broadcast_to(cells, theta.shape)
    return np.where(mask, bounded, theta), int(np.count_nonzero(mask & (bounded != raw)))


def _interpolate(
    samples: np.ndarray, depths: np.ndarray, targets: np.ndarray, label: str,
) -> np.ndarray:
    """WRF's linear interpolation, in WRF's float32 expression order."""

    out = np.empty((targets.size,) + samples.shape[1:], dtype=np.float32)
    for want, target in enumerate(targets):
        have = _bracket(target, depths)
        if have < 0:
            raise ValueError(
                f"{label}: RUC level {want + 1} at {float(target)} m lies "
                f"outside the source depths "
                f"{[float(d) for d in depths]}; init_soil_3_real:1958-1968 "
                "leaves such a level UNSET in an INTENT(OUT) array rather "
                "than extrapolating, so there is no value to reproduce"
            )
        upper = depths[have]
        lower = depths[have + 1]
        out[want] = (
            samples[have] * (lower - target)
            + samples[have + 1] * (target - upper)
        ) / (lower - upper)
    return out


def fractional_sea_ice_post(*, xice, tsk, sst, deep_soil_temperature,
                            soil_temperature, soil_moisture, liquid_moisture,
                            ice=None):
    """real.exe's RUC sea-ice column under ``fractional_seaice = 1``.

    ``share/module_soil_pre.F`` adjust_for_seaice_post, the RUCLSMSCHEME arm
    of the HRRR v4.1.21 fork (:337-391): every cell left holding ice (the
    Noah surface call above keeps the fraction at ``xice >= 0.02`` and
    zeroes the rest, :392-393) takes

    * the blended skin temperature (:357-363)
      ``TSK = XICE*min(271.4, TSK) + (1 - XICE)*SST``, with ``SST`` where the
      input has one (``flag_sst = 1``) and ``TSK`` itself where it has none;
    * the ice column (:375-385): ``TSLB(1) = TSK``, ``TSLB(n) = TMN`` and,
      for the levels between, the quarter-layer midpoints of a 3 m column,
      ``mid = (3/n)/4 + (k-2)*(3/n)``, ``TSLB(k) = ((3 - mid)*TSK +
      mid*TMN)/3``;
    * ``SMOIS = 1`` and ``SH2O = 0`` on every level (:387-390).

    float32 throughout, as real.exe's REAL arithmetic.  A cell whose SST is
    missing or outside 170..400 K blends with its own TSK, which is the
    ``flag_sst = 0`` arm for that cell.  Called at the binary default too,
    where the Noah call has set XICE = 1 on every ice cell (the arm's
    ``FRACTIONAL_SEAICE == 0`` branch), so the blend is ``min(271.4, TSK)``.

    ``ice`` is the Noah call's ``sea_ice_cells``: the ``xice >= 0.02``
    cells and the ``seaice_threshold`` cells (water colder than the
    threshold, :341-342), which take this column with their XICE as
    analysed -- possibly 0, so the blend is then the SST.  ``None`` keeps
    the fraction-only decision ``xice > 0``.
    """
    f32 = np.float32
    xice = np.asarray(xice, dtype=f32)
    ice = (xice > f32(0.0)) if ice is None else np.asarray(ice, dtype=bool)
    tsk = np.array(tsk, dtype=f32, copy=True)
    if sst is None:
        water = tsk
    else:
        candidate = np.asarray(sst, dtype=f32)
        valid = (np.isfinite(candidate) & (candidate >= f32(170.0))
                 & (candidate <= f32(400.0)))
        water = np.where(valid, candidate, tsk).astype(f32)
    blended = (xice * np.minimum(f32(271.4), tsk)
               + (f32(1.0) - xice) * water).astype(f32)
    tsk = np.where(ice, blended, tsk).astype(f32)
    soil_temperature = np.array(soil_temperature, copy=True)
    soil_moisture = np.array(soil_moisture, copy=True)
    liquid_moisture = np.array(liquid_moisture, copy=True)
    if not np.any(ice):
        return tsk, soil_temperature, soil_moisture, liquid_moisture
    n = soil_temperature.shape[0]
    tmn = np.asarray(deep_soil_temperature, dtype=f32)
    total = f32(3.0)
    layer = total / f32(n)
    column = np.empty((n,) + tsk.shape, dtype=f32)
    column[0] = tsk
    column[n - 1] = tmn
    for k in range(2, n):
        mid = layer / f32(4.0) + f32(k - 2) * layer
        column[k - 1] = ((total - mid) * tsk + mid * tmn) / total
    soil_temperature[:, ice] = column[:, ice].astype(soil_temperature.dtype)
    soil_moisture[:, ice] = 1.0
    liquid_moisture[:, ice] = 0.0
    return tsk, soil_temperature, soil_moisture, liquid_moisture


def _interp_nodes(nodes, zsource, ztarget):
    """``init_soil_2_real``'s linear blend in real.exe's own REAL arithmetic.

    module_soil_pre.F takes the FIRST bracket with ``zhave(l) <= zs <=
    zhave(l+1)`` and forms ``(v(l)*(zhave(l+1)-zs) + v(l+1)*(zs-zhave(l)))
    / (zhave(l+1)-zhave(l))``, each operation rounded to float32.  The old
    float64 blend rounded once at the end and left 1,270 of 9,404 land SMOIS
    words one unit off native WRF on the January 2000 tutorial case.
    """
    f32 = np.float32
    zh = _wrf_source_depths(zsource)
    zs = _wrf_target_depths(ztarget)
    values = np.asarray(nodes, dtype=f32)
    out = []
    for z in zs:
        lower = None
        for level in range(len(zh) - 1):
            if zh[level] <= z <= zh[level + 1]:
                lower = level
                break
        if lower is None:
            lower = int(min(max(np.searchsorted(zh, z) - 1, 0), len(zh) - 2))
        upper_gap = zh[lower + 1] - z
        lower_gap = z - zh[lower]
        span = zh[lower + 1] - zh[lower]
        out.append(((values[lower] * upper_gap
                     + values[lower + 1] * lower_gap) / span).astype(f32))
    return np.stack(out)


def sample_footprint(values: np.ndarray, head: Mapping, lat, lon, spacing_m: float):
    """Mean of the valid analysis pixels inside each target cell's footprint.

    The footprint is ``floor(spacing / (2 * pixel))`` pixels each side of the
    nearest pixel along each axis, pixel widths in metres at the cell's
    latitude.  Returns ``(mean (lat's shape), found mask)``.
    """

    lat = np.asarray(lat, dtype=np.float64)
    lon = ((np.asarray(lon, dtype=np.float64) + 180.0) % 360.0) - 180.0
    x0 = float(head["Benchmark x-axis coordinate"])
    y0 = float(head["Benchmark y-axis coordinate"])
    rx = float(head["X-axis resolution"])
    ry = float(head["Y-axis resolution"])
    ny, nx = values.shape
    col = np.rint((lon - x0) / rx).astype(np.int64)
    row = np.rint((y0 - lat) / ry).astype(np.int64)
    inside = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
    py = math.radians(ry) * 6371000.0
    px = math.radians(rx) * 6371000.0 * np.maximum(np.cos(np.radians(lat)), 0.05)
    hy = int(spacing_m // (2.0 * py))
    hx_cell = np.floor(spacing_m / (2.0 * px)).astype(np.int64)
    hx = int(hx_cell.max()) if hx_cell.size else 0
    total = np.zeros(lat.shape)
    count = np.zeros(lat.shape)
    for dj in range(-hy, hy + 1):
        jj = np.clip(row + dj, 0, ny - 1)
        for di in range(-hx, hx + 1):
            ii = np.clip(col + di, 0, nx - 1)
            v = values[jj, ii]
            ok = inside & (abs(di) <= hx_cell) & np.isfinite(v)
            total += np.where(ok, v, 0.0)
            count += ok
    found = count > 0
    return np.where(found, total / np.where(found, count, 1.0), np.nan), found


def monthly_interp_to_date(monthly, date_str):
    """Temporal weighting in float32, matching real.exe's REAL arithmetic."""
    month1, month2, w1, w2, den = monthly_interp_weights(date_str)
    monthly = np.asarray(monthly, dtype=np.float32)
    f1 = monthly[month1 - 1]
    f2 = monthly[month2 - 1]
    return ((f2 * np.float32(w2) + f1 * np.float32(w1))
            / np.float32(den)).astype(np.float32)


def _integer_categories(value, shape: tuple[int, int], name: str) -> np.ndarray:
    raw = _surface_field(value, shape, name, np.float64)
    rounded = np.rint(raw)
    if not np.all(np.isfinite(raw)) or not np.array_equal(raw, rounded):
        raise ValueError(f"{name} must contain finite integer categories")
    return np.ascontiguousarray(rounded, dtype=np.int32)


def soil_category_matched_to_land(soil, land, *,
                                  isoilwater: int = 14) -> np.ndarray:
    """real.exe's soil-to-landmask match, ``module_initialize_real.F:3108-3131``.

    For ``surface_input_source = 3`` (the Registry default, ``IVGTYP`` taken
    from ``LU_INDEX``) real.exe matches the soil category to the land mask
    before its final consistency pass: a land column whose dominant soil is
    water takes silty clay loam (8) and keeps its land-use category, and a
    water column takes the water soil.  The fractional branch
    (``share/module_soil_pre.F:550-590``) ends the same way on land.

    The soil and land-use maps are independent and disagree along coasts,
    rivers and reclaimed land.  Left to the final pass, each such land
    column would lose its vegetation to category 5.
    """

    soil = np.asarray(soil)
    land = np.asarray(land, dtype=bool)
    soil = np.where(land & (soil == int(isoilwater)), _LAND_SOIL_FOR_WATER,
                    soil)
    return np.where(~land, int(isoilwater), soil).astype(np.int32)


def _reconcile_landmask_soil_category(
        ivgtyp: np.ndarray, soil: np.ndarray, land: np.ndarray, *,
        iswater: int, isoilwater: int,
        soil_temperature, sst, shape: tuple[int, int]) -> np.ndarray:
    """Transcribe ``dyn_em/module_initialize_real.F:3608-3650``.

    real.exe's final "let us make sure (again) that the landmask and the
    veg/soil categories match" pass, which every ``surface_input_source``
    reaches.  A column whose land/water sense disagrees with its soil
    category is never run as it stands: with a real soil temperature it
    becomes land (``IVGTYP 5``, ``ISLTYP 8``), with a real SST it becomes
    water, and with neither WRF calls
    ``wrf_error_fatal('mismatch_landmask_ivgtyp')``.

    The branches that start from geogrid's categories (1 and 3) have
    already matched the soil category to the land mask by the time they
    get here (:func:`soil_category_matched_to_land`), so on their
    categories this pass finds nothing to change; in particular it never
    replaces the vegetation of a land column whose soil map said water.
    It is kept as real.exe keeps it: a derivation that let a disagreeing
    column through would meet WRF's own answer for it.

    RUC LSM relies on the categories matching and never re-verifies it.
    ``soilvegin`` (``phys/module_sf_ruclsm.F:6973``) has no ``else`` for
    ``isltyp == 14``, so a land column carrying water soil leaves it with
    ``ref == qmin == 0`` and ``:913`` evaluates ``0./0.`` into ``MAVAIL``.

    Returns the recomputed land mask; ``ivgtyp`` and ``soil`` are updated
    in place.
    """

    mismatch = ((land & (soil == int(isoilwater)))
                | (~land & (soil != int(isoilwater))))
    if not np.any(mismatch):
        return land
    top_soil = _top_soil_level(soil_temperature, shape, "soil_temperature")
    # The SST travels with the soil temperature and reaches this read the
    # same way, so it takes the same host marshalling; leaving it bare
    # would move the CuPy TypeError one line down rather than removing it.
    sst = _host_input(sst)
    surface_sea = (None if sst is None
                   else _surface_field(sst, shape, "sst", np.float64))
    warm_soil = (np.zeros(shape, dtype=bool) if top_soil is None
                 else np.asarray(top_soil > 1.0))
    warm_sea = (np.zeros(shape, dtype=bool) if surface_sea is None
                else np.asarray(surface_sea > 1.0))
    to_land = mismatch & warm_soil
    to_water = mismatch & ~warm_soil & warm_sea
    unresolved = mismatch & ~to_land & ~to_water
    if np.any(unresolved):
        rows, columns = np.nonzero(unresolved)
        j, i = int(rows[0]), int(columns[0])
        raise ValueError(
            "mismatch_landmask_ivgtyp: "
            f"{int(unresolved.sum())} column(s) disagree between land mask "
            f"and soil category with no soil temperature above 1 K and no "
            f"SST above 1 K to resolve them (first at j={j}, i={i}: "
            f"land={bool(land[j, i])}, IVGTYP={int(ivgtyp[j, i])}, "
            f"ISLTYP={int(soil[j, i])}, ISWATER={int(iswater)}); "
            "dyn_em/module_initialize_real.F:3631-3641 aborts here")
    ivgtyp[to_land] = 5
    soil[to_land] = 8
    ivgtyp[to_water] = int(iswater)
    soil[to_water] = int(isoilwater)
    return ivgtyp != int(iswater)


def _derive_categories(raw_lu, soil, xice, *, shape, iswater, islake, isice,
                       isoilwater, isoilice, fractional_seaice,
                       soil_temperature, sst, sea_ice_cells=None):
    """IVGTYP/ISLTYP/land as real.exe leaves them, reconciliation included.

    THE one rulebook.  Both :func:`initialize_landuse` (what the physics
    driver integrates) and :func:`reconciled_soil_category` (what the soil
    ingest builds its column from) come through here, so the category the
    soil state is BUILT with and the category Noah RUNS cannot drift apart.
    They used to: ingest read the raw geogrid ``SCT_DOM`` while the driver
    read the reconciled one, so a shoreline cell was initialized with
    SOILPARM's WATER row (bexp 0, SMCMAX 1.0, SMCDRY 0) and then integrated
    as ISLTYP 8 silty clay loam (bexp 8.72, SMCMAX 0.464, SMCWLT 0.12).
    """

    lake = raw_lu == int(islake)
    ivgtyp = np.where(raw_lu == 0, int(iswater), raw_lu)
    # module_initialize_real.F:2859-2872 merges lake LANDUSEF into water
    # before process_percent_cat_new determines IVGTYP.  LAKEMASK was saved
    # earlier from the unmodified LU_INDEX (:295-306).
    ivgtyp = np.where(lake, int(iswater), ivgtyp).astype(np.int32)
    threshold = np.float32(0.02 if fractional_seaice else 0.5)
    seaice = xice >= threshold
    # adjust_for_seaice_post gives the ice category and soil class 16 to
    # every cell it converted, including a seaice_threshold cell (water
    # colder than the threshold) whose XICE stays below the threshold under
    # fractional sea ice; the soil ingest carries that decision as
    # ``sea_ice_cells``.  ``seaice`` stays the XICE test: landuse_init's
    # ice albedo/emissivity blend (module_physics_init.F:1633) reads XICE,
    # so such a cell takes the ice category's own table row unblended.
    category_ice = seaice
    if sea_ice_cells is not None:
        cells = np.asarray(sea_ice_cells, dtype=bool)
        if cells.shape != shape:
            raise ValueError(
                f"sea_ice_cells must have shape {shape}, got {cells.shape}")
        category_ice = seaice | cells
    ivgtyp = np.where(category_ice, int(isice), ivgtyp).astype(np.int32)
    land = ivgtyp != int(iswater)
    soil = soil_category_matched_to_land(soil, land, isoilwater=isoilwater)
    # share/module_soil_pre.F:adjust_for_seaice_post assigns category 16
    # before physics_init.  The associated SMOIS/SH2O/TSLB rewrite remains
    # intentionally out of scope here.
    soil = np.where(category_ice, int(isoilice), soil).astype(np.int32)
    land = _reconcile_landmask_soil_category(
        ivgtyp, soil, land, iswater=iswater, isoilwater=isoilwater,
        soil_temperature=soil_temperature, sst=sst, shape=shape)
    return ivgtyp, soil, land, lake, seaice


def monthly_background_albedo(albedo12m, landmask, valid_time) -> np.ndarray:
    """real.exe's ALBBCK under ``usemonalb``: ALBEDO12M on the run date.

    ``dyn_em/module_initialize_real.F:1192`` interpolates the twelve
    mid-month values to the date (``monthly_interp_to_date``), ``:1235``
    turns the percent into a fraction and ``:1236-1238`` set every water
    point (LANDMASK < 0.5) to 0.08.  ``landuse_init`` then leaves the
    field alone (``module_physics_init.F:1611``), so this is the snow-free
    albedo every land-surface scheme sees when the switch is on.
    """
    monthly = np.asarray(albedo12m, dtype=np.float32)
    if monthly.ndim != 3 or monthly.shape[0] != 12:
        raise ValueError(
            "ALBEDO12M must be (12, ny, nx) mid-month values, got shape "
            f"{monthly.shape}")
    albbck = monthly_real_field(monthly, valid_time) / np.float32(100.0)
    water = np.asarray(landmask, dtype=np.float32) < np.float32(0.5)
    return np.where(water, np.float32(WATER_ALBEDO), albbck).astype(np.float32)


def monthly_snow_albedo(snoalb, landmask) -> np.ndarray:
    """real.exe's SNOALB as ``landuse_init`` reads it: percent to fraction,
    water 0.08 (``module_initialize_real.F:1236-1239``)."""
    value = np.asarray(snoalb, dtype=np.float32) / np.float32(100.0)
    water = np.asarray(landmask, dtype=np.float32) < np.float32(0.5)
    return np.where(water, np.float32(WATER_ALBEDO), value).astype(np.float32)


def initialize_landuse(
        lu_index, *, soil_type, landmask, snow, xice,
        valid_time, cen_lat: float, mminlu: str, iswater: int,
        islake: int, isice: int, isoilwater: int = 14,
        isoilice: int = 16,
        fractional_seaice: bool = False,
        urban_legend: bool = False,
        soil_temperature=None, sst=None, sea_ice_cells=None,
        tbl_dir: Path | None = None,
        usemonalb: bool = False, albbck_monthly=None,
        snoalb=None) -> LanduseInitialization:
    """Transcribe the WRF real-data/``landuse_init`` cold-start contract.

    ``valid_time`` supplies WRF's one-based integer ``JULDAY``.  The table
    always has a fixed seasonal state for a run: winter is day <105 or >288
    in the Northern Hemisphere, with the selection reversed south of the
    equator.

    ``usemonalb`` (WRF ``&physics usemonalb``, ``landuse_init`` at
    ``module_physics_init.F:1611-1618``): false, the default, takes the
    table's seasonal ALBD row as ALBBCK and brightens it by SCFX under
    snow; true leaves real.exe's monthly ALBBCK (``albbck_monthly``, from
    :func:`monthly_background_albedo`) in place and takes ``snoalb`` as the
    albedo of a snow-covered cell.  Sea-ice cells keep the table's ice row
    under both (``:1635``).

    ``soil_temperature`` (a ``(nsoil, ny, nx)`` profile; its top level is
    the one WRF reads) and ``sst`` are the evidence real.exe's final
    landmask/category reconciliation uses -- see
    :func:`_reconcile_landmask_soil_category`.  They are optional because
    not every caller has them.  A land column whose soil category is water
    needs neither: it is matched before that pass, keeping its land-use
    category and taking silty clay loam, exactly as real.exe does.

    Timestep-one SMOIS/TSLB/SMCREL initialization over water and sea ice is
    intentionally outside this function and remains a separate porting
    batch.
    """
    raw_lu = np.asarray(lu_index)
    if raw_lu.ndim != 2:
        raise ValueError(f"lu_index must be 2-D, got shape {raw_lu.shape}")
    shape = raw_lu.shape
    raw_lu = _integer_categories(raw_lu, shape, "lu_index")
    soil = _integer_categories(soil_type, shape, "soil_type")
    _surface_field(landmask, shape, "landmask", np.float32)
    snow = _surface_field(snow, shape, "snow", np.float32)
    xice = _surface_field(xice, shape, "xice", np.float32)
    if not np.isfinite(cen_lat):
        raise ValueError("cen_lat must be finite")

    table = load_landuse_table(mminlu, tbl_dir)
    veg = load_tables(mminlu=mminlu, tbl_dir=tbl_dir)
    ivgtyp, soil, land, lake, seaice = _derive_categories(
        raw_lu, soil, xice, shape=shape, iswater=iswater, islake=islake,
        isice=isice, isoilwater=isoilwater, isoilice=isoilice,
        fractional_seaice=fractional_seaice,
        soil_temperature=soil_temperature, sst=sst,
        sea_ice_cells=_host_input(sea_ice_cells))

    if np.any(ivgtyp < 1) or np.any(ivgtyp > table.lucats):
        bad = int(ivgtyp[(ivgtyp < 1) | (ivgtyp > table.lucats)][0])
        raise ValueError(
            f"IVGTYP category {bad} is outside LANDUSE.TBL 1..{table.lucats}")
    # Noah VEGPARM has 20 categories for MODIFIED_IGBP_MODIS_NOAH even
    # though LANDUSE.TBL retains LCZ/unassigned slots.  Fail before a device
    # kernel can index an unsupported active land category; raw lake 21 has
    # already been source-faithfully normalized to supported water 17.
    unsupported_noah = land & (ivgtyp > veg.lucats)
    if urban_legend:
        # The urban legend keeps WRF's LCZ categories (VEGPARM LCZ_1..11);
        # Noah and Noah-MP run those columns as NATURAL under an urban
        # model, so VEGPARM's own rows for them are never indexed.
        from .urban_tables import lcz_categories
        unsupported_noah &= ~np.isin(
            ivgtyp, lcz_categories(mminlu, tbl_dir=tbl_dir))
    if np.any(unsupported_noah):
        bad = int(ivgtyp[unsupported_noah][0])
        raise ValueError(
            f"active land IVGTYP {bad} exceeds VEGPARM.TBL category count "
            f"{veg.lucats}")

    julday = int(valid_time.timetuple().tm_yday)
    season = 2 if julday < 105 or julday > 288 else 1
    if float(cen_lat) < 0.0:
        season = 3 - season
    if table.luseas == 1:
        season = 1
    if season > table.luseas:
        raise ValueError(
            f"LANDUSE.TBL {mminlu!r} has {table.luseas} seasons, "
            f"cannot select {season}")

    row = table.values[season - 1, ivgtyp - 1]
    table_albbck = np.asarray(row[..., 0] / 100.0, np.float32)
    mavail = np.asarray(row[..., 1], np.float32)
    embck = np.asarray(row[..., 2], np.float32)
    z0 = np.asarray(row[..., 3] / 100.0, np.float32)
    # THC(I,J)=THERIN(IS,ISN)/100.  REAL: the table value is a float32
    # list-directed read and the quotient a float32 division.
    thc = (np.asarray(row[..., 4], np.float32) / np.float32(100.0)).astype(
        np.float32)
    # SCFX is declared without a season dimension in WRF.  Each seasonal
    # block overwrites it, so the last block read is used in every season.
    snow_effect = np.asarray(
        table.values[table.luseas - 1, ivgtyp - 1, 5], np.float32)
    snowc = np.asarray(snow >= np.float32(10.0), np.float32)
    if type(usemonalb) is not bool:
        raise TypeError("usemonalb must be bool")
    if usemonalb:
        # module_physics_init.F:1611: ``IF(.NOT.usemonalb)ALBBCK=ALBD/100``,
        # so ALBBCK stays what real.exe interpolated from ALBEDO12M; :1635
        # still writes the ice row over every sea-ice cell.
        if albbck_monthly is None or snoalb is None:
            raise ValueError(
                "usemonalb=True needs real.exe's monthly ALBBCK and SNOALB "
                "(gpuwm.core.landuse.monthly_background_albedo and "
                "monthly_snow_albedo); without them landuse_init has no "
                "background albedo to leave in place and no snow albedo "
                "for a snow-covered cell")
        monthly = _surface_field(
            albbck_monthly, shape, "albbck_monthly", np.float32)
        snow_albedo = _surface_field(snoalb, shape, "snoalb", np.float32)
        albbck = np.where(seaice, table_albbck, monthly).astype(np.float32)
        # :1614-1615: a snow-covered cell takes SNOALB outright.
        albedo = np.where(
            snowc > np.float32(0.5), snow_albedo, albbck).astype(np.float32)
    else:
        albbck = table_albbck
        albedo = np.where(
            snowc > np.float32(0.5),
            albbck * (np.float32(1.0) + snow_effect),
            albbck).astype(np.float32)
    emiss = embck.copy()
    if np.any(seaice):
        if fractional_seaice:
            albedo = np.where(
                seaice, xice * albbck + (np.float32(1.0) - xice)
                * np.float32(WATER_ALBEDO), albedo).astype(np.float32)
            emiss = np.where(
                seaice, xice * embck + (np.float32(1.0) - xice)
                * np.float32(0.98), emiss).astype(np.float32)
        else:
            albedo = np.where(seaice, albbck, albedo).astype(np.float32)
            emiss = np.where(seaice, embck, emiss).astype(np.float32)

    def real(value) -> np.ndarray:
        return np.ascontiguousarray(value, dtype=np.float32)

    return LanduseInitialization(
        season=season,
        landmask=real(land),
        xland=real(np.where(land, 1.0, 2.0)),
        lakemask=real(lake),
        ivgtyp=np.ascontiguousarray(ivgtyp, dtype=np.int32),
        isltyp=np.ascontiguousarray(soil, dtype=np.int32),
        snowc=real(snowc),
        pblh=np.zeros(shape, dtype=np.float32),
        ust=np.full(shape, np.float32(1.0e-4), dtype=np.float32),
        mavail=real(mavail), z0=real(z0), znt=real(z0),
        albbck=real(albbck), albedo=real(albedo),
        embck=real(embck), emiss=real(emiss), thc=real(thc),
        with_sea_ice=partial(
            initialize_landuse, lu_index, soil_type=soil_type,
            landmask=landmask, snow=snow, valid_time=valid_time,
            cen_lat=cen_lat, mminlu=mminlu, iswater=iswater, islake=islake,
            isice=isice, isoilwater=isoilwater, isoilice=isoilice,
            fractional_seaice=fractional_seaice, urban_legend=urban_legend,
            soil_temperature=soil_temperature, sst=sst, tbl_dir=tbl_dir,
            usemonalb=usemonalb, albbck_monthly=albbck_monthly,
            snoalb=snoalb))



def monthly_real_field(monthly, valid_time):
    return monthly_interp_to_date(monthly, valid_time.strftime("%Y-%m-%d"))


def _median_along_edge(a, side, radius, xp):
    """Median over ``radius`` columns either way ALONG the edge.

    West/east tables are ``(..., nz, ny, width)``, south/north
    ``(..., nz, width, nx)``; the window is clipped at the ends, and the
    median is that of the columns it holds (the mean of the middle two
    where their number is even).  Rows with no mass are not searched.

    The forecast waits for this at every new boundary interval, so the rows
    are searched on the host's threads, a few MB of windows at a time: one
    thread took 3 s an interval on a 1799 x 1059 x 50 domain at 3 km and
    10 s on 1500 x 1500 x 60 at 1 km, with the card idle.
    """
    axis = a.ndim - 2 if side in ("west", "east") else a.ndim - 1
    last = xp.moveaxis(a, axis, -1)
    n, radius = last.shape[-1], int(radius)
    width = 2 * radius + 1
    result = xp.zeros_like(last)
    rows = xp.any(last > 0, axis=-1)

    def medians(part):
        out = xp.empty_like(part)
        if n >= width:
            windows = xp.lib.stride_tricks.sliding_window_view(part, width, axis=-1)
            out[:, radius:n - radius] = xp.partition(windows, radius, axis=-1)[..., radius]
        for j in (*range(min(radius, n)), *range(max(radius, n - radius), n)):
            held = part[:, max(0, j - radius):j + radius + 1]
            low, high = (held.shape[-1] - 1) // 2, held.shape[-1] // 2
            held = xp.partition(held, sorted({low, high}), axis=-1)
            out[:, j] = 0.5 * (held[:, low] + held[:, high])
        return out

    if bool(rows.any()):
        from gpuwm.ingest.host_parallel import map_ordered
        searched = last[rows]
        block = max(1, 2**22 // (n * width * searched.itemsize))
        parts = [searched[k:k + block] for k in range(0, len(searched), block)]
        result[rows] = xp.concatenate(map_ordered(
            medians, parts, workers=None if xp is np else 1))
    return xp.moveaxis(result, -1, axis)


def _unheld_graupel(get, names, span, xp) -> dict:
    """The two frames of ring graupel mass before the hold, by side, where
    the ring also carries its volume."""
    if _ring_graupel_volume(names) is None:
        return {}
    frames = {}
    for side in ("west", "east", "south", "north"):
        value, tendency = get("qg", side, "value"), get("qg", side, "tendency")
        frames[side] = (xp.maximum(value, 0), xp.maximum(value + tendency * span, 0))
    return frames


def _hold_graupel_volume(get, graupel, name, span, xp) -> None:
    """Graupel volume served at its own frame's density: in each frame the
    volume is cut as its mass was, so the hold cannot make graupel lighter."""
    for side, before in graupel.items():
        value, tendency = get("qg", side, "value"), get("qg", side, "tendency")
        after = (value, value + tendency * span)
        volume, volume_tendency = get(name, side, "value"), get(name, side, "tendency")
        served = tuple(
            xp.where(mass > 0, xp.maximum(own, 0)
                     * (kept / xp.where(mass > 0, mass, 1)), 0)
            for own, kept, mass in zip(
                (volume, volume + volume_tendency * span), after, before))
        volume_tendency[...] = (served[1] - served[0]) / span
        volume[...] = served[0]


def hold_hydrometeor_ring_envelope(get, names, duration, radius, xp) -> int:
    """Serve each ring hydrometeor mass at no more than its stretch's median.

    THE DEFECT IT PREVENTS.  A source's hydrometeor masses ride the root's
    specified ring (:mod:`gpuwm.boundary_fields`), linear in time between
    forcing frames an hour apart.  A convective cell is at a given boundary
    point for minutes: in hourly frames it is there in one frame and gone in
    the next, and the linear interval turned it into a source fixed at that
    point that poured its snow and rain into the domain for the whole hour.
    The relaxation zone resupplied it every step with no updraft under it,
    and the mass streamed downwind as a straight band at full strength from
    the edge.  On the HRRR-forced Toronto 2.25 km parent of 29 Oct 12Z the
    west ring's column-maximum snow ramped from 0.78 to 2.21 g/kg between
    20Z and 21Z at one row and fed a 40-46 dBZ band running 150-250 km due
    east; five to seven such bands stood at fixed latitudes where HRRR and
    MRMS had separate cells.

    THE RULE.  Each of the two frames is served at the smaller of its own
    value and one cap per interval: the median, along the stretch of edge
    around the point (``radius`` columns either way,
    ``RunConfig.lbc_hydrometeor_envelope_km``, default
    :data:`RING_CELL_SCALE_M`, a convective cell's diameter; 0 skips this
    function and serves the linear table), of the two frames' mean.  The ring
    is linear in time between the two capped frames.  A cloud deck or a snow
    band that covers most of the stretch comes in, clear columns and all,
    and changes over the hour as the source's does.  A cell that covers less
    than half of it, which the frames cannot place between their times, is
    not served.  No mass is added: the served value is never above the
    source's.

    The rule this replaced (3.0.2 to 3.0.15) served the smaller frame eroded
    by the minimum over the same stretch, with zero tendency.  One clear
    column within 12.5 km, or one clear hour, then emptied a point, and
    natural cloud has such columns nearly everywhere: a winter stratus
    domain over the Ohio Valley (3 km, HRRR hourly, 10 Dec 2025 14Z) was fed
    10% of the source's cloud water and 24% of its cloud ice over four
    hours, and 0.4% of the cloud water on the inflow side.

    Each paired number moment is scaled as its mass is in the same frame, so
    the ring's particle sizes stay the ones the cold start gave.

    ``get(name, side, item)`` returns the writable served table
    (``item`` ``"value"`` or ``"tendency"``, the value at the interval
    start, coupled as the ring stores it); ``names`` is the interval's field
    inventory and ``duration`` its length in seconds.  The served tables
    are rewritten in place, so the host tables, the prepared cache and its
    digests are untouched.  Returns the number of masses held.
    """
    from gpuwm.boundary_fields import BOUNDARY_HYDROMETEOR_MASSES
    from gpuwm.ingest.handover_numbers import PAIRED_NUMBER_OF_MASS

    duration = float(duration)
    if not (np.isfinite(duration) and duration > 0.0):
        return 0
    names = set(names)
    span = np.float32(duration)
    graupel = _unheld_graupel(get, names, span, xp)
    held = 0
    for mass in BOUNDARY_HYDROMETEOR_MASSES:
        if mass not in names:
            continue
        number = PAIRED_NUMBER_OF_MASS.get(mass)
        if number not in names:
            number = None
        for side in ("west", "east", "south", "north"):
            value, tendency = get(mass, side, "value"), get(mass, side, "tendency")
            frames = (xp.maximum(value, 0), xp.maximum(value + tendency * span, 0))
            cap = _median_along_edge(
                0.5 * (frames[0].astype(xp.float64) + frames[1]), side, radius,
                xp).astype(value.dtype)
            served = tuple(xp.minimum(frame, cap) for frame in frames)
            if number is not None:
                n_value = get(number, side, "value")
                n_tendency = get(number, side, "tendency")
                numbers = (n_value, n_value + n_tendency * span)
                n_served = tuple(
                    xp.where(frame > 0, xp.maximum(count, 0)
                             * (kept / xp.where(frame > 0, frame, 1)), 0)
                    for count, kept, frame in zip(numbers, served, frames))
                n_tendency[...] = (n_served[1] - n_served[0]) / span
                n_value[...] = n_served[0]
            tendency[...] = (served[1] - served[0]) / span
            value[...] = served[0]
        held += 1
    _hold_graupel_volume(get, graupel, _ring_graupel_volume(names), span, xp)
    return held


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
    numerator = np.where(valid, values, 0.0).astype(np.float64)
    denominator = np.asarray(valid, dtype=np.float64)

    def one_axis(num, den, width, axis):
        if axis == 1:
            num, den = num.T.copy(), den.T.copy()
        n = num.shape[0]
        # A source cell NARROWER than one target cell along this axis has
        # nothing to average: the window is the cell itself.  Clamped
        # rather than refused because the two axes are independent -- a
        # source can be coarser in latitude and finer in longitude than
        # the target, and that is one legitimate window per axis, not an
        # error.  Without the clamp the half-width goes negative and the
        # cumulative-sum window inverts, which silently returns negative
        # "means".
        half = (max(float(width), 1.0) - 1.0) / 2.0
        core = int(np.floor(half))
        edge = half - core
        cum_n = np.concatenate(
            [np.zeros((1,) + num.shape[1:]), np.cumsum(num, axis=0)])
        cum_d = np.concatenate(
            [np.zeros((1,) + den.shape[1:]), np.cumsum(den, axis=0)])
        index = np.arange(n)
        low = np.clip(index - core, 0, n)
        high = np.clip(index + core + 1, 0, n)
        out_n = cum_n[high] - cum_n[low]
        out_d = cum_d[high] - cum_d[low]
        if edge > 0.0:
            for offset in (-(core + 1), core + 1):
                neighbour = index + offset
                inside = (neighbour >= 0) & (neighbour < n)
                clipped = np.clip(neighbour, 0, n - 1)
                out_n = out_n + edge * np.where(
                    inside[:, None], num[clipped], 0.0)
                out_d = out_d + edge * np.where(
                    inside[:, None], den[clipped], 0.0)
        if axis == 1:
            return out_n.T.copy(), out_d.T.copy()
        return out_n, out_d

    numerator, denominator = one_axis(numerator, denominator, width_y, 0)
    numerator, denominator = one_axis(numerator, denominator, width_x, 1)
    return np.where(denominator > 1e-9,
                    numerator / np.maximum(denominator, 1e-30), np.nan)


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

    safe_span = np.where(active, span_cell, 1.0)
    span_target = smcmax - smcdry
    result = np.array(values, copy=True)
    per_layer = {}
    clipped_dry = clipped_wet = 0
    for layer in range(values.shape[0]):
        ratio = (values[layer] - smcdry_cell) / safe_span
        below = active & (ratio < 0.0)
        above = active & (ratio > 1.0)
        clipped_dry += int(np.count_nonzero(below))
        clipped_wet += int(np.count_nonzero(above))
        ratio = np.clip(np.where(active, ratio, 0.0), 0.0, 1.0)
        rebuilt = smcdry + ratio * span_target
        result[layer] = np.where(active, rebuilt, values[layer])
        delta = result[layer][active] - values[layer][active]
        per_layer[f"SMOIS_L{layer + 1}"] = {
            "mean_abs_change": float(np.abs(delta).mean()),
            "max_abs_change": float(np.abs(delta).max()),
            "sratio_mean": float(ratio[active].mean()),
            "sratio_clipped_dry": int(np.count_nonzero(below)),
            "sratio_clipped_saturated": int(np.count_nonzero(above)),
        }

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
    thickness = (NOAH_DEFAULT_LAYER_THICKNESS_M if layer_thickness_m is None
                 else np.asarray(layer_thickness_m, dtype=np.float64))
    change = None
    if thickness.size == values.shape[0] and values.shape[0] > 0:
        cells = max(int(np.count_nonzero(active)), 1)
        before = float(np.einsum("l,lij->ij", thickness, values)[active].sum())
        after = float(np.einsum("l,lij->ij", thickness, result)[active].sum())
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
    anomaly = np.where(active, deep - cell_mean, 0.0)
    result = np.array(values, copy=True)
    per_layer = {}
    for layer in range(values.shape[0]):
        weight = float(midpoints[layer]) / DEEP_SOIL_BOUNDARY_DEPTH_M
        increment = weight * anomaly
        result[layer] = np.where(active, values[layer] + increment,
                                 values[layer])
        per_layer[f"TSLB_L{layer + 1}"] = {
            "weight": weight,
            "rms_change_k": float(np.sqrt((increment[active] ** 2).mean())),
            "max_abs_change_k": float(np.abs(increment[active]).max()),
        }
    receipt.update({
        "applied": True,
        "cells": int(np.count_nonzero(active)),
        "deep_anomaly_std_k": float(anomaly[active].std()),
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


def onto(share, thickness, latitude, longitude):
    """``(share, thickness, found)`` at the given places, from the analysis cells around them that hold ice.

    The four around a place, weighted by nearness; where none of them has ice, the nearest of the sixteen around it.
    Open water beside the ice does not thin it: the source has drawn that edge already, on its own finer grid.
    """
    rows, columns = share.shape
    step = 360.0 / columns
    y = (90.0 - np.asarray(latitude, dtype=np.float64)) / step
    x = (np.asarray(longitude, dtype=np.float64) % 360.0) / step
    y0, x0 = np.floor(y).astype(np.int64), np.floor(x).astype(np.int64)
    total, near = np.zeros(y.shape), np.full(y.shape, np.inf)
    sums, nearest = [np.zeros(y.shape) for _ in range(2)], [np.zeros(y.shape) for _ in range(2)]
    ice = np.isfinite(share) & (share > 0.0) & (share <= 1.0)
    for dy in range(-1, 3):
        for dx in range(-1, 3):
            j, i = np.clip(y0 + dy, 0, rows - 1), (x0 + dx) % columns
            has = ice[j, i]
            weight = np.where(has, np.maximum(1.0 - np.abs(y - y0 - dy), 0.0)
                              * np.maximum(1.0 - np.abs(x - x0 - dx), 0.0), 0.0)
            far = np.where(has, np.hypot(y - y0 - dy, (x - x0 - dx) * np.cos(np.radians(latitude))), np.inf)
            closer = far < near
            near = np.minimum(near, far)
            total += weight
            for k, values in enumerate((share, thickness)):
                here = np.nan_to_num(values[j, i])
                sums[k] += weight * here
                nearest[k] = np.where(closer, here, nearest[k])
    inside = total > 1e-6
    out = [np.where(inside, s / np.where(inside, total, 1.0), n) for s, n in zip(sums, nearest)]
    return out[0], out[1], np.isfinite(near)


# ---------------------------------------- points of a target in a source's window (gpuwm/ingest/hrrr.py)

def window_cells(global_x, global_y, i_start, j_start, nx, ny, whole):
    ix = np.floor(global_x).astype(np.int64) - i_start
    iy = np.floor(global_y).astype(np.int64) - j_start
    global_ix, global_iy = np.floor(global_x).astype(np.int64), np.floor(global_y).astype(np.int64)
    if whole:
        for index, limit in ((ix, nx), (iy, ny)):
            np.subtract(index, 1, out=index, where=index >= limit - 1)
        global_ix, global_iy = ix + i_start, iy + j_start
    x, y = global_x - i_start, global_y - j_start
    near = (np.floor(global_x + 0.5).astype(np.int64) - i_start, np.floor(global_y + 0.5).astype(np.int64) - j_start)
    fx = np.asarray((x + i_start) - global_ix, dtype=np.float32)
    fy = np.asarray((y + j_start) - global_iy, dtype=np.float32)
    leaves = ((ix - 1 < 0) | (ix + 2 > nx - 1) | (iy - 1 < 0) | (iy + 2 > ny - 1))
    return x, y, ix, iy, *near, fx, fy, leaves


def snap_lattice(global_x, global_y, shift, origin, last):
    rows, cols = np.indices(global_x.shape, dtype=np.float64)
    exact_x, exact_y = cols + shift[0] + origin[0], rows + shift[1] + origin[1]
    distance = float(max(np.abs(exact_x - global_x).max(), np.abs(exact_y - global_y).max()))
    return np.clip(exact_x, 0.0, float(last[0])), np.clip(exact_y, 0.0, float(last[1])), distance


def wind_angle(longitude, standard, factor):
    difference = standard - longitude
    difference = np.where(difference > 180.0, difference - 360.0, difference)
    difference = np.where(difference < -180.0, difference + 360.0, difference)
    alpha = factor * difference
    return np.sin(alpha), np.cos(alpha)


# ------------------------------------------------- snow under a grid's cells (gpuwm/ingest/snow_analysis.py)

def cell_spacing(lat, lon):
    p1, p2 = np.radians(lat[:, :-1]), np.radians(lat[:, 1:])
    dl = np.radians(lon[:, 1:] - lon[:, :-1])
    cosine = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
    return float(np.median(6371000.0 * host_libm.arccos(np.clip(cosine, -1.0, 1.0))))


def footprint_cells(lat, lon, raster, spacing_m):
    x0, y0, rx, ry = raster
    lon = ((np.asarray(lon, dtype=np.float64) + 180.0) % 360.0) - 180.0
    col = np.rint((lon - x0) / rx).astype(np.int64)
    row = np.rint((y0 - lat) / ry).astype(np.int64)
    px = math.radians(rx) * 6371000.0 * np.maximum(np.cos(np.radians(lat)), 0.05)
    return row, col, np.floor(spacing_m / (2.0 * px)).astype(np.int64)


def snow_carry(water, depth, melt, fresh, fresh_depth, found, rules):
    light, heavy, divisor, factor = rules
    old_water = np.maximum(np.nan_to_num(np.asarray(water, dtype=np.float64)), 0.0)
    old_depth = np.maximum(np.nan_to_num(np.asarray(depth, dtype=np.float64)), 0.0)
    melt, fresh, fresh_depth = (np.where(found, field, 0.0).astype(np.float64) for field in (melt, fresh, fresh_depth))
    left = np.maximum(old_water - melt, 0.0)
    new_water = left + fresh
    new_depth = old_depth * left / np.where(old_water > 0.0, old_water, 1.0) + fresh_depth
    changed = np.isfinite(water) & (new_water != old_water)
    new_depth = np.where(new_depth > 0.0, np.clip(new_depth, new_water / heavy, new_water / light),
                         new_water / divisor * factor)
    counts = (int(np.count_nonzero(np.isfinite(water))), int(np.count_nonzero(changed & (left < old_water))),
              int(np.count_nonzero(changed & (old_water > 0.0) & (new_water <= 0.0))),
              int(np.count_nonzero(changed & (fresh > 0.0))))
    sums = float((old_water - left).sum()), float(np.where(np.isfinite(water), fresh, 0.0).sum())
    return np.where(changed, new_water, water), np.where(changed, new_depth, depth), counts, sums


# ------------------------------------------------- per-cell rules of a start's surface

def face_slopes(terrain, dx, dy, msfu=None, msfv=None):    # gpuwm/acoustic_adaptation.py
    h = np.asarray(terrain, dtype=np.float64)
    ny, nx = h.shape
    across_x = np.gradient(h, float(dx), axis=1) if nx > 1 else np.zeros_like(h)
    across_y = np.gradient(h, float(dy), axis=0) if ny > 1 else np.zeros_like(h)
    slope_x = slope_y = None
    if nx > 1:
        slope_x = np.hypot(np.diff(h, axis=1) / float(dx), 0.5 * (across_y[:, 1:] + across_y[:, :-1]))
        if msfu is not None:
            slope_x = slope_x * np.asarray(msfu, dtype=np.float64)[:, 1:-1]
    if ny > 1:
        slope_y = np.hypot(np.diff(h, axis=0) / float(dy), 0.5 * (across_x[1:, :] + across_x[:-1, :]))
        if msfv is not None:
            slope_y = slope_y * np.asarray(msfv, dtype=np.float64)[1:-1, :]
    return slope_x, slope_y


def height_lapse(ter, toposoil, terrestrial):    # gpuwm/ingest/soil.py
    difference = ter - toposoil
    usable = terrestrial & (toposoil >= -1000.0) & (toposoil <= 10000.0) & (np.abs(difference) <= 3000.0)
    return np.where(usable, -0.0065 * difference, 0.0)


def put_on_unit_range(moisture, land, lowest, highest):
    finite = np.isfinite(moisture)
    outside = finite & ((moisture < 0.0) | (moisture > 1.0))
    counted = outside if land is None else outside & np.broadcast_to(np.asarray(land, dtype=bool), moisture.shape)
    beyond = counted & ((moisture < lowest) | (moisture > highest))
    extremes = (float(np.min(moisture[beyond])), float(np.max(moisture[beyond]))) if beyond.any() else (np.inf, -np.inf)
    exceedance = float(np.max(np.where(counted, np.maximum(-moisture, moisture - 1.0), 0.0)))
    return (np.where(outside, np.clip(moisture, 0.0, 1.0), moisture), int(outside.sum()), int(counted.sum()),
            int(beyond.sum()), *extremes, exceedance)


def moisture_floor(soil_m, pre_clip, categories, terrestrial, table, constant):
    in_table = (np.isfinite(categories) & (categories == np.floor(categories))
                & (categories >= 1) & (categories <= len(table)))
    smcdry = table[np.where(in_table, categories, 1).astype(np.int64) - 1]
    floor = np.where(in_table & (smcdry > 0.0), smcdry, constant)
    usable = np.asarray(terrestrial, dtype=bool)
    needs = usable[None, ...] & (soil_m < np.where(usable, floor, 0.0))
    categorical = in_table & (smcdry > 0.0)
    result, rows = np.array(soil_m, copy=True), []
    for level in range(soil_m.shape[0]):
        mask = needs[level]
        if not mask.any():
            rows.append((0, 0))
            continue
        rows.append((int(mask.sum()), int((mask & ~categorical).sum()), float(np.min(pre_clip[level][mask])),
                     float(np.min(floor[mask])), float(np.max(floor[mask]))))
        result[level][mask] = floor[mask]
    return result, rows


def analysed_snow(swe, depth, covered, snow, snowh, divisor, factor):    # gpuwm/ingest/snow_analysis.py
    new_swe = np.maximum(np.nan_to_num(swe), 0.0)
    new_depth = np.where(new_swe > 0.0, np.maximum(np.nan_to_num(depth), 0.0), 0.0)
    thin = (new_swe > 0.0) & (new_depth * 1000.0 < new_swe)
    new_depth = np.where(thin, new_swe / divisor * factor, new_depth)
    dense = covered & (new_depth > 0.05)
    return (new_swe, new_depth, np.where(covered, new_swe, snow), np.where(covered, new_depth, snowh),
            float(snow[covered].mean()), float(new_swe[covered].mean()), int(np.count_nonzero(thin & covered)),
            int(dense.sum()), float(np.median(new_swe[dense] / new_depth[dense])))


def replay_within(stored, regen, unit):    # gpuwm/native_wrf_contract.py
    scale = np.maximum(np.abs(stored), np.abs(regen))
    if unit:
        scale = np.maximum(1.0, scale)
    tol = 16.0 * np.spacing(scale)
    d = np.abs(stored - regen)
    return (bool(np.all(d <= tol)), bool(np.all(np.abs(stored + regen) <= tol)), float(d.max()),
            int(np.count_nonzero(d)))


# The child of an archived parent and the winds of its boundary tables (tests/test_child_columns_native.py).


def rebalance_to_child_terrain(*, theta, mu, qv, coord, p_top: float,
                               terrain_interpolated, terrain_child,
                               base_temp: float, hypsometric_opt: int
                               ) -> RebalancedColumns:

    from gpuwm.ingest.real import _make_real_base_serial
    from gpuwm.offline_child_geography import ChildGeographyError, RebalancedColumns

    theta = np.asarray(theta, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    qv = np.asarray(qv, dtype=np.float64)
    nz = int(coord.dnw.size)
    if theta.shape[0] != nz or qv.shape != theta.shape:
        raise ChildGeographyError(
            f"rebalance needs theta and qv on the child's {nz} levels, got "
            f"{theta.shape} and {qv.shape}")
    if nz < 2:
        raise ChildGeographyError(
            "rebalance needs at least two levels for its surface pressure")
    fine = _make_real_base_serial(coord, terrain_child, float(p_top),
                                  float(base_temp), int(hypsometric_opt))
    interp = _make_real_base_serial(coord, terrain_interpolated,
                                    float(p_top), float(base_temp),
                                    int(hypsometric_opt))
    shift = fine.thb - interp.thb
    theta_new = theta + shift
    mub = fine.mub
    rd, p1000, t0 = c.RD, c.P0, c.T0
    cvpm = -c.CV / c.CP
    rvovrd = float(c.RVOVRD)
    c1f, c2f = coord.c1f, coord.c2f
    p = np.empty_like(theta_new)
    alt = np.empty_like(theta_new)

    def inverse_density(h):
        return ((rd / p1000) * (theta_new[h] + t0)
                * (1.0 + rvovrd * qv[h])
                * pm.power((p[h] + fine.pb[h]) / p1000, cvpm))

    top = nz - 1
    qvf1 = 0.5 * (qv[top] + qv[top])
    qvf2 = 1.0 / (1.0 + qvf1)
    qvf1 = qvf1 * qvf2
    p[top] = (-0.5 * ((c1f[nz] * mu) + qvf1 * (c1f[nz] * mub + c2f[nz]))
              / coord.rdnw[top] / qvf2)
    alt[top] = inverse_density(top)
    for h in range(nz - 2, -1, -1):
        qvf1 = 0.5 * (qv[h] + qv[h + 1])
        qvf2 = 1.0 / (1.0 + qvf1)
        qvf1 = qvf1 * qvf2
        p[h] = p[h + 1] - (((c1f[h + 1] * mu)
                            + qvf1 * (c1f[h + 1] * mub + c2f[h + 1]))
                           / qvf2 / coord.rdn[h + 1])
        alt[h] = inverse_density(h)
    al = alt - fine.alb
    ph = np.zeros((nz + 1,) + theta_new.shape[1:], dtype=np.float64)
    if int(hypsometric_opt) == 1:
        for f in range(1, nz + 1):
            h = f - 1
            ph[f] = ph[f - 1] - coord.dnw[h] * (
                ((coord.c1h[h] * mub + coord.c2h[h]) + coord.c1h[h] * mu)
                * al[h] + (coord.c1h[h] * mu) * fine.alb[h])
    elif int(hypsometric_opt) == 2:
        total = np.empty_like(ph)
        total[0] = fine.phb[0]
        column = mub + mu
        for f in range(1, nz + 1):
            pfu = coord.c3f[f] * column + coord.c4f[f] + float(p_top)
            pfd = coord.c3f[f - 1] * column + coord.c4f[f - 1] + float(p_top)
            phm = coord.c3h[f - 1] * column + coord.c4h[f - 1] + float(p_top)
            total[f] = total[f - 1] + alt[f - 1] * phm * pm.log(pfd / pfu)
        ph = total - fine.phb
    else:
        raise ChildGeographyError(
            f"hypsometric_opt must be 1 or 2, got {hypsometric_opt}")
    ph0 = ph + fine.phb
    z0 = ph0[0] / c.G
    z1 = 0.5 * (ph0[0] + ph0[1]) / c.G
    z2 = 0.5 * (ph0[1] + ph0[2]) / c.G
    w1 = (z0 - z2) / (z1 - z2)
    w2 = 1.0 - w1
    psfc = w1 * (p[0] + fine.pb[0]) + w2 * (p[1] + fine.pb[1])
    return RebalancedColumns(base=fine, theta=theta_new, p=p, ph=ph,
                             alt=alt, psfc=psfc, theta_shift=shift)


def base_from_columns(mub, pb, phb, coord, p_top, cfg):    # gpuwm/offline_child.py, _base_from_interpolated_initial
    delta_phi = phb[1:] - phb[:-1]
    if cfg.hypsometric_opt == 1:
        denominator = (-coord.dnw[:, None, None]
                       * (coord.c1h[:, None, None] * mub[None]
                          + coord.c2h[:, None, None]))
    elif cfg.hypsometric_opt == 2:
        pfu = (coord.c3f[1:, None, None] * mub[None]
               + coord.c4f[1:, None, None] + p_top)
        pfd = (coord.c3f[:-1, None, None] * mub[None]
               + coord.c4f[:-1, None, None] + p_top)
        phm = (coord.c3h[:, None, None] * mub[None]
               + coord.c4h[:, None, None] + p_top)
        denominator = phm * pm.log(pfd / pfu)
    else:
        raise ValueError(
            f"unsupported hypsometric_opt={cfg.hypsometric_opt}")
    if np.any(denominator <= 0.0):
        raise ValueError(
            "interpolated parent base has non-positive hydrostatic increments")
    alb = delta_phi / denominator
    if not np.isfinite(alb).all() or np.any(alb <= 0.0):
        raise ValueError(
            "interpolated parent PHB/PB imply invalid base inverse density")
    thb = alb * pb / (c.RD * pm.power(pb / c.P0, c.RCP))
    if not np.isfinite(thb).all() or np.any(thb <= 0.0):
        raise ValueError(
            "interpolated parent base implies invalid base potential temperature")
    return alb, thb


def couple_boundary_frame(coeffs, fields, microphysics, child_cfg):    # gpuwm/offline_child.py
    from gpuwm.offline_child import _edge_pinned, mu_at_u_faces, mu_at_v_faces
    def column(name):
        return np.asarray(coeffs[name], dtype=np.float64)[:, None, None]

    c1h, c2h, c1f, c2f = (column(name) for name in ("c1h", "c2h",
                                                    "c1f", "c2f"))
    mu = np.asarray(fields["MU"], dtype=np.float64)
    total = np.asarray(fields["MUB"], dtype=np.float64) + mu
    mux = _edge_pinned(np.asarray(mu_at_u_faces(total), dtype=np.float64),
                       total, axis=1)
    muy = _edge_pinned(np.asarray(mu_at_v_faces(total), dtype=np.float64),
                       total, axis=0)
    chm = c1h * total[None] + c2h
    chf = c1f * total[None] + c2f

    def host(name):
        return np.asarray(fields[name], dtype=np.float64)

    coupled = {
        "u": (c1h * mux[None] + c2h) * host("U") / host("MAPFAC_U")[None],
        "v": (c1h * muy[None] + c2h) * host("V") / host("MAPFAC_V")[None],
        "w": chf * host("W") / host("MAPFAC_M")[None],
        "theta": chm * host("THM" if getattr(child_cfg, "use_theta_m", 0) else "T"),
        "phi": chf * host("PH"),
        "mu": mu[None],
    }
    coupled.update({name: chm * np.asarray(value, dtype=np.float64)
                    for name, value in microphysics.items()})
    out = ({name: np.ascontiguousarray(value, dtype=np.float32)
                            for name, value in coupled.items()})
    return out


def _strongest(speed, heights, crest_height):

    speed = np.asarray(speed, dtype=np.float64)
    heights = np.asarray(heights, dtype=np.float64)
    from gpuwm.terrain_clock import crest_band
    band = crest_band(heights, crest_height)
    masked = np.where(band & np.isfinite(speed), speed, -np.inf)
    index = int(np.argmax(masked))
    value = float(masked.flat[index])
    if not math.isfinite(value):
        return None
    return value, float(heights.flat[index])


def _face_mass(mu, low):

    inner = 0.5 * (mu[:, :-1] + mu[:, 1:])
    if low:
        return np.concatenate([mu[:, :1], inner], axis=1)
    return np.concatenate([inner, mu[:, -1:]], axis=1)


def _row_mass(mu):

    inner = 0.5 * (mu[:-1] + mu[1:])
    return np.concatenate([mu[:1], inner, mu[-1:]], axis=0)


def side_winds(self, fields, side, offset):
    from gpuwm.terrain_clock import mass_heights

    geo = self.geometry

    def value(name):
        part = getattr(fields[name], side)
        array = np.asarray((np.asarray(part.value, np.float64) + float(offset) * np.asarray(part.tendency, np.float64)),
                           dtype=np.float64).reshape(part.value.shape)
        if side == "east":
            array = array[..., ::-1]
        elif side == "north":
            array = array[..., ::-1, :]
        return array

    across_x = side in ("west", "east")
    low = side in ("west", "south")
    # A south or north slab is an x-side slab with the two horizontal
    # axes exchanged, v and u trading places, and msfv and msfu.
    normal = value("u" if across_x else "v")
    along = value("v" if across_x else "u")
    mu = value("mu")[0]
    phi = value("phi") if "phi" in fields else None
    mub = np.asarray(geo.mub, dtype=np.float64)
    phb = np.asarray(geo.phb, dtype=np.float64)
    msf_normal = geo.msfu if across_x else geo.msfv
    msf_along = geo.msfv if across_x else geo.msfu
    if not across_x:
        normal = np.swapaxes(normal, -1, -2)
        along = np.swapaxes(along, -1, -2)
        mu = mu.T
        phi = None if phi is None else np.swapaxes(phi, -1, -2)
        mub = mub.T
        phb = np.swapaxes(phb, -1, -2)
        msf_normal = None if msf_normal is None else np.asarray(
            msf_normal).T
        msf_along = None if msf_along is None else np.asarray(
            msf_along).T
    w = mu.shape[-1]
    columns = slice(0, w) if low else slice(mub.shape[-1] - w, None)
    faces = (slice(0, w) if low
             else slice(mub.shape[-1] + 1 - w, None))
    total = mub[:, columns] + mu
    c1h = np.asarray(geo.c1h, dtype=np.float64)[:, None, None]
    c2h = np.asarray(geo.c2h, dtype=np.float64)[:, None, None]
    normal = normal / (c1h * _face_mass(total, low)[None] + c2h)
    along = along / (c1h * _row_mass(total)[None] + c2h)
    if msf_normal is not None:
        normal = normal * np.asarray(msf_normal,
                                     dtype=np.float64)[:, faces][None]
    if msf_along is not None:
        along = along * np.asarray(msf_along,
                                   dtype=np.float64)[:, columns][None]
    if phi is not None:
        c1f = np.asarray(geo.c1f, dtype=np.float64)[:, None, None]
        c2f = np.asarray(geo.c2f, dtype=np.float64)[:, None, None]
        weight = c1f * total[None] + c2f
        # The top full level carries no column mass (c1f = c2f = 0), so
        # its coupled perturbation is zero and says nothing: the base
        # geopotential stands there.
        php = np.divide(phi, weight, out=np.zeros_like(phi),
                        where=weight != 0.0)
    else:
        php = 0.0
    heights = mass_heights(phb[:, :, columns] + php)
    # Mass cells with both of their faces in the slab: all but the one
    # next to the interior.
    cells = slice(0, w - 1) if low else slice(1, w)
    normal = 0.5 * (normal[..., :-1] + normal[..., 1:])
    along = 0.5 * (along[..., :-1, cells] + along[..., 1:, cells])
    # Domain indices of the cells: the slab's rows run along the side
    # (rows of the domain on west and east, its columns on south and
    # north), its cells inward from the domain's edge.
    rows = np.arange(normal.shape[-2])
    span = int(mub.shape[-1])
    inward = (np.arange(0, w - 1) if low
              else np.arange(span - w + 1, span))
    along_idx, in_idx = np.meshgrid(rows, inward, indexing="ij")
    if across_x:
        jj, ii = along_idx, in_idx
    else:
        jj, ii = in_idx, along_idx
    return normal, along, heights[..., cells], jj, ii


def interp_mask_columns(cfld, ci, dx, cj, dy, parent_lu, child_lu, flag_category, child_land=None, parent_land=None,
                        child_lake=None, parent_water=None):    # gpuwm/core/nest_interp.py, interp_mask_field
    # WRF evaluates dx/dy and the whole 4-point form in REAL (FP32).  The
    # offsets are exact either way (small integers over a small integer,
    # one correctly-rounded divide), but the products are NOT, so a
    # float32 field is interpolated in float32, in WRF's operand order.
    work = (cfld.dtype if cfld.dtype.kind == "f" and cfld.dtype.itemsize >= 4
            else np.dtype(np.float64))
    one = work.type(1.0)
    jj = cj[:, None]
    ii = ci[None, :]
    wx = dx.astype(work)[None, :]
    wy = dy.astype(work)[:, None]

    def corners(field):
        return (field[..., jj, ii], field[..., jj, ii + 1],
                field[..., jj + 1, ii], field[..., jj + 1, ii + 1])

    f00, f10, f01, f11 = (part.astype(work, copy=False)
                          for part in corners(cfld))
    bilinear = ((one - wx) * ((one - wy) * f00 + wy * f01)
                + wx * ((one - wy) * f10 + wy * f11))

    flag = int(flag_category)
    m00, m10, m01, m11 = (np.rint(part).astype(np.int64) == flag
                          for part in corners(parent_lu))
    if child_land is not None:
        m00, m10, m01, m11 = (
            part | (child_land & ~land) for part, land
            in zip((m00, m10, m01, m11), corners(parent_land)))
    child_is_flag = np.rint(child_lu).astype(np.int64) == flag
    if child_lake is not None:
        w00, w10, w01, w11 = corners(parent_water)
        lake = child_lake & (w00 | w10 | w01 | w11)
        m00, m10, m01, m11 = (
            np.where(lake, water, part) for part, water
            in zip((m00, m10, m01, m11), (w00, w10, w01, w11)))
        child_is_flag = child_is_flag | lake

    in_flag = m00.astype(np.int64) + m10 + m01 + m11
    all_flag = in_flag == 4
    all_other = in_flag == 0
    uniform = all_flag | all_other
    # "All four corners are the child's own class" collapses to comparing
    # the child's class against the (single) coarse class of a uniform cell.
    same_class = uniform & (child_is_flag == all_flag)
    opposite_class = uniform & ~same_class
    mixed = ~uniform

    # Branch 2: mean over the corners whose class matches the child's.  A
    # mixed cell always has at least one of each class, so the divisor is
    # never zero -- the WRF loop relies on the same fact.
    keep = [np.where(child_is_flag, part, ~part)
            for part in (m00, m10, m01, m11)]
    tally = (keep[0].astype(np.int64) + keep[1] + keep[2] + keep[3]
             ).astype(work)
    zero = work.type(0.0)
    total = np.zeros(bilinear.shape, dtype=work)
    for part, corner in zip(keep, (f00, f10, f01, f11)):
        total = total + np.where(part, corner, zero)
    averaged = total / np.where(tally > zero, tally, work.type(1.0))

    nfld = np.where(mixed, averaged, bilinear).astype(cfld.dtype, copy=False)
    counts = {
        "cells": int(child_lu.size),
        "child_flag_class_cells": int(np.count_nonzero(child_is_flag)),
        "same_class_bilinear": int(np.count_nonzero(same_class)),
        "class_matched_average": int(np.count_nonzero(mixed)),
        "opposite_class_bilinear": int(np.count_nonzero(opposite_class)),
    }
    return nfld, counts


# gpuwm/terrain_clock.py, SnapshotWinds
def forcing_column_band(self, tops):

    from gpuwm.ingest.horiz import source_coordinate_transform
    from gpuwm.terrain_clock import _axis_window, _boundary_when, _brackets, _longitude_window

    tops = np.asarray(tops, dtype=np.float64)
    best = np.full(tops.shape, -np.inf)
    for snapshot in self.snapshots:
        u, v, z, soil = _snapshot_wind_fields(snapshot)
        transform, projected = source_coordinate_transform(snapshot)
        y, x = transform(np.asarray(self.latitude, dtype=np.float64),
                         np.asarray(self.longitude, dtype=np.float64))
        y = np.asarray(y, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        axis_y = np.asarray(snapshot.latitude, dtype=np.float64)
        axis_x = np.asarray(snapshot.longitude, dtype=np.float64)
        rows = _axis_window(axis_y, y)
        cols = (_axis_window(axis_x, x) if projected
                else _longitude_window(axis_x, x))
        if rows.size == 0 or cols.size == 0:
            continue
        jy = _brackets(axis_y[rows], y, wrap=False)
        ix = _brackets(axis_x[cols], x, wrap=not projected)
        order = np.argsort(-np.asarray(snapshot.levels_hpa,
                                       dtype=np.float64))

        def cut(field):
            field = np.asarray(field, dtype=np.float64)
            return field[order][:, rows][:, :, cols]
        speed = np.hypot(cut(u), cut(v))
        heights = cut(z)
        if soil is not None:
            ground = soil[rows][:, cols]
            speed = np.where(heights >= ground[None], speed, np.nan)
        source_top = np.full(speed.shape[1:], -np.inf)
        for a in jy:
            for b in ix:
                np.maximum.at(source_top, (a.ravel(), b.ravel()),
                              tops.ravel())
        under = heights[:-1] < source_top[None]
        band = np.concatenate(
            [np.ones((1,) + source_top.shape, dtype=bool), under],
            axis=0)
        column = np.where(band & np.isfinite(speed), speed,
                          -np.inf).max(axis=0)
        for a in jy:
            for b in ix:
                best = np.maximum(best, column[a, b])
    return np.where(np.isfinite(best), best, np.nan)


def forcing_strongest(self, crest_height):
    from gpuwm.ingest.horiz import source_coordinate_transform
    from gpuwm.terrain_clock import _axis_window, _boundary_when, _brackets, _longitude_window

    best = None
    for snapshot in self.snapshots:
        u, v, z, soil = _snapshot_wind_fields(snapshot)
        transform, projected = source_coordinate_transform(snapshot)
        y, x = transform(np.asarray(self.latitude, dtype=np.float64),
                         np.asarray(self.longitude, dtype=np.float64))
        y = np.asarray(y, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        axis_y = np.asarray(snapshot.latitude, dtype=np.float64)
        axis_x = np.asarray(snapshot.longitude, dtype=np.float64)
        rows = _axis_window(axis_y, y)
        cols = (_axis_window(axis_x, x) if projected
                else _longitude_window(axis_x, x))
        if rows.size == 0 or cols.size == 0:
            continue
        order = np.argsort(-np.asarray(snapshot.levels_hpa,
                                       dtype=np.float64))

        def cut(field):
            field = np.asarray(field, dtype=np.float64)
            return field[order][:, rows][:, :, cols]
        speed = np.hypot(cut(u), cut(v))
        heights = cut(z)
        if soil is not None:
            ground = soil[rows][:, cols]
            speed = np.where(heights >= ground[None], speed, np.nan)
        found = _strongest(speed, heights, crest_height)
        if found is None:
            continue
        seconds = (snapshot.valid_time - self.start_time).total_seconds()
        when = "start" if seconds <= 0 else _boundary_when(seconds)
        if best is None or found[0] > best[0]:
            best = (found[0], found[1], when)
    return best


def _snapshot_wind_fields(snapshot):

    fields = snapshot.fields
    missing = [name for name in ("U", "V") if name not in fields]
    if "Z" not in fields and "HGT" not in fields:
        missing.append("Z (or HGT)")
    if missing:
        raise ValueError(
            "terrain clock: the decoded forcing at "
            f"{getattr(snapshot, 'valid_time', '?')} carries no "
            f"{', '.join(missing)} on its pressure levels, so the crest-level "
            "wind that caps the step over steep ground cannot be read")
    if "Z" in fields:
        heights = np.asarray(fields["Z"], dtype=np.float64) / _G
    else:
        heights = np.asarray(fields["HGT"], dtype=np.float64)
    ground = None
    if "SOILGEO" in fields:
        ground = np.asarray(fields["SOILGEO"], dtype=np.float64) / _G
    elif "SOILHGT" in fields:
        ground = np.asarray(fields["SOILHGT"], dtype=np.float64)
    return fields["U"], fields["V"], heights, ground


# gpuwm/static/highres.py, _nearest_donors
def nearest_donors(valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

    valid = np.asarray(valid, dtype=bool)
    if valid.ndim != 2 or not valid.any():
        raise ValueError("nearest-donor mask must be 2-D with a valid cell")
    ny, nx = valid.shape
    donor_y = np.full((ny, nx), -1, dtype=np.int32)
    donor_x = np.full((ny, nx), -1, dtype=np.int32)
    queue: deque[tuple[int, int]] = deque()
    for y, x in np.argwhere(valid):
        donor_y[y, x], donor_x[y, x] = y, x
        queue.append((int(y), int(x)))
    while queue:
        y, x = queue.popleft()
        for yy, xx in ((y - 1, x), (y, x - 1),
                       (y, x + 1), (y + 1, x)):
            if (0 <= yy < ny and 0 <= xx < nx and donor_y[yy, xx] < 0):
                donor_y[yy, xx] = donor_y[y, x]
                donor_x[yy, xx] = donor_x[y, x]
                queue.append((yy, xx))
    return donor_y, donor_x


# gpuwm/static/build.py
def landmask_from_landusef(luf, iswater, islake=None):
    w = luf[iswater - 1].copy()
    if islake is not None:
        w += luf[islake - 1]
    return np.where(w >= 0.5, 0.0, 1.0)


def lu_index_from_landusef(luf, landmask, iswater, islake=None):
    masked = np.array(luf, dtype=np.float64, copy=True)
    masked[iswater - 1] = -1.0
    if islake is not None:
        masked[islake - 1] = -1.0
    dom_land = np.argmax(masked, axis=0) + 1.0
    if islake is not None:
        dom_water = np.where(luf[islake - 1] > luf[iswater - 1],
                             float(islake), float(iswater))
    else:
        dom_water = np.full(luf.shape[1:], float(iswater))
    return np.where(landmask < 0.5, dom_water, dom_land)


def dominant_category(frac):
    return np.argmax(frac, axis=0) + 1.0


# gpuwm/core/noah_mosaic.py
def real_exe_landusef(landusef, *, landmask, xice, iswater: int, islake: int,
                      isice: int, fractional_seaice: bool) -> np.ndarray:
    f = np.array(landusef, dtype=np.float32, copy=True)
    if f.ndim != 3:
        raise ValueError("landusef must be (nlcat, ny, nx) for category indexing")
    landmask = np.asarray(landmask, dtype=np.float32)
    xice = np.asarray(xice, dtype=np.float32)
    if landmask.shape != f.shape[1:] or xice.shape != f.shape[1:]:
        raise ValueError("LANDMASK/XICE shape differs from LANDUSEF; real.exe edits would address other columns")
    if islake >= 0:
        water, lake = f[iswater - 1], f[islake - 1]
        merged = water + lake
        # Geogrid multiplies category counts by a float32 reciprocal.
        # An entirely water-covered cell with 1 and 6 of 7 source pixels
        # therefore merges to the next float above one. Its combined area
        # is exactly one. Preserve ordinary merge bits and repair only this
        # endpoint when both source weights are valid and no land is present.
        rounded_full_water = (
            (merged == np.nextafter(np.float32(1), np.float32(np.inf)))
            & (water >= np.float32(0)) & (water <= np.float32(1))
            & (lake >= np.float32(0)) & (lake <= np.float32(1)))
        for category in range(f.shape[0]):
            if category not in (iswater - 1, islake - 1):
                rounded_full_water &= f[category] == np.float32(0)
        merged[rounded_full_water] = np.float32(1)
        f[iswater - 1] = merged
        f[islake - 1] = np.float32(0)
    # adjust_for_seaice_pre, module_soil_pre.F:149-157, runs before post.
    xice = np.where(landmask > np.float32(.5), np.float32(0), xice)
    ice = np.asarray(xice) >= np.float32(.02 if fractional_seaice else .5)
    f[:, ice] = np.float32(0)
    f[isice - 1, ice] = np.float32(1)
    return f


def soil_on_land(fractions, landmask, fallback):    # gpuwm/static/highres.py, build_highres_overrides
    water = landmask == 0.0
    fractions[:, water] = 0.0
    fractions[13, water] = 1.0  # WRF soil category 14 = water
    land = ~water
    missing_land = land & (
        ~np.all(np.isfinite(fractions), axis=0)
        | (np.nansum(fractions, axis=0) <= 0.0))
    if np.any(missing_land):
        fractions[:, missing_land] = fallback[:, missing_land]
    water_soil = land & (np.argmax(np.nan_to_num(fractions), axis=0)
                         == 13)
    soil_donors = land & ~water_soil
    if water_soil.any() and soil_donors.any():
        donor_y, donor_x = nearest_donors(soil_donors)
        fractions[:, water_soil] = fractions[
            :, donor_y[water_soil], donor_x[water_soil]]
    fractions[:, land] /= fractions[:, land].sum(axis=0)
    return missing_land, int(water_soil.sum()) if soil_donors.any() else 0, dominant_category(fractions)


# gpuwm/vertical_remap.py and gpuwm/offline_child.py, a child on its own ladder
def _flatten(edges: np.ndarray, name: str):
    """Interfaces as ``(n+1, ncol)`` measured UP from 0 at the surface."""

    cols = _column_shape(edges, name)
    ncol = int(np.prod(cols)) if cols else 1
    flat = edges.reshape(edges.shape[0], ncol)
    # Increasing from 0 at the surface; np.searchsorted-style logic below
    # needs a monotonically increasing coordinate.
    return (flat[:1] - flat), cols, ncol


def _bin_index(x: np.ndarray, xs: np.ndarray, nbin: int) -> np.ndarray:
    """Index of the source bin containing ``x``, per column."""

    return np.clip(np.count_nonzero(xs <= x, axis=0) - 1, 0, nbin - 1)


def _limited_slopes(v: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Slope of each source layer, limited so its ends stay between its neighbours.

    The centred difference where the layer lies between its neighbours, held
    to twice the smaller one-sided jump across the layer; zero at an extremum
    and in the first and last layer.  No new extremum and no sign change can
    come out of a reconstruction built on it.
    """

    out = np.zeros_like(v)
    if v.shape[0] < 3:
        return out
    centre = 0.5 * (xs[1:] + xs[:-1])
    width = np.diff(xs, axis=0)[1:-1]
    below, above = v[1:-1] - v[:-2], v[2:] - v[1:-1]
    slope = (v[2:] - v[:-2]) / (centre[2:] - centre[:-2])
    bound = 2.0 * np.minimum(np.abs(below), np.abs(above)) / width
    out[1:-1] = np.where(below * above > 0.0,
                         np.sign(slope) * np.minimum(np.abs(slope), bound), 0.0)
    return out


def _cumulative_at(x: np.ndarray, idx: np.ndarray, xs: np.ndarray,
                   cum: np.ndarray, col: np.ndarray) -> np.ndarray:
    """Exact piecewise-linear cumulative integral evaluated at ``x``."""

    x0, x1 = xs[idx, col], xs[idx + 1, col]
    c0, c1 = cum[idx, col], cum[idx + 1, col]
    return c0 + (c1 - c0) * (x - x0) / (x1 - x0)


def remap_layer_means(src_edges, values, dst_edges, *,
                      linear: bool = False) -> np.ndarray:

    src = np.asarray(src_edges, dtype=np.float64)
    dst = np.asarray(dst_edges, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    xs, cols, ncol = _flatten(src, "src_edges")
    xd, dcols, dncol = _flatten(dst, "dst_edges")
    if cols != dcols:
        raise VerticalRemapRefusal(
            f"source columns {cols} and target columns {dcols} differ; a "
            "remap moves one column between two ladders")
    ns, nd = xs.shape[0] - 1, xd.shape[0] - 1
    if values.shape != (ns,) + cols:
        raise VerticalRemapRefusal(
            f"layer field shape {values.shape} does not match the "
            f"{(ns,) + cols} layers of the source ladder")
    v = values.reshape(ns, ncol)

    # Exact piecewise-linear cumulative of the source density.
    cum = np.empty((ns + 1, ncol), dtype=np.float64)
    cum[0] = 0.0
    np.cumsum(v * np.diff(xs, axis=0), axis=0, out=cum[1:])

    col = np.arange(ncol)
    slope = _limited_slopes(v, xs) if linear else None
    out = np.empty((nd, ncol), dtype=np.float64)
    for j in range(nd):
        a, b = xd[j], xd[j + 1]
        ia = _bin_index(a, xs, ns)
        # A target layer that lies inside ONE source layer is that source
        # value exactly -- no multiply, no divide, no rounding.
        contained = (xs[ia, col] <= a) & (b <= xs[ia + 1, col])
        ib = _bin_index(b, xs, ns)
        lower = _cumulative_at(a, ia, xs, cum, col)
        upper = _cumulative_at(b, ib, xs, cum, col)
        inside = v[ia, col]
        if slope is not None:
            # The profile v + s*(x - centre): its mean over [a, b] inside one
            # layer, and its integral from a layer's lower edge to x.
            x0, x1 = xs[ia, col], xs[ia + 1, col]
            whole = (a == x0) & (b == x1)
            inside = np.where(whole, inside, inside
                              + slope[ia, col] * 0.5 * ((a + b) - (x0 + x1)))
            lower = lower - 0.5 * slope[ia, col] * (a - x0) * (x1 - a)
            y0, y1 = xs[ib, col], xs[ib + 1, col]
            upper = upper - 0.5 * slope[ib, col] * (b - y0) * (y1 - b)
        out[j] = np.where(contained, inside, (upper - lower) / (b - a))
    return out.reshape((nd,) + cols)


def remap_interface_values(src_edges, values, dst_edges) -> np.ndarray:

    src = np.asarray(src_edges, dtype=np.float64)
    dst = np.asarray(dst_edges, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    xs, cols, ncol = _flatten(src, "src_edges")
    xd, dcols, _ = _flatten(dst, "dst_edges")
    if cols != dcols:
        raise VerticalRemapRefusal(
            f"source columns {cols} and target columns {dcols} differ; a "
            "remap moves one column between two ladders")
    ns, nd = xs.shape[0] - 1, xd.shape[0] - 1
    if values.shape != (ns + 1,) + cols:
        raise VerticalRemapRefusal(
            f"interface field shape {values.shape} does not match the "
            f"{(ns + 1,) + cols} interfaces of the source ladder")
    v = values.reshape(ns + 1, ncol)

    col = np.arange(ncol)
    out = np.empty((nd + 1, ncol), dtype=np.float64)
    for j in range(nd + 1):
        x = xd[j]
        raw = np.clip(np.count_nonzero(xs <= x, axis=0) - 1, 0, ns)
        # An interface the two ladders share takes the source value exactly.
        exact = xs[raw, col] == x
        idx = np.minimum(raw, ns - 1)
        x0, x1 = xs[idx, col], xs[idx + 1, col]
        v0, v1 = v[idx, col], v[idx + 1, col]
        out[j] = np.where(exact, v[raw, col],
                          v0 + (v1 - v0) * (x - x0) / (x1 - x0))
    return out.reshape((nd + 1,) + cols)


def remap_receipt(field: str, src_edges, values, dst_edges,
                  remapped) -> VerticalRemapReceipt:

    src = np.asarray(src_edges, dtype=np.float64)
    dst = np.asarray(dst_edges, dtype=np.float64)
    before = np.atleast_1d(column_integral(src, values))
    after = np.atleast_1d(column_integral(dst, remapped))
    # A column whose integral is exactly zero (a species this scheme does not
    # carry) scales by 1 instead of dividing by zero; its drift is then an
    # absolute number, and for an all-zero field that is exactly 0.
    scale = np.where(np.abs(before) > 0.0, np.abs(before), 1.0)
    return VerticalRemapReceipt(
        field=str(field),
        source_levels=int(src.shape[0] - 1),
        target_levels=int(dst.shape[0] - 1),
        source_integral=float(before.sum()),
        target_integral=float(after.sum()),
        max_relative_drift=float(np.abs((after - before) / scale).max()),
        min_source_layer_mass_pa=float(layer_masses(src).min()),
        min_target_layer_mass_pa=float(layer_masses(dst).min()),
        minimum_value=float(np.asarray(remapped).min()),
    )


def geopotential_thickness_per_mass(phi, edges) -> np.ndarray:

    phi = np.asarray(phi, dtype=np.float64)
    dm = layer_masses(np.asarray(edges, dtype=np.float64))
    if phi.shape != (dm.shape[0] + 1,) + dm.shape[1:]:
        raise VerticalRemapRefusal(
            f"geopotential shape {phi.shape} does not match the "
            f"{(dm.shape[0] + 1,) + dm.shape[1:]} interfaces of its ladder")
    return (phi[1:] - phi[:-1]) / dm


def rebuild_geopotential(phi_surface, alt, edges) -> np.ndarray:

    alt = np.asarray(alt, dtype=np.float64)
    dm = layer_masses(np.asarray(edges, dtype=np.float64))
    if alt.shape != dm.shape:
        raise VerticalRemapRefusal(
            f"alt shape {alt.shape} does not match the {dm.shape} layers of "
            "its ladder")
    phi = np.empty((dm.shape[0] + 1,) + dm.shape[1:], dtype=np.float64)
    phi[0] = phi_surface
    for k in range(dm.shape[0]):
        phi[k + 1] = phi[k] + alt[k] * dm[k]
    return phi


def _balanced_child_geopotential(phi, *, mu, parent_znw, child_znw,
                                 theta_parent, theta_child, qv_parent,
                                 qv_child, water_parent, water_child,
                                 hybrid_opt, etac, p_top, hypsometric_opt):

    def ladder(znw):
        co = compute_hybrid_coeffs(np.asarray(znw, dtype=np.float64),
                                   int(hybrid_opt), float(etac), float(c.P0),
                                   float(p_top))
        full = (co["c3f"][:, None, None] * mu[None]
                + co["c4f"][:, None, None] + float(p_top))
        half = (co["c3h"][:, None, None] * mu[None]
                + co["c4h"][:, None, None] + float(p_top))
        return full, half

    def thickness_per_alt(full, half):
        if int(hypsometric_opt) == 2:
            return half * np.log(full[:-1] / full[1:])
        return full[:-1] - full[1:]

    def hydrostatic(half, water):
        out = np.empty_like(half)
        out[-1] = float(p_top) + (half[-1] - float(p_top)) * (1.0 + water[-1])
        for k in range(half.shape[0] - 2, -1, -1):
            out[k] = out[k + 1] + (half[k] - half[k + 1]) * (
                1.0 + 0.5 * (water[k] + water[k + 1]))
        return out

    mu = np.asarray(mu, dtype=np.float64)
    full, half = ladder(parent_znw)
    alt = np.diff(phi, axis=0) / thickness_per_alt(full, half)
    pressure = c.P0 * (c.RD * theta_parent * (1.0 + float(c.RVOVRD) * qv_parent)
                       / (c.P0 * alt)) ** (c.CP / c.CV)
    departure = pressure - hydrostatic(half, water_parent)
    full_c, half_c = ladder(child_znw)
    pressure_c = hydrostatic(half_c, water_child) + remap_layer_means(
        full - float(p_top), departure, full_c - float(p_top), linear=True)
    alt_c = (c.RD * theta_child * (1.0 + float(c.RVOVRD) * qv_child) / c.P0
             * (pressure_c / c.P0) ** (-c.CV / c.CP))
    out = np.empty_like(full_c)
    out[0] = phi[0]
    out[1:] = phi[0][None] + np.cumsum(
        alt_c * thickness_per_alt(full_c, half_c), axis=0)
    return out, pressure_c


def coverage_weight(covered, width):    # gpuwm/static/highres.py, _coverage_weight
    covered = np.asarray(covered, dtype=bool)
    weight = np.where(covered, 1.0, 0.0)
    if covered.all() or not covered.any():
        return weight
    reach = ~covered
    for ring in range(1, int(width) + 1):
        rows = reach.copy()
        rows[1:, :] |= reach[:-1, :]
        rows[:-1, :] |= reach[1:, :]
        grown = rows.copy()
        grown[:, 1:] |= rows[:, :-1]
        grown[:, :-1] |= rows[:, 1:]
        weight[grown & ~reach] = ring / (int(width) + 1.0)
        reach = grown
    return weight


def month_blend(monthly, month1, month2, before, after, span):    # gpuwm/static/build.py, monthly_interp_to_date
    f32 = np.float32
    later, earlier = monthly[month2].astype(f32, copy=False), monthly[month1].astype(f32, copy=False)
    return ((later * f32(before) + earlier * f32(after)) / f32(span)).astype(f32)


def rational_side(value, tendency, q, d, t):    # gpuwm/ingest/lateral_bc.py, evaluate_boundary_side
    denominator = 1.0 + t * d
    if np.any(denominator <= 0.0):
        return None
    return (value + t * (tendency + t * q) / denominator,
            (tendency + 2.0 * t * q + t * t * q * d) / (denominator * denominator))


def parallel_plane(latitude, longitude):    # gpuwm/offline_child.py, sint_longitude
    lat, lon = np.deg2rad(np.asarray(latitude, dtype=np.float64)), np.deg2rad(np.asarray(longitude, dtype=np.float64))
    return tuple(part.astype(np.float32) for part in (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon)))


def plane_longitude(x, y):
    return np.rad2deg(np.arctan2(y.astype(np.float64), x.astype(np.float64))).astype(np.float32)


# ------------------------------------------------- where a target lies in a source's grid (gpuwm/ingest/horiz.py)

def regular_coordinates(latitude, longitude, lat, lon):
    middle = 0.5 * (longitude[0] + longitude[-1])
    unwrapped = lon + 360.0 * np.round((middle - lon) / 360.0)
    y, x = (lat - latitude[0]) / np.diff(latitude)[0], (unwrapped - longitude[0]) / np.diff(longitude)[0]
    eps = 2.0e-10
    if np.any((x < -eps) | (x > longitude.size - 1 + eps) | (y < -eps) | (y > latitude.size - 1 + eps)):
        return None
    return np.clip(y, 0.0, latitude.size - 1.0), np.clip(x, 0.0, longitude.size - 1.0)


def regular_source_support(source_shape, y, x):
    ny, nx = source_shape
    y, x = np.asarray(y, dtype=np.float32), np.asarray(x, dtype=np.float32)
    if (not np.isfinite(y).all() or not np.isfinite(x).all() or np.any(y < 0) or np.any(y > ny - 1) or np.any(x < 0)
            or np.any(x > nx - 1)):
        return None
    y0, y1 = max(0, int(np.floor(y.min())) - 1), min(ny, int(np.floor(y.max())) + 3)
    x0, x1 = max(0, int(np.floor(x.min())) - 1), min(nx, int(np.floor(x.max())) + 3)
    if (y0, y1, x0, x1) == (0, ny, 0, nx):
        return None
    local = []
    for values, origin in ((y, y0), (x, x0)):
        shifted = (values.astype(np.float64) - origin).astype(np.float32)
        if not np.array_equal(shifted.astype(np.float64) + origin, values.astype(np.float64)):
            return None
        local.append(shifted)
    return slice(y0, y1), slice(x0, x1), *local


# --------------------------------------------- an analysis on cells of many sizes (gpuwm/ingest/snow_analysis.py)

def sample_by_size(sample, lat, lon, spacing):
    mean, found = np.full(lat.shape, np.nan), np.zeros(lat.shape, bool)
    size = np.rint(np.log(np.maximum(spacing, 1.0)) / np.log(1.1)).astype(np.int64)
    for one in np.unique(size):
        like = size == one
        mean[like], found[like] = sample(lat[like], lon[like], float(np.median(spacing[like])))
    return mean, found


# -- the GFS v17 physics' set-up (tests/test_gfs_setup_in_rust.py)
def ladder_index(dx_m):
    from gpuwm.core.ugwpv1_gsldrag import GFS_RESOLUTION_LADDER, cube_sphere_dx
    dx = np.asarray(dx_m, dtype=np.float64).reshape(-1)
    ref = np.array([cube_sphere_dx(row[0]) for row in GFS_RESOLUTION_LADDER], dtype=np.float64)
    return np.argmin(np.abs(np.log(ref[None, :] / dx[:, None])), axis=1)


def column_rows(local_area_m2, whole_area_m2, overrides=None):
    from gpuwm.core.ugwpv1_gsldrag import GFS_RESOLUTION_LADDER, VARIABLE_MESH_SPACING_RATIO, ColumnRows
    whole = np.sqrt(np.asarray(whole_area_m2, dtype=np.float64).reshape(-1))
    ratio = float(whole.max() / whole.min())
    overrides = dict(overrides or {})
    if ratio < VARIABLE_MESH_SPACING_RATIO or "knob_ugwp_tauamp" in overrides:
        return None
    mesh_index = np.unique(ladder_index(whole))
    index = ladder_index(np.sqrt(np.asarray(local_area_m2, dtype=np.float64).reshape(-1)))
    tauamp = np.array([GFS_RESOLUTION_LADDER[i][1] for i in index], dtype=np.float64)
    factors = {GFS_RESOLUTION_LADDER[i][2] for i in mesh_index}
    per_factor = len(factors) > 1 and "psl_gwd_dx_factor" not in overrides
    if per_factor:
        dx_factor = np.array([GFS_RESOLUTION_LADDER[i][2] for i in index], dtype=np.float64)
    else:
        dx_factor = np.full(index.shape, float(overrides.get("psl_gwd_dx_factor", next(iter(factors)))), dtype=np.float64)
    return ColumnRows(index=index, tauamp=tauamp, dx_factor=dx_factor, spacing_ratio=ratio,
                      mesh_rows=tuple(GFS_RESOLUTION_LADDER[i][0] for i in mesh_index), per_column_dx_factor=per_factor)


def rows_of(rows):
    from gpuwm.core.ugwpv1_gsldrag import GFS_RESOLUTION_LADDER
    counts = np.bincount(rows.index, minlength=len(GFS_RESOLUTION_LADDER))
    return {GFS_RESOLUTION_LADDER[i][0]: int(count) for i, count in enumerate(counts) if count}


def land_state_soils():
    """The soil hydraulics of gpuwm/ingest/land_state.py as they were, beside the module's names of now."""
    from types import SimpleNamespace
    from gpuwm.ingest import land_state
    held = dict(vars(land_state))
    exec(compile(_LAND_STATE_SOILS, "numpy_references/land_state", "exec"), held)
    return SimpleNamespace(**held)


_LAND_STATE_SOILS = '''def _hydraulics(rules, model: str, soil_class: np.ndarray):
    spec = rules['soil_models'][model]['hydraulics']
    nan = np.full(soil_class.shape, np.nan)
    if spec.startswith('SOILPARM:'):
        from gpuwm.core.noah import load_tables
        table = load_tables(mminsl=spec.split(':', 1)[1])
        count = len(table.wltsmc)
        valid = (soil_class >= 1) & (soil_class <= count) & (soil_class != _STAS_WATER)
        index = np.clip(soil_class - 1, 0, count - 1)
        out = []
        for name in ('wltsmc', 'refsmc', 'drysmc', 'maxsmc'):
            values = np.asarray(getattr(table, name), dtype=np.float64)
            out.append(np.where(valid, values[index], np.nan))
        return tuple(out)
    block = rules['hydraulics'][spec]
    mapping = block['class_from_stas']
    wp, fc = (nan.copy(), nan.copy())
    for stas, cls in mapping.items():
        if stas == 'comment':
            continue
        row = block['classes'][str(cls)]
        cells = soil_class == int(stas)
        wp[cells] = row['wilting_point']
        fc[cells] = row['field_capacity']
    return (wp, fc, nan, nan)

def _mapped_hydraulics(row, values, latitude, longitude, spacing_deg):
    classes = _class_map(row)
    step = float(row['spacing_deg'])
    rows, columns = classes.shape
    dlat, dlon = (step, step) if spacing_deg is None else (abs(float(v)) for v in spacing_deg)
    y = (90.0 - np.asarray(latitude, dtype=np.float64)) / dlat
    x = np.mod(np.asarray(longitude, dtype=np.float64), 360.0) / dlon
    j0, i0 = (np.floor(y), np.floor(x))
    fy, fx = (y - j0, x - i0)

    def at(j, i):
        return classes[np.clip(np.rint(j).astype(np.int64), 0, rows - 1), np.mod(np.rint(i).astype(np.int64), columns)]
    usable = np.isfinite(values).all(axis=1)
    table = np.where(usable[:, None], values, 0.0)
    between = bool(y.size) and _between_points(row, spacing_deg)
    if between:
        first_j, first_i = (int(j0.min()), int(i0.min()))

        def soils_of(first, last, spacing):
            """The map points round each source point along one axis, with their weights."""
            centre = np.arange(first, last + 2) * spacing / step
            near = np.floor(centre)
            for offset in range(-int(np.ceil(spacing / step)), int(np.ceil(spacing / step)) + 2):
                weight = np.round(np.clip(1.0 - np.abs(near + offset - centre) * step / spacing, 0.0, 1.0), 9)
                if weight.any():
                    yield (near + offset, weight)
        means = np.zeros((int(j0.max()) + 2 - first_j, int(i0.max()) + 2 - first_i, 3))
        soils = np.zeros(means.shape[:2])
        across = list(soils_of(first_i, int(i0.max()), dlon))
        for j, along in soils_of(first_j, int(j0.max()), dlat):
            for i, cross in across:
                found = at(j[:, None], i[None])
                share = along[:, None] * cross[None] * usable[found]
                means += table[found] * share[..., None]
                soils += share
        means /= np.where(soils > 0, soils, 1.0)[..., None]
    total, weight = (np.zeros((3,) + y.shape), np.zeros(y.shape))
    for dj, di, w in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
        if between:
            point = ((j0 + dj - first_j).astype(np.int64), (i0 + di - first_i).astype(np.int64))
            mean, soil = (means[point], soils[point] > 0)
        else:
            found = at((j0 + dj) * dlat / step, (i0 + di) * dlon / step)
            mean, soil = (table[found], usable[found])
        share = np.where(soil, w, 0.0)
        total += np.moveaxis(mean, -1, 0) * share
        weight += share
    known = weight > 1e-09
    out = np.where(known, total / np.where(known, weight, 1.0), np.nan)
    reach = int(round(float(row['search_radius_deg']) / step))
    centre_j, centre_i = (y * dlat / step, x * dlon / step)
    for dj, di in _offsets(reach):
        need = ~known
        if not need.any():
            break
        found = at(centre_j[need] + dj, centre_i[need] + di)
        hit = usable[found]
        index = tuple((axis[hit] for axis in np.nonzero(need)))
        out[(slice(None),) + index] = values[found[hit]].T
        known[index] = True
    return (out, known)

def _source_hydraulics(rules, model: str, soil_class, peak, *, latitude=None, longitude=None, spacing_deg=None, moisture_fields='mapped', soil_source=None):
    wp, fc, _, _ = _hydraulics(rules, model, soil_class)
    spec = rules['soil_models'][model]
    maps = spec.get('soil_class_maps', ())
    if not maps:
        return (wp, fc, None, {})
    block = rules['hydraulics'][spec['hydraulics']]
    values = _class_values(block)
    sat = np.full(soil_class.shape, np.nan)
    for stas, cls in block['class_from_stas'].items():
        if stas != 'comment':
            sat[soil_class == int(stas)] = values[int(cls), 2]
    out = np.stack([wp, fc, sat])
    row = class_map_row(maps, moisture_fields, soil_source)
    known = np.zeros(soil_class.shape, dtype=bool)
    if latitude is not None and longitude is not None:
        mapped, known = _mapped_hydraulics(row, values, latitude, longitude, spacing_deg)
        known &= np.isfinite(wp)
        out = np.where(known, mapped, out)
    tolerance = float(block['porosity_tolerance'])
    peak = np.where(np.isfinite(peak), peak, -np.inf)
    impossible = np.isfinite(out[2]) & (peak > out[2] + tolerance)
    order = [c for c in np.argsort(np.where(np.isfinite(values[:, 2]), values[:, 2], np.inf), kind='stable') if np.isfinite(values[c, 2])]
    replaced = np.zeros(soil_class.shape, dtype=bool)
    for cls in order:
        take = impossible & ~replaced & ((values[cls, 2] + tolerance >= peak) | (cls == order[-1]))
        out[:, take] = values[cls][:, None]
        replaced |= take
    near = f', mean of the soils within {max((abs(float(v)) for v in spacing_deg)):g} degrees' if _between_points(row, spacing_deg) else ''
    receipt = {'source_soil_class': f"map {row['id']}{near}" if known.any() else 'target texture: this route passed no position', '_known': known, '_replaced': replaced}
    return (out[0], out[1], out[2], receipt)

def _class_receipt(receipt, cells) -> dict:
    if not receipt:
        return {}
    known, replaced = (receipt['_known'], receipt['_replaced'])
    return {'source_soil_class': receipt['source_soil_class'], 'cells_with_mapped_class': int(np.count_nonzero(cells & known)), 'cells_with_texture_class': int(np.count_nonzero(cells & ~known)), 'cells_class_could_not_hold_the_water': int(np.count_nonzero(cells & replaced))}

def soil_moisture_index_remap(theta, soil_class, *, source_model: str, target_model: str, land=None, latitude=None, longitude=None, source_spacing_deg=None, soil_source=None):
    rules = load_rules()
    theta = np.asarray(theta, dtype=np.float64)
    soil_class = np.rint(np.asarray(soil_class, dtype=np.float64)).astype(np.int64)
    if source_model == target_model:
        return (theta.copy(), {'moisture': 'copied: source and target share a soil model', 'source_soil_model': source_model, 'target_soil_model': target_model})
    wp_s, fc_s, sat_s, class_receipt = _source_hydraulics(rules, source_model, soil_class, theta.max(axis=0), latitude=latitude, longitude=longitude, spacing_deg=source_spacing_deg, soil_source=soil_source)
    wp_t, fc_t, dry_t, sat_t = _hydraulics(rules, target_model, soil_class)
    usable = np.isfinite(wp_s) & np.isfinite(fc_s) & (fc_s > wp_s) & np.isfinite(wp_t) & np.isfinite(fc_t)
    if land is not None:
        usable &= np.asarray(land, dtype=bool)
    cells = usable & np.isfinite(theta).all(axis=0)
    converted, bounded = _index_remap(theta, cells, (wp_s, fc_s, sat_s), (wp_t, fc_t, dry_t, sat_t))
    return (converted, {'moisture': 'soil-moisture index remap', 'source_soil_model': source_model, 'target_soil_model': target_model, 'table': _TABLE.name, 'formula': _FORMULA if sat_s is None else _FORMULA_WET, **_class_receipt(class_receipt, cells), 'cells_converted': int(np.count_nonzero(cells)), 'level_mean_before': [round(float(theta[k][cells].mean()), 4) for k in range(theta.shape[0])] if cells.any() else [], 'level_mean_after': [round(float(converted[k][cells].mean()), 4) for k in range(theta.shape[0])] if cells.any() else [], 'values_bounded': bounded})

def convert_source_soil_moisture(fields, *, sf_surface_physics, soil_type, landmask=None, lake_mask=None, soil_layer_contract=None, context=None, source_spacing_deg=None, source_footprint_cells=None, soil_source=None):
    from gpuwm.ingest import host_arrays
    rules = load_rules()
    target = target_soil_model(sf_surface_physics)
    source, ladder, keys = identify_source_soil(fields, soil_layer_contract)
    receipt: dict[str, object] = {'schema': 'gpuwm-land-state-receipt-v1', 'table': _TABLE.name, 'source_soil_model': source, 'source_ladder': ladder, 'target_soil_model': target}
    if _disabled():
        receipt['moisture'] = f"copied ({rules['opt_out_env']}=off)"
        return (fields, receipt)
    _own_layers_above_donor(rules, soil_layer_contract, target, receipt)
    if target is None or source is None:
        receipt['moisture'] = 'copied: no soil model row for ' + ('the target land surface' if target is None else 'this source ladder')
        if source is None and keys == () and (target is not None):
            receipt['moisture'] = 'copied: no soil moisture ladder in the source fields'
        elif source is None and keys:
            _note_unknown_soil(ladder)
        return (fields, receipt)
    if source == target:
        receipt['moisture'] = 'copied: source and target share a soil model'
        return (fields, receipt)
    if any((pair['source'] == source and pair['target'] == target for pair in rules.get('copy_pairs', ()))):
        receipt['moisture'] = f"copied: the table's copy pair {source} -> {target}"
        return (fields, receipt)
    soil_class = np.rint(np.asarray(_host(soil_type), dtype=np.float64)).astype(np.int64)
    donor_layers = (soil_layer_contract or {}).get('deep_donor_layers')
    first = 0 if donor_layers is None else int(donor_layers['first_index'])
    latitude = longitude = peak = None
    if rules['soil_models'][source].get('soil_class_maps'):
        from gpuwm.ingest.soil_contract import MAPPED_SOIL_MOISTURE
        columns = [np.asarray(_host(fields[name]), dtype=np.float64) for name, _ in keys]
        peak = np.max([c if c.ndim == 2 else c[first:].max(axis=0) for c in columns], axis=0)
        if context is not None:
            latitude, longitude = (context.latitude, context.longitude)
            if latitude.shape != soil_class.shape:
                raise ValueError(f'land-state context {latitude.shape} is not the soil grid {soil_class.shape}')
        kind = getattr(context, 'moisture_fields', None) or ('mapped' if keys[0][0] == MAPPED_SOIL_MOISTURE else 'native')
    else:
        kind = 'mapped'
    wp_s, fc_s, sat_s, class_receipt = _source_hydraulics(rules, source, soil_class, peak, latitude=latitude, longitude=longitude, spacing_deg=source_spacing_deg, moisture_fields=kind, soil_source=soil_source)
    wp_t, fc_t, dry_t, sat_t = _hydraulics(rules, target, soil_class)
    land = np.ones(soil_class.shape, dtype=bool)
    if landmask is not None:
        land &= _host(landmask) >= 0.5
    if lake_mask is not None:
        land &= ~_host(lake_mask).astype(bool)
    usable = land & np.isfinite(wp_s) & np.isfinite(fc_s) & (fc_s > wp_s) & np.isfinite(wp_t) & np.isfinite(fc_t)
    if not usable.any():
        receipt['moisture'] = 'copied: no land cell in the domain' if not land.any() else "copied: no land cell carries both soil models' hydraulics"
        receipt['land_cells_converted'] = 0
        receipt['land_cells_without_hydraulics'] = int(np.count_nonzero(land))
        return (fields, receipt)
    if np.isnan(dry_t[usable]).any() or np.isnan(sat_t[usable]).any():
        raise ValueError(f'target soil model {target!r} must carry air-dry/saturation values')
    source_cell = None
    if not class_receipt and source_footprint_cells is not None:
        width_x, width_y = (float(value) for value in source_footprint_cells)
        if width_x > 1.0 or width_y > 1.0:
            from gpuwm.ingest.soil_downscale import _frac_box_mean

            def cell_mean(values):
                return np.where(usable, _frac_box_mean(values, usable, width_x, width_y), values)
            wp_s, fc_s = (cell_mean(wp_s), cell_mean(fc_s))
            wp_t, fc_t, dry_t, sat_t = (cell_mean(v) for v in (wp_t, fc_t, dry_t, sat_t))
            source_cell = [round(width_x, 3), round(width_y, 3)]
    out = dict(fields)
    before, after, clipped = ([], [], 0)
    for name, _count in keys:
        values = _host(fields[name])
        if first:
            kept = values[:first]
            values = values[first:]
        dtype = values.dtype if values.dtype.kind == 'f' else np.float32
        theta = np.asarray(values, dtype=dtype if dtype in (np.float32, np.float64) else np.float64)
        stacked = theta if theta.ndim == 3 else theta[None]
        converted, cells, bounded_count = host_arrays.soil_water_remap(stacked, usable, (wp_s, fc_s, sat_s), (wp_t, fc_t, dry_t, sat_t), whole=True)
        clipped += bounded_count
        converted = converted.reshape(theta.shape).astype(dtype, copy=False)
        theta = theta.astype(np.float64, copy=False)
        if theta.ndim == 3:
            before += [float(theta[k][cells].mean()) for k in range(theta.shape[0])] if cells.any() else []
            after += [float(converted[k][cells].mean()) for k in range(theta.shape[0])] if cells.any() else []
        elif cells.any():
            before.append(float(theta[cells].mean()))
            after.append(float(converted[cells].mean()))
        if first:
            converted = np.concatenate([np.asarray(kept, dtype=converted.dtype), converted], axis=0)
        out[name] = converted
    if first:
        receipt['layers_kept_as_published'] = first
    receipt.update({'moisture': 'soil-moisture index remap', 'formula': _FORMULA if sat_s is None else _FORMULA_WET, 'land_cells_converted': int(np.count_nonzero(usable)), 'land_cells_without_hydraulics': int(np.count_nonzero(land & ~usable)), 'layer_mean_before': [round(value, 4) for value in before], 'layer_mean_after': [round(value, 4) for value in after], 'values_bounded': clipped})
    if class_receipt:
        receipt.update(_class_receipt(class_receipt, usable), target_texture=True)
    elif source_cell is not None:
        receipt['texture'] = f"converted on the source cell's mean texture ({source_cell[0]} x {source_cell[1]} cells); the texture step places it"
    if before:
        classes = ''
        if class_receipt:
            classes = f"; source soil class from {receipt['source_soil_class']} on {receipt['cells_with_mapped_class']} cell(s), changed on {receipt['cells_class_could_not_hold_the_water']} that hold more water than it can"
        _note(f"soil moisture: {source} -> {target} soil-moisture index remap on {receipt['land_cells_converted']} land cell(s); top layer mean {before[0]:.3f} -> {after[0]:.3f} (gpuwm/data/soil/land-state.v1.json){classes}")
    return (out, receipt)

def _donor_soil(rules, donor, model: str, shape, start):
    from gpuwm.wrf_exact import ENABLED as wrf_exact
    row = donor.get('soil_class')
    if row is None or wrf_exact or start < _utc(datetime.fromisoformat(row['valid_from'].replace('Z', '+00:00'))):
        return None
    with npfiles.load(_TABLE.parent / row['file']) as stored:
        soil_class = stored['soil_class'].astype(np.int64)
    if soil_class.shape != tuple(shape):
        raise ValueError(f"{row['file']} is {soil_class.shape}, the donor analysis {tuple(shape)}")
    wp, fc, _, sat = _hydraulics(rules, model, soil_class)
    return np.stack([wp, fc, sat])

def _donor_on_target_soil(rules, model: str, theta, own_soil, cells, soil_type):
    if soil_type is None:
        return (theta, 0)
    soil_class = np.rint(np.asarray(_host(soil_type), dtype=np.float64)).astype(np.int64)
    wp_t, fc_t, dry_t, sat_t = _hydraulics(rules, model, soil_class)
    source = tuple((np.asarray(v, dtype=np.float64) for v in own_soil))
    other = cells & np.isfinite(wp_t) & np.isfinite(own_soil).all(axis=0) & (np.abs(np.stack(source) - np.stack([wp_t, fc_t, sat_t])) > 1e-06).any(axis=0)
    if not other.any():
        return (theta, 0)
    moved, _ = _index_remap(np.asarray(theta, dtype=np.float64), other, source, (wp_t, fc_t, dry_t, sat_t))
    return (moved.astype(theta.dtype), int(np.count_nonzero(other)))

def _donor_reason(donor, context, start) -> str | None:
    if start < datetime.fromisoformat(donor['valid_from'].replace('Z', '+00:00')):
        return f"start {start:%Y-%m-%d %H}Z is before the donor archive ({donor['valid_from']})"
    if start.minute or start.second or start.microsecond:
        return f'start {start:%H:%M:%S}Z is not on an analysis hour'
    box = donor.get('coverage_box')
    if box is not None:
        lat = np.asarray(context.latitude)
        lon = (np.asarray(context.longitude) + 180.0) % 360.0 - 180.0
        inside = (lat >= box['lat'][0]) & (lat <= box['lat'][1]) & (lon >= box['lon'][0]) & (lon <= box['lon'][1])
        if not inside.any():
            return "the domain lies outside the donor's coverage"
    return None

def apply_land_state_donor(state, *, sf_surface_physics, context, receipt, landmask=None, lake_mask=None, soil_type=None):
    import dataclasses
    rules = load_rules()
    target = target_soil_model(sf_surface_physics)
    receipt = dict(receipt)
    donors = [row for row in rules['donors'] if row['soil_model'] == target]
    if not donors or _disabled() or receipt.get('source_soil_model') == target:
        return (state, receipt)
    if context is None:
        receipt['donor'] = 'none: this route passed no domain context'
        return (state, receipt)
    start = _utc(context.valid_time)
    level_depths = getattr(state, 'level_depths', None)
    land = _host(landmask if landmask is not None else state.landmask) >= 0.5
    if lake_mask is not None:
        land &= ~_host(lake_mask).astype(bool)
    reasons = []
    for donor in donors:
        reason = _donor_reason(donor, context, start)
        if reason is not None:
            reasons.append(f"{donor['id']}: {reason}")
            continue
        try:
            path = _fetch_donor_file(donor, start.replace(tzinfo=None), _cache_root(context))
            values, depths, projection = _decode_donor(donor, path)
            if level_depths is None or values.shape[0] != len(level_depths) or (not np.allclose(depths, np.asarray(level_depths, dtype=np.float64), atol=0.0001)):
                raise ValueError(f'donor nodes {depths.tolist()} m are not the target levels {(None if level_depths is None else np.asarray(level_depths).tolist())}')
            grid = _donor_grid(projection, donor['grib2']['earth_radius_m'])
            x, y = grid.latlon_to_ij(context.latitude, context.longitude)
            x = np.asarray(x) - 1.0
            y = np.asarray(y) - 1.0
            water = float(donor['water_value'])
            donor_land = np.isfinite(values).all(axis=0) & (values > 0.0).all(axis=0) & (values < water - 1e-06).all(axis=0)
            own_soil = _donor_soil(rules, donor, target, donor_land.shape, start)
            if own_soil is not None:
                donor_land &= np.isfinite(own_soil).all(axis=0)
                values = np.concatenate([values, own_soil.astype(values.dtype)])
            sampled, found = _sample_land(values, donor_land, x, y, int(donor['search_radius_cells']))
            on_target_soil = 0
            if own_soil is not None:
                sampled, on_target_soil = _donor_on_target_soil(rules, target, sampled[:-3], sampled[-3:], land & found, soil_type)
        except Exception as error:
            reasons.append(f"{donor['id']}: {type(error).__name__}: {error}")
            _note(f"soil moisture: same-model donor {donor['id']} unavailable for this run ({type(error).__name__}: {error}); the index-remapped source moisture stays", warning=True)
            continue
        covered = land & found
        if not covered.any():
            reasons.append(f"{donor['id']}: covers none of this domain's land")
            continue
        moisture = np.array(state.soil_moisture, copy=True)
        before_top = float(moisture[0][covered].mean())
        moisture[:, covered] = sampled[:, covered].astype(moisture.dtype)
        liquid = np.array(state.liquid_moisture, copy=True)
        liquid[:, covered] = moisture[:, covered]
        receipt['donor'] = {'id': donor['id'], 'cycle': f'{start:%Y-%m-%dT%H}Z', 'grib': str(path), 'land_cells_covered': int(np.count_nonzero(covered)), 'land_cells_not_covered': int(np.count_nonzero(land & ~found)), 'top_level_mean_before': round(before_top, 4), 'top_level_mean_after': round(float(moisture[0][covered].mean()), 4), 'column_mean_after': round(float(moisture[:, covered].mean()), 4), 'cells_of_another_soil': on_target_soil}
        _note(f"soil moisture: {donor['id']} {start:%Y-%m-%d %H}Z (the target land model's own analysis) on {receipt['donor']['land_cells_covered']} of {int(np.count_nonzero(land))} land cell(s); top level mean {before_top:.3f} -> {receipt['donor']['top_level_mean_after']:.3f}" + (f"; {on_target_soil} of another soil than the donor's keep its wetness, not its volume" if on_target_soil else ''))
        updates = {'soil_moisture': moisture, 'liquid_moisture': liquid}
        return (dataclasses.replace(state, **updates), receipt)
    receipt['donor'] = 'none: ' + '; '.join(reasons)
    return (state, receipt)

def _offsets(reach: int):
    """Neighbour offsets within ``reach``, nearest first, the point itself first of all."""
    return sorted(((dj, di) for dj in range(-reach, reach + 1) for di in range(-reach, reach + 1)), key=lambda offset: offset[0] ** 2 + offset[1] ** 2)
'''


def ring_band_wind(u, v, msft, columns, dx, side):    # gpuwm/ingest/lateral_bc.py, _band_rates
    b = int(columns)
    sign = -1.0 if side in ("east", "north") else 1.0
    if side in ("north", "south"):    # the west and east edges of the turned grid
        u, v = np.swapaxes(v, -1, -2), np.swapaxes(u, -1, -2)
        msft = None if msft is None else np.swapaxes(msft, -1, -2)
    if side in ("east", "north"):
        u, v = u[..., ::-1], v[..., ::-1]
        msft = None if msft is None else msft[..., ::-1]
    n, t = u[..., :b + 1], v[..., :b]
    n = 0.5 * (n[..., :-1] + n[..., 1:])
    t = 0.5 * (t[..., :-1, :] + t[..., 1:, :])
    scale = 1.0 / dx if msft is None else msft[..., :b][None] / dx
    return (sign * n * scale).mean(axis=-1), (t * scale).mean(axis=-1)


def _band_sample(band, x, y):    # gpuwm/ingest/lateral_bc.py, ring_motion_knots
    nz, length, depth = band.shape
    ok = x >= 0.0
    x, y = np.clip(x, 0.0, depth - 1.0), np.clip(y, 0.0, length - 1.0)
    i0 = np.minimum(np.floor(x).astype(np.int64), max(depth - 2, 0))
    j0 = np.minimum(np.floor(y).astype(np.int64), max(length - 2, 0))
    fx, fy = x - i0, y - j0
    i1, j1 = np.minimum(i0 + 1, depth - 1), np.minimum(j0 + 1, length - 1)
    z = np.arange(nz)[:, None, None]
    return ((1.0 - fy) * ((1.0 - fx) * band[z, j0, i0] + fx * band[z, j0, i1])
            + fy * ((1.0 - fx) * band[z, j1, i0] + fx * band[z, j1, i1])), ok


def ring_knots(a, b, winds, side, duration, width, pieces):
    inward0, along0, inward1, along1 = winds
    rows = np.arange(int(width), dtype=np.float64)[None, None, :]
    reach = (0.5 * (inward0 + inward1) * float(duration))[..., None]
    drift = (0.5 * (along0 + along1) * float(duration))[..., None]
    along = np.arange(reach.shape[-2], dtype=np.float64)[None, :, None]
    a = np.zeros_like(b) if a is None else a
    b = np.zeros_like(a) if b is None else b
    out = np.empty((pieces - 1,) + a.shape[:2] + (int(width),), np.float32)
    for k in range(1, pieces):
        s = k / pieces
        before, upwind = _band_sample(a, rows - s * reach, along - s * drift)
        after, downwind = _band_sample(b, rows + (1.0 - s) * reach, along + (1.0 - s) * drift)
        value = np.where(upwind & downwind, (1.0 - s) * before + s * after, np.where(upwind, before, after))
        out[k - 1] = np.maximum(value, 0.0)
    return out if side in ("west", "east") else np.ascontiguousarray(np.swapaxes(out, -1, -2))


def partition_soil_water(stc, smc, slc, vtype, stype, is_land, table, frz=1):    # gpuwm/gfs_v17_start.py
    from gpuwm import gfs_v17_start as start
    stc = np.asarray(stc, dtype=np.float64)
    smc = np.asarray(smc, dtype=np.float64)
    slc = np.array(slc, dtype=np.float64, copy=True)
    vtype = np.asarray(vtype).astype(np.int64)
    stype = np.asarray(stype).astype(np.int64)
    bexp_t = np.asarray(table["bexp"], dtype=np.float64)
    soil = np.asarray(is_land, dtype=bool) & (vtype != start.glacier_vtype(table)) & (stype >= 1) & (stype <= bexp_t.size)
    pick = np.clip(stype, 1, bexp_t.size) - 1
    bexp = bexp_t[pick]
    psisat = np.asarray(table["psisat"], dtype=np.float64)[pick]
    smcmax = np.where(vtype == int(table["isurban"]), 0.45, np.asarray(table["smcmax"], dtype=np.float64)[pick])
    usable = soil & (bexp > 0) & (psisat > 0) & (smcmax > 0)
    cold = usable[None, :] & (stc < start.NOAHMP_TFRZ)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        smp = start.NOAHMP_HFUS * (start.NOAHMP_TFRZ - stc) / (start.NOAHMP_GRAV * stc)
        limit = smcmax[None, :] * (smp / psisat[None, :]) ** (-1.0 / bexp[None, :])
    freeze = cold & (slc > limit) & (int(frz) == 1)
    thaw = usable[None, :] & (stc >= start.NOAHMP_TFRZ) & (slc < smc)
    slc = np.where(freeze, limit, np.where(thaw, smc, slc))
    return slc, {"frozen_cells": int(freeze.any(axis=0).sum()), "thawed_cells": int(thaw.any(axis=0).sum()),
                 "layers_changed": int((freeze | thaw).sum())}


def donor_fill_plan(overlap_mask, landmask):
    """``(donor_flat, counts)`` of gpuwm.ingest.relocation_init.donor_fill_plan: every pair of columns measured."""
    overlap_mask, land = np.asarray(overlap_mask, dtype=bool), np.asarray(landmask) >= 0.5
    ny, nx = overlap_mask.shape
    donor_flat = np.arange(ny * nx, dtype=np.int64).reshape(ny, nx)
    counts = {"strip_cells": int(np.count_nonzero(~overlap_mask)), "overlap_cells": int(np.count_nonzero(overlap_mask)),
              "land_donor_filled": 0, "water_donor_filled": 0, "class_fallback_filled": 0}
    yy, xx = np.mgrid[0:ny, 0:nx]
    coords = np.stack([yy.ravel(), xx.ravel()], axis=1).astype(np.float64)
    inside, land = overlap_mask.ravel(), land.ravel()
    for is_land, label in ((True, "land_donor_filled"), (False, "water_donor_filled")):
        targets = np.flatnonzero(~inside & (land == is_land))
        donors = np.flatnonzero(inside & (land == is_land))
        if not donors.size:
            donors, label = np.flatnonzero(inside), "class_fallback_filled"
        for at in targets:
            apart = ((coords[at] - coords[donors]) ** 2).sum(axis=1)
            donor_flat.ravel()[at] = donors[np.argmin(apart)]
        counts[label] += int(targets.size)
    return donor_flat, counts


def strip_mask(plan, shape, ring=0):
    """gpuwm.offline_child_warm._strip_mask."""
    ny, nx = shape
    mask = np.ones(shape, dtype=bool)
    window = plan.window(shape)
    if window is not None:
        (dst_j, _), (dst_i, _) = window
        mask[dst_j, dst_i] = False
    if ring > 0:
        jj, ii = np.meshgrid(np.arange(ny) + plan.shift_j, np.arange(nx) + plan.shift_i, indexing="ij")
        inside = (jj >= 0) & (jj < ny) & (ii >= 0) & (ii < nx)
        mask |= inside & ((jj < ring) | (jj >= ny - ring) | (ii < ring) | (ii >= nx - ring))
    return mask


def regular_longitude_index(longitude, target_lon):
    """gpuwm.ingest.horiz._regular_longitude_index."""
    lon_mid = 0.5 * (longitude[0] + longitude[-1])
    unwrapped = target_lon + 360.0 * np.round((lon_mid - target_lon) / 360.0)
    return (unwrapped - longitude[0]) / (longitude[1] - longitude[0])


def water_overlay(fields, values, covered, ice_cell):
    """The replaced fields of gpuwm.ingest.water_overlay.apply_water_temperature_overlay and its count of ice cells."""
    rows, cols = np.nonzero(np.asarray(fields["LANDSEA"], dtype=np.float64) < 0.5)
    ice = np.asarray(fields["SEAICE"], dtype=np.float64)[rows, cols]
    iced = (ice >= ice_cell) & (ice <= 1.01)
    replaced = {}
    for name in ("SST", "SKINTEMP"):
        replaced[name] = np.array(fields[name], dtype=np.float64)
        take = covered & ~iced if name == "SKINTEMP" else covered
        replaced[name][rows[take], cols[take]] = values[take]
    return replaced, rows, cols, int(np.count_nonzero(covered & iced))


def nearest_of_kind(kinds, value, window, y, x):
    """The search of gpuwm.ingest.moved_ground.ParentGround._reach: every cell of the kind measured from every target."""
    j0, j1, i0, i1 = window
    donors = np.argwhere(kinds[j0:j1, i0:i1] == value) + (j0, i0)
    if not len(donors):
        return None
    picked = donors[[np.argmin(((donors - at) ** 2).sum(axis=1)) for at in np.stack((y, x), 1)]]
    return picked[:, 0], picked[:, 1]


def texture_bounds(soil_type, params, columns):
    """gpuwm.ingest.soil_downscale.soil_texture_bounds."""
    categories = np.asarray(soil_type)
    in_table = (np.isfinite(categories) & (categories == np.floor(categories)) & (categories >= 1)
                & (categories <= params.slcats))
    rows = np.where(in_table, categories, 1).astype(np.int64) - 1
    smcdry, smcmax = (params.soil[rows, columns.index(name)] for name in ("smcdry", "smcmax"))
    return smcdry, smcmax, in_table & (smcdry > 0.0) & (smcmax > smcdry)


def weighted_centroid(plane: np.ndarray, threshold: float,
                      box: tuple[slice, slice],
                      radius_cells: float | None = None) -> dict | None:
    """``gpuwm.core.storm_tracking.weighted_centroid`` in NumPy, one statement at a time."""
    from gpuwm.core.storm_tracking import CENTROID_MAX_ITERATIONS, CENTROID_TOLERANCE_CELLS, COMPETING_CENTRE_FRACTION
    j_slice, i_slice = box
    window = plane[j_slice, i_slice]
    with np.errstate(invalid="ignore"):
        qualifies = np.isfinite(window) & (window >= threshold)
    cells = int(qualifies.sum())
    if cells == 0:
        return None

    def centroid_of(mask):
        weights = np.where(mask, window - threshold, 0.0)
        total = float(weights.sum())
        if total <= 0.0:
            weights = mask.astype(np.float64)
            total = float(mask.sum())
        jj, ii = np.nonzero(mask)
        w = weights[jj, ii]
        return (float((jj * w).sum() / total),
                float((ii * w).sum() / total))

    if radius_cells is None or cells == 1:
        cj, ci = centroid_of(qualifies)
        return {"ci": ci + i_slice.start, "cj": cj + j_slice.start,
                "cells": cells,
                "max_value": float(window[qualifies].max())}

    ny_w, nx_w = window.shape
    jj, ii = np.ogrid[0:ny_w, 0:nx_w]
    radius2 = float(radius_cells) ** 2
    radius_int = int(math.ceil(float(radius_cells)))
    # Loop-invariant, and MEASURED the single largest cost when it was
    # not: recomputing (window - threshold) inside the iteration was
    # 0.451 ms of a 1.073 ms step.  Hoisting it is bitwise -- the array
    # np.where() sees is the same array either way.
    deficit = window - threshold
    # One full-window scratch buffer, reused.  It exists so `total` is
    # ALWAYS a reduction over shape (ny, nx): numpy's pairwise summation
    # groups by element count, so summing a cropped array rounds
    # differently and a crop there would silently move the answer (it
    # did -- 1 ULP on 5 of 21 real frames, which is why the obvious
    # version of this optimisation was reverted).  Everything else is
    # cropped to the disc's bounding box, which is exact because the
    # disc lies wholly inside it.
    buffer = np.zeros_like(deficit)
    dirty: list[tuple[int, int, int, int]] = []

    def settle(seed):
        """Iterate the bounded centroid from ``seed`` to a fixed point.

        Bitwise identical to the whole-window form, and ~4x cheaper.
        Two facts make the crop exact:

        * ``np.nonzero`` over a contiguous crop that contains every mask
          cell yields those cells in the SAME row-major order as over
          the whole window, so adding the crop origin back (exact
          integer arithmetic) reproduces the same index array, hence the
          same 1-D products and the same 1-D reductions;
        * the only shape-locked reduction, ``buffer.sum()``, is left on
          the full window.
        """
        cj, ci = seed
        found_box = None
        converged = False
        iterations = 0
        for iterations in range(1, CENTROID_MAX_ITERATIONS + 1):
            j0 = max(0, int(math.floor(cj)) - radius_int)
            j1 = min(ny_w, int(math.ceil(cj)) + radius_int + 1)
            i0 = max(0, int(math.floor(ci)) - radius_int)
            i1 = min(nx_w, int(math.ceil(ci)) + radius_int + 1)
            step = qualifies[j0:j1, i0:i1] & (
                ((jj[j0:j1] - cj) ** 2 + (ii[:, i0:i1] - ci) ** 2)
                <= radius2)
            if not step.any():
                break
            for pj0, pj1, pi0, pi1 in dirty:
                buffer[pj0:pj1, pi0:pi1] = 0.0
            dirty.clear()
            np.copyto(buffer[j0:j1, i0:i1], deficit[j0:j1, i0:i1],
                      where=step)
            dirty.append((j0, j1, i0, i1))
            # The EXCEEDANCE total, which is also the basin's weight.
            # Kept separate from the normaliser below: when the field is
            # degenerate the normaliser becomes a cell count, and
            # returning that as the weight would let a bigger-but-flatter
            # basin outrank a deeper one on a tie.
            exceedance = float(buffer.sum())
            wj, wi = np.nonzero(step)
            if exceedance <= 0.0:
                w = np.ones(wj.size, dtype=np.float64)
                norm = float(wj.size)
            else:
                w = buffer[j0:j1, i0:i1][wj, wi]
                norm = exceedance
            new_cj = float(((wj + j0) * w).sum() / norm)
            new_ci = float(((wi + i0) * w).sum() / norm)
            found_box = (step, j0, i0, exceedance)
            moved = math.hypot(new_cj - cj, new_ci - ci)
            cj, ci = new_cj, new_ci
            if moved < CENTROID_TOLERANCE_CELLS:
                converged = True
                break
        if found_box is None:                           # pragma: no cover
            return (cj, ci), None, False, iterations, -math.inf
        step, j0, i0, exceedance = found_box
        # The basin's WEIGHT is what makes it a centre rather than a
        # coincidence: the summed exceedance it is supported by.  It is
        # the same full-window reduction the loop already made.
        return (cj, ci), (step, j0, i0), converged, iterations, exceedance

    # TWO SEEDS, AND THE HEAVIER BASIN WINS.  A fixed point supported by
    # almost nothing is still a fixed point -- seed the iteration on one
    # isolated deep cell and the disc around it can contain only that
    # cell, which is self-consistent and is not a storm.  Seeding also
    # from the region's own unbounded centroid gives a second basin that
    # is multi-cell by construction, and taking the heavier of the two
    # makes the rule explicit rather than lucky.  On a clean field both
    # seeds converge to the same point and the choice is a formality
    # (MEASURED: ten scattered starts, one basin, spread 12-88 m).
    extremum = np.unravel_index(
        int(np.nanargmax(np.where(qualifies, window, -np.inf))),
        window.shape)
    seeds = [(float(extremum[0]), float(extremum[1])), centroid_of(qualifies)]
    best = None
    for seed in seeds:
        candidate = settle(seed)
        if best is None or candidate[4] > best[4]:
            best = candidate
    (cj, ci), mask_box, converged, iterations, _ = best
    if mask_box is None:                                # pragma: no cover
        return None
    step, j0, i0 = mask_box
    # Back to a full-window mask ONCE, outside the iteration, for the
    # reported cell count, the extremum and the competing-centre pass.
    mask = np.zeros_like(qualifies)
    mask[j0:j0 + step.shape[0], i0:i0 + step.shape[1]] = step
    if not mask.any():                                  # pragma: no cover
        return None

    found = {
        "ci": ci + i_slice.start, "cj": cj + j_slice.start,
        "cells": int(mask.sum()),
        "max_value": float(window[mask].max()),
        "iterations": int(iterations),
        "converged": bool(converged),
    }
    # A competing centre: the best qualifying cell OUTSIDE the located
    # core, when it is comparably deep.  One extra pass, and it is the
    # difference between "the storm is here" and "the storm is here, and
    # there is another one that may take over".
    outside = qualifies & ~mask
    if outside.any():
        rival = float(window[outside].max())
        core = float(window[mask].max())
        if core > threshold and (rival - threshold) >= (
                COMPETING_CENTRE_FRACTION * (core - threshold)):
            rj, ri = np.unravel_index(
                int(np.nanargmax(np.where(outside, window, -np.inf))),
                window.shape)
            found["competing_centre"] = {
                "cell_ij": [float(ri) + i_slice.start,
                            float(rj) + j_slice.start],
                "distance_cells": round(math.hypot(float(rj) - cj,
                                                   float(ri) - ci), 3),
                "depth_ratio": round((rival - threshold)
                                     / (core - threshold), 3),
            }
    return found


def signal_closure(plane: np.ndarray, box: tuple[slice, slice],
                   threshold: float, *, centre=None,
                   radius_cells: float | None = None) -> dict:
    """The NumPy form."""
    ny, nx = int(plane.shape[-2]), int(plane.shape[-1])
    j_slice, i_slice = box
    window = plane[j_slice, i_slice]
    finite = np.isfinite(window)
    # ONE SHAPE on every return, including this one: the function is
    # public, and a caller reading a key off the blank verdict that
    # every other path carries would raise KeyError on exactly the
    # empty-or-all-NaN box it exists to report.
    blank = {"closed": False, "qualifying_cells": 0,
             "boundary_qualifying_cells": 0, "boundary_cells_in_box": 0,
             "box_cells": int(window.size),
             "open_sides": 0, "centre_margin_cells": None,
             "radius_cells": (None if radius_cells is None
                              else round(float(radius_cells), 3))}
    if window.size == 0 or not bool(finite.any()):
        return blank
    floor_value = float(window[finite].min())
    with np.errstate(invalid="ignore"):
        qualifies = finite & (window <= floor_value + float(threshold))
    ring = np.zeros(window.shape, dtype=bool)
    margins = []
    sides = 0
    jj, ii = np.mgrid[j_slice.start:j_slice.stop, i_slice.start:i_slice.stop]
    if int(j_slice.start) > 0:
        ring[0, :] = True
        sides += 1
        if centre is not None:
            margins.append(float(centre[1]) - int(j_slice.start))
    if int(j_slice.stop) < ny:
        ring[-1, :] = True
        sides += 1
        if centre is not None:
            margins.append(int(j_slice.stop) - 1 - float(centre[1]))
    if int(i_slice.start) > 0:
        ring[:, 0] = True
        sides += 1
        if centre is not None:
            margins.append(float(centre[0]) - int(i_slice.start))
    if int(i_slice.stop) < nx:
        ring[:, -1] = True
        sides += 1
        if centre is not None:
            margins.append(int(i_slice.stop) - 1 - float(centre[0]))
    contact = qualifies & ring
    if centre is not None and radius_cells is not None:
        # Only the cells the answer was actually drawn from.  A trailing
        # trough that reaches the box edge far from the centre did not
        # move the centroid a millimetre, and holding a nest on it would
        # be refusing a storm that is plainly there.
        reach = ((ii - float(centre[0])) ** 2
                 + (jj - float(centre[1])) ** 2) <= float(radius_cells) ** 2
        contact = contact & reach
    on_edge = int(np.count_nonzero(contact))
    return {"closed": on_edge == 0,
            "qualifying_cells": int(np.count_nonzero(qualifies)),
            "boundary_qualifying_cells": on_edge,
            "boundary_cells_in_box": int(np.count_nonzero(qualifies & ring)),
            "box_cells": int(window.size),
            "open_sides": sides,
            "centre_margin_cells": (None if not margins
                                    else round(min(margins), 3)),
            "radius_cells": (None if radius_cells is None
                             else round(float(radius_cells), 3))}


def boundary_reason(plane, box, center, *, extremum: str,
                    radius_cells=None, signal: str | None = None) -> str | None:
    """The NumPy form."""
    if extremum not in ("minimum", "maximum"):
        raise ValueError(
            "boundary_reason needs extremum='minimum' or 'maximum'; it is "
            "which end of the tracked field is the centre, and there is no "
            "sense to assume for a field whose configuration states one")
    values = np.asarray(plane)
    if values.ndim != 2 or min(values.shape) < 3:
        return None
    ny, nx = values.shape
    js, is_ = box
    window = values[js, is_]
    if window.size == 0:
        return None
    jj, ii = np.mgrid[js.start:js.stop, is_.start:is_.stop]
    mask = np.isfinite(window)
    if radius_cells is not None:
        ci, cj = center
        mask &= (ii - ci) ** 2 + (jj - cj) ** 2 <= float(radius_cells) ** 2
    finite = window[mask]
    if finite.size < 2 or float(finite.max()) == float(finite.min()):
        return None
    peak = float(finite.min()) if extremum == "minimum" else float(finite.max())
    extrema = mask & (window == peak)
    boundary = (ii == 0) | (ii == nx - 1) | (jj == 0) | (jj == ny - 1)
    if np.any(extrema) and np.all(boundary[extrema]):
        return (f"tracked {signal or 'signal'} {extremum} reached the "
                "parent-domain boundary; an enclosed center is no longer "
                "resolved")
    return None


# ------------------------------------------------- a child made from an archived parent (gpuwm/offline_child.py)

def parent_alt(phi_total, mu, coeffs, znw, *, p_top, hypsometric_opt):
    f32 = np.float32
    phi = np.asarray(phi_total, dtype=np.float32)
    dphi = np.asarray(phi[1:] - phi[:-1], dtype=np.float32)
    mu = np.asarray(mu, dtype=np.float32)[None]
    if int(hypsometric_opt) == 2:
        c3f, c4f, c3h, c4h = (np.asarray(coeffs[name], dtype=np.float32)[:, None, None]
                              for name in ("c3f", "c4f", "c3h", "c4h"))
        top = f32(p_top)
        pfu = np.asarray(c3f[1:] * mu + c4f[1:] + top, dtype=np.float32)
        dpf = np.asarray((c3f[:-1] - c3f[1:]) * mu + (c4f[:-1] - c4f[1:]), dtype=np.float32)
        phm = np.asarray(c3h * mu + c4h + top, dtype=np.float32)
        return np.asarray(dphi / phm / log1pf_array(np.asarray(dpf / pfu, dtype=np.float32)), dtype=np.float32)
    znw = np.asarray(znw, dtype=np.float32).reshape(-1)
    rdnw = np.asarray(f32(1.0) / (znw[1:] - znw[:-1]), dtype=np.float32)[:, None, None]
    c1h, c2h = (np.asarray(coeffs[name], dtype=np.float32)[:, None, None] for name in ("c1h", "c2h"))
    return np.asarray(-dphi * rdnw / (c1h * mu + c2h), dtype=np.float32)


def tiles_as_landusef(weights, index, nlcat):
    out = np.zeros((nlcat,) + weights.shape[1:], dtype=np.float32)
    jj, ii = np.indices(weights.shape[1:])
    for tile in range(weights.shape[0]):
        out[index[tile] - 1, jj, ii] += weights[tile]
    return out


def ice_thickness_on_child(thickness, ice, interpolate):
    thickness, ice = (np.asarray(value, dtype=np.float32) for value in (thickness, ice))
    has = (thickness > 0) & (ice > 0)
    metres = np.asarray(interpolate(np.where(has, thickness, np.float32(0))), dtype=np.float32)
    share = np.asarray(interpolate(has.astype(np.float32)), dtype=np.float32)
    return np.where(share > 0, metres / np.where(share > 0, share, np.float32(1)), np.float32(0)).astype(np.float32)


def couple_parent(raw, scalars, coeffs, mux, muy):
    total_mu = raw["MUB"] + raw["MU"]
    c1h, c2h, c1f, c2f = (np.asarray(coeffs[name], dtype=np.float32)[:, None, None] for name in ("c1h", "c2h", "c1f", "c2f"))
    chm = c1h * total_mu[None] + c2h
    chf = c1f * total_mu[None] + c2f
    result = {"u": (c1h * mux[None] + c2h) * raw["U"] / raw["MAPFAC_U"][None],
              "v": (c1h * muy[None] + c2h) * raw["V"] / raw["MAPFAC_V"][None],
              "w": chf * raw["W"] / raw["MAPFAC_M"][None], "theta": chm * raw["T"], "phi": chf * raw["PH"],
              "mu": raw["MU"][None]}
    result.update({name: chm * value for name, value in scalars.items()})
    return result, chm
