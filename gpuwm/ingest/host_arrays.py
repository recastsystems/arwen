"""Large host setup arrays copied directly by bounded native workers."""
from __future__ import annotations
import ctypes
import numpy as np


def _entry(library, name):
    """One entry of the library, or a stop that says the library is older than this package."""
    entry = getattr(library, name, None)
    if entry is None:
        from gpuwm import native_package
        from gpuwm.ingest.cpu_backend import resolve_cpu_bridge
        raise RuntimeError(
            f"the CPU preprocessing library {resolve_cpu_bridge()} is older than this gpuwm: it has no {name}.  Build "
            f"tools/grib1_bridge or run `{native_package.stage_command('gpuwm_preprocess_cpu')}`")
    return entry


def _library():
    from gpuwm.core import portable_math as pm
    return pm, pm._need()


def copy_float32(target, source, *, workers=None):
    """Return whether a supported native copy filled this host target."""
    if (not isinstance(target, np.ndarray) or not isinstance(source, np.ndarray) or source.shape != target.shape
            or source.dtype not in (np.float64, np.float32)
            or target.dtype != np.float32 or not target.flags.writeable
            or not source.flags.c_contiguous or not target.flags.c_contiguous
            or not source.flags.aligned or not target.flags.aligned
            or np.shares_memory(source, target)):
        return False
    pm, library = _library()
    entry = _entry(library, "gpuwm_host_copy_f64_f32" if source.dtype == np.float64 else "gpuwm_parallel_copy_f32")
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    entry.argtypes = [pointer, pointer, size, size]
    entry.restype = ctypes.c_int32
    result = entry(source.ctypes.data, target.ctypes.data, source.size, pm._workers(workers))
    if result:
        raise RuntimeError(f"native host setup copy failed with code {result}")
    return True


def stagger_pressure(source, axis, *, workers=None):
    """Return an exact native staggered array, or None for the reference path."""
    if (not isinstance(source, np.ndarray) or source.dtype != np.float64
            or source.ndim != 3 or not source.flags.c_contiguous or not source.flags.aligned
            or source.size == 0 or axis not in (1, 2)):
        return None
    pm, library = _library()
    entry = _entry(library, "gpuwm_host_stagger_f64")
    shape = list(source.shape)
    shape[axis] += 1
    target = np.empty(shape, dtype=np.float64)
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    entry.argtypes = [pointer, pointer, size, size, size, ctypes.c_uint32, size]
    entry.restype = ctypes.c_int32
    result = entry(source.ctypes.data, target.ctypes.data, *source.shape,
                   axis, pm._workers(workers))
    if result:
        raise RuntimeError(f"native host pressure staggering failed with code {result}")
    return target


def moist_pressure(pressure_guess, qtot, dry_mass, base, coord, *, workers=None):
    """Fuse the reference moist-pressure recurrence over independent columns."""
    if (not isinstance(pressure_guess, np.ndarray) or pressure_guess.ndim != 3
            or pressure_guess.dtype != np.float64 or pressure_guess.size == 0):
        return None
    levels = pressure_guess.shape[0]
    arrays = (qtot, dry_mass, base.mub, base.pb,
              coord.c1f, coord.c2f, coord.rdn, coord.rdnw)
    shapes = (pressure_guess.shape, pressure_guess.shape[1:],
              pressure_guess.shape[1:], pressure_guess.shape,
              (levels + 1,), (levels + 1,), (levels,), (levels,))
    if any(not isinstance(value, np.ndarray) or value.dtype != np.float64
           or value.shape != shape or not value.flags.c_contiguous
           or not value.flags.aligned for value, shape in zip(arrays, shapes)):
        return None
    pm, library = _library()
    entry = _entry(library, "gpuwm_host_moist_pressure_f64")
    target = np.empty(pressure_guess.shape, dtype=np.float64)
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    entry.argtypes = [pointer] * 9 + [size] * 3
    entry.restype = ctypes.c_int32
    result = entry(*(value.ctypes.data for value in arrays), target.ctypes.data,
                   levels, target.size // levels, pm._workers(workers))
    if result == 3:
        raise ValueError("moist hydrostatic pressure recurrence failed")
    if result:
        raise RuntimeError(f"native moist pressure recurrence failed with code {result}")
    return target


def sum_fields(sources, *, workers=None):
    """Widen and sum independent fields in the original left-to-right order."""
    sources = tuple(sources)
    if (not sources or any(not isinstance(value, np.ndarray)
                          or value.dtype not in (np.float32, np.float64)
                          or not value.flags.c_contiguous or not value.flags.aligned for value in sources)
            or any(value.shape != sources[0].shape for value in sources)):
        return None
    pm, library = _library()
    entry = _entry(library, "gpuwm_host_sum_f64")
    target = np.empty(sources[0].shape, dtype=np.float64)
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    source_pointers = (pointer * len(sources))(*(value.ctypes.data for value in sources))
    kinds = (ctypes.c_uint32 * len(sources))(*(value.itemsize for value in sources))
    entry.argtypes = [ctypes.POINTER(pointer), ctypes.POINTER(ctypes.c_uint32),
                      size, pointer, size, size]
    entry.restype = ctypes.c_int32
    result = entry(source_pointers, kinds, len(sources), target.ctypes.data,
                   target.size, pm._workers(workers))
    if result:
        raise RuntimeError(f"native host field sum failed with code {result}")
    return target


def difference_float32(target, first, second, *, workers=None):
    """Fill target with the exact widened subtraction followed by f32 cast."""
    if (not isinstance(target, np.ndarray) or target.dtype != np.float32
            or not target.flags.c_contiguous or not target.flags.aligned or not target.flags.writeable
            or any(not isinstance(value, np.ndarray) or value.dtype != np.float64
                   or not value.flags.c_contiguous or not value.flags.aligned or value.shape != target.shape
                   or np.shares_memory(value, target) for value in (first, second))):
        return False
    pm, library = _library()
    entry = _entry(library, "gpuwm_host_difference_f64_f32")
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    entry.argtypes = [pointer, pointer, pointer, size, size]
    entry.restype = ctypes.c_int32
    result = entry(first.ctypes.data, second.ctypes.data, target.ctypes.data,
                   target.size, pm._workers(workers))
    if result:
        raise RuntimeError(f"native host state difference failed with code {result}")
    return True


def deepest_level(pressure, field, *, workers=None):
    """Each column's ``field`` value at its level of greatest ``pressure``.

    The surface pseudo-level WPS takes for a number field that has no
    two-metre product, whichever way the source levels run.  The level is
    the first one holding the column's maximum and a NaN pressure counts
    as the maximum, the order :func:`numpy.argmax` reads a column in, so
    the result is byte for byte ``take_along_axis(field, argmax(pressure,
    axis=0)[None], axis=0)[0]``.  Returns ``None`` for the reference path
    (a device array, an unsupported layout, or a library that predates
    the entry).
    """
    if (not isinstance(pressure, np.ndarray) or not isinstance(field, np.ndarray)
            or pressure.dtype not in (np.float32, np.float64) or field.dtype != np.float32
            or pressure.ndim != 3 or pressure.shape != field.shape or pressure.size == 0
            or not pressure.flags.c_contiguous or not field.flags.c_contiguous
            or not pressure.flags.aligned or not field.flags.aligned):
        return None
    pm, library = _library()
    entry = _entry(library, "gpuwm_host_deepest_level_f32")
    levels = pressure.shape[0]
    target = np.empty(pressure.shape[1:], dtype=np.float32)
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    entry.argtypes = [pointer, ctypes.c_uint32, pointer, pointer, size, size, size]
    entry.restype = ctypes.c_int32
    result = entry(pressure.ctypes.data, pressure.itemsize, field.ctypes.data,
                   target.ctypes.data, levels, target.size, pm._workers(workers))
    if result:
        raise RuntimeError(f"native host deepest-level selection failed with code {result}")
    return target


def geopotential_cache(state, source, gravity):
    """Return whether the exact native store/cache operation was available."""
    if (source.ndim < 1 or source.dtype != np.float64 or not source.flags.c_contiguous or not source.flags.aligned
            or source.size == 0 or source.shape != state.phb.shape
            or state.phb.dtype != np.float32 or state.dphb_resid.dtype != np.float32
            or state.dphb_resid.shape != source[1:].shape
            or not state.phb.flags.c_contiguous or not state.dphb_resid.flags.c_contiguous
            or not state.phb.flags.aligned or not state.dphb_resid.flags.aligned
            or not state.phb.flags.writeable or not state.dphb_resid.flags.writeable
            or np.shares_memory(source, state.phb)
            or np.shares_memory(source, state.dphb_resid)
            or np.shares_memory(state.phb, state.dphb_resid)):
        return False
    state._phb_host, state._dz_min = _split_geopotential(source, state.phb, state.dphb_resid, gravity)
    return True


def geopotential_parts(source, gravity):
    """``(f32 profile, f32 correction of its layers, f64 snapshot, thinnest half layer or None)`` of a base geopotential."""
    source = contiguous(source)
    stored = np.empty(source.shape, dtype=np.float32)
    residual = np.empty((source.shape[0] - 1, *source.shape[1:]), dtype=np.float32)
    return (stored, residual, *_split_geopotential(source, stored, residual, gravity))


def _split_geopotential(source, stored, residual, gravity):
    pm, library = _library()
    entry = _entry(library, "gpuwm_host_geopotential")
    snapshot = np.empty_like(source)
    minimum = ctypes.c_double()
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    entry.argtypes = [pointer, pointer, pointer, pointer, size, size,
                      ctypes.c_double, ctypes.POINTER(ctypes.c_double), size]
    entry.restype = ctypes.c_int32
    result = entry(source.ctypes.data, stored.ctypes.data, snapshot.ctypes.data,
                   residual.ctypes.data, source.shape[0],
                   source.size // source.shape[0], gravity, ctypes.byref(minimum), pm._workers(None))
    if result:
        raise RuntimeError(f"native host geopotential cache failed with code {result}")
    if source.shape[0] <= 2:
        return snapshot, None
    if np.isnan(minimum.value):
        # Preserve the original reduction's NaN/signed-zero behavior for
        # unusual profiles, without changing the normal data path.
        height = 0.5 * (source[:-1] + source[1:]) / gravity
        return snapshot, float(np.diff(height, axis=0).min())
    return snapshot, minimum.value


# ------------------------------------------------- the start state's arithmetic (tools/grib1_bridge/src/real_init.rs)

#: What gpuwm_real_convert_f64 computes, by the number it takes.
_CONVERSIONS = {name: code for code, name in enumerate((
    "potential_temperature", "temperature", "specific_volume", "saturation_mixing_ratio", "stratospheric_cap",
    "relative_humidity", "mixing_ratio", "dewpoint_humidity", "dewpoint_humidity_ungrib", "surface_pressure",
    "vertical_velocity", "qv_floor", "assembled_surface", "dry_mass", "difference"))}
_NEAR_GROUND = {"two_metre_on_our_ground": 0, "under_mixed_air": 1, "inversion": 2, "wind": 3, "under_inversion": 4,
                "ground_humidity": 5}
_P, _N, _U, _D, _I, _F = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_double, ctypes.c_int32,
                          ctypes.c_float)
_ENTRIES = {
    "gpuwm_real_convert_f64": [_U, _P, _P, _N, _P, _N, _P, _N, _N],
    "gpuwm_real_integrate_moisture_f64": [_P] * 9 + [_N, _N, _D, _D, _P, _P, _P, _N],
    "gpuwm_real_base_state_f64": [_P, _P, _P, _P, _U, _N, _N, _P, _P, _P, _P, _P, _N],
    "gpuwm_glibc_log1pf": [_P, _P, _N, _N],
    "gpuwm_glibc239_unary_array_f32": [_U, _P, _P, _N, _N],
    "gpuwm_real_geopotential_split_f32": [_P, _P, _P, _P, _P, _D, _U, _N, _N, _P, _N],
    "gpuwm_real_half_level_height_f64": [_P, _P, _P, _P, _D, _D, _U, _N, _N, _P, _N],
    "gpuwm_real_pressure_ladder_f64": [_P, _P, _P, _D, _N, _N, _P, _N],
    "gpuwm_real_near_ground_f64": [_U, _P, _N, _P, _N, _P, _N, _N, _N, _P, _N, _N],
    "gpuwm_real_keep_vapour_f64": [_P, _P, _P, _D, _D, _D, _N, _N],
    "gpuwm_real_first_level_above": [_P, _U, _P, _U, _P, _N, _N, _P, _N],
    "gpuwm_field_gather": [_P, _U, _P, _P, _P, _U, _N],
    "gpuwm_field_scan": [_P, _U, _N, _D, _D, _P, _N],
    "gpuwm_field_take_levels": [_P, _P, _N, _N, _N, _P, _N],
    "gpuwm_real_lowest_level_gap": [_P, _U, _P, _N, _N, _P],
    "gpuwm_real_interface_w_f32": [_P, _N, _N, _P, _N],
    "gpuwm_state_eos_f32": [_P, _P, _P, _U, _N, _N, _N, _N],
    "gpuwm_drop_lost_numbers_f32": [_P, _P, _N, _F, _F, _U, _P, _N],
    "gpuwm_boundary_tendency": [_P, _P, _U, _N, _D, _P, _N],
    "gpuwm_clamp_to_bounds_f64": [_P, _N, _D, _D, _D, _D, _D, _D, _P, _P, _P, _N],
    "gpuwm_level_statistics_f64": [_P, _P, _N, _N, _P, _P],
    "gpuwm_level_outside_f64": [_P, _P, _N, _N, _P, _P, _P],
    "gpuwm_soil_outside_f64": [_P, _P, _N, _N, _D, _D, _P, _P],
    "gpuwm_integer_categories": [_P, _N, _P, _N],
    "gpuwm_match_soil": [_P, _P, _N, _I, _P, _N],
    "gpuwm_land_categories": [_P, _P, _P, _N, _P, _D, _P, _P, _P, _P, _P, _N],
    "gpuwm_reconcile_land": [_P, _P, _P, _P, _P, _N, _I, _I, _P, _N],
    "gpuwm_first_other_category": [_P, _P, _N, _P, _N, _P, _N],
    "gpuwm_landuse_fields": [_P, _P, _P, _P, _P, _P, _P, _P, _N, _P, _N, _D, _U, _P, _N],
    "gpuwm_land_share_f32": [_P, _D, _P, _N, _D, _P, _N],
    "gpuwm_hold_ring": [_U, _P, _P, _P, _P, _N, _N, _N, _N, _D, _P, _P, _P, _P, _N],
    "gpuwm_ring_band_wind": [_P, _U, _P, _P, _U, _P, _P, _U, _P, _N, _N, _N, _D, _D, _P, _P, _N],
    "gpuwm_ring_knots": [_P, _P, _P, _N, _N, _N, _N, _N, _D, _U, _P, _N],
    "gpuwm_ring_volume": [_U, _P, _P, _P, _P, _P, _P, _N, _D, _N],
    "gpuwm_box_mean": [_P, _P, _N, _N, _D, _D, _P, _N],
    "gpuwm_texture_downscale": [_P, _P, _P, _N, _N, _P, _P, _P, _P, _N],
    "gpuwm_deep_soil_downscale": [_P, _P, _P, _P, _P, _N, _N, _P, _P, _N],
    "gpuwm_ice_onto": [_P, _P, _N, _N, _P, _P, _P, _N, _P, _P, _P, _N],
    "gpuwm_blend_fields": [_P, _U, _N, _N, _P, _P, _P, _N, _P, _N],
    "gpuwm_footprint_mean": [_P, _U, _N, _N, _P, _P, ctypes.c_int64, _P, _N, _P, _P, _N],
    "gpuwm_sample_land": [_P, _U, _P, _N, _N, _N, _P, _P, _N, _N, _P, _P, _N],
    "gpuwm_soil_water_remap": [_P, _U, _N, _N, _P, _P, _U, _P, _U, _P, _P, _P, _N],
    "gpuwm_sea_ice_column_f32": [_P, _P, _P, _P, _P, _N, _N, _P, _P, _P, _P, _N],
    "gpuwm_field_take_columns": [_P, _N, _N, _N, _P, _N, _P, _N],
    "gpuwm_window_max_f64": [_P, _N, _N, _N, _P, _N],
    "gpuwm_crest_band_wind": [_P, _P, _P, _P, _P, _N, _N, _N, _D, _P, _D, _P, _P, _N],
    "gpuwm_strongest_courant_wind": [_P, _P, _U, _N, _N, _N, _P, _N],
    "gpuwm_nearest_points": [_P, _N, _P, _N, _N, _N, _D, _P, _P, _N],
    "gpuwm_covered_rim": [_P, _N, _N, _N, _P],
    "gpuwm_snow_ease_edge": [_P, _P, _P, _P, _P, _P, _N, _P, _P, _P, _N],
    "gpuwm_pack_bits": [_P, _N, _P, _N],
    "gpuwm_flagged_columns": [_P, _N, _N, _N, _P, _P, _U, _N],
    "gpuwm_field_formula": [_P, _N, _P, _N, _P, _N, _P, _U, ctypes.c_int64, _P, _N],  # gpuwm/ingest/field_formula.py
    "gpuwm_field_sum": [_P, _U, _N, _U, _P],
    "gpuwm_storm_centre": [_P, _U, _N, _N, _D, _P, _P],
    "gpuwm_mapped_hydraulics": [_P, _N, _N, _D, _P, _N, _P, _P, _N, _D, _D, _U, _N, _P, _P, _N],
    "gpuwm_selected": [_P, _N, _P, _N, _P, _N],
    "gpuwm_class_that_holds": [_P, _N, _P, _N, _P, _N, _D, _P, _P, _N],
}
#: What an entry returns for a value the caller must refuse.
REFUSED = 3


def _call(name, *arguments, allowed=(REFUSED,)):
    """Run one entry of the CPU preparation library; 0 or a code of ``allowed``.

    A library that is missing or older than this package stops the run here and says so.
    """
    pm, library = _library()
    entry = _entry(library, name)
    if entry.argtypes is None:
        entry.argtypes = _ENTRIES[name]
        entry.restype = _I
    code = entry(*arguments)
    if code and code not in allowed:
        raise RuntimeError(f"{name} failed in the CPU preprocessing library (code {code})")
    return code


def _threads(workers, size):
    from gpuwm.core import portable_math as pm
    return pm._workers(workers, size)


def contiguous(value, dtype=np.float64, *, workers=None):
    """``value`` (a field on the card is fetched) as one C-ordered block of ``dtype``: itself when it is one, else a
    native copy of up to four dimensions."""
    value = np.asarray(value.get() if hasattr(value, "get") else value)
    dtype = np.dtype(dtype)
    if not value.flags.aligned and _one_block(value) and value.size:
        value = duplicate(value, workers=workers)
    if value.dtype == dtype and value.flags.c_contiguous and value.flags.aligned:
        return value
    real, simple = (np.float32, np.float64), ("int32", "int64", "uint32", "float32", "float64")
    if value.dtype in real and dtype in real and value.flags.aligned and 1 <= value.ndim <= 3 and value.size:
        return owned(value, dtype, workers=workers)
    if value.dtype in (*simple, "bool") and dtype in simple and 1 <= value.ndim <= 4 and value.size:
        from gpuwm.ingest.field_formula import compute
        return compute("value", value=value, dtype=dtype, workers=workers)
    return np.require(value, dtype=dtype, requirements=["C", "A"]).reshape(value.shape)


def frozen(value, *, workers=None):
    """A read-only copy of an array on the storage of a ``bytes`` object, which nothing can write any more."""
    value = _block(value)
    if value.dtype.hasobject or not value.size:
        return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
    make = ctypes.pythonapi.PyBytes_FromStringAndSize
    make.restype, make.argtypes = ctypes.py_object, [_P, ctypes.c_ssize_t]
    held = make(None, value.nbytes)   # filled here, before anyone else has it
    out = np.frombuffer(held, dtype=value.dtype).reshape(value.shape)
    _call("gpuwm_copy_bytes", value.ctypes.data, out.ctypes.data, value.nbytes, _threads(workers, value.size))
    return out


def owned(value, dtype=np.float64, *, workers=None):
    """A new C-ordered block of ``dtype`` holding ``value`` (f32 or f64, up to three dimensions)."""
    if value.dtype not in (np.float32, np.float64) or value.ndim > 3:
        return np.array(value, dtype=dtype, order="C")
    target = np.empty(value.shape, dtype=dtype)
    if value.size == 0:
        return target
    pad = 3 - value.ndim
    shape = (_N * 3)(*(1,) * pad, *value.shape)
    strides = (ctypes.c_ssize_t * 3)(*(0,) * pad, *value.strides)
    _call("gpuwm_field_gather", value.ctypes.data, value.itemsize, strides, shape, target.ctypes.data,
          target.itemsize, _threads(workers, value.size))
    return target


def take_levels(value, order, *, workers=None):
    """``value[order]`` along the first axis, copied by the native workers."""
    value = np.asarray(value)
    order = np.asarray(order, dtype=np.int64)
    if not value.flags.c_contiguous or value.size == 0 or value.dtype.hasobject:
        value = np.ascontiguousarray(value)
    out = np.empty((order.size, *value.shape[1:]), dtype=value.dtype)
    if out.size:
        _call("gpuwm_field_take_levels", value.ctypes.data, order.ctypes.data, value.shape[0], order.size,
              value.itemsize * (value.size // value.shape[0]), out.ctypes.data, _threads(workers, out.size))
    return out


def take_columns(value, order, *, workers=None):
    """``value[..., order]``, copied by the native workers."""
    value = np.ascontiguousarray(value)
    order = np.ascontiguousarray(order, dtype=np.int64)
    out = np.empty((*value.shape[:-1], order.size), dtype=value.dtype)
    if out.size:
        _call("gpuwm_field_take_columns", value.ctypes.data, value.itemsize, value.size // value.shape[-1],
              value.shape[-1], order.ctypes.data, order.size, out.ctypes.data, _threads(workers, out.size))
    return out


class FieldScan(ctypes.Structure):
    """What one pass over a field found; least and greatest are of its finite values."""
    _fields_ = [(name, ctypes.c_uint64) for name in (
        "non_finite", "zero", "negative", "not_positive", "above", "under")] + [
        ("least", _D), ("greatest", _D), ("first_non_finite", ctypes.c_uint64), ("first_least", ctypes.c_uint64)]


def scan(field, *, above=np.inf, under=-np.inf, workers=None):
    """Count and range ``field`` (f32 or f64) in one native pass."""
    field = np.asarray(field)
    if field.dtype not in (np.float32, np.float64) or not field.flags.c_contiguous or not field.flags.aligned:
        field = contiguous(field, np.float32 if field.dtype == np.float32 else np.float64, workers=workers)
    out = FieldScan()
    _call("gpuwm_field_scan", field.ctypes.data, field.itemsize, field.size, float(above), float(under),
          ctypes.byref(out), _threads(workers, field.size))
    return out


def finite_and_positive(field, *, workers=None):
    found = scan(field, workers=workers)
    return found.non_finite == 0 and found.not_positive == 0


def convert(name, operands, constants=(), *, workers=None):
    """One elementwise f64 conversion of the start state, or None for a value the caller must refuse."""
    operands = [np.asarray(value) for value in operands]
    shape = np.broadcast_shapes(*(value.shape for value in operands))
    size = int(np.prod(shape, dtype=np.int64))
    ready = [np.asarray(value, dtype=np.float64).reshape(1) if value.size == 1 and size != 1
             else contiguous(value if value.shape == shape else np.broadcast_to(value, shape), workers=workers)
             for value in operands]
    out = np.empty(shape, dtype=np.float64)
    if size == 0:
        return out
    count = len(ready)
    given = (_D * max(1, len(constants)))(*constants)
    code = _call("gpuwm_real_convert_f64", _CONVERSIONS[name], (_P * count)(*(value.ctypes.data for value in ready)),
                 (_N * count)(*(value.size for value in ready)), count, given, len(constants), out.ctypes.data, size,
                 _threads(workers, size))
    return None if code == REFUSED else out


def near_ground(name, surface, volume=(), constants=(), *, levels=1, out=None, answers=1, workers=None):
    """One of the near-ground steps of an isobaric source (f64 fields); ``out`` is a column changed in place."""
    surface = [contiguous(value, workers=workers) for value in surface]
    volume = [contiguous(value, workers=workers) for value in volume]
    columns = surface[0].size
    if any(value.size != columns for value in surface) or any(value.size != columns * levels for value in volume):
        raise ValueError("near-ground fields do not share one grid")
    results = [out] if out is not None else [
        np.empty(volume[0].shape if name == "under_inversion" else surface[0].shape) for _ in range(answers)]
    pointers = lambda values: (_P * max(1, len(values)))(*(value.ctypes.data for value in values))
    _call("gpuwm_real_near_ground_f64", _NEAR_GROUND[name], pointers(surface), len(surface), pointers(volume),
          len(volume), (_D * len(constants))(*constants), len(constants), levels, columns, pointers(results),
          len(results), _threads(workers, columns * levels))
    return results[0] if answers == 1 else tuple(results)


def keep_vapour(line, temperature, humidity, constants, *, workers=None):
    """``humidity`` where ``temperature`` left ``line``, changed so that the vapour stays; changes and returns it."""
    line, temperature = contiguous(line, workers=workers), contiguous(temperature, workers=workers)
    humidity = contiguous(humidity, workers=workers)
    _call("gpuwm_real_keep_vapour_f64", line.ctypes.data, temperature.ctypes.data, humidity.ctypes.data, *constants,
          humidity.size, _threads(workers, humidity.size))
    return humidity


def first_level_above(values, pressure, limit, *, workers=None):
    """Each column's value at its first level (from the ground up) with a pressure below ``limit``."""
    kinds = [np.float32 if np.asarray(value).dtype == np.float32 else np.float64 for value in (values, pressure)]
    values, pressure = (contiguous(value, kind, workers=workers) for value, kind in zip((values, pressure), kinds))
    limit = contiguous(limit, workers=workers)
    if values.shape != pressure.shape or limit.shape != values.shape[1:]:
        raise ValueError("source levels and their surface do not share one grid")
    out = np.empty(limit.shape, dtype=values.dtype)
    _call("gpuwm_real_first_level_above", values.ctypes.data, values.itemsize, pressure.ctypes.data,
          pressure.itemsize, limit.ctypes.data, values.shape[0], limit.size, out.ctypes.data,
          _threads(workers, values.size))
    return out


def pressure_ladder(c3, c4, mass, p_top, *, workers=None):
    """``(c3 * mass + c4 + p_top, it falls with height everywhere)``."""
    c3, c4 = (np.ascontiguousarray(value, dtype=np.float64) for value in (c3, c4))
    mass = contiguous(mass, workers=workers)
    out = np.empty((c3.size, *mass.shape), dtype=np.float64)
    code = _call("gpuwm_real_pressure_ladder_f64", c3.ctypes.data, c4.ctypes.data, mass.ctypes.data, float(p_top),
                 c3.size, mass.size, out.ctypes.data, _threads(workers, out.size))
    return out, code == 0


def integrate_moisture(qv, pressure, temperature, height, psfc, tsfc, qsfc, surface_height, order, gravity, gas,
                       *, workers=None):
    """WRF's integ_moist: ``(dry pressure, vapour's weight, first column with no level above ground or None)``."""
    volumes = [contiguous(value, workers=workers) for value in (qv, pressure, temperature, height)]
    surfaces = [contiguous(value, workers=workers) for value in (psfc, tsfc, qsfc, surface_height)]
    shape = volumes[0].shape
    if any(value.shape != shape for value in volumes) or any(value.shape != shape[1:] for value in surfaces):
        raise ValueError("moisture integral fields do not share one grid")
    order = np.ascontiguousarray(order, dtype=np.int64)
    dry, weight, below = np.empty(shape), np.empty(shape[1:]), _N()
    code = _call("gpuwm_real_integrate_moisture_f64", *(value.ctypes.data for value in volumes + surfaces),
                 order.ctypes.data, shape[0], weight.size, gravity, gas, dry.ctypes.data, weight.ctypes.data,
                 ctypes.byref(below), _threads(workers, dry.size))
    return dry, weight, (int(below.value) if code == REFUSED else None)


def _coordinate(coord, half, full=("c3f", "c4f")):
    return (np.concatenate([np.asarray(getattr(coord, name), dtype=np.float64) for name in half]),
            np.concatenate([np.asarray(getattr(coord, name), dtype=np.float64) for name in full]))


def base_state(coord, terrain, constants, hypsometric_opt, *, workers=None):
    """WRF's analytic base state ``(mub, pb, alb, thb, phb)``, or None for a terrain the caller must refuse."""
    terrain = contiguous(terrain, workers=workers)
    half, full = _coordinate(coord, ("c1h", "c2h", "c3h", "c4h", "dnw"))
    levels = np.asarray(coord.dnw).size
    out = [np.empty(terrain.shape), *(np.empty((levels, *terrain.shape)) for _ in range(3)),
           np.empty((levels + 1, *terrain.shape))]
    code = _call("gpuwm_real_base_state_f64", terrain.ctypes.data, half.ctypes.data, full.ctypes.data,
                 (_D * 9)(*constants), hypsometric_opt, levels, terrain.size,
                 *(value.ctypes.data for value in out), _threads(workers, out[1].size))
    return None if code == REFUSED else out


def geopotential_split(base_geopotential, coord, dry_mass, volume, p_top, hypsometric_opt, *, workers=None):
    """The perturbation geopotential in f32 that best keeps the f64 hydrostatic layers."""
    half, full = _coordinate(coord, ("c1h", "c2h", "c3h", "c4h", "dnw", "rdnw"))
    base, mass, volume = (contiguous(value, workers=workers) for value in (base_geopotential, dry_mass, volume))
    out = np.empty(base.shape, dtype=np.float32)
    _call("gpuwm_real_geopotential_split_f32", base.ctypes.data, half.ctypes.data, full.ctypes.data, mass.ctypes.data,
          volume.ctypes.data, float(p_top), hypsometric_opt, volume.shape[0], mass.size, out.ctypes.data,
          _threads(workers, out.size))
    return out


def half_level_height(coord, dry_mass, volume, p_top, gravity, hypsometric_opt, *, workers=None):
    """Mass-level heights above the ground, m, of the hydrostatic column in f64."""
    half, full = _coordinate(coord, ("c1h", "c2h", "c3h", "c4h", "dnw", "rdnw"))
    mass, volume = contiguous(dry_mass, workers=workers), contiguous(volume, workers=workers)
    out = np.empty(volume.shape, dtype=np.float64)
    _call("gpuwm_real_half_level_height_f64", half.ctypes.data, full.ctypes.data, mass.ctypes.data,
          volume.ctypes.data, float(p_top), gravity, hypsometric_opt, volume.shape[0], mass.size, out.ctypes.data,
          _threads(workers, out.size))
    return out


def lowest_level_gap(pressure, surface):
    """Median of ``(surface - p) / p`` on the source level of greatest pressure."""
    kind = np.float32 if np.asarray(pressure).dtype == np.float32 else np.float64
    pressure, surface = contiguous(pressure, kind), contiguous(surface)
    answer = _D()
    _call("gpuwm_real_lowest_level_gap", pressure.ctypes.data, pressure.itemsize, surface.ctypes.data,
          pressure.shape[0], surface.size, ctypes.byref(answer))
    return answer.value


def interface_w(mass_level_w, *, workers=None):
    """W on the interfaces from W on the mass levels (f32)."""
    w = contiguous(mass_level_w, np.float32, workers=workers)
    out = np.empty((w.shape[0] + 1, *w.shape[1:]), dtype=np.float32)
    _call("gpuwm_real_interface_w_f32", w.ctypes.data, w.shape[0], out[0].size, out.ctypes.data,
          _threads(workers, out.size))
    return out


def glibc_unary(which, value, *, workers=None):
    """glibc's logf (0) or expf (1) of a float32 array (gpuwm/core/noahmp_libm.py, value for value)."""
    source = contiguous(value, np.float32, workers=workers)
    out = np.empty(source.shape, dtype=np.float32)
    if source.size:
        _call("gpuwm_glibc239_unary_array_f32", which, source.ctypes.data, out.ctypes.data, source.size,
              _threads(workers, source.size))
    return out


def log1pf(value, *, workers=None):
    """glibc's log1pf of a float32 array (gpuwm/core/noahmp_libm.py, value for value)."""
    source = contiguous(value, np.float32, workers=workers)
    out = np.empty(source.shape, dtype=np.float32)
    if source.size:
        _call("gpuwm_glibc_log1pf", source.ctypes.data, out.ctypes.data, source.size, _threads(workers, source.size))
    return out


# ------------------------------------------- the hydrometeor receipt (tools/grib1_bridge/src/real_receipts.rs)

_ENTRIES.update({
    "gpuwm_hrrr_labels_encode": [_P, _N, _P, _P],
    "gpuwm_hrrr_labels_free": [_P, _N],
    "gpuwm_hrrr_labels_decode": [ctypes.c_char_p, _N, _P, _N],
    "gpuwm_mask": [_U, _P, _U, _P, _U, ctypes.c_uint8, _P, _U, _N, _N],
    "gpuwm_mask_digest": [_U, _P, _U, _P, _U, ctypes.c_uint8, _N, _P, _P, _P, _N],
    "gpuwm_column_any_f32": [_P, _N, _N, _P, _N],
    "gpuwm_real_hydrometeor_geometry": [_P, _P, _P, _P, _N, _N, _N, _N, ctypes.c_float, _D, _P, _P, _P, _P, _N],
    "gpuwm_real_hydrometeor_labels": [_P] * 7 + [_N, _N, _N, _P, _P, _N],
    "gpuwm_real_hydrometeor_crosscheck": [_P] * 5 + [_N, _N, _P, _P, _N],
})
_TESTS = {"nonzero": 0, "equal": 1, "other": 2, "both": 3, "without": 4, "either": 5}


def encode_hrrr_labels(labels) -> str:
    """One C-order uint8 field as the canonical compressed text in the preparation receipt."""
    if labels.dtype != np.uint8 or not labels.flags.c_contiguous:
        raise ValueError("hydrometeor receipt labels require contiguous bytes")
    text, size = _P(), _N()
    _call("gpuwm_hrrr_labels_encode", labels.ctypes.data, labels.size, ctypes.byref(text), ctypes.byref(size),
          allowed=())
    try:
        return ctypes.string_at(text, size.value).decode("ascii")
    finally:
        _call("gpuwm_hrrr_labels_free", text, size.value, allowed=())


def decode_hrrr_labels(encoded: str, size: int):
    """Only the declared number of label bytes may be written, even for a corrupt receipt."""
    text = encoded.encode("utf-8")
    out = np.empty(size, dtype=np.uint8)
    code = _call("gpuwm_hrrr_labels_decode", text, len(text), out.ctypes.data, size, allowed=(2, 8, 9))
    if code == 8:
        raise ValueError("hydrometeor disposition label encoding is invalid")
    if code == 9:
        raise ValueError("hydrometeor disposition labels are not valid zlib data")
    if code == 2:
        raise ValueError("hydrometeor disposition label payload has the wrong length")
    out.flags.writeable = False
    return out


def _mask_operands(test, first, second):
    def ready(value):
        value = np.asarray(value)
        if value.dtype not in (np.bool_, np.uint8, np.float32, np.float64):
            raise TypeError(f"a native mask reads bytes, float32 or float64, not {value.dtype}")
        return value if value.flags.c_contiguous and value.flags.aligned else np.ascontiguousarray(value)
    first = ready(first)
    second = first if second is None else ready(second)
    if first.shape != second.shape:
        raise ValueError("mask operands do not share one shape")
    return _TESTS[test], first, second


def mask(test, first, second=None, *, code=0, dtype=np.bool_, workers=None):
    """``nonzero``, ``equal`` to a code, ``other`` than it and nonzero, ``both``, one ``without`` the other, ``either``."""
    op, first, second = _mask_operands(test, first, second)
    out = np.empty(first.shape, dtype=dtype)
    _call("gpuwm_mask", op, first.ctypes.data, first.itemsize, second.ctypes.data, second.itemsize, code,
          out.ctypes.data, out.itemsize, first.size, _threads(workers, first.size))
    return out


def mask_digest(test, first, second=None, *, code=0, limit=0):
    """``(sha256 of the packed mask, how many cells it holds, the first of them)``."""
    op, first, second = _mask_operands(test, first, second)
    digest, count, places = (ctypes.c_ubyte * 32)(), ctypes.c_uint64(), (ctypes.c_uint64 * max(1, limit))()
    _call("gpuwm_mask_digest", op, first.ctypes.data, first.itemsize, second.ctypes.data, second.itemsize, code,
          first.size, digest, ctypes.byref(count), places, limit)
    return bytes(digest).hex(), int(count.value), [int(value) for value in places[:min(limit, count.value)]]


def column_any(field, *, workers=None):
    """Whether any level of each column is not zero (f32)."""
    field = contiguous(field, np.float32, workers=workers)
    out = np.empty(field.shape[1:], dtype=np.bool_)
    _call("gpuwm_column_any_f32", field.ctypes.data, field.shape[0], out.size, out.ctypes.data,
          _threads(workers, field.size))
    return out


def hydrometeor_geometry(source, surface, target, active, force, zap, tie_band, *, workers=None):
    """``(first level above ground, next, class, tie)`` of WRF's column assembly, or None for a column it refuses."""
    active = mask("nonzero", active) if np.asarray(active).dtype != np.bool_ else np.ascontiguousarray(active)
    out = (np.empty(surface.shape, np.int32), np.empty(surface.shape, np.int32), np.empty(source.shape, np.uint8),
           np.empty(source.shape, np.bool_))
    code = _call("gpuwm_real_hydrometeor_geometry", source.ctypes.data, surface.ctypes.data, target.ctypes.data,
                 active.ctypes.data, source.shape[0], target.shape[0], surface.size, max(0, int(force)), float(zap),
                 tie_band, *(value.ctypes.data for value in out), _threads(workers, source.size))
    return None if code == REFUSED else out


def hydrometeor_labels(raw, order, support, geometry, *, workers=None):
    """The receipt's class of every sample: ``(in WRF's level order, in the file's)``."""
    raw = contiguous(raw, np.float32, workers=workers)
    order = np.ascontiguousarray(order, dtype=np.int32)
    labels, raw_labels = np.empty(raw.shape, np.uint8), np.empty(raw.shape, np.uint8)
    target = geometry["target_pressure"]
    _call("gpuwm_real_hydrometeor_labels", raw.ctypes.data, order.ctypes.data, support.ctypes.data,
          geometry["operator_class"].ctypes.data, geometry["source_pressure"].ctypes.data,
          geometry["surface_pressure"].ctypes.data, target.ctypes.data, raw.shape[0], target.shape[0],
          geometry["surface_pressure"].size, labels.ctypes.data, raw_labels.ctypes.data,
          _threads(workers, raw.size))
    return labels, raw_labels


def hydrometeor_crosscheck(active, tie, operator_class, support, order, *, workers=None):
    """``(samples the geometry and the operator disagree on, in the file's order; the six counts)``."""
    order = np.ascontiguousarray(order, dtype=np.int32)
    out, counts = np.empty(active.shape, np.bool_), (ctypes.c_uint64 * 6)()
    code = _call("gpuwm_real_hydrometeor_crosscheck", active.ctypes.data, tie.ctypes.data,
                 operator_class.ctypes.data, support.ctypes.data, order.ctypes.data, active.shape[0],
                 active.size // active.shape[0], out.ctypes.data, counts, _threads(workers, active.size))
    if code == REFUSED:
        raise AssertionError("WRF hydrometeor operator geometry is unclassified")
    return out, [int(value) for value in counts]


# ------------------------------- nests, winds and snow (tools/grib1_bridge/src/nest_fields.rs)

_ENTRIES.update({
    "gpuwm_nest_sint_f32": [_P, _N, _N, _N, _P, _P, _N, _P, _P, _N, _P, _N],
    "gpuwm_nest_blend_terrain": [_P, _U, _P, _U] + [_N] * 7 + [ctypes.c_int64, ctypes.c_int64, _N],
    "gpuwm_nest_adjust_tempqv": [_P, _P, _P, _P, _D, _D, _U, _N, _N, _N],
    "gpuwm_nest_base_f64": [_P, _P, _P, _D, _D, _D, _D, _D, _N, _N, _P, _P, _P, _N],
    "gpuwm_wind_to_earth_f32": [_U, _P, _P, _P, _P, _N, _N, _P, _P, _N],
    "gpuwm_snow_raster": [_P, _N, _D, _D, _D, _D, _P, _N, _P, _N],
    "gpuwm_snow_melt_f64": [_P, _N, _D, _P, _D, _P, _D, _D, _P, _N, _N],
    "gpuwm_snow_gain_f64": [_P] * 6 + [_N, _N],
    "gpuwm_field_outside": [_P, _U, _D, _D, _N, _P, _N],
})


def _ready(value):
    """``value`` as one C-ordered block of f32 or f64: itself when it is one."""
    value = np.asarray(value.get() if hasattr(value, "get") else value)
    return contiguous(value, value.dtype if value.dtype in (np.float32, np.float64) else np.float64)


class _InPlace:
    """The field itself when the library can write it where it lies, else a block that is copied back."""

    def __init__(self, target):
        self.target, self.block = target, _ready(target)

    def finish(self):
        if self.block is not self.target:
            self.target[...] = self.block


def sint(parent, ci, ax, cj, ay, *, workers=None):
    """WRF's SINT of an f32 parent field ``([nz,] ny, nx)`` onto a child grid."""
    parent = contiguous(parent, np.float32, workers=workers)
    levels = parent.shape[0] if parent.ndim == 3 else 1
    ci, cj = (np.ascontiguousarray(value, dtype=np.int64) for value in (ci, cj))
    ax, ay = (np.ascontiguousarray(value, dtype=np.float32) for value in (ax, ay))
    out = np.empty(parent.shape[:-2] + (cj.size, ci.size), dtype=np.float32)
    _call("gpuwm_nest_sint_f32", parent.ctypes.data, levels, *parent.shape[-2:], ci.ctypes.data, ax.ctypes.data,
          ci.size, cj.ctypes.data, ay.ctypes.data, cj.size, out.ctypes.data, _threads(workers, out.size))
    return out


def blend_terrain(coarse, fine, *, domain, origin, spec_bdy_width, blend_width, workers=None):
    """WRF's blend of the parent's and the child's terrain, stored in ``fine``."""
    coarse, held = _ready(coarse), _InPlace(fine)
    levels = fine.shape[0] if fine.ndim == 3 else 1
    _call("gpuwm_nest_blend_terrain", coarse.ctypes.data, coarse.itemsize, held.block.ctypes.data,
          held.block.itemsize, levels, *fine.shape[-2:], *(int(value) for value in (*domain, *origin)),
          int(spec_bdy_width), int(blend_width), _threads(workers, fine.size))
    held.finish()


def adjust_tempqv(mub, saved, c3, c4, p_top, theta, pp, vapour, *, rvord, moist, workers=None):
    """WRF's correction of theta and vapour for a changed column mass, stored in ``theta`` and ``vapour``."""
    held = [_InPlace(theta), _InPlace(vapour)]
    fields = [_ready(mub), _ready(saved), _ready(pp), held[0].block, held[1].block]
    c3, c4 = (np.ascontiguousarray(value, dtype=np.float64) for value in (c3, c4))
    _call("gpuwm_nest_adjust_tempqv", (_P * 5)(*(value.ctypes.data for value in fields)),
          (_U * 5)(*(value.itemsize for value in fields)), c3.ctypes.data, c4.ctypes.data, float(p_top),
          float(rvord), int(moist), theta.shape[0], fields[0].size, _threads(workers, theta.size))
    for one in held:
        one.finish()


def nest_base(mub, c3h, c4h, p_top, base_temp, p0, rd, rcp, *, workers=None):
    """``(pb, alb, thb)`` of WRF's base state on a blended column mass, or None when a column is not monotonic."""
    c3h, c4h = (np.ascontiguousarray(value, dtype=np.float64) for value in (c3h, c4h))
    out = [np.empty((c3h.size, *mub.shape)) for _ in range(3)]
    code = _call("gpuwm_nest_base_f64", mub.ctypes.data, c3h.ctypes.data, c4h.ctypes.data, float(p_top),
                 float(base_temp), float(p0), float(rd), float(rcp), c3h.size, mub.size,
                 *(value.ctypes.data for value in out), _threads(workers, out[0].size))
    return None if code == REFUSED else tuple(out)


def wind_to_earth(u, v, sine, cosine, *, back=False, workers=None):
    """Map winds ``([nz,] ny, nx)`` turned to east and north by one plane's rotation (f32); ``back``: the other way.

    A rotation given as one number, one row, one column or one plane a level is spread over the winds, as on the card.
    """
    given = [np.asarray(value) for value in (u, v, sine, cosine)]
    if given[0].shape == given[1].shape and any(value.shape != given[0].shape[-2:] for value in given[2:]):
        try:
            spread = np.broadcast_arrays(*given)
        except ValueError:
            raise ValueError("winds and their rotation do not share one grid") from None
        turned = wind_to_earth(*(contiguous(value, np.float32, workers=workers).reshape(1, -1) for value in spread),
                               back=back, workers=workers)
        return tuple(value.reshape(spread[0].shape) for value in turned)
    fields = [contiguous(value, np.float32, workers=workers) for value in given]
    out = np.empty(fields[0].shape, np.float32), np.empty(fields[0].shape, np.float32)
    columns = fields[2].size
    if fields[1].shape != fields[0].shape or fields[3].size != columns or fields[0].shape[-2:] != fields[2].shape:
        raise ValueError("winds and their rotation do not share one grid")
    _call("gpuwm_wind_to_earth_f32", int(back), *(value.ctypes.data for value in fields), fields[0].size // columns, columns,
          *(value.ctypes.data for value in out), _threads(workers, out[0].size))
    return out


def snow_raster(packed: bytes, shape, *, slope, intercept, divisor, missing, name, workers=None):
    """A gzipped raster of big-endian 2-byte counts as f64 values, NaN where there is none."""
    out, held = np.empty(shape), ctypes.c_uint64()
    data = np.frombuffer(packed, np.uint8)
    code = _call("gpuwm_snow_raster", data.ctypes.data, data.size, float(slope), float(intercept), float(divisor),
                 float(missing), out.ctypes.data, out.size, ctypes.byref(held), _threads(workers, out.size),
                 allowed=(REFUSED, 2))
    if code == REFUSED:
        raise ValueError(f"{name}: its gzip stream is damaged or cut off")
    if code:
        raise ValueError(f"{name}: {held.value} pixels, header says {shape[0]} x {shape[1]}")
    return out


def snow_melt(melted, series, point, trapezoid, last, way, mean, span, *, workers=None):
    """Snow melted by the warmth of a series of hours, added to ``melted``."""
    series = [contiguous(value, workers=workers) for value in series]
    trapezoid, way = (np.ascontiguousarray(value, dtype=np.float64) for value in (trapezoid, way))
    _call("gpuwm_snow_melt_f64", (_P * len(series))(*(value.ctypes.data for value in series)), len(series),
          float(point), trapezoid.ctypes.data, float(last), way.ctypes.data, float(mean), float(span),
          melted.ctypes.data, melted.size, _threads(workers, melted.size))


def snow_gain(water, water_before, depth, depth_before, *, workers=None):
    """``(snow gained, how much deeper it lies where any was gained)`` between two analyses."""
    fields = [contiguous(value, workers=workers) for value in (water, water_before, depth, depth_before)]
    out = np.empty(fields[0].shape), np.empty(fields[0].shape)
    _call("gpuwm_snow_gain_f64", *(value.ctypes.data for value in fields), *(value.ctypes.data for value in out),
          out[0].size, _threads(workers, out[0].size))
    return out


def outside(field, least, most, *, workers=None) -> int:
    """How many cells are not finite or lie outside ``least..most``, taken in the field's own precision."""
    field, count = _ready(field), ctypes.c_uint64()
    if field.dtype == np.float32:
        least, most = (float(np.float32(value)) if abs(value) < 1e30 else value for value in (least, most))
    _call("gpuwm_field_outside", field.ctypes.data, field.itemsize, float(least), float(most), field.size,
          ctypes.byref(count), _threads(workers, field.size))
    return int(count.value)


# --------------------------------------------------- a state in host memory (tools/grib1_bridge/src/state_fields.rs)

class _Strided(ctypes.Structure):
    _fields_ = [("at", _P), ("k", ctypes.c_ssize_t), ("j", ctypes.c_ssize_t), ("i", ctypes.c_ssize_t)]


def equation_of_state(state, option, window, *, workers=None):
    """``p``, ``al`` and ``alt`` of a host state (or of its ``(rows, columns)`` slices) in f32, as the kernel has them."""
    from gpuwm.core import constants as c
    whole = (slice(None), *window)
    levels, rows, columns = state.p[whole].shape
    kept = []

    def field(value, layers=levels):
        value = np.asarray(value)
        if value.dtype != np.float32 or not value.flags.aligned:
            value = np.asarray(value, dtype=np.float32).copy()
        if value.ndim >= 2:
            value = value[whole[-value.ndim:]]
        elif value.ndim == 1:
            value = value[:, None, None]
        value = np.broadcast_to(value, (layers, rows, columns))
        kept.append(value)
        return _Strided(value.ctypes.data, *(step // 4 for step in value.strides))

    mub, mup = np.asarray(state.mub2d), np.asarray(state.mup)
    if mub.dtype != np.float32 or mup.dtype != np.float32:
        mub, mup = np.asarray(mub + mup, dtype=np.float32), np.asarray(np.float32(-0.0))
    moist = state.qv is not None and not getattr(state, "use_theta_m", 0)
    fields = (_Strided * 12)(
        field(state.thb), field(state.thp), field(state.qv) if moist else _Strided(), field(state.phb, levels + 1),
        field(state.php, levels + 1), field(state.dphb_resid), field(state.alb), field(mub), field(mup),
        *(field(getattr(state, name)) for name in ("p", "al", "alt")))
    for name in ("p", "al", "alt"):
        target = getattr(state, name)
        if target.dtype != np.float32 or not target.flags.aligned or not target.flags.writeable:
            raise ValueError(f"state.{name} is not a writable f32 field")
    names = ("c3f", "c4f", "c3h", "c4h", "dc3f", "dc4f") if option == 2 else ("rdnw", "c1h", "c2h")
    lines = [contiguous(getattr(state, name), np.float32) for name in names]
    for name, line in zip(names, lines):
        if line.shape != (levels + (name in ("c3f", "c4f")),):
            raise ValueError(f"state.{name} has shape {line.shape} for {levels} levels")
    profiles = (_P * 9)(*([None] * 6 if option == 1 else []), *(line.ctypes.data for line in lines))
    scalars = np.array([state.p_top if option == 2 else 0.0, c.RD, c.P0, c.GAMMA, c.RVOVRD], dtype=np.float32)
    _call("gpuwm_state_eos_f32", fields, profiles, scalars.ctypes.data, option, levels, rows, columns,
          _threads(workers, levels * rows * columns))


def drop_lost_numbers(mass, number, least, *, seeded, workers=None):
    """Zero (or size by ``least`` per mass) the numbers under half of ``least`` per mass, in place; how many."""
    mass, held = contiguous(mass, np.float32, workers=workers), number
    if mass.shape != number.shape:
        raise ValueError("a mass and its number do not share one grid")
    if number.dtype != np.float32 or not number.flags.c_contiguous or not number.flags.aligned:
        held = owned(number, np.float32, workers=workers)
    count = ctypes.c_uint64()
    _call("gpuwm_drop_lost_numbers_f32", mass.ctypes.data, held.ctypes.data, held.size, 0.5 * least, least, int(seeded),
          ctypes.byref(count), _threads(workers, held.size))
    if held is not number and count.value:
        number[...] = held
    return count.value


def boundary_tendency(before, after, seconds, *, workers=None):
    """``(after - before) / seconds`` in the fields' own precision (f32 or f64)."""
    dtype = np.result_type(before, after)
    before, after = contiguous(before, dtype, workers=workers), contiguous(after, dtype, workers=workers)
    out = np.empty(before.shape, dtype)
    if out.size:
        _call("gpuwm_boundary_tendency", before.ctypes.data, after.ctypes.data, out.itemsize, out.size, seconds,
              out.ctypes.data, _threads(workers, out.size))
    return out


def clamp_to_bounds(values, low, high, low_tolerance, high_tolerance, *, workers=None):
    """``(copy, count, widest excursion)``: values past a bound by no more than its tolerance put on it, as f64."""
    values = np.asarray(values)
    compared = np.float32 if values.dtype == np.float32 else np.float64
    field = contiguous(values, workers=workers)
    out, count, worst = np.empty(field.shape), ctypes.c_uint64(), _D()
    if field.size:
        _call("gpuwm_clamp_to_bounds_f64", field.ctypes.data, field.size,
              *(float(compared(value)) for value in (low, high, low_tolerance, high_tolerance)), low, high,
              out.ctypes.data, ctypes.byref(count), ctypes.byref(worst), _threads(workers, field.size))
    return out, count.value, worst.value


def level_statistics(values, selected):
    """Each level's least, greatest and mean over the selected columns, and how many columns are selected."""
    values, selected = contiguous(values), np.ascontiguousarray(selected, dtype=np.bool_)
    out, count = np.empty((3, values.shape[0])), ctypes.c_uint64()
    _call("gpuwm_level_statistics_f64", values.ctypes.data, selected.ctypes.data, values.shape[0], selected.size,
          out.ctypes.data, ctypes.byref(count))
    return *out, count.value


def level_outside(values, selected, low, high):
    """How many selected values of each level lie outside that level's bounds."""
    values, selected = contiguous(values), np.ascontiguousarray(selected, dtype=np.bool_)
    low, high, out = contiguous(low), contiguous(high), np.empty(values.shape[0], np.uint64)
    _call("gpuwm_level_outside_f64", values.ctypes.data, selected.ctypes.data, values.shape[0], selected.size,
          low.ctypes.data, high.ctypes.data, out.ctypes.data)
    return out.astype(np.int64)


def soil_outside(values, land, low, high):
    """``(land columns with a value outside low..high, values outside it elsewhere)``."""
    values, land = contiguous(values), np.ascontiguousarray(land, dtype=np.bool_)
    columns, elsewhere = ctypes.c_uint64(), ctypes.c_uint64()
    _call("gpuwm_soil_outside_f64", values.ctypes.data, land.ctypes.data, values.shape[0], land.size, low, high,
          ctypes.byref(columns), ctypes.byref(elsewhere))
    return columns.value, elsewhere.value


# ------------------------------------------------------- what a start is read for (tools/grib1_bridge/src/start_reads.rs)

def window_max(field, radius, *, workers=None):
    """The greatest value in the square of ``2 radius + 1`` cells around each cell, cut at the grid's edge (f64)."""
    field = contiguous(field, workers=workers)
    out = np.empty(field.shape)
    if field.size:
        _call("gpuwm_window_max_f64", field.ctypes.data, *field.shape, radius, out.ctypes.data,
              _threads(workers, field.size))
    return out


def _own_precision(field, workers):
    field = np.asarray(field)
    return contiguous(field, np.float32 if field.dtype == np.float32 else np.float64, workers=workers)


def crest_band_wind(phb, php, u, v, gravity, *, tops=None, crest=0.0, workers=None):
    """The strongest wind from the ground to the first mass level at or above ``tops`` (each column's, NaN where none)
    or ``crest`` (the domain's: ``(speed, height)``, or None)."""
    php = np.asarray(php)
    levels, rows, columns = php.shape[0] - 1, *php.shape[1:]
    phb = np.asarray(phb)
    if phb.ndim == 1:
        phb = np.broadcast_to(phb[:, None, None], php.shape)
    fields = [_own_precision(value, workers) for value in (phb, php, u, v)]
    if [value.shape for value in fields] != [php.shape, php.shape, (levels, rows, columns + 1), (levels, rows + 1, columns)]:
        raise ValueError(f"a start's winds and geopotential do not share one grid: {[value.shape for value in fields]}")
    kinds, found = np.array([value.itemsize for value in fields], np.uint32), np.empty(2)
    tops = None if tops is None else contiguous(tops)
    out = None if tops is None else np.empty((rows, columns))
    if tops is not None and tops.shape != out.shape:
        raise ValueError(f"the band tops {tops.shape} are not on the grid {out.shape}")
    _call("gpuwm_crest_band_wind", *(value.ctypes.data for value in fields), kinds.ctypes.data, levels, rows, columns,
          gravity, None if tops is None else tops.ctypes.data, float(crest), None if out is None else out.ctypes.data,
          found.ctypes.data, _threads(workers, php.size))
    if out is not None:
        return out
    return None if np.isnan(found[0]) else (float(found[0]), float(found[1]))


def strongest_courant_wind(u, v, *, workers=None):
    """The greatest ``|u| + |v|`` of a C grid's cells on any level."""
    u, v = np.asarray(u), np.asarray(v)
    dtype = np.float32 if u.dtype == v.dtype == np.float32 else np.float64
    u, v, out = contiguous(u, dtype, workers=workers), contiguous(v, dtype, workers=workers), _D()
    levels, rows, columns = v.shape[0], u.shape[1], v.shape[2]
    if u.shape != (levels, rows, columns + 1) or v.shape != (levels, rows + 1, columns):
        raise ValueError(f"winds {u.shape} and {v.shape} do not share one C grid")
    _call("gpuwm_strongest_courant_wind", u.ctypes.data, v.ctypes.data, u.itemsize, levels, rows, columns,
          ctypes.byref(out), _threads(workers, u.size))
    return out.value


def nearest_points(points, queries, k=1, *, reach=np.inf, workers=None):
    """``(distances, numbers)``, each ``(queries, k)``: the points nearest each query and closer than ``reach``.

    Where there are fewer than ``k`` the distance is infinite and the number the count of points; of points at exactly
    one distance the lower number comes first.
    """
    points, queries = contiguous(points), contiguous(queries)
    away, which = np.empty((queries.shape[0], k)), np.empty((queries.shape[0], k), np.int64)
    if points.shape[1] != queries.shape[1]:
        raise ValueError("points and queries have different coordinates")
    _call("gpuwm_nearest_points", points.ctypes.data, points.shape[0], queries.ctypes.data, queries.shape[0],
          points.shape[1], k, reach, away.ctypes.data, which.ctypes.data, _threads(workers, 64 * queries.shape[0]))
    return away, which


def covered_rim(covered, steps):
    """Covered cells of a grid with an uncovered one within ``steps`` steps along its axes."""
    covered = np.ascontiguousarray(covered, dtype=np.bool_)
    out = np.empty(covered.shape, np.bool_)
    _call("gpuwm_covered_rim", covered.ctypes.data, *covered.shape, steps, out.ctypes.data)
    return out


def snow_ease_edge(lat, lon, open_land, rim, old, new, *, reach, most, light, heavy, workers=None):
    """Snow water and depth with an analysis's correction faded out beyond its edge, and the count of cells changed."""
    shape = np.shape(old[0])
    lat, lon = contiguous(lat), contiguous(lon)
    flags = [np.ascontiguousarray(value, dtype=np.bool_) for value in (open_land, rim)]
    old, new = (stack([contiguous(part) for part in pair]) for pair in (old, new))
    out, moved, rules = np.empty((2, *shape)), ctypes.c_uint64(), np.array([reach, most, light, heavy])
    if any(value.size != out.size // 2 for value in (lat, lon, *flags)) or new.shape != out.shape:
        raise ValueError("a snow analysis and its start do not share one grid")
    _call("gpuwm_snow_ease_edge", lat.ctypes.data, lon.ctypes.data, *(value.ctypes.data for value in flags),
          old.ctypes.data, new.ctypes.data, lat.size, rules.ctypes.data, out.ctypes.data, ctypes.byref(moved),
          _threads(workers, lat.size))
    return out[0], out[1], moved.value


# ------------------------------------------------------------- the start's soil (tools/grib1_bridge/src/soil_fields.rs)

def blend_fields(samples, first, second, weights, *, workers=None):
    """``(samples[first] * w0 + samples[second] * w1) / w2`` for each asked field, each step in ``samples``' precision."""
    samples = _own_precision(samples, workers)
    first, second = (np.ascontiguousarray(place, dtype=np.int64) for place in (first, second))
    weights = np.ascontiguousarray(np.stack([np.asarray(part, dtype=np.float64) for part in weights], axis=1))
    out = np.empty((first.size, *samples.shape[1:]), samples.dtype)
    if weights.shape != (first.size, 3) or second.size != first.size:
        raise ValueError("a blend takes two places and three weights for each field")
    if out.size:
        _call("gpuwm_blend_fields", samples.ctypes.data, samples.itemsize, samples.shape[0],
              samples.size // samples.shape[0], first.ctypes.data, second.ctypes.data, weights.ctypes.data, first.size,
              out.ctypes.data, _threads(workers, out.size))
    return out


def footprint_mean(raster, row, column, up, across, *, workers=None):
    """The mean of a raster's finite values ``up`` rows and ``across`` (one a cell) columns each side of each cell's own
    pixel.  ``(mean, found)``."""
    raster = _own_precision(raster, workers)
    row, column, across = (np.ascontiguousarray(value, dtype=np.int64) for value in (row, column, across))
    if not row.shape == column.shape == across.shape:
        raise ValueError("a footprint takes one row, column and width a cell")
    out, found = np.empty(row.shape), np.empty(row.shape, np.bool_)
    if out.size:
        _call("gpuwm_footprint_mean", raster.ctypes.data, raster.itemsize, *raster.shape, row.ctypes.data, column.ctypes.data, int(up),
              across.ctypes.data, row.size, out.ctypes.data, found.ctypes.data,
              _threads(workers, row.size * (2 * int(up) + 1) ** 2))
    return out, found


def sample_land(values, land, x, y, radius, *, workers=None):
    """A donor grid's land under the points ``x``, ``y`` (its own places, from 0): bilinear among its land points, else
    the nearest land point within ``radius`` cells.  ``(f32 fields, found)``."""
    values, land = _own_precision(values, workers), np.ascontiguousarray(land, dtype=np.bool_)
    x, y = contiguous(x), contiguous(y)
    if values.shape[1:] != land.shape or x.shape != y.shape:
        raise ValueError(f"donor {values.shape} with land {land.shape}, points {x.shape} and {y.shape}")
    out, found = np.empty((values.shape[0], *x.shape), np.float32), np.empty(x.shape, np.bool_)
    _call("gpuwm_sample_land", values.ctypes.data, values.itemsize, land.ctypes.data, *values.shape, x.ctypes.data,
          y.ctypes.data, x.size, radius, out.ctypes.data, found.ctypes.data, _threads(workers, 16 * x.size))
    return out, found


def soil_water_remap(theta, usable, source, target, *, whole, workers=None):
    """Soil water (levels first, f32 or f64) moved between two land models' hydraulics.

    ``source`` is ``(wilting point, field capacity, saturation or None)``, ``target`` ``(wilting point, field capacity,
    air dry, saturation)``; ``whole`` leaves out columns that are not finite.  ``(water, cells moved, values bounded)``.
    """
    theta, usable = _own_precision(theta, workers), np.ascontiguousarray(usable, dtype=np.bool_)
    if theta.shape[1:] != usable.shape:
        raise ValueError(f"soil water {theta.shape} is not on the cells {usable.shape}")
    saturated = source[2] is not None
    parts = [*source[:2], source[2] if saturated else np.nan]
    source, target = (stack([contiguous(np.broadcast_to(part, usable.shape)) for part in group]) for group in (parts, target))
    out, cells, bounded = np.empty(theta.shape, theta.dtype), np.empty(usable.shape, np.bool_), ctypes.c_uint64()
    if theta.size:
        _call("gpuwm_soil_water_remap", theta.ctypes.data, theta.itemsize, theta.shape[0], usable.size,
              usable.ctypes.data, source.ctypes.data, saturated, target.ctypes.data, whole, out.ctypes.data,
              cells.ctypes.data, ctypes.byref(bounded), _threads(workers, theta.size))
    return out, cells, bounded.value


def mapped_hydraulics(classes, step, values, latitude, longitude, dlat, dlon, *, between, reach, workers=None):
    """What the soils of a class map (``step`` degrees, from 90N and 0E) hold at points between a source's mesh points
    ``dlat`` by ``dlon`` apart: ``(values (3, points), found)``, NaN where no soil is.

    ``values`` is each class's wilting point, field capacity and saturation; ``between`` gives a mesh point the mean of the
    soils out to its neighbours, else its own class; ``reach`` is how many map points away a soil may lie."""
    classes, values = np.ascontiguousarray(classes, dtype=np.uint8), contiguous(values)
    latitude, longitude = contiguous(latitude), contiguous(longitude)
    if latitude.shape != longitude.shape:
        raise ValueError(f"latitudes {latitude.shape} and longitudes {longitude.shape} are not of the same points")
    out, known = np.empty((3, *latitude.shape)), np.empty(latitude.shape, np.bool_)
    _call("gpuwm_mapped_hydraulics", classes.ctypes.data, *classes.shape, step, values.ctypes.data, len(values),
          latitude.ctypes.data, longitude.ctypes.data, known.size, dlat, dlon, between, reach, out.ctypes.data,
          known.ctypes.data, _threads(workers, 16 * known.size))
    return out, known


def selected(field, flag):
    """``field[flag]``: the values where a flag stands, in reading order."""
    field, flag = _block(field), _flags(flag)
    if field.shape != flag.shape:
        raise ValueError(f"flags of {flag.shape} are not on a field of {field.shape}")
    out = np.empty(flagged(flag), field.dtype)
    _call("gpuwm_selected", field.ctypes.data, field.itemsize, flag.ctypes.data, flag.size, out.ctypes.data, out.size)
    return out


def class_that_holds(peak, values, order, tolerance, out, *, workers=None):
    """Where the saturation ``out[2]`` cannot hold the wettest layer ``peak``, ``out`` takes the first class of ``order``
    that can, else the last: where that is."""
    peak, values, order = contiguous(peak), contiguous(values), np.array(order, np.int64)
    replaced = np.empty(peak.shape, np.bool_)
    if out.shape != (3, *peak.shape) or out.dtype != np.float64 or not out.flags.c_contiguous:
        raise ValueError(f"the wettest layers {peak.shape} are not on the cells of {out.shape}")
    _call("gpuwm_class_that_holds", peak.ctypes.data, peak.size, values.ctypes.data, len(values), order.ctypes.data,
          order.size, tolerance, out.ctypes.data, replaced.ctypes.data, _threads(workers, peak.size))
    return replaced


def sea_ice_column(xice, tsk, sst, deep, ice, temperature, moisture, liquid, *, workers=None):
    """real.exe's skin and soil column under sea ice: ``(tsk, temperature, moisture, liquid)``, new f32 arrays."""
    xice, tsk, deep = (contiguous(value, np.float32) for value in (xice, tsk, deep))
    sst = None if sst is None else contiguous(sst, np.float32)
    ice = None if ice is None else np.ascontiguousarray(ice, dtype=np.bool_)
    skin, columns = np.empty(tsk.shape, np.float32), [owned(value, np.float32) for value in (temperature, moisture, liquid)]
    given = [value for value in (xice, deep, sst, ice) if value is not None]
    if any(value.shape != tsk.shape for value in given) or any(value.shape[1:] != tsk.shape for value in columns):
        raise ValueError("the sea-ice fields are not on one grid")
    _call("gpuwm_sea_ice_column_f32", xice.ctypes.data, tsk.ctypes.data, None if sst is None else sst.ctypes.data,
          deep.ctypes.data, None if ice is None else ice.ctypes.data, columns[0].shape[0], tsk.size, skin.ctypes.data,
          *(value.ctypes.data for value in columns), _threads(workers, columns[0].size))
    return (skin, *columns)


# ----------------------------------------------------------- land-use start (tools/grib1_bridge/src/land_start.rs)

def _flags(value):
    return np.ascontiguousarray(value, dtype=np.bool_)


def integer_categories(values, *, workers=None):
    """The i32 categories of a field, or None when one is not a finite whole number."""
    values = contiguous(values)
    out = np.empty(values.shape, np.int32)
    refused = _call("gpuwm_integer_categories", values.ctypes.data, values.size, out.ctypes.data,
                    _threads(workers, values.size))
    return None if refused else out


def match_soil(soil, land, water_soil, *, workers=None):
    """Soil categories (i32) with silty clay loam on land that had water soil, and water soil off land."""
    soil, land = np.ascontiguousarray(soil, dtype=np.int32), _flags(land)
    if soil.shape != land.shape:
        soil, land = (np.ascontiguousarray(value) for value in np.broadcast_arrays(soil, land))
    out = np.empty(soil.shape, np.int32)
    _call("gpuwm_match_soil", soil.ctypes.data, land.ctypes.data, soil.size, int(water_soil), out.ctypes.data,
          _threads(workers, soil.size))
    return out


def land_categories(raw, xice, ice, codes, threshold, *, workers=None):
    """``(vegetation, land, lake, sea ice, cells of the ice category)`` of the raw land use; ``codes`` is water, lake, ice."""
    raw, xice = np.ascontiguousarray(raw, dtype=np.int32), contiguous(xice, np.float32)
    ice = None if ice is None else _flags(ice)
    codes = np.asarray(codes, dtype=np.int32)
    out = [np.empty(raw.shape, np.int32), *(np.empty(raw.shape, np.bool_) for _ in range(4))]
    _call("gpuwm_land_categories", raw.ctypes.data, xice.ctypes.data, None if ice is None else ice.ctypes.data, raw.size,
          codes.ctypes.data, threshold, *(value.ctypes.data for value in out), _threads(workers, raw.size))
    return tuple(out)


def reconcile_land(category, soil, land, soil_temperature, sea, water, water_soil, *, workers=None):
    """real.exe's last category pass in place: ``(columns that disagreed, unresolved, first unresolved cell)``."""
    land = _flags(land)
    given = [None if value is None else contiguous(value) for value in (soil_temperature, sea)]
    blocks = [np.ascontiguousarray(value, dtype=np.int32) for value in (category, soil)]
    counts = np.zeros(3, np.uint64)
    _call("gpuwm_reconcile_land", *(value.ctypes.data for value in blocks), land.ctypes.data,
          *(None if value is None else value.ctypes.data for value in given), land.size, int(water), int(water_soil),
          counts.ctypes.data, _threads(workers, land.size))
    if counts[0] and not counts[1]:
        for value, block in zip((category, soil), blocks):
            if block is not value:
                value[...] = block
    return tuple(int(value) for value in counts)


def first_other_category(category, allowed, land=None, *, workers=None):
    """The first category (row order) that is not among ``allowed`` (flags, category 1 first), or None."""
    category, allowed = np.ascontiguousarray(category, dtype=np.int32), _flags(allowed)
    land = None if land is None else _flags(land)
    first = np.zeros(1, np.uint64)
    _call("gpuwm_first_other_category", category.ctypes.data, None if land is None else land.ctypes.data, category.size,
          allowed.ctypes.data, allowed.size, first.ctypes.data, _threads(workers, category.size))
    return None if first[0] == category.size else int(category.flat[int(first[0])])


def landuse_fields(category, land, lake, seaice, snow, xice, table, *, monthly=None, snow_albedo=None, water_albedo,
                   fractional, workers=None):
    """landuse_init's f32 fields: SNOWC, MAVAIL, Z0, ALBBCK, ALBEDO, EMBCK, EMISS, THC, LANDMASK, XLAND, LAKEMASK."""
    category = np.ascontiguousarray(category, dtype=np.int32)
    flags = [_flags(value) for value in (land, lake, seaice)]
    fields = [None if value is None else contiguous(value, np.float32) for value in (snow, xice, monthly, snow_albedo)]
    table = np.ascontiguousarray(table, dtype=np.float32)
    if any(value is not None and value.shape != category.shape for value in (*flags, *fields)) or table.shape[1] != 6:
        raise ValueError("the land-use fields are not on one grid")
    block = np.empty((11, *category.shape), np.float32)
    _call("gpuwm_landuse_fields", category.ctypes.data, *(value.ctypes.data for value in flags),
          *(None if value is None else value.ctypes.data for value in fields), category.size, table.ctypes.data,
          table.shape[0], water_albedo, bool(fractional), block.ctypes.data, _threads(workers, 4 * category.size))
    return list(block)


def land_share(values, landmask, water, *, divisor=1.0, workers=None):
    """``values / divisor`` in f32 over land, ``water`` where ``landmask`` is below 0.5."""
    values, landmask = contiguous(values, np.float32), contiguous(landmask, np.float32)
    if values.shape != landmask.shape:
        values, landmask = (np.ascontiguousarray(value) for value in np.broadcast_arrays(values, landmask))
    out = np.empty(values.shape, np.float32)
    _call("gpuwm_land_share_f32", values.ctypes.data, divisor, landmask.ctypes.data, values.size, water, out.ctypes.data,
          _threads(workers, values.size))
    return out


# --------------------------------------------------- the ring's hydrometeors (tools/grib1_bridge/src/ring_hold.rs)

def _tables(*tables):
    """Tables of one interval as contiguous blocks of one precision."""
    dtype = np.result_type(*(table.dtype for table in tables))
    return [contiguous(table, np.float64 if dtype == np.float64 else np.float32) for table in tables]


def hold_ring(value, tendency, side, radius, span, number=None, slope=None, *, workers=None):
    """An edge's mass table (value, tendency), each frame held under the edge's median; with a number's table
    (``number``, ``slope``) that moment instead, cut as its mass is.  Two new tables."""
    given = _tables(value, tendency, *(() if number is None else (number, slope)))
    axis = value.ndim - (2 if side in ("west", "east") else 1)
    outer, along = int(np.prod(value.shape[:axis])), value.shape[axis]
    inner = int(np.prod(value.shape[axis + 1:]))
    if any(table.shape != value.shape for table in given) or radius < 0:
        raise ValueError("the ring's tables are not on one edge")
    pair = tuple(np.empty(value.shape, given[0].dtype) for _ in range(2))
    out = [*pair, None, None] if number is None else [None, None, *pair]
    _call("gpuwm_hold_ring", given[0].itemsize, *(table.ctypes.data for table in given),
          *((None,) * (4 - len(given))), outer, along, inner, int(radius), float(span),
          *(None if table is None else table.ctypes.data for table in out), _threads(workers, 8 * value.size))
    return pair


def ring_volume(mass, held, volume, span, *, workers=None):
    """A volume's table (value, tendency) cut in each frame as its mass table was, from ``mass`` to ``held``."""
    given = _tables(*mass, *held)
    pair = tuple(owned(table, given[0].dtype) for table in volume)
    if any(table.shape != given[0].shape for table in (*given, *pair)):
        raise ValueError("the ring's tables are not on one edge")
    _call("gpuwm_ring_volume", given[0].itemsize, *(table.ctypes.data for table in (*given, *pair)), given[0].size,
          float(span), _threads(workers, given[0].size))
    return pair


# ------------------------------------- the ring moved with the wind (tools/grib1_bridge/src/ring_motion.rs)

def ring_band_wind(normal, tangent, factor, spacing, sign, *, workers=None):
    """``(inward, along)``, each (levels, along the edge), f64: a band's mean wind in columns per second.

    ``normal`` is (levels, along, inward + 1 faces), ``tangent`` (levels, along + 1 faces, inward) and ``factor``, the map
    factor, (along, inward) or None; views of any strides.  ``sign`` turns the grid's direction inward."""
    levels, along, depth = tangent.shape[0], normal.shape[1], tangent.shape[2]
    given = [None if part is None else np.asarray(part, None if part.dtype == np.float32 else np.float64)
             for part in (normal, tangent, factor)]
    if (normal.shape != (levels, along, depth + 1) or tangent.shape != (levels, along + 1, depth)
            or factor is not None and factor.shape != (along, depth)):
        raise ValueError(f"winds of {normal.shape} and {tangent.shape} are not on one band of an edge")
    words = []
    for part in given:
        words += [None, 0, None] if part is None else [
            part.ctypes.data, part.itemsize, (ctypes.c_ssize_t * 3)(*(0,) * (3 - part.ndim), *part.strides)]
    out = np.empty((levels, along)), np.empty((levels, along))
    _call("gpuwm_ring_band_wind", *words, levels, along, depth, float(spacing), float(sign),
          *(part.ctypes.data for part in out), _threads(workers, 2 * tangent.size))
    return out


def ring_knots(first, second, winds, side, duration, width, pieces, *, workers=None):
    """``(pieces - 1, *side table)``, f32: a ring's outermost ``width`` rows at the times between two frames.

    ``first`` and ``second`` are the frames' (levels, along, inward) bands, one of them None where it holds nothing;
    ``winds`` the four fields of :func:`ring_band_wind` in both frames."""
    bands = [None if band is None else contiguous(band, np.float32) for band in (first, second)]
    winds = [contiguous(wind) for wind in winds]
    levels, along, depth = next(band for band in bands if band is not None).shape
    if (any(band is not None and band.shape != (levels, along, depth) for band in bands)
            or any(wind.shape != (levels, along) for wind in winds)):
        raise ValueError("the ring's bands and winds are not on one edge")
    upright = side in ("west", "east")
    out = np.empty((int(pieces) - 1, levels, *((along, int(width)) if upright else (int(width), along))), np.float32)
    _call("gpuwm_ring_knots", *(None if band is None else band.ctypes.data for band in bands),
          (_P * 4)(*(wind.ctypes.data for wind in winds)), levels, along, depth, int(width), int(pieces),
          float(duration), 0 if upright else 1, out.ctypes.data, _threads(workers, 8 * out.size))
    return out


# ------------------------------------------- soil below a source's mesh (tools/grib1_bridge/src/soil_mesh.rs)

def box_mean(values, valid, width_x, width_y, *, workers=None):
    """The f64 mean of a field's valid cells in a window of ``width_y`` by ``width_x`` cells; NaN where it holds none."""
    values, valid = contiguous(values), _flags(valid)
    if values.ndim != 2 or values.shape != valid.shape:
        raise ValueError(f"field {values.shape} and its valid cells {valid.shape} are not one grid")
    out = np.empty(values.shape)
    _call("gpuwm_box_mean", values.ctypes.data, valid.ctypes.data, *values.shape, float(width_x), float(width_y),
          out.ctypes.data, _threads(workers, 8 * values.size))
    return out


def texture_downscale(values, active, dry, wet, dry_cell, wet_cell, *, thickness=None, workers=None):
    """Soil water rebuilt on each active cell's own texture.  ``(water, one row of figures a level, column water before
    and after)``: mean and greatest change, mean place between dry and wet, values clipped dry and wet."""
    values, active = contiguous(values), _flags(active)
    texture = contiguous(np.stack([dry, wet, dry_cell, wet_cell]))
    if values.shape[1:] != active.shape or texture.shape[1:] != active.shape:
        raise ValueError("the soil's fields are not on one grid")
    thickness = None if thickness is None else contiguous(thickness)
    out, figures, water = np.empty(values.shape), np.empty((values.shape[0], 5)), np.zeros(2)
    _call("gpuwm_texture_downscale", values.ctypes.data, active.ctypes.data, texture.ctypes.data, values.shape[0],
          active.size, None if thickness is None else thickness.ctypes.data, out.ctypes.data, figures.ctypes.data,
          water.ctypes.data, _threads(workers, values.size))
    return out, figures, water


def deep_soil_downscale(values, active, deep, cell_mean, weights, *, workers=None):
    """Soil temperature given each active cell's own deep anomaly by the levels' weights.  ``(temperature, one row a
    level of root mean square and greatest change, the anomaly's standard deviation)``."""
    values, active, deep, cell_mean, weights = (contiguous(values), _flags(active), contiguous(deep),
                                                contiguous(cell_mean), contiguous(weights))
    if values.shape[1:] != active.shape or not deep.shape == cell_mean.shape == active.shape:
        raise ValueError("the soil's fields are not on one grid")
    out, figures = np.empty(values.shape), np.empty(2 * values.shape[0] + 1)
    _call("gpuwm_deep_soil_downscale", values.ctypes.data, active.ctypes.data, deep.ctypes.data, cell_mean.ctypes.data,
          weights.ctypes.data, values.shape[0], active.size, out.ctypes.data, figures.ctypes.data,
          _threads(workers, values.size))
    return out, figures[:-1].reshape(-1, 2), float(figures[-1])


def ice_onto(share, thickness, y, x, stretch, *, workers=None):
    """A sea-ice analysis at places given in its rows and columns: ``(share, thickness, found)``."""
    share, thickness = contiguous(share), contiguous(thickness)
    y, x, stretch = contiguous(y), contiguous(x), contiguous(stretch)
    if share.shape != thickness.shape or not y.shape == x.shape == stretch.shape:
        raise ValueError("the sea-ice fields are not on one grid")
    out, found = [np.empty(y.shape) for _ in range(2)], np.empty(y.shape, np.bool_)
    _call("gpuwm_ice_onto", share.ctypes.data, thickness.ctypes.data, *share.shape, y.ctypes.data, x.ctypes.data,
          stretch.ctypes.data, y.size, *(value.ctypes.data for value in out), found.ctypes.data,
          _threads(workers, 16 * y.size))
    return (*out, found)


# ------------------------------- a target's points in a source's window (tools/grib1_bridge/src/grid_points.rs)

_ENTRIES.update({
    "gpuwm_stack": [_P, _N, _N, _P, _N],
    "gpuwm_choose": [_P, _P, _N, _N, _P, _N, _N, _U, _N, _N, _P, _N],
    "gpuwm_unpack_bits": [_P, _N, _P, _N],
    "gpuwm_take_points": [_P, _U, _N, _N, _N, _P, _P, _N, _P, _N],
    "gpuwm_mesh": [_D, _D, _N, _N, _P, _P, _N],
    "gpuwm_wind_angle": [_P, _N, _D, _D, _P, _P, _N],
    "gpuwm_snap_lattice": [_P, _P, _N, _N, _P, _P, _D, _D, _P, _N],
    "gpuwm_window_cells": [_P, _P, _N] + [ctypes.c_int64] * 4 + [_U, _P, _P, _N],
    "gpuwm_cell_fraction": [_P, _P, ctypes.c_int64, _N, _P, _N],
    "gpuwm_narrow_cells": [_P, _N, _P, _N],
    "gpuwm_stencil_leaves": [_P, _P, _N, ctypes.c_int64, ctypes.c_int64, _P, _P, _N],
})
_LARGEST = float(np.finfo(np.float64).max)


def on_card(value, dtype=np.float32, cp=None):
    """``cupy.asarray(value, dtype)``: a host field of another type is converted by the library before it goes up.

    ``cp``: the caller's own array module, where it has bound one."""
    if cp is None:
        import cupy as cp
    if isinstance(value, np.ndarray) and value.size >= 4096 and value.dtype != dtype and value.dtype.isnative:
        value = contiguous(value, dtype)
    return cp.asarray(value, dtype=dtype)


def all_finite(field, *, workers=None) -> bool:
    """Whether no cell of a field is a NaN or an infinity."""
    return outside(field, -_LARGEST, _LARGEST, workers=workers) == 0


def _block(value):
    value = np.asarray(value)
    return value if value.flags.c_contiguous else contiguous(value, value.dtype)


def stack(parts, *, workers=None):
    """``numpy.stack`` of fields of one shape and type."""
    parts = [_block(part) for part in parts]
    if not parts or any(part.shape != parts[0].shape or part.dtype != parts[0].dtype for part in parts):
        raise ValueError("fields to stack are not of one shape and type")
    out = np.empty((len(parts), *parts[0].shape), dtype=parts[0].dtype)
    _call("gpuwm_stack", (_P * len(parts))(*(part.ctypes.data for part in parts)), len(parts), parts[0].nbytes,
          out.ctypes.data, _threads(workers, out.size))
    return out


def choose(flag, first, second, *, dtype=None, workers=None):
    """``numpy.where(flag, first, second)`` for a flag a column; an operand is a number, a column field or a volume."""
    flag = _flags(flag)
    first, second = np.asarray(first), np.asarray(second)
    if dtype is None:
        dtype = np.result_type(*([value.dtype for value in (first, second) if value.ndim] or (first, second)))
    given = [np.asarray(value, dtype=dtype) if value.ndim == 0 else
             contiguous(value, dtype) if value.dtype in (np.float32, np.float64) and dtype in (np.float32, np.float64) else
             np.ascontiguousarray(value, dtype=dtype) for value in (first, second)]
    lead = max((value.shape[:-flag.ndim] for value in given if value.ndim), key=len, default=())
    for value in given:
        if value.ndim and value.shape not in (flag.shape, (*lead, *flag.shape)):
            raise ValueError(f"a field of {value.shape} does not lie on the columns {flag.shape}")
    out = np.empty((*lead, *flag.shape), dtype=dtype)
    levels = out.size // flag.size if flag.size else 0
    steps = [(value.ctypes.data, flag.size if value.ndim > flag.ndim else 0, int(value.ndim > 0)) for value in given]
    _call("gpuwm_choose", flag.ctypes.data, *steps[0], *steps[1], out.itemsize, levels, flag.size, out.ctypes.data,
          _threads(workers, out.size))
    return out


def unpack_bits(packed, bits, *, workers=None):
    """``bits`` flags packed eight to a byte from the lowest bit up; None when a bit past the last one is set."""
    packed = np.frombuffer(packed, np.uint8)
    if packed.size != (bits + 7) // 8:
        raise ValueError(f"{packed.size} bytes do not hold {bits} flags")
    out = np.empty(bits, np.bool_)
    code = _call("gpuwm_unpack_bits", packed.ctypes.data, bits, out.ctypes.data, _threads(workers, bits))
    return None if code else out


def pack_bits(flag, *, workers=None):
    """A mask's cells, first axis slowest, packed eight to a byte from the lowest bit up."""
    flag = _flags(flag)
    out = np.empty((flag.size + 7) // 8, np.uint8)
    _call("gpuwm_pack_bits", flag.ctypes.data, flag.size, out.ctypes.data, _threads(workers, flag.size))
    return out


def take_points(field, y, x, *, workers=None):
    """``field[..., y, x]`` for int32 cells ``y``, ``x`` of one shape."""
    field, y, x = _block(field), np.ascontiguousarray(y, np.int32), np.ascontiguousarray(x, np.int32)
    lead, (rows, columns) = field.shape[:-2], field.shape[-2:]
    out = np.empty((*lead, *y.shape), dtype=field.dtype)
    levels = field.size // max(1, rows * columns)
    _call("gpuwm_take_points", field.ctypes.data, field.itemsize, levels, rows, columns, y.ctypes.data, x.ctypes.data,
          y.size, out.ctypes.data, _threads(workers, out.size))
    return out


def mesh(x_first, y_first, rows, columns, *, workers=None):
    """``(x, y)`` of a window's cells, counted on from the first."""
    x, y = np.empty((rows, columns)), np.empty((rows, columns))
    _call("gpuwm_mesh", float(x_first), float(y_first), rows, columns, x.ctypes.data, y.ctypes.data,
          _threads(workers, 2 * x.size))
    return x, y


def wind_angle(longitude, standard, factor, *, workers=None):
    """``(sine, cosine)`` of ``factor`` times the longitude west of ``standard``, wrapped at half a turn."""
    longitude = contiguous(longitude)
    out = np.empty(longitude.shape), np.empty(longitude.shape)
    _call("gpuwm_wind_angle", longitude.ctypes.data, longitude.size, float(standard), float(factor),
          *(value.ctypes.data for value in out), _threads(workers, 8 * longitude.size))
    return out


def snap_lattice(x, y, shift, origin, last, *, workers=None):
    """``(x, y)`` on their own places of a lattice, kept inside ``last``, and how far the farthest point lay off."""
    x, y, distance = owned(np.asarray(x, np.float64)), owned(np.asarray(y, np.float64)), ctypes.c_double()
    if x.ndim != 2 or x.shape != y.shape:
        raise ValueError("lattice positions are two fields of rows and columns")
    pair = _D * 2
    _call("gpuwm_snap_lattice", x.ctypes.data, y.ctypes.data, *x.shape, pair(*shift), pair(*origin), float(last[0]),
          float(last[1]), ctypes.byref(distance), _threads(workers, 2 * x.size))
    return x, y, distance.value


def window_cells(x, y, start, size, *, whole=False, workers=None):
    """Positions in a source grid as cells of its window ``start`` (i, j), ``size`` (columns, rows).

    ``((x, y) in the window, (ix, iy, nearest_ix, nearest_iy) int64, (least ix, greatest ix, least iy, greatest iy))``.
    """
    x, y = owned(np.asarray(x, np.float64)), owned(np.asarray(y, np.float64))
    if x.shape != y.shape:
        raise ValueError("positions in x and y are not of one shape")
    cells, reach = np.empty((4, *x.shape), np.int64), (ctypes.c_int64 * 4)()
    if _call("gpuwm_window_cells", x.ctypes.data, y.ctypes.data, x.size, *map(int, start), *map(int, size), int(whole),
             cells.ctypes.data, reach, _threads(workers, 4 * x.size)):
        raise ValueError("a target point has no finite position on the source grid")
    return (x, y), tuple(cells), tuple(reach)


def cell_fraction(position, cell, start, *, workers=None):
    """How far a position lies past its cell, both counted from the window's ``start`` again, in float32."""
    position, cell, out = contiguous(position), np.ascontiguousarray(cell, np.int64), np.empty(cell.shape, np.float32)
    _call("gpuwm_cell_fraction", position.ctypes.data, cell.ctypes.data, int(start), cell.size, out.ctypes.data,
          _threads(workers, cell.size))
    return out


def narrow_cells(cells, *, workers=None):
    """int64 cells as int32."""
    cells = np.ascontiguousarray(cells, np.int64)
    out = np.empty(cells.shape, np.int32)
    if _call("gpuwm_narrow_cells", cells.ctypes.data, cells.size, out.ctypes.data, _threads(workers, cells.size)):
        raise ValueError("a cell index does not fit 32 bits")
    return out


def stencil_leaves(ix, iy, columns, rows, *, workers=None):
    """The points whose stencil of one cell before to two after leaves the window; None when there is none."""
    ix, iy = np.ascontiguousarray(ix, np.int64), np.ascontiguousarray(iy, np.int64)
    out, count = np.empty(ix.shape, np.bool_), ctypes.c_uint64()
    _call("gpuwm_stencil_leaves", ix.ctypes.data, iy.ctypes.data, ix.size, int(columns), int(rows), out.ctypes.data,
          ctypes.byref(count), _threads(workers, ix.size))
    return out if count.value else None


# ----------------------- snow under a grid's cells, columns of a volume (tools/grib1_bridge/src/snow_points.rs)

_ENTRIES.update({
    "gpuwm_cell_spacing": [_P, _P, _N, _N, _P, _N],
    "gpuwm_footprint_cells": [_P, _P, _N, _P, _D, _P, _P, _P, _N],
    "gpuwm_size_classes": [_P, _N, _D, _P, _N, _P, _P, _P, _N],
    "gpuwm_snow_carry": [_P] * 6 + [_N] + [_P] * 4 + [_N],
    "gpuwm_add_column": [_P, _U, _P, _N, _N, _P, _N],
    "gpuwm_column_band": [_P, _U, _N, _N, _D, _D, _P, _N],
    "gpuwm_rounded": [_P, _N, _D, _D, _P, _N],
})


def cell_spacing(lat, lon, *, workers=None) -> float:
    """The median distance (m) between neighbours of a row of a grid's points."""
    lat, lon, out = contiguous(lat), contiguous(lon), ctypes.c_double()
    if lat.ndim != 2 or lat.shape != lon.shape:
        raise ValueError("a grid's latitudes and longitudes are two fields of rows and columns")
    _call("gpuwm_cell_spacing", lat.ctypes.data, lon.ctypes.data, *lat.shape, ctypes.byref(out),
          _threads(workers, 8 * lat.size))
    return out.value


def size_classes(spacing, ratio, *, workers=None):
    """``(class of every cell, [(class, median spacing of its cells), ...])``: the nearest power of ``ratio`` (m)."""
    spacing, room, count = contiguous(spacing), 4096, ctypes.c_uint64()
    out, classes, middles = np.empty(spacing.shape, np.int64), (ctypes.c_int64 * room)(), (_D * room)()
    _call("gpuwm_size_classes", spacing.ctypes.data, spacing.size, float(ratio), out.ctypes.data, room, classes, middles,
          ctypes.byref(count), _threads(workers, spacing.size))
    if count.value > room:
        raise ValueError(f"{count.value} size classes in one mesh")
    return out, [(classes[at], middles[at]) for at in range(count.value)]


def footprint_cells(lat, lon, raster, spacing, *, workers=None):
    """``(row, column, pixels to each side along a row)`` of a raster (first longitude, first latitude, steps)."""
    lat, lon = contiguous(lat), contiguous(lon)
    if lat.shape != lon.shape:
        raise ValueError("latitudes and longitudes are not of one shape")
    column, row, across = (np.empty(lat.shape, np.int64) for _ in range(3))
    _call("gpuwm_footprint_cells", lat.ctypes.data, lon.ctypes.data, lat.size, (_D * 4)(*raster), float(spacing),
          column.ctypes.data, row.ctypes.data, across.ctypes.data, _threads(workers, 8 * lat.size))
    return row, column, across


def snow_carry(water, depth, melt, fresh, fresh_depth, found, rules, *, workers=None):
    """Snow carried on: ``(water, depth, (cells with an analysis, melting, melted bare, with new snow), (melted,
    fallen))``; ``rules`` is the light and heavy density, then divisor and factor of the depth of a bare amount."""
    given = [contiguous(value) for value in (water, depth, melt, fresh, fresh_depth)]
    found = _flags(found)
    if any(value.shape != found.shape for value in given):
        raise ValueError("the snow's fields are not on one grid")
    out, told = [np.empty(found.shape) for _ in range(2)], (_D * 6)()
    _call("gpuwm_snow_carry", *(value.ctypes.data for value in given), found.ctypes.data, found.size, (_D * 4)(*rules),
          *(value.ctypes.data for value in out), told, _threads(workers, 8 * found.size))
    return out[0], out[1], tuple(map(int, told[:4])), tuple(told[4:])


def add_column(volume, column, *, workers=None):
    """``volume + column`` in float64, the column field added to every level."""
    volume, column = _ready(volume), contiguous(column)
    if volume.shape[volume.ndim - column.ndim:] != column.shape:
        raise ValueError(f"a field of {column.shape} does not lie on a volume of {volume.shape}")
    out = np.empty(volume.shape)
    _call("gpuwm_add_column", volume.ctypes.data, volume.itemsize, column.ctypes.data,
          volume.size // max(1, column.size), column.size, out.ctypes.data, _threads(workers, out.size))
    return out


def column_band(volume, low, high, *, workers=None):
    """``(columns with a value that is not finite, columns with a finite value outside low..high)``."""
    volume = _ready(volume)
    out = np.empty(volume.shape[1:], np.uint8)
    _call("gpuwm_column_band", volume.ctypes.data, volume.itemsize, volume.shape[0], out.size, float(low), float(high),
          out.ctypes.data, _threads(workers, volume.size))
    from gpuwm.ingest import field_formula
    return field_formula.compute("(out == 1) | (out == 3)", out=out), field_formula.compute("out >= 2", out=out)


def rounded(values, shift, parts, *, workers=None):
    """``values - shift`` to the nearest 1/``parts``, halves to even."""
    values, out = contiguous(values), np.empty(np.shape(values))
    _call("gpuwm_rounded", values.ctypes.data, values.size, float(shift), float(parts), out.ctypes.data,
          _threads(workers, values.size))
    return out


_ENTRIES.update({
    "gpuwm_face_slopes": [_P, _N, _N, _D, _D, _P, _P, _P, _P, _N],
    "gpuwm_height_lapse": [_P, _P, _P, _N, _D, _D, _D, _D, _P, _N],
    "gpuwm_put_on_unit_range": [_P, _P, _N, _N, _D, _D, _P, _P, _N],
    "gpuwm_moisture_floor": [_P, _U, _P, _P, _P, _N, _N, _P, _N, _D, _P, _N],
    "gpuwm_analysed_snow": [_P] * 5 + [_N, _D, _D] + [_P] * 5 + [_N],
    "gpuwm_replay_within": [_P, _P, _N, _D, _U, _P],
    "gpuwm_level_order_f32": [_P, _N, _N, _P, _N],
    "gpuwm_wrap_longitude": [_P, _N, _P, _N],
})


def face_slopes(height, dx, dy, map_u=None, map_v=None, *, workers=None):
    """A terrain's slope at every face along a row and along a column; None along an axis one cell wide."""
    height = contiguous(height)
    rows, columns = height.shape
    maps = [None if value is None else contiguous(value) for value in (map_u, map_v)]
    for value, shape in zip(maps, ((rows, columns + 1), (rows + 1, columns))):
        if value is not None and value.shape != shape:
            raise ValueError(f"a map factor of {value.shape} does not lie on faces of {shape}")
    x = np.empty((rows, columns - 1)) if columns > 1 else None
    y = np.empty((rows - 1, columns)) if rows > 1 else None
    _call("gpuwm_face_slopes", height.ctypes.data, rows, columns, float(dx), float(dy),
          *(None if value is None else value.ctypes.data for value in (*maps, x, y)), _threads(workers, 8 * height.size))
    return x, y


def height_lapse(height, source, flag, low, high, reach, rate, *, workers=None):
    """``rate`` times the height above the source's on flagged cells whose source height is within the bounds, else 0."""
    height, source, flag = contiguous(height), contiguous(source), _flags(flag)
    out = np.empty(height.shape)
    _call("gpuwm_height_lapse", height.ctypes.data, source.ctypes.data, flag.ctypes.data, out.size, float(low),
          float(high), float(reach), float(rate), out.ctypes.data, _threads(workers, 8 * out.size))
    return out


def put_on_unit_range(values, flag, low, high, *, workers=None):
    """``(values, how many lay outside 0..1, those on flagged columns, of these outside low..high, their least and
    greatest, the greatest distance from 0..1)``; ``values`` itself when none did."""
    values, told = contiguous(values), (_D * 6)()
    columns = values.size
    if flag is not None:
        flag = _flags(np.broadcast_to(np.asarray(flag, np.bool_), values.shape[-np.ndim(flag):] if np.ndim(flag) else (1,)))
        if values.shape[values.ndim - flag.ndim:] != flag.shape:
            raise ValueError(f"flags of {flag.shape} do not lie on a volume of {values.shape}")
        columns = flag.size
    out = np.empty(values.shape)
    _call("gpuwm_put_on_unit_range", values.ctypes.data, None if flag is None else flag.ctypes.data,
          values.size // max(1, columns), columns, float(low), float(high), out.ctypes.data, told,
          _threads(workers, values.size))
    return (out if told[0] else values), *map(int, told[:3]), *told[3:]


def moisture_floor(soil, before, category, land, table, other, *, workers=None):
    """``(soil, five numbers a level)``: moisture of land raised to its category's floor in ``table`` or to ``other``.

    A level's numbers are the cells raised, those raised to ``other``, the least value ``before`` held at them and the
    least and greatest floor they took.  ``soil`` itself comes back when nothing was raised.
    """
    out, before, category, land = owned(soil, soil.dtype), contiguous(before), contiguous(category), _flags(land)
    if before.shape != out.shape or category.shape != land.shape or out.shape[1:] != land.shape:
        raise ValueError("soil moisture, category and land are not on one grid")
    table, told = contiguous(table), np.zeros((out.shape[0], 5))
    _call("gpuwm_moisture_floor", out.ctypes.data, out.itemsize, before.ctypes.data, category.ctypes.data,
          land.ctypes.data, out.shape[0], land.size, table.ctypes.data, table.size, float(other), told.ctypes.data,
          _threads(workers, out.size))
    return (out if told[:, 0].any() else soil), told


def analysed_snow(water, depth, covered, snow, snow_depth, divisor, factor, *, workers=None):
    """``(water, depth, water laid over the source's, depth laid over the source's, mean before, mean after, cells with
    the rule's depth, cells above 5 cm, their median density)`` of an analysis over ``covered`` cells."""
    given, covered = [contiguous(value) for value in (water, depth, snow, snow_depth)], _flags(covered)
    if any(value.shape != covered.shape for value in given):
        raise ValueError("the snow's fields are not on one grid")
    out, told = [np.empty(covered.shape) for _ in range(4)], (_D * 5)()
    _call("gpuwm_analysed_snow", *(value.ctypes.data for value in given[:2]), covered.ctypes.data,
          *(value.ctypes.data for value in given[2:]), covered.size, float(divisor), float(factor),
          *(value.ctypes.data for value in out), told, _threads(workers, 8 * covered.size))
    return *out, told[0], told[1], int(told[2]), int(told[3]), told[4]


def replay_within(stored, replay, units, *, at_one=False):
    """``(equal within units spacings, the replay's negative is, greatest difference, cells that differ)``."""
    stored, replay, told = contiguous(stored), contiguous(replay), (_D * 4)()
    _call("gpuwm_replay_within", stored.ctypes.data, replay.ctypes.data, stored.size, float(units), int(at_one), told)
    return bool(told[0]), bool(told[1]), told[2], int(told[3])


def level_order(volume, *, workers=None):
    """``(every level below the one before it, every level above it)`` of a float32 volume."""
    volume, order = contiguous(volume, np.float32), ctypes.c_uint8()
    _call("gpuwm_level_order_f32", volume.ctypes.data, volume.shape[0], volume.size // max(1, volume.shape[0]),
          ctypes.byref(order), _threads(workers, volume.size))
    return bool(order.value & 1), bool(order.value & 2)


def wrap_longitude(longitude, *, workers=None):
    """Longitudes on -180..180."""
    longitude = contiguous(longitude)
    out = np.empty(longitude.shape)
    _call("gpuwm_wrap_longitude", longitude.ctypes.data, longitude.size, out.ctypes.data, _threads(workers, 4 * out.size))
    return out


# ---------------------------------- a finer grid made from an archived parent (tools/grib1_bridge/src/child_columns.rs)

_ENTRIES.update({
    "gpuwm_child_rebalance_f64": [_P] * 13 + [_U, _N, _N] + [_P] * 6 + [_N],
    "gpuwm_child_base_from_columns_f64": [_P] * 6 + [_U, _N, _N, _P, _P, _P, _N],
    "gpuwm_face_mass_f64": [_P, _N, _N, _U, _P],
    "gpuwm_couple_f32": [_P, _U, _P, _P, _P, _P, _U, _N, _N, _P, _N],
    "gpuwm_moist_theta_f32": [_P, _P, _N, _F, _U, _P, _N],
    "gpuwm_terrain_change": [_P, _P, _N, _P],
})
_COLUMN_LADDER = ("c1h", "c2h", "c3h", "c4h", "dnw", "rdnw", "rdn"), ("c1f", "c2f", "c3f", "c4f")


def rebalance(theta, mass, vapour, coord, base, theta_before, constants, hypsometric_opt, *, workers=None):
    """WRF's ``rebalance`` onto ``base``: ``(theta, p, alt, ph, psfc, theta's shift)`` in f64.

    ``theta_before`` is the reference theta of the terrain the columns came from, or None where that is ``base``'s.
    """
    theta, vapour = _ready(theta), _ready(vapour)
    mass, before = contiguous(mass), None if theta_before is None else contiguous(theta_before)
    parts = [contiguous(value) for value in (base.mub, base.pb, base.alb, base.thb, base.phb)]
    half, full = _coordinate(coord, *_COLUMN_LADDER)
    levels, plane = theta.shape[0], theta.shape[1:]
    shapes = [vapour.shape, mass.shape, *(value.shape for value in parts), *([] if before is None else [before.shape])]
    wanted = [theta.shape, plane, plane, theta.shape, theta.shape, theta.shape, (levels + 1, *plane)]
    if shapes != wanted + [theta.shape] * (before is not None):
        raise ValueError(f"the columns to rebalance do not lie on one grid: {shapes}")
    out = [np.empty(theta.shape) for _ in range(3)] + [np.empty((levels + 1, *plane)), np.empty(plane),
                                                       np.empty(theta.shape)]
    new, pressure, volume, phi, surface, shift = out
    _call("gpuwm_child_rebalance_f64", theta.ctypes.data, vapour.ctypes.data, (_U * 2)(theta.itemsize, vapour.itemsize),
          mass.ctypes.data, *(value.ctypes.data for value in parts), None if before is None else before.ctypes.data,
          half.ctypes.data, full.ctypes.data, (_D * 7)(*constants), hypsometric_opt, levels, mass.size,
          *(value.ctypes.data for value in (new, pressure, volume, phi, surface, shift)), _threads(workers, theta.size))
    return new, pressure, volume, phi, surface, shift


def base_from_columns(mass, pressure, phi, coord, constants, hypsometric_opt, *, workers=None):
    """``(alb, thb, refusal)`` of a base mass, pressure and geopotential; ``refusal`` is 0 or which value is impossible:
    1 a layer's increment, 2 its inverse density, 3 its potential temperature."""
    mass, pressure, phi = contiguous(mass), contiguous(pressure), contiguous(phi)
    half, full = _coordinate(coord, *_COLUMN_LADDER)
    volume, theta, wrong = np.empty(pressure.shape), np.empty(pressure.shape), _U()
    _call("gpuwm_child_base_from_columns_f64", mass.ctypes.data, pressure.ctypes.data, phi.ctypes.data,
          half.ctypes.data, full.ctypes.data, (_D * 4)(*constants), hypsometric_opt, pressure.shape[0], mass.size,
          volume.ctypes.data, theta.ctypes.data, ctypes.byref(wrong), _threads(workers, volume.size))
    return volume, theta, int(wrong.value)


def face_mass(mass, axis):
    """Column mass at the faces across ``axis`` (0 or 1) of a plane; an outer face holds its cell's own."""
    mass = contiguous(mass)
    out = np.empty((mass.shape[0] + (axis == 0), mass.shape[1] + (axis == 1)))
    _call("gpuwm_face_mass_f64", mass.ctypes.data, *mass.shape, axis, out.ctypes.data)
    return out


def couple(field, c1, c2, mass, divisor=None, *, workers=None):
    """``(c1 * mass + c2) * field / divisor`` in f64, stored as f32."""
    field, mass = _ready(field), contiguous(mass)
    c1, c2 = contiguous(c1), contiguous(c2)
    by = None if divisor is None else _ready(divisor)
    if field.shape != (c1.size, *mass.shape) or c2.size != c1.size or (by is not None and by.shape != mass.shape):
        raise ValueError(f"a field of {field.shape} cannot be coupled with a mass of {mass.shape}")
    out = np.empty(field.shape, dtype=np.float32)
    _call("gpuwm_couple_f32", field.ctypes.data, field.itemsize, c1.ctypes.data, c2.ctypes.data, mass.ctypes.data,
          None if by is None else by.ctypes.data, 0 if by is None else by.itemsize, c1.size, mass.size,
          out.ctypes.data, _threads(workers, out.size))
    return out


def moist_theta(theta, vapour, ratio, *, moist, workers=None):
    """The moist potential temperature of a dry one, or with ``moist`` False back; both less 300 K, in f32."""
    theta, vapour = contiguous(theta, np.float32), contiguous(vapour, np.float32)
    if theta.shape != vapour.shape:
        raise ValueError(f"a vapour of {vapour.shape} does not lie on a temperature of {theta.shape}")
    out = np.empty(theta.shape, dtype=np.float32)
    _call("gpuwm_moist_theta_f32", theta.ctypes.data, vapour.ctypes.data, theta.size, float(np.float32(ratio)),
          int(moist), out.ctypes.data, _threads(workers, theta.size))
    return out


def terrain_change(before, after):
    """``(greatest rise, deepest drop, mean size, top before, top after)`` of two terrains."""
    before, after, out = contiguous(before), contiguous(after), (_D * 5)()
    if before.shape != after.shape:
        raise ValueError(f"terrains of {before.shape} and {after.shape} are not one grid")
    _call("gpuwm_terrain_change", before.ctypes.data, after.ctypes.data, before.size, out)
    return tuple(out)


# --------------------------------------------- the winds of a domain's boundary tables (tools/grib1_bridge/src/side_winds.rs)

class _View(ctypes.Structure):
    _fields_ = [("at", _P), ("kind", _U), ("k", ctypes.c_ssize_t), ("j", ctypes.c_ssize_t), ("i", ctypes.c_ssize_t)]


_ENTRIES.update({
    "gpuwm_table_at": [_P, _P, _P, _D, _N, _P, _N],
    "gpuwm_side_winds_f64": [_P, _P, _D, _U, _N, _N, _N, _P, _P, _P, _N],
    "gpuwm_side_strongest": [_P, _P, _P, _N, _N, _D, _P],
    "gpuwm_side_jet": [_P, _P, _N, _P],
    "gpuwm_side_column_band": [_P, _P, _P, _N, _N, _N, _N, _U, _P, _P, _N, _N],
})


def table_at(value, tendency, seconds, *, workers=None):
    """``value + seconds * tendency`` in f64."""
    value, tendency = _ready(value), _ready(tendency)
    if value.shape != tendency.shape:
        raise ValueError(f"a tendency of {tendency.shape} does not belong to a table of {value.shape}")
    out = np.empty(value.shape)
    _call("gpuwm_table_at", value.ctypes.data, tendency.ctypes.data, (_U * 2)(value.itemsize, tendency.itemsize),
          float(seconds), value.size, out.ctypes.data, _threads(workers, value.size))
    return out


def _view(value, shape):
    """A strided view of a field (f32 or f64, up to three dimensions) for the library, None for none."""
    if value is None:
        return _View(None, 4, 0, 0, 0), None
    value = np.asarray(value)
    if value.dtype not in (np.float32, np.float64) or not value.flags.aligned:
        value = np.array(value, dtype=np.float64)
    value = value.reshape((1,) * (3 - value.ndim) + value.shape) if value.ndim < 3 else value
    if value.shape != shape:
        raise ValueError(f"a boundary slab of {value.shape} where {shape} is read")
    return _View(value.ctypes.data, value.itemsize, *value.strides), value


def side_winds(across, along, mass, phi, base_mass, base_phi, map_across, map_along, profiles, gravity, *, low,
               workers=None):
    """``(wind across, wind along, heights)`` on the mass cells of one side, each view laid as an x-side."""
    levels, rows, width = across.shape
    shapes = ((levels, rows, width), (levels, rows + 1, width), (1, rows, width), (levels + 1, rows, width),
              (1, rows, width), (levels + 1, rows, width), (1, rows, width), (1, rows + 1, width))
    views = [_view(value, shape) for value, shape in zip(
        (across, along, mass, phi, base_mass, base_phi, map_across, map_along), shapes)]
    profiles = [contiguous(value) for value in profiles]
    out = [np.empty((levels, rows, width - 1)) for _ in range(3)]
    _call("gpuwm_side_winds_f64", (_View * 8)(*(view for view, _ in views)),
          (_P * 4)(*(value.ctypes.data for value in profiles)), gravity, int(low), levels, rows, width,
          *(value.ctypes.data for value in out), _threads(workers, levels * rows * width))
    return tuple(out)


def side_strongest(normal, along, heights, crest):
    """``(speed, height)`` of a side's strongest wind under ``crest``, None where no wind is a number."""
    out = (_D * 2)()
    _call("gpuwm_side_strongest", normal.ctypes.data, along.ctypes.data, heights.ctypes.data, normal.shape[0],
          normal[0].size, float(crest), out)
    return (out[0], out[1]) if np.isfinite(out[0]) else None


def side_jet(normal, along) -> float:
    """The largest finite ``|normal| + |along|`` of a side."""
    out = _D()
    _call("gpuwm_side_jet", normal.ctypes.data, along.ctypes.data, normal.size, ctypes.byref(out))
    return out.value


def side_column_band(normal, along, heights, start, turned, tops, best) -> None:
    """Raise ``best`` (a whole domain's f64 plane) to each side column's strongest wind under ``tops`` there."""
    _call("gpuwm_side_column_band", normal.ctypes.data, along.ctypes.data, heights.ctypes.data, *normal.shape,
          int(start), int(turned), tops.ctypes.data, best.ctypes.data, *best.shape)


class _Forcing(ctypes.Structure):
    _fields_ = [("u", _P), ("v", _P), ("heights", _P), ("ground", _P), ("kinds", _U * 4), ("divisors", _D * 2),
                ("ny", _N), ("nx", _N), ("order", _P), ("levels", _N), ("rows", _P), ("high", _N), ("columns", _P),
                ("wide", _N), ("grid_levels", _N)]


_ENTRIES.update({
    "gpuwm_forcing_strongest": [_P, _D, _P],
    "gpuwm_forcing_column_band": [_P, _P, _P, _P, _P, _N, _N],
})


class ForcingPart:
    """A decoded forcing's wind and heights over the ``rows`` and ``columns`` a domain reads, its levels taken in ``order``.

    ``heights`` and ``ground`` (may be None) are each a field and what it is divided by to give metres.
    """

    def __init__(self, u, v, heights, ground, order, rows, columns):
        u, v, z = (_ready(value) for value in (u, v, heights[0]))
        soil = None if ground is None else _ready(ground[0])
        if not (u.ndim == 3 and u.shape == v.shape == z.shape and (soil is None or soil.shape == u.shape[1:])):
            raise ValueError("a forcing's wind, heights and ground do not lie on one grid")
        order, rows, columns = (np.ascontiguousarray(value, dtype=np.int64) for value in (order, rows, columns))
        self._held = (u, v, z, soil, order, rows, columns)
        self._part = _Forcing(
            u.ctypes.data, v.ctypes.data, z.ctypes.data, None if soil is None else soil.ctypes.data,
            (_U * 4)(u.itemsize, v.itemsize, z.itemsize, 4 if soil is None else soil.itemsize),
            (_D * 2)(heights[1], 1.0 if ground is None else ground[1]), *u.shape[1:], order.ctypes.data, order.size,
            rows.ctypes.data, rows.size, columns.ctypes.data, columns.size, u.shape[0])
        self._cells = order.size * rows.size * columns.size

    def strongest(self, crest):
        """``(speed, height)`` of the strongest wind under ``crest``, None where no wind is a number."""
        out = (_D * 2)()
        _call("gpuwm_forcing_strongest", ctypes.byref(self._part), float(crest), out)
        return (out[0], out[1]) if np.isfinite(out[0]) else None

    def column_band(self, rows, columns, tops, best, *, workers=None) -> None:
        """Raise ``best`` (f64, the domain's plane) to the strongest wind under ``tops`` of the four columns around each
        domain column; ``rows`` and ``columns`` are each the pair of index planes around it."""
        rows, columns = (np.ascontiguousarray(np.stack(pair), dtype=np.int64) for pair in (rows, columns))
        if rows.shape != (2, *best.shape) or columns.shape != rows.shape or tops.shape != best.shape:
            raise ValueError("the columns around a domain do not lie on its grid")
        _call("gpuwm_forcing_column_band", ctypes.byref(self._part), rows.ctypes.data, columns.ctypes.data,
              tops.ctypes.data, best.ctypes.data, best.size, _threads(workers, self._cells))


# ------------------------------------------- numbers beside a handed-over mass (tools/grib1_bridge/src/handover_numbers.rs)

class _Air(ctypes.Structure):
    _fields_ = [(name, _P) for name in ("density", "inverse", "temperature", "theta", "pressure", "base", "vapour")] + [
        ("kinds", _U * 7), ("offset", _D)]


_ENTRIES.update({
    "gpuwm_handover_numbers_f32": [_U, _P, _P, _P, _P, _P, _N, _N, _P, _P, _P, _P, _D, _P, _N],
    "gpuwm_handover_volume_f32": [_P, _P, _N, _D, _D, _P, _N],
    "gpuwm_handover_clamp_f32": [_U, _P, _P, _P, _N, _P, _P, _N],
})


def _air(fields, offset, shape):
    """The structure of what a cell's density and temperature come from, and the blocks it points at."""
    held, kinds, pointers = [], [4] * 7, [None] * 7
    for n, value in enumerate(fields):
        if value is None:
            continue
        value = np.asarray(value)
        if value.shape != shape:
            value = np.broadcast_to(value, shape)
        value = _ready(value)
        held.append(value)
        kinds[n], pointers[n] = value.itemsize, value.ctypes.data
    return _Air(*pointers, (_U * 7)(*kinds), float(offset)), held


def handover_numbers(relation, mass, number, air, offset, rule, floor, *, aerosol=None, land=None, workers=None):
    """Seed ``number`` beside ``mass`` in place: ``(cells seeded, trace cells left, whether a cell was refused)``."""
    from gpuwm.ingest.cold_start_cpu import _constants
    constants, radii, ratios, _tables = _constants()
    cells, held = _air(air, offset, mass.shape)
    aerosol = None if aerosol is None else contiguous(aerosol, np.float32)
    land = None if land is None else contiguous(land, np.float32)
    counts = (ctypes.c_uint64 * 2)()
    rule = (_D * 8)(*rule, *(0.0,) * (8 - len(rule)))
    code = _call("gpuwm_handover_numbers_f32", relation, mass.ctypes.data, number.ctypes.data, ctypes.byref(cells),
                 None if aerosol is None else aerosol.ctypes.data, None if land is None else land.ctypes.data,
                 1 if land is None else land.size, mass.size, constants.ctypes.data, radii.ctypes.data,
                 ratios.ctypes.data, rule, float(floor), counts, _threads(workers, mass.size))
    del held
    return int(counts[0]), int(counts[1]), code == REFUSED


def handover_volume(mass, volume, density, floor, *, workers=None) -> int:
    """Give every mass without a volume ``mass / density``, in place; how many cells took one."""
    count = ctypes.c_uint64()
    _call("gpuwm_handover_volume_f32", mass.ctypes.data, volume.ctypes.data, mass.size, float(density), float(floor),
          ctypes.byref(count), _threads(workers, mass.size))
    return int(count.value)


def handover_clamp(species, mass, number, air, offset, *, workers=None):
    """Thompson's entry clamps on a rain (0) or ice (1) number, in place: ``(cells with both, cells moved)``."""
    from gpuwm.ingest.cold_start_cpu import _constants
    cells, held = _air(air, offset, mass.shape)
    counts = (ctypes.c_uint64 * 2)()
    _call("gpuwm_handover_clamp_f32", species, mass.ctypes.data, number.ctypes.data, ctypes.byref(cells), mass.size,
          _constants()[0].ctypes.data, counts, _threads(workers, mass.size))
    del held
    return int(counts[0]), int(counts[1])


# ------------------------------------------------------ whole blocks (tools/grib1_bridge/src/plain_memory.rs)

_ENTRIES.update({
    "gpuwm_same_bytes": [_P, _P, _N, _P, _N],
    "gpuwm_copy_bytes": [_P, _P, _N, _N],
    "gpuwm_same_values": [_P, _P, _U, _N, _P, _N],
    "gpuwm_coordinate_span": [_P, _P, _P, _N, _P],
    "gpuwm_grid_intersects_box": [_P, _P, _P, _N, _P, _P, _N],
})


def _one_block(value):
    return value.flags.c_contiguous or value.flags.f_contiguous


def same_bytes(a, b, *, workers=None) -> bool:
    """Whether two arrays of one shape, type and layout hold the same bytes."""
    if a.shape != b.shape or a.dtype != b.dtype or a.strides != b.strides or not _one_block(a) or not _one_block(b):
        raise ValueError("only two whole blocks of one shape, type and layout are compared byte for byte")
    same = _U()
    _call("gpuwm_same_bytes", a.ctypes.data, b.ctypes.data, a.nbytes, ctypes.byref(same), _threads(workers, a.size))
    return bool(same.value)


def duplicate(value, *, workers=None):
    """A copy of an array, in its own layout, made by the native workers."""
    if isinstance(value, np.ma.MaskedArray):
        return value.copy()
    value = np.asarray(value)
    if value.dtype.hasobject or not _one_block(value):
        return np.array(value, copy=True, order="K")
    out = np.empty_like(value)
    _call("gpuwm_copy_bytes", value.ctypes.data, out.ctypes.data, value.nbytes, _threads(workers, value.size))
    return out


def put(target, source, *, workers=None):
    """``source`` into ``target``, both of one shape: byte for byte where both are whole blocks of one type, else each
    value in the target's type."""
    if target.shape != source.shape:
        raise ValueError(f"{source.shape} does not go into {target.shape}")
    if not target.size:
        return target
    if target.dtype == source.dtype and target.flags.c_contiguous and source.flags.c_contiguous:
        _call("gpuwm_copy_bytes", source.ctypes.data, target.ctypes.data, target.nbytes, _threads(workers, target.size))
    elif (target.dtype in (np.float32, np.float64) and source.dtype in (np.float32, np.float64) and target.ndim <= 3
          and target.flags.c_contiguous and target.flags.aligned and source.flags.aligned):
        pad = 3 - source.ndim
        _call("gpuwm_field_gather", source.ctypes.data, source.itemsize,
              (ctypes.c_ssize_t * 3)(*(0,) * pad, *source.strides), (_N * 3)(*(1,) * pad, *source.shape),
              target.ctypes.data, target.itemsize, _threads(workers, target.size))
    elif (target.dtype == source.dtype and not target.dtype.hasobject and target.flags.writeable and 2 <= target.ndim <= 3
          and target.strides[-1] == source.strides[-1] == target.itemsize       # rows that lie apart, as a run in tiles keeps them
          and all(step >= 0 and not step % target.itemsize for step in (*target.strides, *source.strides))):
        steps = [step // a.itemsize for a in (target, source) for step in (a.strides[-2], a.strides[0] if a.ndim == 3 else 0)]
        _call("gpuwm_copy_windows", (_WindowPair * 1)(_WindowPair(
            target.ctypes.data, source.ctypes.data, target.itemsize, target.shape[0] if target.ndim == 3 else 1,
            *target.shape[-2:], *steps)), 1, _threads(workers, target.size), allowed=())
    else:
        np.copyto(target, source, casting="same_kind")
    return target


def with_empty_top(volume, *, workers=None):
    """A volume with one more level of zeros above it."""
    volume = _block(volume)
    out = np.zeros((volume.shape[0] + 1, *volume.shape[1:]), dtype=volume.dtype)
    if volume.size:
        _call("gpuwm_copy_bytes", volume.ctypes.data, out.ctypes.data, volume.nbytes, _threads(workers, volume.size))
    return out


def same_values(a, b, *, workers=None) -> bool:
    """``numpy.array_equal`` of two f32 or f64 fields of one type; a NaN equals nothing."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype != b.dtype or a.dtype not in (np.float32, np.float64):
        a, b = contiguous(a), contiguous(b)
    a, b, same = _ready(a), _ready(b), _U()
    _call("gpuwm_same_values", a.ctypes.data, b.ctypes.data, a.itemsize, a.size, ctypes.byref(same),
          _threads(workers, a.size))
    return bool(same.value)


def grid_intersects_box(latitude, longitude, bounds, *, workers=None) -> bool:
    """Whether any grid point lies in the closed (west, south, east, north) box."""
    latitude, longitude = np.broadcast_arrays(latitude, longitude)
    lat, lon = _ready(latitude), _ready(longitude)
    west, south, east, north = bounds
    hit = _U()
    _call("gpuwm_grid_intersects_box", lat.ctypes.data, lon.ctypes.data, (_U * 2)(lat.itemsize, lon.itemsize),
          lat.size, (_D * 4)(west, south, east, north), ctypes.byref(hit), _threads(workers, lat.size))
    return bool(hit.value)


def coordinate_span(latitude, longitude):
    """``(south, north, west, east)`` of a grid, its longitudes unwrapped about the first cell."""
    latitude, longitude, out = _ready(latitude), _ready(longitude), (_D * 4)()
    if latitude.shape != longitude.shape:
        raise ValueError(f"latitudes of {latitude.shape} do not lie on longitudes of {longitude.shape}")
    _call("gpuwm_coordinate_span", latitude.ctypes.data, longitude.ctypes.data,
          (_U * 2)(latitude.itemsize, longitude.itemsize), latitude.size, out)
    return tuple(out)


# ------------------------------ a nest's masked surface fields and a host state's sums (tools/grib1_bridge/src/mask_interp.rs)

class _Masks(ctypes.Structure):
    _fields_ = [("parent", _P), ("child", _P), ("kinds", _U * 2), ("flag", _D), ("planes", _P * 4)]


_ENTRIES.update({
    "gpuwm_mask_interp": [_P, _U, _N, _N, _N, _P, _P, _P, _N, _P, _P, _N, _P, _P, _N],
    "gpuwm_sum_f32": [_P, _P, _F, _U, _N, _P, _N],
})


def mask_interp(field, ci, dx, cj, dy, parent_use, child_use, flag, planes, *, workers=None):
    """WRF's masked 4-point interpolation of ``([layers,] ny, nx)``: ``(child field, the four counts of its columns)``.

    ``planes``: child land, parent land, child lake and parent water flags, each None for none.
    """
    field, parent_use, child_use = _ready(field), _ready(parent_use), _ready(child_use)
    ci, cj = (np.ascontiguousarray(value, dtype=np.int64) for value in (ci, cj))
    dx, dy = (np.ascontiguousarray(value, dtype=np.float64) for value in (dx, dy))
    planes = [None if value is None else _flags(value) for value in planes]
    shape = (cj.size, ci.size)
    if (child_use.shape != shape or parent_use.shape != field.shape[-2:]
            or any(value is not None and value.shape != (parent_use.shape if n % 2 else shape)
                   for n, value in enumerate(planes))):
        raise ValueError("a mask of the masked interpolation lies on another grid than its field")
    out, counts = np.empty((*field.shape[:-2], *shape), dtype=field.dtype), (ctypes.c_uint64 * 4)()
    masks = _Masks(parent_use.ctypes.data, child_use.ctypes.data, (_U * 2)(parent_use.itemsize, child_use.itemsize),
                   float(flag), (_P * 4)(*(None if value is None else value.ctypes.data for value in planes)))
    _call("gpuwm_mask_interp", field.ctypes.data, field.itemsize, field.size // parent_use.size, *parent_use.shape,
          ctypes.byref(masks), ci.ctypes.data, dx.ctypes.data, ci.size, cj.ctypes.data, dy.ctypes.data, cj.size,
          out.ctypes.data, counts, _threads(workers, out.size))
    return out, tuple(counts)


def _sum(a, b, minus, workers):
    kind = np.float64 if a.dtype == np.float64 else np.float32
    a, field = contiguous(a, kind), isinstance(b, np.ndarray) and b.ndim > 0
    if field:
        b = contiguous(b, kind)
        if b.shape != a.shape:
            raise ValueError(f"fields of {a.shape} and {b.shape} do not add")
    out = np.empty(a.shape, dtype=kind)
    _call(f"gpuwm_sum_f{8 * out.itemsize}", a.ctypes.data, b.ctypes.data if field else None, 0.0 if field else float(b),
          minus, a.size, out.ctypes.data, _threads(workers, a.size))
    return out


def plus(a, b, *, workers=None):
    """``a + b`` of two fields, or of a field and a number, in ``a``'s precision (f32 or f64)."""
    return _sum(a, b, 0, workers)


def less(a, b, *, workers=None):
    """``a - b`` of two fields, or of a field and a number, in ``a``'s precision (f32 or f64)."""
    return _sum(a, b, 1, workers)


def minus(a, b):
    """``a - b`` wherever the two fields lie: :func:`less` for two host fields of one type and shape."""
    if (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.size and a.shape == b.shape
            and a.dtype == b.dtype and a.dtype in (np.float32, np.float64)):
        return less(a, b)
    return a - b


# ----------------------------------- category fractions, donors and RUC's cold start (tools/grib1_bridge/src/category_rules.rs)

_ENTRIES.update({
    "gpuwm_nearest_donors": [_P, _N, _N, _P, _P],
    "gpuwm_repair_category_seam": [_P, _P, _N, _P, _N, ctypes.c_int64, _P, _P],
    "gpuwm_category_strip": [_P, ctypes.c_ssize_t, _N, _U, _U, _P, _N, _N, _U],
    "gpuwm_repair_soil_void": [_P, _P, _N, _N, ctypes.c_int64, _N, _D, _P, _P, _N],
    "gpuwm_soil_columns_missing": [_P, _N, _N, _P, _N, _P, _N],
    "gpuwm_soil_columns_finish": [_P, _N, _N, _N, _P, _N, _P, _P, _P, _P, _N],
    "gpuwm_fraction_sums_off": [_P, _U, _N, _N, _P, _N],
    "gpuwm_land_index": [_P, _U, _N, _N, _N, _N, _P, _U, _P, _N],
    "gpuwm_real_fractions_f32": [_P, _N, _N, _P, _P, _N, _N, _N, _F, _N],
    "gpuwm_ruc_cold_start_f32": [_P, _P, _P, _P, _P, _N, _N, _P, _N, _P, _N, ctypes.c_int32, _P, _P, _P, _P, _P, _N],
})


def nearest_donors(valid):
    """The row and column (i32) of the Manhattan-nearest cell of ``valid`` for every cell, or None when none is."""
    valid = _flags(valid)
    row, column = (np.empty(valid.shape, np.int32) for _ in range(2))
    refused = _call("gpuwm_nearest_donors", valid.ctypes.data, *valid.shape, row.ctypes.data, column.ctypes.data)
    return None if refused else (row, column)


_ENTRIES.update({
    "gpuwm_axis_places": [_P, _N, _P, _N, _P, _P, _N],
    "gpuwm_nearest_of_kind": [_P, _N, _N, _P, ctypes.c_int8, _P, _P, _N, _P, _P, _N],
    "gpuwm_carry_strip": [_N, _N, ctypes.c_int64, ctypes.c_int64, _N, _P, _P, _N],
    "gpuwm_carry_donors": [_P, _P, _N, _N, _P, _N],
    "gpuwm_carry_places": [_P, _N, _N, ctypes.c_int64, ctypes.c_int64, _N, _P, _P, _N],
    "gpuwm_carry_window": [_P, _P, _N, _N, _N, _N, _P, _P, _N],
    "gpuwm_copy_windows": [_P, _N, _N],
    "gpuwm_windows_differ": [_P, _N, _P, _N],
    "gpuwm_cells_that_hold": [_P, _N, _N, _N, _N, _D, _P, _N, _N, _N, _P, _P],
})


def axis_places(axis, points, *, workers=None):
    """``(cell, part)`` of points on a rising axis: the entry below each, at most the last but one, and how far to the
    next, 0 to 1; a point off the axis stands on its end."""
    axis, points = contiguous(axis), contiguous(points)
    cell, part = np.empty(points.shape, np.int64), np.empty(points.shape)
    _call("gpuwm_axis_places", axis.ctypes.data, axis.size, points.ctypes.data, points.size, cell.ctypes.data,
          part.ctypes.data, _threads(workers, points.size), allowed=())
    return cell, part


def _windows(window, shape):
    """A move's window (``RelocationPlan.window``) of a field of ``shape`` as the library reads it, rows then columns: the
    first cell in the new field, the first in the old one, how many; zeros when the places share nothing."""
    told = []
    for (to, source), length in zip(window or (), shape):
        (first, last, step), (start, stop, stride) = to.indices(length), source.indices(length)
        if (step, stride, last - first) != (1, 1, stop - start):
            raise ValueError(f"{to} and {source} are no window of {length} cells")
        told += [first, start, last - first]
    return (_N * 6)(*told)


def carry_strip(shape, window, shift, ring, *, workers=None):
    """The cells of a moved ``(ny, nx)`` field outside ``window``, and those that were the ``ring`` outermost of the old one;
    ``shift`` is the move in rows and columns."""
    out = np.empty(shape, np.bool_)
    if out.size:
        _call("gpuwm_carry_strip", *shape, *shift, ring, _windows(window, shape), out.ctypes.data,
              _threads(workers, out.size), allowed=())
    return out


def carry_donors(inside, land, *, workers=None):
    """For every cell the flat place (i64) of the column it takes: its own where ``inside``, else the nearest inside on
    the same surface, the first in row order of several as near; of any surface where its own has none.  None when no cell
    is inside."""
    inside, land = _flags(inside), _flags(land)
    if inside.shape != land.shape or inside.ndim != 2:
        raise ValueError(f"overlap mask {inside.shape} and landmask {land.shape} disagree")
    out = np.empty(inside.shape, np.int64)
    refused = _call("gpuwm_carry_donors", inside.ctypes.data, land.ctypes.data, *inside.shape, out.ctypes.data,
                    _threads(workers, out.size))
    return None if refused else out


def carry_places(shape, window, shift, ring, donors=None, *, workers=None):
    """The flat place in the old field of every cell of the moved one: the nearest column at least ``ring`` cells inside
    it, or with ``donors`` (:func:`carry_donors`) the donor's; in ``window``, when one is given, its own."""
    out = np.empty(int(shape[0]) * int(shape[1]), np.int64)
    _call("gpuwm_carry_places", None if donors is None else donors.ctypes.data, *shape, *shift, ring, _windows(window, shape),
          out.ctypes.data, _threads(workers, out.size), allowed=())
    return out


def carry_window(target, source, window, only=None, *, workers=None):
    """``target[..., to] = source[..., from]`` for a move's window, in place; with ``only`` on its flagged cells alone."""
    source = np.ascontiguousarray(source)
    if source.shape != target.shape or source.dtype != target.dtype or not target.flags.c_contiguous:
        raise ValueError(f"a field of {source.dtype} {source.shape} does not go into {target.dtype} {target.shape}")
    ny, nx = target.shape[-2:]
    only = None if only is None else _flags(only)
    if only is not None and only.shape != (ny, nx):
        raise ValueError(f"flags of {only.shape} do not lie on a field of {target.shape}")
    if target.size:
        _call("gpuwm_carry_window", source.ctypes.data, target.ctypes.data, target.itemsize, target.size // (ny * nx), ny, nx,
              _windows(window, (ny, nx)), None if only is None else only.ctypes.data, _threads(workers, target.size), allowed=())
    return target


class _WindowPair(ctypes.Structure):
    """One field of a set of windows as the library reads it (``WindowPair`` in child_carry.rs)."""

    _fields_ = [("a", _P), ("b", _P), *((name, _N) for name in (
        "kind", "levels", "rows", "columns", "a_row", "a_level", "b_row", "b_level"))]


def _window_pair(a, b, a_window, b_window, kind):
    """The library's row for ``a[..., a_window]`` beside ``b[..., b_window]``: two C-ordered fields of one type and one
    count of levels, each window two slices with both ends given."""
    (aj, ai), (bj, bi) = a_window, b_window
    rows, columns = aj.stop - aj.start, ai.stop - ai.start
    levels = int(np.prod(a.shape[:-2], dtype=np.int64))
    for value, (j, i) in ((a, a_window), (b, b_window)):
        ny, nx = value.shape[-2:]
        if (not value.flags.c_contiguous or value.dtype != a.dtype or value.shape[:-2] != a.shape[:-2]
                or (j.stop - j.start, i.stop - i.start) != (rows, columns) or min(rows, columns) < 0
                or not (0 <= j.start and j.stop <= ny and 0 <= i.start and i.stop <= nx)):
            raise ValueError(f"windows {a_window} of {a.shape} and {b_window} of {b.shape} do not lie on each other")
    size, (any_, anx), (bny, bnx) = a.itemsize, a.shape[-2:], b.shape[-2:]
    return _WindowPair(a.ctypes.data + (aj.start * anx + ai.start) * size, b.ctypes.data + (bj.start * bnx + bi.start) * size,
                       kind, levels, rows, columns, anx, any_ * anx, bnx, bny * bnx)


def crop_fields(fields, rows, columns, *, workers=None):
    """``field[..., rows, columns]`` of every field of a mapping, each a block of its own, in one call."""
    fields = {name: _block(value) for name, value in fields.items()}
    whole = slice(0, rows.stop - rows.start), slice(0, columns.stop - columns.start)
    out = {name: np.empty((*value.shape[:-2], whole[0].stop, whole[1].stop), value.dtype) for name, value in fields.items()}
    pairs = [_window_pair(out[name], value, whole, (rows, columns), value.itemsize)
             for name, value in fields.items() if out[name].size]
    _call("gpuwm_copy_windows", (_WindowPair * max(1, len(pairs)))(*pairs), len(pairs),
          _threads(workers, sum(value.size for value in out.values())), allowed=())
    return out


def paste_windows(target, parts, *, workers=None):
    """``target[..., rows, columns] = part`` for every ``(part, (rows, columns))``, in place and in one call."""
    pairs = [_window_pair(target, part, window, (slice(0, part.shape[-2]), slice(0, part.shape[-1])), target.itemsize)
             for part, window in parts if part.size]
    if pairs:
        _call("gpuwm_copy_windows", (_WindowPair * len(pairs))(*pairs), len(pairs),
              _threads(workers, sum(part.size for part, _window in parts)), allowed=())
    return target


def copy_windows(parts, *, workers=None):
    """``target[..., window] = source[..., source_window]`` for every ``(target, source, window, source_window)``, in
    place and in one call."""
    if parts:
        pairs = [_window_pair(target, source, window, source_window, target.itemsize)
                 for target, source, window, source_window in parts]
        _call("gpuwm_copy_windows", (_WindowPair * len(pairs))(*pairs), len(pairs),
              _threads(workers, sum(pair.levels * pair.rows * pair.columns for pair in pairs)), allowed=())


def windows_differ(pairs, *, workers=None):
    """How many values differ in each ``(a, b, a_window, b_window)``: ``(by more than one, by exactly one)`` step to the
    next number of their kind, in one call for all of them.  Whole numbers and flags differ or do not (the first count);
    a NaN differs from everything."""
    from gpuwm.ingest.field_formula import _STORED

    told, held, values = [], [], 0
    for a, b, a_window, b_window in pairs:
        dtype = np.result_type(a, b)
        if dtype not in _STORED:
            raise TypeError(f"windows of {dtype} are not compared here")
        a, b = contiguous(a, dtype), contiguous(b, dtype)
        held += [a, b]
        told.append(_window_pair(a, b, a_window, b_window, _STORED[dtype]))
        values += told[-1].levels * told[-1].rows * told[-1].columns
    counts = (ctypes.c_uint64 * max(1, 2 * len(told)))()
    _call("gpuwm_windows_differ", (_WindowPair * max(1, len(told)))(*told), len(told), counts, _threads(workers, values),
          allowed=())
    return [(int(counts[2 * at]), int(counts[2 * at + 1])) for at in range(len(told))]


def cells_that_hold(plane, value, parts, shape):
    """The flat numbers (i32, in order) of the cells of a ``shape`` window that hold ``value``: the window is put together
    from ``parts`` of ``plane``, each ``(row, column in the plane, row, column in the window, rows, columns)``; a cell no
    part covers holds nothing."""
    if plane.ndim != 2:
        raise ValueError(f"a window is cut from one plane, not from {plane.shape}")
    if plane.dtype not in (np.float32, np.float64) or not plane.flags.aligned or plane.strides[1] != plane.itemsize or (
            plane.strides[0] < plane.shape[1] * plane.itemsize or plane.strides[0] % plane.itemsize):
        plane = contiguous(plane, np.float32 if plane.dtype == np.float32 else np.float64)
    parts = np.asarray(parts, dtype=np.int64).reshape(-1, 6)
    out, count = np.empty(shape[0] * shape[1], np.int32), ctypes.c_uint64()
    _call("gpuwm_cells_that_hold", plane.ctypes.data, plane.itemsize, *plane.shape, plane.strides[0] // plane.itemsize, float(value),
          parts.ctypes.data, len(parts), *shape, out.ctypes.data, ctypes.byref(count), allowed=())
    return out[:count.value].copy()


def nearest_of_kind(kinds, value, window, y, x, *, workers=None):
    """``(row, column)`` (i64) of the cell of ``kinds`` (int8, rows x columns) that is ``value`` and lies nearest to each
    target, the first in row order of several as near, looked for in ``window`` (first and end row, first and end
    column); None when none is there."""
    kinds, y, x = (np.ascontiguousarray(part, kind) for part, kind in ((kinds, np.int8), (y, np.int64), (x, np.int64)))
    row, column = np.empty(y.shape, np.int64), np.empty(y.shape, np.int64)
    refused = _call("gpuwm_nearest_of_kind", kinds.ctypes.data, *kinds.shape, (_N * 4)(*window), int(value), y.ctypes.data,
                    x.ctypes.data, y.size, row.ctypes.data, column.ctypes.data, _threads(workers, y.size))
    return None if refused else (row, column)


def cells_of(flag):
    """``numpy.nonzero`` of a two-dimensional mask: the rows and the columns of its cells."""
    from gpuwm.ingest.field_formula import compute
    at, columns = places(flag), np.shape(flag)[1]
    return tuple(compute(rule, at=at, columns=columns, dtype=np.int64)
                 for rule in ("floor(at / columns)", "float64(at) % columns"))


def same_or_both_lost(one, other) -> bool:
    """``numpy.array_equal(..., equal_nan=True)`` of two fields of numbers."""
    from gpuwm.ingest.field_formula import count
    return np.shape(one) == np.shape(other) and not count(
        "(one != other) & ((one == one) | (other == other))", one=np.asarray(one), other=np.asarray(other))


def repair_category_seam(last, first, wet, water):
    """The repaired land-use edge and the changed cells, in row and column order."""
    last, first = (contiguous(field, np.int64) for field in (last, first))
    if last.ndim != 2 or last.shape[1] != 2 or first.shape != (last.shape[0], 3):
        raise ValueError("last must be (ny, 2) and first (ny, 3)")
    last, first = duplicate(last), duplicate(first)
    wet = np.asarray(sorted({int(v) for v in wet}), dtype=np.int64)
    changes, count = np.empty((3 * len(last), 4), np.int64), _N()
    _call("gpuwm_repair_category_seam", last.ctypes.data, first.ctypes.data, len(last),
          wet.ctypes.data, wet.size, -1 if water is None else int(water), changes.ctypes.data, ctypes.byref(count),
          allowed=())
    names = ("nx", "1", "2")
    return last, first, [(j, names[k], was, now) for j, k, was, now in changes[:count.value].tolist()]


def category_strip(tile, strip, *, write=False):
    """Transfer one tile edge to or from its int64 working array, preserving file byte order."""
    if (tile.ndim != 2 or tile.shape != strip.shape or tile.dtype.kind not in "iu"
            or tile.itemsize not in (1, 2, 4) or tile.strides[1] != tile.itemsize
            or strip.dtype != np.int64 or not strip.flags.c_contiguous or not strip.flags.aligned
            or not (tile if write else strip).flags.writeable or np.may_share_memory(tile, strip)):
        raise ValueError("category strip needs separate integer tile rows and a matching int64 buffer")
    _call("gpuwm_category_strip", tile.ctypes.data, tile.strides[0], tile.itemsize, tile.dtype.str[0] == ">",
          tile.dtype.kind == "i", strip.ctypes.data, *strip.shape, int(write), allowed=())


def repair_soil_void(west, east, water, min_rows, threshold, *, workers=None):
    """Return owned strips and the soil repair counts at their shared date line."""
    west, east = (contiguous(a, np.int64) for a in (west, east))
    if west.ndim != 2 or east.shape != west.shape or west.shape[1] < 2:
        raise ValueError("west and east must both be (ny, reach + 1)")
    west, east = duplicate(west, workers=workers), duplicate(east, workers=workers)
    counts, share = (_N * 3)(), _D()
    _call("gpuwm_repair_soil_void", west.ctypes.data, east.ctypes.data, *west.shape,
          int(water), min_rows, threshold, counts, ctypes.byref(share), _threads(workers, west.size))
    nw, ne, filled = counts
    info = None if not (nw or ne) else {"west": nw, "east": ne, "share": share.value, "filled": filled}
    return west, east, info


def soil_columns_missing(fractions, land, water, *, workers=None):
    """Make the columns off ``land`` all category ``water`` (0-based), in place, and flag the land columns without soil.

    ``fractions`` is f64 (category, y, x)."""
    land, missing = _flags(land), np.empty(land.shape, np.bool_)
    if fractions.dtype != np.float64 or not fractions.flags.c_contiguous or fractions.shape[1:] != land.shape:
        raise ValueError("soil fractions are one f64 block (category, y, x) on the land mask's grid")
    _call("gpuwm_soil_columns_missing", fractions.ctypes.data, fractions.shape[0], land.size, land.ctypes.data, water,
          missing.ctypes.data, _threads(workers, fractions.size))
    return missing


def soil_columns_finish(fractions, land, water, missing, fallback=None, *, workers=None):
    """Complete the soil fractions in place: ``(the dominant 1-based category, how many land columns were still water)``."""
    land, missing, dominant = _flags(land), _flags(missing), np.empty(land.shape)
    fallback, filled = None if fallback is None else contiguous(fallback), ctypes.c_uint64()
    if fallback is not None and fallback.shape != fractions.shape:
        raise ValueError(f"baseline soil of {fallback.shape} does not stand in for {fractions.shape}")
    _call("gpuwm_soil_columns_finish", fractions.ctypes.data, fractions.shape[0], *land.shape, land.ctypes.data, water,
          missing.ctypes.data, None if fallback is None else fallback.ctypes.data, dominant.ctypes.data,
          ctypes.byref(filled), _threads(workers, fractions.size))
    return dominant, int(filled.value)


def fraction_sums_off(fractions, *, workers=None) -> float:
    """How far a column's fractions are from adding up to one, at most (infinite where one is not a number)."""
    fractions, worst = _ready(fractions), _D()
    _call("gpuwm_fraction_sums_off", fractions.ctypes.data, fractions.itemsize, fractions.shape[0],
          fractions[0].size, ctypes.byref(worst), _threads(workers, fractions.size))
    return worst.value


def land_index(fractions, water, lake=None, mask=None, *, index=True, workers=None):
    """``(land mask, dominant land-use index)`` of category fractions; ``mask`` given is used, not derived."""
    fractions, given = _ready(fractions), mask is not None
    mask = contiguous(mask) if given else np.empty(fractions.shape[1:])
    if mask.shape != fractions.shape[1:]:
        raise ValueError(f"a land mask of {mask.shape} is not on the grid of fractions of {fractions.shape}")
    out = np.empty(mask.shape) if index else None
    _call("gpuwm_land_index", fractions.ctypes.data, fractions.itemsize, fractions.shape[0], mask.size, int(water),
          int(lake or 0), mask.ctypes.data, int(given), None if out is None else out.ctypes.data,
          _threads(workers, fractions.size))
    return mask, out


def real_fractions(fractions, land, ice, *, water=0, lake=0, frozen, least, workers=None):
    """A f32 copy of category fractions with real.exe's lake and sea-ice edits (categories 1-based, 0 for none), or None
    where there is sea ice and no category ``frozen``."""
    out = owned(fractions, np.float32)
    land, ice = contiguous(land, np.float32), contiguous(ice, np.float32)
    if out.ndim != 3 or land.shape != out.shape[1:] or ice.shape != out.shape[1:]:
        raise ValueError("category fractions, land mask and sea ice do not lie on one grid")
    refused = _call("gpuwm_real_fractions_f32", out.ctypes.data, out.shape[0], land.size, land.ctypes.data,
                    ice.ctypes.data, int(water), int(lake), int(frozen), float(least), _threads(workers, out.size))
    return None if refused else out


def ruc_cold_start(temperature, moisture, soil, use, ice, soil_rows, roughness_rows, water_soil, constants, *, workers=None):
    """``ruclsminit``: ``(liquid, frozen, availability, roughness)`` of f32 ``(level, column)`` soil columns."""
    temperature, moisture, ice, soil_rows, roughness_rows, constants = (
        contiguous(value, np.float32)
        for value in (temperature, moisture, ice, soil_rows, roughness_rows, constants))
    soil, use = (np.ascontiguousarray(value, np.int32) for value in (soil, use))
    if moisture.shape != temperature.shape or {soil.shape, use.shape, ice.shape} != {temperature.shape[1:]}:
        raise ValueError("RUC's soil columns do not lie on one grid")
    liquid, frozen = np.empty_like(temperature), np.empty_like(temperature)
    availability, roughness = np.empty(ice.shape, np.float32), np.empty(ice.shape, np.float32)
    _call("gpuwm_ruc_cold_start_f32", temperature.ctypes.data, moisture.ctypes.data, soil.ctypes.data, use.ctypes.data,
          ice.ctypes.data, temperature.shape[0], ice.size, soil_rows.ctypes.data, soil_rows.shape[0],
          roughness_rows.ctypes.data, roughness_rows.size, int(water_soil), constants.ctypes.data, liquid.ctypes.data,
          frozen.ctypes.data, availability.ctypes.data, roughness.ctypes.data, _threads(workers, 4 * temperature.size))
    return liquid, frozen, availability, roughness


_ENTRIES.update({"gpuwm_dominant_category": [_P, _U, _N, _N, _P, _N], "gpuwm_land_heights": [_P, _P, _P, _N, _N, _P],
                 "gpuwm_tiles_to_categories": [_P, _P, _N, _N, _P, _N, _N]})


def tiles_to_categories(weights, index, categories, *, workers=None):
    """Fractions of ``categories`` levels (f32) with each tile's weight added to its 1-based category, or None where a
    tile names another; ``weights`` and ``index`` are (tile, y, x)."""
    weights, index = contiguous(weights, np.float32), contiguous(index, np.int64)
    if weights.ndim != 3 or index.shape != weights.shape:
        raise ValueError(f"tiles of {weights.shape} and their categories of {index.shape} are not one block")
    out = np.empty((int(categories), *weights.shape[1:]), dtype=np.float32)
    refused = _call("gpuwm_tiles_to_categories", weights.ctypes.data, index.ctypes.data, weights.shape[0],
                    weights[0].size, out.ctypes.data, out.shape[0], _threads(workers, weights.size + out.size))
    return None if refused else out


def dominant_category(fractions, *, workers=None):
    """The 1-based category with the largest fraction in every column (f64), the lowest of equals."""
    fractions = _ready(fractions)
    out = np.empty(fractions.shape[1:])
    _call("gpuwm_dominant_category", fractions.ctypes.data, fractions.itemsize, fractions.shape[0], out.size,
          out.ctypes.data, _threads(workers, fractions.size))
    return out


def land_heights(height, land):
    """How many cells are land, how many of those are not at height zero, how many have land on all four sides."""
    height, land = _ready(height), _ready(land)
    if height.shape != land.shape:
        raise ValueError(f"heights of {height.shape} and a land mask of {land.shape} are not one grid")
    counts = (ctypes.c_uint64 * 3)()
    ny, nx = height.shape if height.ndim == 2 else (1, height.size)
    _call("gpuwm_land_heights", height.ctypes.data, land.ctypes.data, (_U * 2)(height.itemsize, land.itemsize), ny, nx,
          counts)
    return tuple(counts)


# ------------------------------------------- a child's own vertical ladder (tools/grib1_bridge/src/ladder_remap.rs)

class _Ladder(ctypes.Structure):
    _fields_ = [("profiles", _P * 4), ("theta", _P), ("vapour", _P), ("water", _P), ("layers", _N)]


_ENTRIES.update({
    "gpuwm_remap_columns_f64": [_P, _P, _P, _N, _N, _N, _U, _P, _N],
    "gpuwm_ladder_f64": [_P, _P, _N, _P, _N, _D, _U, _P, _P, _N],
    "gpuwm_remap_receipt_f64": [_P, _P, _P, _P, _N, _N, _N, _P],
    "gpuwm_layer_rise_f64": [_U, _P, _P, _P, _N, _N, _P, _N],
    "gpuwm_balanced_geopotential_f64": [_P, _P, _N, _P, _P, _P, _U, _P, _P, _N],
    "gpuwm_weigh_f64": [_P, _P, _P, _N, _P, _N, _U, _P, _N],
    "gpuwm_sum_f64": [_P, _P, _D, _U, _N, _P, _N],
})


def remap_columns(source, values, target, way, *, workers=None):
    """Move a f64 field between two ladders of dry-mass edges: ``way`` "mean", "profile" or "interface"."""
    source, values, target = contiguous(source), contiguous(values), contiguous(target)
    ns, nd, way = source.shape[0] - 1, target.shape[0] - 1, ("mean", "profile", "interface").index(way)
    cells = source[0].size
    if (source.shape[1:] != target.shape[1:] or values.shape != (ns + (way == 2), *source.shape[1:])):
        raise ValueError(f"a field of {values.shape} does not go from edges of {source.shape} to {target.shape}")
    out = np.empty((nd + (way == 2), *source.shape[1:]))
    _call("gpuwm_remap_columns_f64", source.ctypes.data, values.ctypes.data, target.ctypes.data, ns, nd, cells, way,
          out.ctypes.data, _threads(workers, source.size + target.size))
    return out


def ladder(a, b, mass, *, top=None, workers=None):
    """``a[k] * mass + b[k] (+ top)`` at every level, and the least step from one level down to the next."""
    a, b, mass, thinnest = contiguous(a), contiguous(b), contiguous(mass), _D()
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"a ladder's profiles have {a.shape} and {b.shape} levels")
    out = np.empty((a.size, *mass.shape))
    _call("gpuwm_ladder_f64", a.ctypes.data, b.ctypes.data, a.size, mass.ctypes.data, mass.size, float(top or 0.0),
          int(top is not None), out.ctypes.data, ctypes.byref(thinnest), _threads(workers, out.size))
    return out, thinnest.value


def remap_receipt(source, values, target, remapped):
    """The sums of a field's column integrals before and after a remap, the greatest relative change of one, the
    thinnest layer of each ladder and the least value after."""
    source, values, target, remapped = (contiguous(value) for value in (source, values, target, remapped))
    ns, nd, grid, out = source.shape[0] - 1, target.shape[0] - 1, source.shape[1:], (_D * 6)()
    if target.shape[1:] != grid or values.shape != (ns, *grid) or remapped.shape != (nd, *grid):
        raise ValueError(f"fields of {values.shape} and {remapped.shape} do not lie on edges of {source.shape} and "
                         f"{target.shape}")
    _call("gpuwm_remap_receipt_f64", source.ctypes.data, values.ctypes.data, target.ctypes.data, remapped.ctypes.data,
          ns, nd, source[0].size, out)
    return tuple(out)


def layer_rise(phi, edges, *, workers=None):
    """The rise of the geopotential over each layer, divided by the layer's dry mass."""
    phi, edges = contiguous(phi), contiguous(edges)
    if phi.shape != edges.shape:
        raise ValueError(f"a geopotential of {phi.shape} does not lie on edges of {edges.shape}")
    out = np.empty((phi.shape[0] - 1, *phi.shape[1:]))
    _call("gpuwm_layer_rise_f64", 0, phi.ctypes.data, None, edges.ctypes.data, out.shape[0], edges[0].size,
          out.ctypes.data, _threads(workers, phi.size))
    return out


def stack_rises(surface, rise, edges, *, workers=None):
    """The geopotential of :func:`layer_rise`'s values from ``surface`` up."""
    surface, rise, edges = contiguous(np.broadcast_to(surface, edges.shape[1:])), contiguous(rise), contiguous(edges)
    if rise.shape != (edges.shape[0] - 1, *edges.shape[1:]):
        raise ValueError(f"layers of {rise.shape} do not lie between edges of {edges.shape}")
    out = np.empty(edges.shape)
    _call("gpuwm_layer_rise_f64", 1, rise.ctypes.data, surface.ctypes.data, edges.ctypes.data, rise.shape[0],
          edges[0].size, out.ctypes.data, _threads(workers, out.size))
    return out


def balanced_geopotential(phi, mass, parent, child, constants, hypsometric_opt, *, workers=None):
    """``(geopotential, pressure)`` of columns moved to a child's ladder in their parent's vertical balance.

    ``parent`` and ``child`` are each (c3f, c4f, c3h, c4h, potential temperature, vapour or None, water); ``constants``
    p0, rd, rv/rd, cp/cv, -cv/cp and the pressure of the top."""
    phi, mass, held, sides = contiguous(phi), contiguous(mass), [], []
    for *profiles, theta, vapour, water in (parent, child):
        profiles = [contiguous(value) for value in profiles]
        theta, water = contiguous(theta), contiguous(water)
        vapour = None if vapour is None else contiguous(vapour)
        layers = theta.shape[0]
        if ([value.size for value in profiles] != [layers + 1, layers + 1, layers, layers] or theta.shape[1:] != mass.shape
                or water.shape != theta.shape or (vapour is not None and vapour.shape != theta.shape)):
            raise ValueError("a ladder's profiles, temperature, vapour and water do not lie on one grid")
        held.append((profiles, theta, vapour, water))
        sides.append(_Ladder((_P * 4)(*(value.ctypes.data for value in profiles)), theta.ctypes.data,
                             None if vapour is None else vapour.ctypes.data, water.ctypes.data, layers))
    if phi.shape != (sides[0].layers + 1, *mass.shape):
        raise ValueError(f"a geopotential of {phi.shape} does not lie on the parent's ladder")
    out, pressure = np.empty((sides[1].layers + 1, *mass.shape)), np.empty((sides[1].layers, *mass.shape))
    _call("gpuwm_balanced_geopotential_f64", phi.ctypes.data, mass.ctypes.data, mass.size, ctypes.byref(sides[0]),
          ctypes.byref(sides[1]), (_D * 6)(*map(float, constants)), int(hypsometric_opt), out.ctypes.data,
          pressure.ctypes.data, _threads(workers, 8 * (phi.size + out.size)))
    return out, pressure


def weigh(field, c1, c2, mass, *, divide=False, workers=None):
    """A f64 field times (``divide``: over) the layer mass ``c1[k] * mass + c2[k]``."""
    field, c1, c2, mass = (contiguous(value) for value in (field, c1, c2, mass))
    if field.shape != (c1.size, *mass.shape) or c1.shape != c2.shape:
        raise ValueError(f"a field of {field.shape} does not lie on {c1.size} levels of a mass of {mass.shape}")
    out = np.empty(field.shape)
    _call("gpuwm_weigh_f64", field.ctypes.data, c1.ctypes.data, c2.ctypes.data, c1.size, mass.ctypes.data, mass.size,
          int(not divide), out.ctypes.data, _threads(workers, out.size))
    return out


_ENTRIES["gpuwm_dry_theta_f64"] = [_P, _P, _D, _N, _P, _N]


def dry_theta(theta, vapour, ratio, *, workers=None):
    """``theta / (1 + ratio * vapour) - 300`` in f64."""
    theta, vapour = contiguous(theta), contiguous(vapour)
    if theta.shape != vapour.shape:
        raise ValueError(f"a vapour of {vapour.shape} does not lie on a temperature of {theta.shape}")
    out = np.empty(theta.shape)
    _call("gpuwm_dry_theta_f64", theta.ctypes.data, vapour.ctypes.data, float(ratio), theta.size, out.ctypes.data,
          _threads(workers, theta.size))
    return out


# ------------------------------------------------ the surface of a start (tools/grib1_bridge/src/surface_start.rs)

_ENTRIES.update({
    "gpuwm_compare": [_P, _U, _U, _D, _D, _N, _P, _P, _N],
    "gpuwm_scaled": [_P, _U, _D, _D, _N, _P, _N],
    "gpuwm_depth_line_f64": [_P, _N, _D, _P, _P, _N, _P, _N],
    "gpuwm_flagged_range": [_P, _U, _N, _N, _P, _D, _D, _P],
    "gpuwm_flag_box": [_P, _N, _N, _P],
    "gpuwm_flagged_distinct_f64": [_P, _P, _N, _N, _P, _P],
    "gpuwm_column_extremes_f64": [_P, _N, _N, _P, _P, _N],
    "gpuwm_coverage_weight": [_P, _N, _N, _N, _P],
    "gpuwm_mix_f64": [_P, _P, _P, _N, _N, _P, _N],
    "gpuwm_parallel_plane": [_P, _P, _N, _P, _P, _N],
    "gpuwm_plane_longitude": [_P, _P, _N, _P, _N],
    "gpuwm_half_heights_f64": [_P, _N, _N, _D, _P, _N],
    "gpuwm_time_law_f64": [_P, _P, _P, _P, _D, _N, _P, _P, _N],
})
_COMPARISONS = {name: code for code, name in enumerate((
    "at least", "above", "below", "at most", "within", "zero or one", "finite"))}


def _compare(field, test, low, high, out, workers):
    field, count = _ready(field), ctypes.c_uint64()
    _call("gpuwm_compare", field.ctypes.data, field.itemsize, _COMPARISONS[test], float(low), float(high), field.size,
          None if out is None else out.ctypes.data, ctypes.byref(count), _threads(workers, field.size))
    return int(count.value)


def compare(field, test, low=0.0, high=0.0, *, workers=None):
    """The cells that pass a test against numbers taken as they are; a NaN passes none.

    Tests: ``at least``, ``above``, ``below``, ``at most``, ``within`` (both bounds count), ``zero or one``, ``finite``."""
    out = np.empty(np.shape(field), np.bool_)
    _compare(field, test, low, high, out, workers)
    return out


def how_many(field, test, low=0.0, high=0.0, *, workers=None) -> int:
    """How many cells pass a test of :func:`compare`."""
    return _compare(field, test, low, high, None, workers)


def flagged(flag) -> int:
    """How many cells of a mask are set."""
    return mask_digest("nonzero", _flags(flag))[1]


def neither(flag, *, workers=None):
    """The cells of a mask that are not set."""
    return mask("equal", _flags(flag), code=0, workers=workers)


def every(*flags, workers=None):
    """The cells set in every mask."""
    out = _flags(flags[0])
    for flag in flags[1:]:
        out = mask("both", out, _flags(flag), workers=workers)
    return out


def either(first, second, *, workers=None):
    """The cells set in one mask or the other."""
    return mask("either", _flags(first), _flags(second), workers=workers)


def without(first, second, *, workers=None):
    """The cells set in the first mask and not in the second."""
    return mask("without", _flags(first), _flags(second), workers=workers)


def scaled(values, factor, *, divisor=1.0, workers=None):
    """``values / divisor * factor`` in float64."""
    values, out = _ready(values), np.empty(np.shape(values))
    _call("gpuwm_scaled", values.ctypes.data, values.itemsize, float(divisor), float(factor), values.size,
          out.ctypes.data, _threads(workers, values.size))
    return out


def storm_centre(window, threshold, *, radius=None, steps, tolerance):
    """The centre of what reaches ``threshold`` in a window, as ``gpuwm.core.storm_tracking.weighted_centroid`` defines
    it: None, or ``(row, column, greatest value, its cells or None, steps, settled, rival)`` with ``rival`` the greatest
    value beside the centre, its row and its column, or None."""
    window = _block(window)
    if window.dtype not in (np.float32, np.float64):
        window = contiguous(window)
    if not window.size:
        return None
    rule = (_D * 4)(*((float("nan"),) * 2 if radius is None else (float(radius), float(radius) ** 2)), steps, tolerance)
    out = (_D * 11)()
    _call("gpuwm_storm_centre", window.ctypes.data, window.itemsize, *window.shape, float(threshold), rule, out)
    if not out[0] or out[4] == 0:
        return None
    if out[4] != out[4]:
        return out[1], out[2], out[3], int(out[0]), None, None, None
    rival = (out[8], int(out[9]), int(out[10])) if out[7] else None
    return out[1], out[2], out[3], int(out[4]), int(out[5]), bool(out[6]), rival


def depth_line(depths, top, bottom, *, reach, workers=None):
    """The straight line from ``top`` at the ground to ``bottom`` at ``reach``, at each depth: (depths, y, x), f64."""
    depths, top, bottom = contiguous(depths), contiguous(top), contiguous(bottom)
    if top.shape != bottom.shape:
        raise ValueError(f"fields of {top.shape} and {bottom.shape} do not share a column")
    out = np.empty((depths.size, *top.shape))
    _call("gpuwm_depth_line_f64", depths.ctypes.data, depths.size, float(reach), top.ctypes.data, bottom.ctypes.data,
          top.size, out.ctypes.data, _threads(workers, out.size))
    return out


def flagged_range(values, flag, low=-np.inf, high=np.inf):
    """What the flagged columns of a field or volume hold: ``(values, not finite, outside low..high, least, greatest,
    mean of the first level)``; least and greatest are of the finite values, and None where there are none."""
    values, flag, told = _ready(values), _flags(flag), (_D * 6)()
    if values.shape[values.ndim - flag.ndim:] != flag.shape:
        raise ValueError(f"flags of {flag.shape} do not lie on a field of {values.shape}")
    levels = values.size // max(1, flag.size)
    _call("gpuwm_flagged_range", values.ctypes.data, values.itemsize, levels, flag.size, flag.ctypes.data, float(low),
          float(high), told)
    count, wrong, beyond = (int(value) for value in told[:3])
    span = (None, None) if count == wrong else (told[3], told[4])
    return count, wrong, beyond, *span, told[5] / (count // levels) if count else None


def take_flagged(values, flag, *, workers=None):
    """``values[..., flag]``: the flagged columns of a field or volume side by side, in their order."""
    values, flag = _block(values), _flags(flag)
    if values.shape[values.ndim - flag.ndim:] != flag.shape:
        raise ValueError(f"flags of {flag.shape} do not lie on a field of {values.shape}")
    out = np.empty((*values.shape[:values.ndim - flag.ndim], flagged(flag)), dtype=values.dtype)
    _call("gpuwm_flagged_columns", values.ctypes.data, values.itemsize, values.size // max(1, flag.size), flag.size,
          flag.ctypes.data, out.ctypes.data, 0, _threads(workers, values.size))
    return out


def put_flagged(target, flag, values, *, workers=None):
    """``target[..., flag] = values``, in place, for values that lie side by side as :func:`take_flagged` gives them."""
    flag, values = _flags(flag), _block(values)
    wanted = (*target.shape[:target.ndim - flag.ndim], flagged(flag))
    if target.shape[target.ndim - flag.ndim:] != flag.shape or values.shape != wanted or not target.flags.c_contiguous:
        raise ValueError(f"values of {values.shape} do not go on the flagged cells of {target.shape}, {wanted}")
    if values.dtype != target.dtype:
        values = contiguous(values, target.dtype)
    _call("gpuwm_flagged_columns", target.ctypes.data, target.itemsize, target.size // max(1, flag.size), flag.size,
          flag.ctypes.data, values.ctypes.data, 1, _threads(workers, target.size))
    return target


def first_flagged(flag, limit):
    """The places, a list of numbers each, of the first ``limit`` flagged cells."""
    flag = _flags(flag)
    return [[int(at) for at in np.unravel_index(place, flag.shape)] for place in mask_digest("nonzero", flag, limit=limit)[2]]


def flag_box(flag):
    """0-based ``(first row, last row, first column, last column)`` that holds a mask's cells, or None."""
    flag, out = _flags(flag), (ctypes.c_int64 * 4)()
    _call("gpuwm_flag_box", flag.ctypes.data, *flag.shape, out)
    return None if out[0] < 0 else tuple(out)


def flagged_distinct(values, flag, limit):
    """The ``limit`` smallest different finite values of the flagged cells."""
    values, flag, out, count = contiguous(values), _flags(flag), (_D * limit)(), ctypes.c_uint64()
    if values.shape != flag.shape:
        raise ValueError(f"flags of {flag.shape} do not lie on a field of {values.shape}")
    _call("gpuwm_flagged_distinct_f64", values.ctypes.data, flag.ctypes.data, flag.size, limit, out, ctypes.byref(count))
    return list(out[:count.value])


def column_extremes(volume, *, workers=None):
    """The least and the greatest value of every column (f64)."""
    volume = contiguous(volume)
    low, high = np.empty(volume.shape[1:]), np.empty(volume.shape[1:])
    _call("gpuwm_column_extremes_f64", volume.ctypes.data, volume.shape[0], low.size, low.ctypes.data, high.ctypes.data,
          _threads(workers, volume.size))
    return low, high


def coverage_weight(covered, width):
    """How much of a covered field counts near the edge of its cover, over ``width`` square rings of cells."""
    covered, out = _flags(covered), np.empty(np.shape(covered))
    _call("gpuwm_coverage_weight", covered.ctypes.data, *covered.shape, int(width), out.ctypes.data)
    return out


def mix(weight, first, second, *, workers=None):
    """``weight*first + (1 - weight)*second`` of two fields or volumes, the weight a column field (f64)."""
    weight, first, second = contiguous(weight), contiguous(first), contiguous(second)
    if first.shape != second.shape or first.shape[first.ndim - weight.ndim:] != weight.shape:
        raise ValueError(f"fields of {first.shape} and {second.shape} do not mix under a weight of {weight.shape}")
    out = np.empty(first.shape)
    _call("gpuwm_mix_f64", weight.ctypes.data, first.ctypes.data, second.ctypes.data, first.size // max(1, weight.size),
          weight.size, out.ctypes.data, _threads(workers, out.size))
    return out


def parallel_plane(latitude, longitude, *, workers=None):
    """``(cos lat cos lon, cos lat sin lon)`` of degrees, f32: smooth across 180 degrees and at a pole."""
    latitude, longitude = contiguous(latitude), contiguous(longitude)
    if latitude.shape != longitude.shape:
        raise ValueError(f"latitudes of {latitude.shape} do not lie on longitudes of {longitude.shape}")
    x, y = np.empty(latitude.shape, np.float32), np.empty(latitude.shape, np.float32)
    _call("gpuwm_parallel_plane", latitude.ctypes.data, longitude.ctypes.data, latitude.size, x.ctypes.data,
          y.ctypes.data, _threads(workers, 8 * latitude.size))
    return x, y


def plane_longitude(x, y, *, workers=None):
    """The longitude, f32 degrees in -180..180, of points of :func:`parallel_plane`."""
    x, y = contiguous(x, np.float32), contiguous(y, np.float32)
    out = np.empty(x.shape, np.float32)
    _call("gpuwm_plane_longitude", x.ctypes.data, y.ctypes.data, x.size, out.ctypes.data, _threads(workers, 8 * x.size))
    return out


def time_law(value, rate, quadratic, denominator, seconds, *, workers=None):
    """A boundary table under its rational law at an offset, ``(value, derivative)``; None where its denominator is not
    positive."""
    given = [contiguous(part) for part in (value, rate, quadratic, denominator)]
    if any(part.shape != given[0].shape for part in given):
        raise ValueError("a boundary table and its time law are not of one shape")
    now, slope = np.empty(given[0].shape), np.empty(given[0].shape)
    refused = _call("gpuwm_time_law_f64", *(part.ctypes.data for part in given), float(seconds), now.size, now.ctypes.data,
                    slope.ctypes.data, _threads(workers, 4 * now.size))
    return None if refused else (now, slope)


def half_heights(phi, gravity, *, workers=None):
    """The heights of the half levels from a geopotential on full levels (f64)."""
    phi = contiguous(phi)
    out = np.empty((phi.shape[0] - 1, *phi.shape[1:]))
    _call("gpuwm_half_heights_f64", phi.ctypes.data, out.shape[0], phi.size // phi.shape[0], float(gravity),
          out.ctypes.data, _threads(workers, out.size))
    return out


def places(flag):
    """``numpy.flatnonzero`` of a mask, as int32."""
    flag = _flags(flag).reshape(-1)
    return take_flagged(np.arange(flag.size, dtype=np.int32), flag)


def mean(field):
    """``numpy.mean`` of an f32 or f64 field: a number of its type."""
    from gpuwm.ingest.field_formula import mean as mean_of
    field = _ready(field)
    return field.dtype.type(mean_of(field))


def categories(field, limit=4096) -> list[int]:
    """The different whole numbers of a field, the smallest first."""
    field = contiguous(field).reshape(-1)
    found = flagged_distinct(field, np.ones(field.size, np.bool_), limit)
    if len(found) == limit:
        raise ValueError(f"a field of categories holds {limit} different values or more")
    return [int(value) for value in found]


def of_category(field, value_of):
    """``value_of(category)`` for each column of a field of categories, float32; asked once a category."""
    from gpuwm.ingest.field_formula import compute
    present = categories(field)
    if present and present[0] < 0:
        raise ValueError(f"category {present[0]} is below 0")
    table = np.zeros((present[-1] if present else 0) + 1, np.float32)
    for category in present:
        table[category] = value_of(category)
    return compute("take(table, field)", table=table, field=field)
