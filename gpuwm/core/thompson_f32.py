"""Opt-in binary32 Thompson (mp_physics=8, classic WRF 4.6.1 generation): ``GPUWM_THOMPSON_F32=1``.

EXPERIMENTAL, off by default.  The classic Thompson unit (kernels/thompson.cu) keeps WRF's
REAL*8 collection and freezing tables and its REAL*8 rate arithmetic: 140 ``const double*``
table parameters and about 6,400 FP64 instructions in its PTX.  Cards whose FP64 runs at
1/64 of FP32 (RTX 5090, RTX PRO 6000, B300 class) pay for each of them.

With the switch on:

* the unit is compiled as a separate virtual unit, ``thompson_f32``, whose source is the
  ordinary unit with every ``double`` made ``float`` and every unsuffixed floating literal
  made a ``float`` literal (the table ABI is binary32), so the ordinary unit, its cache
  entries and its manifest rows are untouched;
* the launch wrapper hands each kernel a binary32 copy of every float64 table it is given
  (made once per table on its card and kept while the table lives); every other argument
  is passed as it is (the state is already binary32).

What it changes: Thompson's rates and its table lookups round to binary32.  It is refused
under strict numerics and ``GPUWM_WRF_EXACT=1``; the WRF 4.4 generated column route
(thompson_column) and the aerosol-aware scheme (mp_physics=28) are not touched.
With the switch off nothing here runs and the forecast is byte-identical.
"""
from __future__ import annotations

import os
import re
import threading

ENV = "GPUWM_THOMPSON_F32"
UNIT = "thompson"
F32_UNIT = "thompson_f32"

_TRUTHY = frozenset(("1", "true", "yes", "on"))

#: An unsuffixed decimal floating literal (C/C++): 1.0, .5, 2., 1e-3, 3.5E+04.
_FLOAT_LITERAL = re.compile(
    r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])")
_DOUBLE = re.compile(r"\bdouble\b")


def enabled() -> bool:
    """True when ``GPUWM_THOMPSON_F32=1``; refused under strict numerics or WRF-exact."""
    raw = os.environ.get(ENV, "").strip().lower()
    if raw not in _TRUTHY:
        return False
    from gpuwm.core import regional_speed
    regional_speed.refuse_under_wrf_exact(f"{ENV}=1")
    from gpuwm import numerics
    if numerics.mode() == "strict":
        raise ValueError(f"{ENV}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")
    from gpuwm.core import launch_observer
    if launch_observer.OBSERVER is not None:
        # A launch observer is the regional adjoint's tape (and its checks): its Thompson rules
        # are the ordinary unit's, and thompson_f32 has none.
        raise ValueError(f"{ENV}=1 has no adjoint and is refused while a launch observer is attached; unset it")
    return True


def _literal_to_float(match: re.Match) -> str:
    text = match.group(1)
    value = float(text)
    if value != 0.0 and not (1.1754943508222875e-38 <= abs(value) <= 3.4028234663852886e+38):
        raise ValueError(f"{ENV}: literal {text} has no binary32 normal value")
    return text + "f"


def rewrite_source(source: str) -> str:
    """The binary32 form of the classic Thompson unit's source (tables, rates, literals)."""
    out = _DOUBLE.sub("float", source)
    out = _FLOAT_LITERAL.sub(_literal_to_float, out)
    return "// GPUWM_THOMPSON_F32=1: binary32 tables, rates and literals\n" + out


# --- launches ---------------------------------------------------------------------------------

_F32_TABLES: dict = {}


def _binary32_table(array):
    """A binary32 copy of a float64 device table, made once per (card, address, shape) and kept."""
    import cupy as cp
    key = (int(array.device.id), int(array.data.ptr), array.shape, array.strides)
    entry = _F32_TABLES.get(key)
    if entry is None or entry[0] is not array:
        order = "F" if array.flags.f_contiguous and not array.flags.c_contiguous else "C"
        copy = cp.array(array, dtype=cp.float32, order=order)
        entry = _F32_TABLES[key] = (array, copy)
    return entry[1]


def release_tables() -> None:
    _F32_TABLES.clear()


class _Binary32Launch:
    """Call a ``thompson_f32`` kernel with every float64 device table replaced by its binary32 copy."""

    __slots__ = ("_kernel",)

    def __init__(self, kernel):
        self._kernel = kernel

    def __call__(self, grid, block, args, *rest, **kwargs):
        import cupy as cp
        import numpy as np
        converted = []
        for value in args:
            if isinstance(value, cp.ndarray) and value.dtype == np.float64:
                value = _binary32_table(value)
            elif isinstance(value, (np.float64, float)) and not isinstance(value, bool):
                value = np.float32(value)
            converted.append(value)
        return self._kernel(grid, block, tuple(converted), *rest, **kwargs)

    def __getattr__(self, name):
        return getattr(self._kernel, name)


def get_kernel(func: str):
    from gpuwm.core.kernels import get_kernel as _get
    return _Binary32Launch(_get(F32_UNIT, func))


_ROUTER_LOCK = threading.Lock()


def install_launch_router() -> None:
    """Route the classic adapter's ``get_kernel("thompson", ...)`` to the binary32 unit while the switch is on.

    Installed once per process, the first time an enabled run reaches Thompson; it reads the switch
    on every launch, so with the switch off it hands out the ordinary kernels.  thompson.py's bytes
    stay as frozen (tests/test_mp8_frozen.py pins them).  The two moist-theta adapter tiers
    (``thompson_adapter_prepare``/``finish`` with GPUWM_USE_THETA_M) are loaded through
    ``get_kernel_int_defines`` and keep the ordinary unit.
    """
    from gpuwm.core import thompson as _thompson
    with _ROUTER_LOCK:
        if getattr(_thompson.get_kernel, "_thompson_f32_router", False):
            return
        ordinary = _thompson.get_kernel

        def router(name, func, *rest):
            if name == UNIT and not rest:
                from gpuwm.core import thompson_fast_pow
                fast_pow = thompson_fast_pow.enabled()
                if enabled():
                    if fast_pow:
                        # Both switches: the binary32 unit of the algebraic-power source.
                        return _Binary32Launch(thompson_fast_pow.get_kernel(
                            func, thompson_fast_pow.F32_UNIT))
                    return get_kernel(func)
                if fast_pow:
                    return thompson_fast_pow.get_kernel(func)
            return ordinary(name, func, *rest)

        router._thompson_f32_router = True
        router._ordinary = ordinary
        _thompson.get_kernel = router
