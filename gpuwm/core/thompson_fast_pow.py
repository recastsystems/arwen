"""Opt-in algebraic powers in classic Thompson (mp_physics=8, WRF 4.6.1 generation):
``GPUWM_THOMPSON_FAST_POW=1``.

EXPERIMENTAL, off by default.  It changes forecast values.  Strict numerics and
``GPUWM_WRF_EXACT=1`` refuse it by name; ``GPUWM_FWD_SPEED=1`` does not turn it on (that
switch's regional fast libm leaves Thompson out, docs/regional-fast.md).

The classic unit (kernels/thompson.cu) forms its size-distribution slopes and fall speeds with
software ``pow``/``powf`` calls whose exponents are small constants.  With the switch on the unit
is compiled as a separate unit, ``thompson_fast_pow`` (``thompson_f32_fast_pow`` when
``GPUWM_THOMPSON_F32=1`` is on as well), whose source is the ordinary unit with:

* ``powf(lambda_arg, 1.0f / 3.0f)`` -> ``cbrtf(lambda_arg)`` (14 sites);
* binary64 ``pow(x, 3.0)``, ``pow(x, 4.0)``, ``pow(x, -5.0)``, ``pow(x, 2.5)`` and
  ``pow(x, -3.5)`` -> products of ``x`` (with ``sqrt(x)`` for the half powers and one IEEE
  division for the negative ones), still in binary64 (19 sites);
* ``powf(ils1, 3.0f)`` -> ``ils1 * ils1 * ils1`` (2 sites).

The results are not the ``pow`` results bit for bit: ``cbrtf`` is the cube root where
``powf(x, 1.0f / 3.0f)`` raises to the binary32 value of one third, and the products round once
per multiply.  The ordinary unit, its cache entries and its manifest rows are untouched; with the
switch off nothing here runs.

The two units are composed and compiled HERE (:func:`unit_source`, :func:`get_kernel`), not in
the shared kernel loader: the loader's bytes are pinned and sealed by receipts of the strict word
proofs (tests/test_gbmpbl_loader_identity.py and the smallstep, diff_opt=1 and diffusion-driver
receipts), which an opt-in that changes values has no business moving.  They compile through the
loader's direct NVRTC helper with the ordinary unit's effective options: the RawModule route the
ordinary unit takes appends ``-ftz=true`` after its ``-std=c++17`` (and NVRTC's compile call adds
``--device-as-default-execution-space`` on both routes), so this unit flushes subnormals exactly
as the ordinary one does.

The WRF 4.4 generated column route (thompson_column), the
aerosol-aware scheme (mp_physics=28) and the moist-theta adapter tiers
(``thompson_adapter_prepare``/``finish`` under use_theta_m) keep the ordinary unit.
"""
from __future__ import annotations

import os
import threading

ENV = "GPUWM_THOMPSON_FAST_POW"
UNIT = "thompson_fast_pow"
F32_UNIT = "thompson_f32_fast_pow"

_TRUTHY = frozenset(("1", "true", "yes", "on"))

#: The helpers the rewritten calls use, prepended to the unit (binary64 here; the binary32
#: unit's rewrite turns them into binary32 with the rest of the unit).
HELPERS = (
    "// GPUWM_THOMPSON_FAST_POW=1: constant-exponent powers as products\n"
    "__device__ __forceinline__ double _th_pow3(double x) { return x * x * x; }\n"
    "__device__ __forceinline__ double _th_pow4(double x) { double x2 = x * x; return x2 * x2; }\n"
    "__device__ __forceinline__ double _th_pow_m5(double x) { double x2 = x * x; return 1.0 / (x2 * x2 * x); }\n"
    "__device__ __forceinline__ double _th_pow2p5(double x) { return (x * x) * sqrt(x); }\n"
    "__device__ __forceinline__ double _th_pow_m3p5(double x) { return 1.0 / ((x * x * x) * sqrt(x)); }\n"
)

#: (ordinary text, replacement, sites in the ordinary unit).  Longer patterns first: the
#: product forms contain ``pow(lambda, ...)`` calls the shorter rows would otherwise take.
REWRITES = (
    ("(double)powf(lambda_arg, 1.0f / 3.0f)", "(double)cbrtf(lambda_arg)", 14),
    ("pow(lambda, 4.0) * pow(lambda + 195.0, -5.0)",
     "_th_pow4(lambda) * _th_pow_m5(lambda + 195.0)", 2),
    ("pow(lambda, 2.5) * pow(lambda + 195.0, -3.5)",
     "_th_pow2p5(lambda) * _th_pow_m3p5(lambda + 195.0)", 2),
    ("pow(lambda, 3.0)", "_th_pow3(lambda)", 11),
    ("pow(rain_lambda, 4.0)", "_th_pow4(rain_lambda)", 2),
    ("pow(rain_lambda + 195.0, -5.0)", "_th_pow_m5(rain_lambda + 195.0)", 2),
    ("powf(ils1, 3.0f)", "(ils1 * ils1 * ils1)", 2),
)


def enabled() -> bool:
    """True when ``GPUWM_THOMPSON_FAST_POW=1``; refused under strict numerics or WRF-exact."""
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
        # are the ordinary unit's, and the rewritten unit has none.
        raise ValueError(f"{ENV}=1 has no adjoint and is refused while a launch observer is attached; unset it")
    return True


def rewrite_source(source: str) -> str:
    """The classic Thompson unit's source with its constant-exponent powers made algebraic."""
    out = source
    for old, new, sites in REWRITES:
        found = out.count(old)
        if found != sites:
            # The ordinary unit moved: a partial rewrite would compile a unit nobody read.
            raise RuntimeError(f"{ENV}: {old!r} found {found} times in the classic Thompson unit, expected {sites}")
        out = out.replace(old, new)
    return HELPERS + out


#: The ordinary unit's effective compile options: its loader route (cupy.RawModule) passes
#: ``-std=c++17`` and appends ``-ftz=true``.
OPTIONS = ("-std=c++17", "-ftz=true")

_MODULES = {}
_MODULES_LOCK = threading.Lock()


def unit_source(unit: str = UNIT) -> str:
    """The exact source the switch compiles for ``unit``: the ordinary Thompson unit as the
    shared loader assembles it, rewritten here; for :data:`F32_UNIT` the binary32 rewrite of
    GPUWM_THOMPSON_F32 is applied on top."""
    from gpuwm.core.kernels import module_source
    source = rewrite_source(module_source("thompson"))
    if unit == F32_UNIT:
        from gpuwm.core.thompson_f32 import rewrite_source as binary32
        return binary32(source)
    if unit != UNIT:
        raise ValueError(f"{ENV}: no unit {unit!r}; the units are {UNIT!r} and {F32_UNIT!r}")
    return source


def _module(unit: str):
    import cupy as cp
    key = (unit, int(cp.cuda.Device().id))
    module = _MODULES.get(key)
    if module is None:
        with _MODULES_LOCK:
            module = _MODULES.get(key)
            if module is None:
                from gpuwm.core.kernels import _load_module_preserving_subnormals
                module = _load_module_preserving_subnormals(unit, unit_source(unit), OPTIONS)
                _MODULES[key] = module
    return module


def get_kernel(func: str, unit: str = UNIT):
    """``func`` from the switch's unit (compiled once per card)."""
    return _module(unit).get_function(func)
