"""Three experimental, opt-in dycore speed switches.  All are off by default and change forecast values.

``GPUWM_DYCORE_FAST_ACOUSTIC=1``
    The acoustic substep's column kernels become ``advance_mu_th_msf_fast`` and ``advance_w_phi_msf_fast``
    (kernels/acoustic.cu).  The mass, theta and Omega update keeps the stage-invariant reference divergence of
    the first substep in a column buffer for the stage's later substeps, takes one reciprocal of the map
    factor, and folds the old-value copies into the same pass.  The w-phi solve runs as two column passes
    (forcing with the forward Thomas sweep; the backward sweep with the Rayleigh damping, the geopotential
    update and the pressure diagnosis), in registers.  Reassociated and reciprocal arithmetic moves values at
    the 1e-7 relative level per call.  Applies to map-factor domains with specified or periodic lateral
    boundaries; radiative open boundaries keep the ordinary kernels.

``GPUWM_DYCORE_FAST_ADVECTION=1``
    Scalar flux divergence on a specified-boundary domain at fifth order runs as ``flux_div_scalar_shfl``
    (kernels/advection.cu): the x faces are shared across a warp by shuffle and the y faces through shared
    memory, so each face flux is formed once instead of twice, and the 1/60 and 1/12 of the fifth- and
    third-order horizontal stencils are reciprocal multiplies.  In RK stages 1 and 2 the same kernel also
    applies the coupled scalar update (physics and fixed tendencies included) for the species that carry
    no lateral tendency of their own, so their tendency array is never written or read.  The u momentum
    flux divergence uses the same reciprocals (the advection unit compiled with
    ``GPUWM_ADVECTION_RECIPROCAL``) on a 32 x 8 block.  The positive-definite limiter of the last stage
    runs as ``pd_scale_field`` and ``pd_renorm_apply_scaled`` (kernels/pd_advection.cu): each cell's scale
    formed once into the planned ``pd_scale`` field, the same words as ``pd_renorm_apply`` (opt-in only
    because that field is one more domain-sized buffer in the memory plan).  Where the limiter's stage
    allows it (no IEVA, no exported qv forcing, fifth-order horizontal), the limiter runs instead as
    ``pd_fluxes_fast``, ``pd_scale_phlow_2d`` and ``pd_apply_divlow_2d`` (kernels/pd_advection_fast.cu,
    appended to the pd_advection unit compiled with its 1/60 and 1/12 divisions as reciprocal
    multiplies): 1/dt once per thread, each cell's low-order divergence stored once and reused by the
    apply, and the coupled update with its clamp fused into the apply.  That needs a second planned
    domain-sized field, ``pd_divlow``.

``GPUWM_DYCORE_FAST_DEFORMATION=1``
    The Smagorinsky deformation tensors of ``km_opt = 4`` (``dycore.launch_wrf_smag2d_km``) come from
    ``wrf_smag_deform_fast`` (kernels/smag_deform_fast.cu, appended to the smag2d unit) on a 32 x 8 block,
    with 1/g folded into the slope factors once per thread and the unit compiled with contracted
    multiply-adds: D11, D22 and D12 move at the 1e-6 relative level.

Strict numerics and ``GPUWM_WRF_EXACT=1`` refuse each switch by name.  ``GPUWM_FWD_SPEED=1`` does not turn
them on: its six parts are a measured, documented set (docs/regional-fast.md) and these are not in it.
The regional adjoint differentiates the ordinary kernels by name, so a recorded window refuses each.

The fast units of the advection limiter and the deformation are composed and compiled here, not in the
shared kernel loader, whose bytes the strict word proofs' receipts pin.  They compile through the
loader's direct NVRTC helper with the options their ordinary units' RawModule route ends with
(``-std=c++17 -ftz=true``; NVRTC's compile call adds ``--device-as-default-execution-space``), as the
units the measured speed-up was taken with were.
"""
from __future__ import annotations

import os
import re
import threading
from pathlib import Path

ACOUSTIC_ENV = "GPUWM_DYCORE_FAST_ACOUSTIC"
ADVECTION_ENV = "GPUWM_DYCORE_FAST_ADVECTION"
DEFORMATION_ENV = "GPUWM_DYCORE_FAST_DEFORMATION"
_TRUTHY = frozenset(("1", "true", "yes", "on"))

#: Effective compile options of the fast units (see the module docstring).
FAST_UNIT_OPTIONS = ("-std=c++17", "-ftz=true")

_KDIR = Path(__file__).resolve().parent / "kernels"
_UNITS = {}
_UNITS_LOCK = threading.Lock()


def requested(env: str) -> bool:
    """Whether ``env`` is set truthy, without the refusals (the scratch registry plans the switch's slot)."""
    return os.environ.get(env, "").strip().lower() in _TRUTHY


def _enabled(env: str) -> bool:
    if not requested(env):
        return False
    from gpuwm.core import regional_speed
    regional_speed.refuse_under_wrf_exact(f"{env}=1")
    from gpuwm import numerics
    if numerics.mode() == "strict":
        raise ValueError(f"{env}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")
    from gpuwm.core import launch_observer
    if launch_observer.OBSERVER is not None:
        # The regional adjoint's tape has rules for the ordinary kernels only; a fast kernel would stop
        # the window at RefusedKernel after the forward had already run.
        raise ValueError(f"{env}=1 has no adjoint and is refused while a launch observer is attached; unset it")
    return True


def acoustic_enabled() -> bool:
    """``GPUWM_DYCORE_FAST_ACOUSTIC=1``; refused under strict numerics, WRF-exact and the adjoint tape."""
    return _enabled(ACOUSTIC_ENV)


def advection_enabled() -> bool:
    """``GPUWM_DYCORE_FAST_ADVECTION=1``; refused under strict numerics, WRF-exact and the adjoint tape."""
    return _enabled(ADVECTION_ENV)


def deformation_enabled() -> bool:
    """``GPUWM_DYCORE_FAST_DEFORMATION=1``; refused under strict numerics, WRF-exact and the adjoint tape."""
    return _enabled(DEFORMATION_ENV)


def fast_div_source(source: str) -> str:
    """``source`` with every ``__fdiv_rn(x, 60.0f)`` and ``__fdiv_rn(x, 12.0f)`` made a multiply by the
    binary32 reciprocal (the fifth- and third-order stencils' constant divisors)."""
    out = re.sub(r"__fdiv_rn\(([^;]+?),\s*60\.0f\)", r"((\1) * 0.01666666753590107f)", source)
    return re.sub(r"__fdiv_rn\(([^;]+?),\s*12\.0f\)", r"((\1) * 0.0833333358168602f)", out)


def unit_source(unit: str) -> str:
    """The exact source of a fast unit: ``pd_advection_fast`` or ``smag_deform_fast``."""
    from gpuwm.core.kernels import module_source
    if unit == "pd_advection_fast":
        base = module_source("pd_advection")
        rewritten = fast_div_source(base)
        if rewritten.count("0.01666666753590107f)") <= base.count("0.01666666753590107f)"):
            # The ordinary unit's divisions moved: a unit with none rewritten would run the
            # ordinary stencils under the switch's name.
            raise RuntimeError(f"{ADVECTION_ENV}: no 1/60 division found in the pd_advection unit")
        return rewritten + "\n" + (_KDIR / "pd_advection_fast.cu").read_text(encoding="utf-8")
    if unit == "smag_deform_fast":
        return module_source("smag2d") + "\n" + (_KDIR / "smag_deform_fast.cu").read_text(encoding="utf-8")
    raise ValueError(f"no fast dycore unit {unit!r}")


def get_kernel(unit: str, func: str):
    """``func`` from a fast unit, compiled once per card."""
    import cupy as cp
    key = (unit, int(cp.cuda.Device().id))
    module = _UNITS.get(key)
    if module is None:
        with _UNITS_LOCK:
            module = _UNITS.get(key)
            if module is None:
                from gpuwm.core.kernels import _load_module_preserving_subnormals
                module = _load_module_preserving_subnormals(unit, unit_source(unit), FAST_UNIT_OPTIONS)
                _UNITS[key] = module
    return module.get_function(func)
