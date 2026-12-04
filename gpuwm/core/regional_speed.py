"""Opt-in regional WRF-ARW forward speedups (``GPUWM_FWD_SPEED=1``).

Every optimization controlled here is OFF by default so ordinary certified
runs, source-identity tests, and ``GPUWM_WRF_EXACT=1`` / ``GPUWM_NUMERICS=strict``
replays stay 100% byte-identical and never freeze process numerics mode.

Master switch:
  - ``GPUWM_FWD_SPEED=1``: enables all vetted regional forward speedups below
    in fast numerics mode unless an individual sub-switch is explicitly set
    to ``0``/``false``/``no``/``off``. Refused with ``ValueError`` under
    ``strict`` numerics or ``GPUWM_WRF_EXACT=1``.

Sub-switches (all OFF by default, individually overridable):
  - ``GPUWM_REGIONAL_FAST_LIBM``: replaces 1/64-rate Blackwell (sm_120/sm_103)
    FP64 software glibc transcendental shims (``gfk_exp/log/pow/log10/cbrt``,
    ``glibc_sinf/cosf/...``, ``glibc_exp/log/pow``, ``mynn_glibc_*``, ``SL_*``,
    Noah-MP ``r_exp/log/pow``, ``glibc_expf/logf/powf``, ``vp_glibc_expf/powf``,
    and ``acoustic.cu`` Rayleigh-damping ``sinf`` -> ``__sinf``) with FP32 CUDA
    hardware math at source-assembly time, without modifying any ``.cu`` file on
    disk.
  - ``GPUWM_REGIONAL_DYCORE_FAST``: enables vetted regional dycore launch/alloc
    optimizations (``GPUWM_STAGE_FACE_FLUX``, ``GPUWM_ACOUSTIC_GRAPH``, and
    stream-safe ready-event cached unit map factors in ``launch_diff6``).
    Deliberately leaves ``GPUWM_SMAG_W_STRESS_CACHE`` OFF (real-case W-tendency
    word divergence).
  - ``GPUWM_REGIONAL_PHY_PREP_REUSE``: fuses FP32 atmosphere preparation
    destaggering/heights (with 64-bit ``size_t`` indexing) and reuses
    ``state.scratch`` for private ``layer`` workspace while preserving returned
    array ownership and moving-frame winds.
  - ``GPUWM_REGIONAL_YSU_REUSE``: reuses thread-local/stream-safe YSU column
    workspace and passes validated ``state.scratch`` output destinations when
    YSU outputs are not retained across steps.
  - ``GPUWM_REGIONAL_RUC_DEVICE_EXNER``: computes RUC's two 2-m Exner powers
    on-device in one FP32 kernel instead of D2H ``psfc`` + side-stream sync +
    CPU ``powf_array`` + 2x H2D upload.
  - ``GPUWM_REGIONAL_MYNN_SCRATCH``: reuses thread-local/stream-safe MYNN
    scalar-diffusion work buffer across steps instead of allocating a fresh
    ``cp.empty`` every call.
"""
from __future__ import annotations

import os
import re

MASTER_ENV = "GPUWM_FWD_SPEED"

FAST_LIBM_ENV = "GPUWM_REGIONAL_FAST_LIBM"
DYCORE_FAST_ENV = "GPUWM_REGIONAL_DYCORE_FAST"
PHY_PREP_REUSE_ENV = "GPUWM_REGIONAL_PHY_PREP_REUSE"
YSU_REUSE_ENV = "GPUWM_REGIONAL_YSU_REUSE"
RUC_DEVICE_EXNER_ENV = "GPUWM_REGIONAL_RUC_DEVICE_EXNER"
MYNN_SCRATCH_ENV = "GPUWM_REGIONAL_MYNN_SCRATCH"

#: EXPERIMENTAL, its own switch (GPUWM_FWD_SPEED does not turn it on): the large-eddy
#: closure units' software libm (calculate_N2, tke_km and the km_opt=5 closure call WOOF's
#: float32 glibc words, whose powf/expf/logf run in binary64) replaced by CUDA's binary32
#: libm.  The units keep their IEEE division/sqrt and no-FMA compile; only the libm changes.
LES_FAST_LIBM_ENV = "GPUWM_REGIONAL_LES_FAST_LIBM"

ALL_SUBSWITCH_ENVS = (
    FAST_LIBM_ENV,
    DYCORE_FAST_ENV,
    PHY_PREP_REUSE_ENV,
    YSU_REUSE_ENV,
    RUC_DEVICE_EXNER_ENV,
    MYNN_SCRATCH_ENV,
)

#: Switches that change no arithmetic (launch fusion, YSU workspace reuse, MYNN
#: scratch reuse): under strict numerics they are turned off with one line
#: rather than refused (refusal audit, 3 Dec 2026).
INERT_UNDER_STRICT = frozenset((DYCORE_FAST_ENV, YSU_REUSE_ENV, MYNN_SCRATCH_ENV))
_INERT_NOTED: set[str] = set()

_TRUTHY = frozenset(("1", "true", "yes", "on"))
_FALSY = frozenset(("0", "false", "no", "off"))
_LEGACY_FALSY = frozenset(("0", "false", "no", "off", ""))


def wrf_exact_requested() -> bool:
    """True when the WRF-exact proof mode is on, read without importing anything.

    The environment word decides; a ``gpuwm.wrf_exact`` module that is already
    imported is honoured too (its ``ENABLED`` is the process's answer).
    """
    if os.environ.get("GPUWM_WRF_EXACT", "0").strip() == "1":
        return True
    import sys
    exact = sys.modules.get("gpuwm.wrf_exact")
    return bool(getattr(exact, "ENABLED", False)) if exact is not None else False


def refuse_under_wrf_exact(what: str) -> None:
    """Raise when ``what`` (a fast source or switch) is asked for in a WRF-exact process."""
    if wrf_exact_requested():
        raise ValueError(
            f"{what} is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")


def _resolve_mode(numerics_mode: str | None = None) -> str:
    # WRF-exact is checked before an explicit mode: the breakage it prevents is
    # fast_libm_enabled("fast") returning True inside a GPUWM_WRF_EXACT=1 process
    # (Track 6 audit R2/R3, P1-4), which handed fast sources to an exact replay.
    if wrf_exact_requested():
        return "strict"
    if numerics_mode is not None:
        return str(numerics_mode).strip().lower()
    from gpuwm import numerics
    return numerics.mode()


def _switch_enabled(sub_env: str, numerics_mode: str | None = None) -> bool:
    """Resolve ``sub_env`` with ``GPUWM_FWD_SPEED`` fallback; refuse under strict.

    When neither ``GPUWM_FWD_SPEED`` nor ``sub_env`` is truthy, returns
    ``False`` immediately WITHOUT consulting :func:`gpuwm.numerics.mode`, so
    OFF-mode source inspection never freezes process numerics selection.
    """
    fwd = os.environ.get(MASTER_ENV, "").strip().lower()
    raw = os.environ.get(sub_env, "").strip().lower()
    fwd_on = fwd in _TRUTHY
    raw_on = raw in _TRUTHY
    if not fwd_on and not raw_on:
        return False
    mode = _resolve_mode(numerics_mode)
    if fwd_on and mode == "strict":
        raise ValueError(
            f"{MASTER_ENV}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)"
        )
    if raw_on:
        if mode == "strict":
            if sub_env in INERT_UNDER_STRICT:
                # These three change scheduling and buffer reuse, not arithmetic;
                # a strict proof run left with one set in its shell runs with it off.
                if sub_env not in _INERT_NOTED:
                    _INERT_NOTED.add(sub_env)
                    import sys
                    print(f"gpuwm: {sub_env}=1 is ignored under strict numerics; running with it off",
                          file=sys.stderr, flush=True)
                return False
            raise ValueError(
                f"{sub_env}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)"
            )
        return True
    if raw in _FALSY:
        return False
    return fwd_on


def fast_libm_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(FAST_LIBM_ENV, numerics_mode)


def les_fast_libm_enabled(numerics_mode: str | None = None) -> bool:
    """``GPUWM_REGIONAL_LES_FAST_LIBM=1`` alone turns it on; refused under strict numerics."""
    raw = os.environ.get(LES_FAST_LIBM_ENV, "").strip().lower()
    if raw not in _TRUTHY:
        return False
    if _resolve_mode(numerics_mode) == "strict":
        raise ValueError(
            f"{LES_FAST_LIBM_ENV}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")
    return True


def dycore_fast_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(DYCORE_FAST_ENV, numerics_mode)


def phy_prep_reuse_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(PHY_PREP_REUSE_ENV, numerics_mode)


def ysu_reuse_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(YSU_REUSE_ENV, numerics_mode)


def ruc_device_exner_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(RUC_DEVICE_EXNER_ENV, numerics_mode)


def mynn_scratch_enabled(numerics_mode: str | None = None) -> bool:
    return _switch_enabled(MYNN_SCRATCH_ENV, numerics_mode)


def _legacy_or_dycore_fast(legacy_env: str, numerics_mode: str | None = None) -> bool:
    """Resolve an existing opt-in dycore switch while preserving legacy ``_env_flag`` semantics.

    Any explicitly supplied non-empty value for ``legacy_env`` uses the
    historical ``dycore._env_flag`` rule (non-empty and not in
    ``{"0","false","no","off",""}`` -> True), AFTER validating that no
    regional speed switch is illegally requested under strict numerics.
    """
    regional_on = dycore_fast_enabled(numerics_mode)
    raw = os.environ.get(legacy_env)
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in _LEGACY_FALSY
    return regional_on


def stage_face_flux_enabled(numerics_mode: str | None = None) -> bool:
    """True when ``GPUWM_STAGE_FACE_FLUX`` is set or enabled via ``GPUWM_FWD_SPEED=1``."""
    return _legacy_or_dycore_fast("GPUWM_STAGE_FACE_FLUX", numerics_mode)


def acoustic_graph_enabled(numerics_mode: str | None = None) -> bool:
    """True when ``GPUWM_ACOUSTIC_GRAPH`` is set or enabled via ``GPUWM_FWD_SPEED=1``."""
    return _legacy_or_dycore_fast("GPUWM_ACOUSTIC_GRAPH", numerics_mode)


# ---------------------------------------------------------------------------
# Checked CUDA source specializations for GPUWM_REGIONAL_FAST_LIBM=1
# (never executed when OFF; zero .cu files mutated on disk).
# ---------------------------------------------------------------------------

#: Regional physics modules in ``gpuwm.core.kernels`` whose software FP64
#: glibc shims (``gfk_*``, ``glibc_*``, ``mynn_glibc_*``, ``r_*``) are aliased
#: to CUDA hardware math when ``GPUWM_REGIONAL_FAST_LIBM=1`` (fast mode only).
FAST_LIBM_MODULES = frozenset({
    "ysu",
    "ysu_480",
    "sfclay",
    "sfclay_tofd",
    "sfclay_dx2d",
    "ruc",
    "noah",
    "noah_mosaic",
    "noah_ua",
    "noah_mosaic_ua",
    "noah_seaice_options",
    "noah_fractional",
    "pxlsm",
    "pxsfclay",
    "gf",
    "g3",
    "gd",
    "bmj",
    "myjpbl",
    "myjsfc",
    "shinhong",
    "shinhong_480",
    "fer_hires",
    "mynn_surface",
    "wsm6",
    "wsm6r",
    "wsm5",
    "wsm3",
    "wdm6",
    "wdm5",
    "wdm7",
    "morrison",
    "morrison_aero",
    "morrison_aero_refl",
})

#: Large-eddy closure units under GPUWM_REGIONAL_LES_FAST_LIBM (not GPUWM_REGIONAL_FAST_LIBM):
#: smag2d holds km_opt=2/3's calculate_N2 and tke_km, km5 the km_opt=5 closure.
LES_FAST_LIBM_MODULES = frozenset({
    "smag2d",
    "km5",
})

#: MYNN PBL units whose own source defines ``mynn_glibc_*`` before its kernels.
FAST_LIBM_MYNN_PBL_MODULES = frozenset({
    "mynn_pbl",
    "mynn_pbl_v61",
    "mynn_dmp_sibling",
})

#: Dycore units with targeted fast-libm source rewrites.
FAST_LIBM_DYCORE_MODULES = frozenset({
    "acoustic",
})

#: Full set of ``gpuwm.core.kernels`` modules affected by ``GPUWM_REGIONAL_FAST_LIBM=1``.
ALL_KERNEL_FAST_LIBM_MODULES = (
    FAST_LIBM_MODULES | FAST_LIBM_MYNN_PBL_MODULES | FAST_LIBM_DYCORE_MODULES
)


def fast_libm_defines_for_header(name: str, header: str) -> str:
    """Macro aliases emitted immediately after ``header`` for regional fast-libm mode."""
    if name not in FAST_LIBM_MODULES and name not in LES_FAST_LIBM_MODULES:
        return ""
    if header == "glibc_flt32.cuh":
        return (
            "\n// GPUWM_REGIONAL_FAST_LIBM=1: IEEE FP32 CUDA libm\n"
            "#define gfk_exp expf\n"
            "#define gfk_log logf\n"
            "#define gfk_pow powf\n"
        )
    if header == "glibc_flt32_extra.cuh":
        return (
            "\n// GPUWM_REGIONAL_FAST_LIBM=1: IEEE FP32 CUDA extra libm\n"
            "#define gfk_log10 log10f\n"
            "#define gfk_cbrt cbrtf\n"
        )
    if header == "glibc_flt64.cuh":
        return (
            "\n// GPUWM_REGIONAL_FAST_LIBM=1: CUDA native libm for double wrappers\n"
            "#define glibc_exp exp\n"
            "#define glibc_log log\n"
            "#define glibc_pow pow\n"
        )
    if header == "flt32_expf_fma.cuh":
        return "\n// GPUWM_REGIONAL_FAST_LIBM=1\n#define gfk_exp_fma expf\n"
    if header == "glibc_trig_flt32.cuh":
        return (
            "\n// GPUWM_REGIONAL_FAST_LIBM=1: IEEE FP32 CUDA trig\n"
            "#define glibc_sinf sinf\n"
            "#define glibc_cosf cosf\n"
            "#define glibc_tanf tanf\n"
            "#define glibc_asinf asinf\n"
            "#define glibc_acosf acosf\n"
            "#define glibc_atanf atanf\n"
        )
    if header in ("mynn_libm.cuh", "mynn_surface_libm.cuh"):
        return (
            "\n// GPUWM_REGIONAL_FAST_LIBM=1: IEEE FP32 CUDA libm\n"
            "#define mynn_glibc_expf expf\n"
            "#define mynn_glibc_logf logf\n"
            "#define mynn_glibc_powf powf\n"
            "#define mynn_glibc_log10f log10f\n"
            "#define mynn_glibc_atanf atanf\n"
        )
    return ""


def fast_libm_header_defines(name: str, headers: tuple[str, ...]) -> str:
    """Aggregate fast-libm defines across ``headers`` for ``name``."""
    return "".join(fast_libm_defines_for_header(name, h) for h in headers)


def _replace_device_function(
    source: str,
    fn_name: str,
    replacement: str,
    *,
    required: bool = True,
) -> str:
    """Replace one ``__device__ ... fn_name(...) { ... }`` body with comment-aware brace matching."""
    pat = re.compile(
        rf"__device__(?:\s+__forceinline__|\s+__noinline__|\s+static)*\s+"
        rf"(?:real|float)\s+{re.escape(fn_name)}\s*\([^)]*\)\s*\{{",
        re.M,
    )
    matches = list(pat.finditer(source))
    if not matches:
        if required:
            raise RuntimeError(
                f"GPUWM_REGIONAL_FAST_LIBM: anchor function {fn_name!r} not found"
            )
        return source
    if len(matches) != 1:
        raise RuntimeError(
            f"GPUWM_REGIONAL_FAST_LIBM: expected 1 definition of {fn_name!r}, found {len(matches)}"
        )
    m = matches[0]
    brace_pos = m.end() - 1
    depth = 0
    end_pos = -1
    i = brace_pos
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            nl = source.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if ch == "/" and nxt == "*":
            end_c = source.find("*/", i + 2)
            i = n if end_c < 0 else end_c + 2
            continue
        if ch == '"' or ch == "'":
            quote = ch
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                    continue
                if source[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_pos = i + 1
                break
        i += 1
    if end_pos < 0:
        raise RuntimeError(
            f"GPUWM_REGIONAL_FAST_LIBM: unbalanced braces in {fn_name!r}"
        )
    return source[:m.start()] + replacement + source[end_pos:]


_MYNN_PBL_REPLACEMENTS = (
    ("mynn_glibc_logf", "__device__ __forceinline__ real mynn_glibc_logf(real x) { return logf(x); }"),
    ("mynn_glibc_expf", "__device__ __forceinline__ real mynn_glibc_expf(real x) { return expf(x); }"),
    ("mynn_glibc_powf", "__device__ __forceinline__ real mynn_glibc_powf(real x, real y) { return powf(x, y); }"),
    ("mynn_glibc_log10f", "__device__ __forceinline__ real mynn_glibc_log10f(real x) { return log10f(x); }"),
    ("mynn_tanhf", "__device__ real mynn_tanhf(real x) { return tanhf(x); }"),
)


def rewrite_mynn_pbl_fast_libm(source: str) -> str:
    """Replace MYNN PBL's FP64 glibc libm bodies with IEEE FP32 CUDA libm."""
    out = source
    for fn_name, repl in _MYNN_PBL_REPLACEMENTS:
        out = _replace_device_function(out, fn_name, repl, required=True)
    return out


_NOAHMP_REPLACEMENTS = (
    ("r_log", "__device__ __forceinline__ real r_log(real x) { return logf(x); }"),
    ("r_exp", "__device__ __forceinline__ real r_exp(real x) { return expf(x); }"),
    ("r_pow", "__device__ __forceinline__ real r_pow(real x, real y) { return powf(x, y); }"),
    ("glibc_logf", "__device__ __forceinline__ float glibc_logf(float x) { return logf(x); }"),
    ("glibc_expf", "__device__ __forceinline__ float glibc_expf(float x) { return expf(x); }"),
    ("glibc_powf", "__device__ __forceinline__ float glibc_powf(float x, float y) { return powf(x, y); }"),
    ("vp_glibc_expf", "__device__ __forceinline__ float vp_glibc_expf(float x) { return expf(x); }"),
    ("vp_glibc_powf", "__device__ __forceinline__ float vp_glibc_powf(float x, float y) { return powf(x, y); }"),
)


def rewrite_noahmp_fast_libm(source: str) -> str:
    """Replace Noah-MP's FP64 glibc libm bodies (``r_*``/``glibc_*``/``vp_glibc_*``) with FP32 CUDA libm."""
    out = source
    for fn_name, repl in _NOAHMP_REPLACEMENTS:
        out = _replace_device_function(out, fn_name, repl, required=False)
    return out


_ACOUSTIC_SINF_ANCHOR = "real sn = sinf(1.5707963267948966f * (hk - hbot) / zdamp);"
_ACOUSTIC_SINF_FAST = "real sn = __sinf(1.5707963267948966f * (hk - hbot) / zdamp);"


def rewrite_acoustic_fast_libm(source: str) -> str:
    """Replace Rayleigh-damping ``sinf`` on ``[0, pi/2]`` with SFU ``__sinf`` (0 FP64 ops)."""
    count = source.count(_ACOUSTIC_SINF_ANCHOR)
    if count != 2:
        raise RuntimeError(
            f"GPUWM_REGIONAL_FAST_LIBM: expected 2 acoustic Rayleigh sinf anchors, found {count}"
        )
    return source.replace(_ACOUSTIC_SINF_ANCHOR, _ACOUSTIC_SINF_FAST)


_SFCLAY_RESCUE_WIDE = (
    "return AD_NARROW(log(AD_WIDEN(num)) - log(zd));",
    "return (float)(log((double)num) - log(zd));",
)
_SFCLAY_RESCUE_FAST = "return logf(num) - logf(fmaxf(z0, 1.1754943508222875e-38f));"


def rewrite_sfclay_rescue_fast_libm(source: str) -> str:
    """The surface layer's non-finite-log rescue in binary32 (fast libm only).

    ``ALOG(num/z0)`` that overflows binary32 (z0 at or below num/FLT_MAX, or z0 <= 0) is rescued
    as ``log(num) - log(max(z0, FLT_MIN))``; the ordinary build does that in binary64 to keep
    subnormal roughness distinct, which leaves 1,814 binary64 instructions in sfclay_column's
    fast-libm image.  In fast libm the floor is applied in binary32: a subnormal z0 then reads as
    FLT_MIN (|log| about 87 instead of up to 103), on a path that runs only when the binary32
    logarithm is not finite.
    """
    out = source
    for wide in _SFCLAY_RESCUE_WIDE:
        out = out.replace(wide, _SFCLAY_RESCUE_FAST)
    return out


def active_summary(numerics_mode: str | None = None) -> dict[str, bool]:
    """Return the resolved state of every regional speed switch."""
    return {
        "fast_libm": fast_libm_enabled(numerics_mode),
        "dycore_fast": dycore_fast_enabled(numerics_mode),
        "stage_face_flux": stage_face_flux_enabled(numerics_mode),
        "acoustic_graph": acoustic_graph_enabled(numerics_mode),
        "phy_prep_reuse": phy_prep_reuse_enabled(numerics_mode),
        "ysu_reuse": ysu_reuse_enabled(numerics_mode),
        "ruc_device_exner": ruc_device_exner_enabled(numerics_mode),
        "mynn_scratch": mynn_scratch_enabled(numerics_mode),
    }
