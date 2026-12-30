"""Thin Python launcher for the equation-of-state diagnostics kernel."""

from __future__ import annotations

import numpy as np

from gpuwm.core import constants as c
from gpuwm.core.kernels import get_kernel
from gpuwm.core.device_cache import cuda_cache
from gpuwm.core.state import DomainState, adopt_wrf_theta_carrier
from gpuwm.wrf_exact import DIAGNOSTICS_ENABLED

_THREADS = 256


def update_diagnostics(state: DomainState, hypsometric_opt: int = 1,
                       window: tuple[int, int, int, int] | None = None,
                       muts=None, *, preparation: bool = False, volume_current: bool = False,
                       on_card: bool = False) -> None:
    """Recompute ``p``, ``al``, ``alt`` in place from (thp, php, mup[, qv]).

    ``volume_current`` asserts that a full fast evaluation just computed
    al and alt with identical mass, geopotential and vertical metrics.
    Only the unobserved moist-theta step sets it across native physics.

    General hybrid/terrain form: the kernel consumes the 2-D dry mass
    ``mub2d`` plus the hybrid coefficients ``c1h``/``c2h``, and the base
    profiles either as Phase 1 flat columns or per-column 3-D fields.
    Moist states (Task 5) evaluate the EOS on ``theta_m = theta *
    (1 + Rv/Rd*qv)``; dry states pass ``thp`` as a dummy qv pointer that
    the kernel never reads (moist = 0).

    ``hypsometric_opt`` keys the WRF calc_p_rho_phi branch
    (dyn_em/module_big_step_utilities_em.F:1025-1052): 1 is the frozen
    gpuwm d(phi)/d(eta) inversion (bitwise the pre-option kernel); 2 is
    the WRF Registry-default log-pressure form, which additionally reads
    the reference-pressure coefficients ``c3h/c4h/c3f/c4f`` and
    ``state.p_top`` loaded by ``load_base``.  Callers with a
    :class:`~gpuwm.config.RunConfig` pass ``cfg.hypsometric_opt``;
    idealized initializers keep the default 1 exactly as WRF forces for
    ideal cases (share/input_wrf.F:1038).

    ``window`` is an optional ``(j0, i0, nyw, nxw)`` column rectangle.
    The kernel is column-local -- each thread reads and writes only its
    own column -- so a windowed call is bitwise the full call on the
    window and leaves every other column untouched; the default remains
    the whole domain, and the full-domain launch is arithmetic-identical
    to the pre-window kernel.  The consumer is the two-way-feedback
    finalize, whose restriction changes only the columns under the nest.

    ``muts`` (strict diagnostics only) is WRF's ``grid%muts`` as the last
    acoustic loop left it, ``MUT + MU''`` (advance_mu_t).  WRF's
    calc_p_rho_phi reads that word, not ``mub + mu_2``; the two differ in
    a few columns and move ``al``/``p`` there.  Without it the column mass
    is ``mub + mu``, start_em's spelling.  Ignored outside strict mode.

    ``preparation`` keeps the host FP32 operation order and pinned log1p/pow
    on CUDA too. The opt-in WRF-exact diagnostics arm retains its own maths.

    ``on_card``: a start in host memory that has to be the one the card builds. The WRF-exact maths are the card's
    only, so with them its rows go through the card; the preparation maths give the same words in both places.
    """
    if hypsometric_opt not in (1, 2):
        raise ValueError(
            f"hypsometric_opt must be 1 or 2, got {hypsometric_opt}")
    if hypsometric_opt == 2 and state.p_top is None:
        raise RuntimeError(
            "hypsometric_opt=2 needs state.p_top: load_base must run "
            "before the log-pressure EOS diagnostic")
    if not preparation and window is None and muts is None:
        # THE ONE PLACE of strict mode's theta form.  Whatever route built a
        # domain, its first pressure is worked out here, and the kernel below
        # reads thp as WRF's t = theta - 300.  Conversions left to the routes
        # were missing on nests of the in-process route and downscaled
        # children (164 K too cold at the top) and came after the pressure
        # elsewhere.  A preparation keeps its own base: its cache seals it.
        adopt_wrf_theta_carrier(state)
    if isinstance(state.p, np.ndarray):
        if on_card and DIAGNOSTICS_ENABLED:
            _update_diagnostics_by_rows(state, hypsometric_opt, preparation)
        else:
            _update_host_diagnostics(state, hypsometric_opt, window)
        return
    if window is None and muts is None and not preparation and not DIAGNOSTICS_ENABLED:
        from gpuwm.core import dycore_fast
        if dycore_fast.slow_enabled():
            # GPUWM_DYCORE_FAST_SLOW (experimental, opt-in): one thread per cell, hardware power.
            if (volume_current and getattr(state, "use_theta_m", 0) == 1
                    and state.thb.ndim == 3 and state.p.size < 2**31):
                dycore_fast.launch_pressure(state)
            else:
                dycore_fast.launch_eos(state, hypsometric_opt)
            return
    nz, ny, nx = state.p.shape
    thp = state.thp
    if preparation and DIAGNOSTICS_ENABLED:
        # A preparation's thp stands on its own base; the strict EOS reads
        # it as WRF's t = theta - 300 whatever thb holds. Hand it that form.
        thb = state.thb
        thp = ((thb if thb.ndim == 3 else thb[:, None, None]) + thp) - np.float32(c.T0)
    j0, i0, nyw, nxw = _validated_window(window, ny, nx)
    moist = state.qv is not None and not getattr(state, "use_theta_m", 0)
    blocks = (nxw * nyw + _THREADS - 1) // _THREADS
    if DIAGNOSTICS_ENABLED and muts is not None:
        if getattr(state, "p_perturbation", None) is None:
            import cupy as cp
            state.p_perturbation = cp.empty_like(state.p)
        get_kernel("diagnostics", "calc_p_alpha_carried_muts")(
            (blocks,), (_THREADS,),
            (state.thp, state.php, state.mup, state.thb, state.phb,
             state.alb, state.pb, muts, state.rdnw, state.c1h, state.c2h,
             state.c3h, state.c4h, state.c3f, state.c4f,
             state.qv if moist else state.thp,
             np.float32(0.0 if state.p_top is None else state.p_top),
             np.int32(hypsometric_opt), np.int32(moist),
             np.int32(state.thb.ndim == 3),
             np.int32(nz), np.int32(ny), np.int32(nx),
             np.int32(j0), np.int32(i0), np.int32(nyw), np.int32(nxw),
             state.p, state.al, state.alt, state.p_perturbation))
        return
    kernel = (_preparation_module().get_function("calc_p_alpha")
              if preparation and not DIAGNOSTICS_ENABLED else
              get_kernel("diagnostics", "calc_p_alpha", (nz, ny, nx)))
    args = (thp, state.php, state.mup,
            state.thb, state.phb, state.dphb_resid, state.alb)
    if DIAGNOSTICS_ENABLED:
        args += (state.pb,)
    args += (state.rdnw,
            state.c1h, state.c2h, state.c3h, state.c4h,
            state.c3f, state.c4f, state.dc3f, state.dc4f, state.mub2d,
            state.qv if moist else thp,
            np.float32(0.0 if state.p_top is None else state.p_top),
            np.int32(hypsometric_opt),
            np.int32(moist), np.int32(state.thb.ndim == 3),
            np.int32(nz), np.int32(ny), np.int32(nx),
            np.int32(j0), np.int32(i0), np.int32(nyw), np.int32(nxw),
            state.p, state.al, state.alt)
    if DIAGNOSTICS_ENABLED:
        if getattr(state, "p_perturbation", None) is None:
            import cupy as cp
            state.p_perturbation = cp.empty_like(state.p)
        args += (state.p_perturbation,)
    kernel((blocks,), (_THREADS,), args)


@cuda_cache(maxsize=None)
def _preparation_module():
    """Compile the existing EOS with the same FP32 maths as host preparation."""
    import cupy as cp
    from pathlib import Path
    from gpuwm.core.kernels import _preamble
    from gpuwm.certify.kernel_manifest import record_module

    directory = Path(__file__).parent / "kernels"
    source = (_preamble() + "\n#define GPUWM_PREPARATION_EOS 1\n"
              + "\n".join((directory / name).read_text(encoding="utf-8")
                          for name in ("glibc_flt32.cuh", "portable_libm64.cuh",
                                       "diagnostics.cu")))
    # CuPy adds -ftz=true behind these. Named here too, the compiler of CUDA 12.8 refuses the pair; the later ones take
    # the last word, so the images are the same without it.
    options = ("-std=c++17", "--fmad=false", "-DGPUWM_PREPARATION_IDENTITY=1")
    module = cp.RawModule(code=source, options=options)
    module.compile()
    record_module("gpuwm.core.diagnostics:preparation", source=source,
                  options=options, module=module)
    return module


def _validated_window(window, ny: int, nx: int) -> tuple[int, int, int, int]:
    """Clamp-free window validation: out of bounds is a caller bug."""
    if window is None:
        return 0, 0, ny, nx
    j0, i0, nyw, nxw = (int(v) for v in window)
    if (j0 < 0 or i0 < 0 or nyw < 1 or nxw < 1
            or j0 + nyw > ny or i0 + nxw > nx):
        raise ValueError(
            f"diagnostics window {window!r} does not fit ({ny}, {nx})")
    return j0, i0, nyw, nxw


#: The most card memory :func:`_update_diagnostics_by_rows` takes for its fields at once.
DIAGNOSTICS_ROWS_BYTES = 512 << 20


def _update_diagnostics_by_rows(state, hypsometric_opt: int, preparation: bool) -> None:
    """The WRF-exact balance of a start in host memory: the card's kernel, a few rows at a time.

    The host library has the preparation maths only. A nest in tiles that took them had other columns where its terrain
    is blended with its parent's (0.1 Pa of column mass) than the same nest started on the card, in the exact mode and
    without a word. Every column is worked out by itself, so the rows may be cut anywhere.
    """
    from types import SimpleNamespace

    import cupy as cp

    names = ("thp", "php", "mup", "thb", "phb", "dphb_resid", "alb", "pb", "mub2d", "qv")
    levels = ("rdnw", "c1h", "c2h", "c3h", "c4h", "c3f", "c4f", "dc3f", "dc4f")
    made = tuple(name for name in ("p", "al", "alt", "p_perturbation") if getattr(state, name, None) is not None)
    fields = {name: getattr(state, name, None) for name in names}
    flat = {name: cp.asarray(value) for name, value in fields.items() if value is not None and value.ndim == 1}
    flat.update({name: cp.asarray(getattr(state, name)) for name in levels})
    nz, ny, nx = state.p.shape
    rows = max(1, DIAGNOSTICS_ROWS_BYTES // (12 * (nz + 1) * nx * state.p.itemsize))
    for first in range(0, ny, rows):
        cut = (Ellipsis, slice(first, min(ny, first + rows)), slice(None))
        part = SimpleNamespace(**flat, p_top=state.p_top, use_theta_m=getattr(state, "use_theta_m", 0))
        for name, value in fields.items():
            if name not in flat:
                setattr(part, name, None if value is None else cp.asarray(value[cut]))
        for name in made:
            setattr(part, name, cp.empty_like(part.thp))
        update_diagnostics(part, hypsometric_opt, preparation=preparation)
        for name in made:
            getattr(state, name)[cut] = cp.asnumpy(getattr(part, name))


def _update_host_diagnostics(state: DomainState, hypsometric_opt: int, window=None) -> None:
    """``calc_p_alpha`` of a setup/export state in host memory, in the preparation library.

    Every operation is FP32, as the CUDA kernel's, with glibc's log1pf and powf on every host.  ``window`` slices the
    column rectangle as the kernel's windowed launch does; the arithmetic is per column, so the slice equals the full
    compute there.  Forecast states use the CUDA kernel above.
    """
    from gpuwm.ingest import host_arrays

    j0, i0, nyw, nxw = _validated_window(window, *state.p.shape[-2:])
    host_arrays.equation_of_state(state, hypsometric_opt, (slice(j0, j0 + nyw), slice(i0, i0 + nxw)))
