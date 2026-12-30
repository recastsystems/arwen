"""Term-by-term prognostic-TKE budget, accumulated on device per step.

WP-L7 window preparation for the LES program (AC-L5.1): the volume-
integrated ``de/dt`` compared against the terms that produced it, with the
residual COMMITTED as a receipt rather than scored against a bound cut from
itself.  Nothing here gates; nothing here is a band.

What is measured
----------------
Every term is a COUPLED tendency -- the same ``(c1*mu + c2) * e`` currency
the RK scalar update consumes -- summed over each horizontal slab as exact
integers by one device launch per model step.  Integer sums do not depend on
their order, so a domain in tiles, in the windows of a nest or on several
cards holds the undivided run's words: each window sums its own cells
(:func:`gpuwm.core.health_ledger.own_cells`) and the windows' sums add up
(:data:`tilestream.domain_words.SUMS`).  The terms partition the completed
step exactly:

``shear``, ``buoyancy``, ``dissipation``, ``limiter``
    the four pieces ``wrf_tke_rhs`` deposits (module_diffusion_em.F
    tke_rhs :6099-6229); ``limiter`` is what the positivity floor at :6221
    added on top of the physical source, exported instead of folded into
    ``dissipation`` so a floor-dominated regime is legible as one.
``diffusion_h``, ``diffusion_v``
    TKE self-diffusion with 2*Km, horizontal and vertical
    (:3988-3996 / :4896-4904).
``diffusion_6th``
    the sixth-order filter row, present only under ``diff_6th_opt > 0``
    with ``tke_mix6_off`` false.
``transport``
    the final RK stage's advective flux divergence (WRF ``rk_scalar_tend``
    for tke, solve_em.F:2362-2399).
``storage``
    ``(chm*e_new - chm0*e_old)/dt`` for the completed step.
``clip``
    what ``bound_tke`` (module_em.F:2490-2520) and the PD zero clamp moved
    at the final update.  Non-conservative by construction and therefore
    never absorbed into the residual.

``residual = storage - sum(all other terms)`` is then a pure discretization
/ FP32-rounding measure of the port, which is exactly the number AC-L5.1
asks to be committed.  The accompanying sensitivity claim -- dropping
dissipation from the trajectory moves the budget by orders of magnitude --
is the bound-free control, and it lives in tests/test_tke_km2.py.

Reading it
----------
A forecast writes the budget into every history frame (:data:`HISTORY`): the
mass-weighted mean of each term over the level and over the steps since the
run began, and the number of those steps, from which a reader forms the mean
between two frames.  :func:`drain` gives the same sums to a caller that steps
a domain itself.

Ownership
---------
The sums and their step counter live in ``DomainState._scratch`` under the
``tke_budget_`` slot family.  A checkpoint keeps both, so a run that is
carried on writes the frames of the run that never stopped; the 3-D work
arrays are rebuilt in every step.  ``cfg.tke_budget`` is a restart-boundary-
adjustable diagnostic toggle exactly like ``nwp_diagnostics``.
"""
from __future__ import annotations

import numpy as np

from gpuwm.core.ad_seams import seam as _ad_seam

#: Terms written as full 3-D fields during the step, in packed-buffer order.
TERM_FIELDS = (
    "shear", "buoyancy", "dissipation", "limiter",
    "diffusion_h", "diffusion_v", "diffusion_6th", "transport",
)
#: Terms the reduction kernel derives from the state itself.
DERIVED_TERMS = ("storage", "clip")
#: Every accumulated row, in accumulator order.
TERMS = TERM_FIELDS + DERIVED_TERMS

#: Terms whose sum must reproduce ``storage``.
SOURCE_TERMS = TERM_FIELDS + ("clip",)

#: Rows of the sums: the terms, then the coupled dry mass they are divided by.
ROWS = TERMS + ("mass",)

#: Each sum is four integers a row and level: units of 2**8, 2**-16 and 2**-40, and the number of cells that could not
#: be counted (not finite, or 2**31 and more).  gpuwm/core/kernels/tke_budget.cu cuts a cell's value into them exactly.
LIMBS = 4
_UNITS = (2.0 ** 8, 2.0 ** -16, 2.0 ** -40)

#: The rows of a history frame, (Time, bottom_top) each, m2 s-3.
HISTORY = {
    "TKEB_SHEAR": "shear", "TKEB_BUOYANCY": "buoyancy", "TKEB_DISSIPATION": "dissipation", "TKEB_LIMITER": "limiter",
    "TKEB_DIFF_H": "diffusion_h", "TKEB_DIFF_V": "diffusion_v", "TKEB_DIFF_6TH": "diffusion_6th",
    "TKEB_TRANSPORT": "transport", "TKEB_CLIP": "clip", "TKEB_STORAGE": "storage", "TKEB_RESIDUAL": "residual",
}
#: The number of steps those rows are a mean over.
HISTORY_STEPS = "TKEB_STEPS"

#: Slot names are written as LITERALS at every ``state.scratch`` call
#: below, deliberately: tests/test_preflight.py's AST completeness gate
#: resolves literal slots against the static registry and would have to
#: allowlist this module wholesale if the names arrived through constants.

_TPB = 256


def enabled(cfg) -> bool:
    """Whether this configuration accumulates the budget at all."""
    return bool(getattr(cfg, "tke_budget", 0)) and cfg.km_opt == 2


def term_buffer(state, cfg):
    """The packed ``(len(TERM_FIELDS), nz, ny, nx)`` term buffer, or None."""
    if not enabled(cfg):
        return None
    nz, ny, nx = state.p.shape
    return state.scratch((len(TERM_FIELDS), nz, ny, nx), "tke_budget_terms")


@_ad_seam('tke_budget.term')
def term(state, cfg, name: str):
    """One term's 3-D view, or None when the budget is off.

    Callers write into the returned view with ``[...] =`` (a fresh value
    each step); an unknown name is a programming error, not a silent no-op.
    """
    if name not in TERM_FIELDS:
        raise KeyError(
            f"{name!r} is not a TKE budget field term; known terms are "
            f"{TERM_FIELDS}")
    buf = term_buffer(state, cfg)
    if buf is None:
        return None
    return buf[TERM_FIELDS.index(name)]


def raw_carrier(state, cfg):
    """Scratch holding the final update BEFORE bound_tke, or None."""
    if not enabled(cfg):
        return None
    return state.scratch(state.p.shape, "tke_budget_raw")


def accumulator(state, cfg):
    """The ``(LIMBS, len(ROWS), nz)`` integer slab sums, or None."""
    if not enabled(cfg):
        return None
    nz = state.p.shape[0]
    return state.scratch((LIMBS, len(ROWS), nz), "tke_budget_sums", dtype=np.int64)


def initialize(state, cfg) -> tuple:
    """Make the sums and their step counter before anyone lists the domain's arrays; the names of the new ones.

    A store, a checkpoint and the first history frame then hold them from the start."""
    if not enabled(cfg) or not hasattr(state, "existing_scratch") or state.existing_scratch("tke_budget_sums") is not None:
        return ()
    accumulator(state, cfg)
    state.scratch((1,), "tke_budget_steps", dtype=np.float64)
    return ("scratch/tke_budget_sums", "scratch/tke_budget_steps")


def reset(state, cfg) -> None:
    """Zero the sums and the step counter (start a new window)."""
    sums = accumulator(state, cfg)
    if sums is None:
        return
    sums[...] = 0
    state.scratch((1,), "tke_budget_steps", dtype=np.float64)[...] = 0.0


def clear_fields(state, cfg) -> None:
    """Zero the packed term buffer at the top of a step.

    Terms that are not produced by this configuration (``diffusion_6th``
    without the filter) must read as an accurate zero, not as last step's
    value.
    """
    buf = term_buffer(state, cfg)
    if buf is not None:
        buf[...] = 0


def accumulate(state, cfg) -> None:
    """Add the completed step to the sums (one device launch): the domain's own cells of these arrays, each once."""
    if not enabled(cfg):
        return
    from gpuwm.core.health_ledger import own_cells
    from gpuwm.core.kernels import get_kernel

    nz, ny, nx = state.p.shape
    terms = term_buffer(state, cfg)
    raw = raw_carrier(state, cfg)
    sums = accumulator(state, cfg)
    # Fresh contiguous (ny, nx) totals, exactly the chm0/chm the RK scalar
    # update formed (mub2d broadcasts for flat terrain).
    mu0 = state.scratch((ny, nx), "tke_budget_mu0")
    mu = state.scratch((ny, nx), "tke_budget_mu")
    mu0[...] = state.mub2d + state.mup0
    mu[...] = state.mub2d + state.mup
    grid = (nz, len(ROWS), 1)
    get_kernel("tke_budget", "tke_budget_accumulate")(
        grid, (_TPB, 1, 1),
        (terms, state.tke0, state.tke, raw, mu0, mu,
         state.c1h, state.c2h,
         np.float32(1.0 / cfg.dt), sums,
         np.int32(len(TERM_FIELDS)),
         np.int32(nz), np.int32(ny), np.int32(nx),
         *(np.int32(edge) for edge in own_cells(ny, nx))),
        shared_mem=_TPB * LIMBS * 8)
    state.scratch((1,), "tke_budget_steps", dtype=np.float64)[...] += 1.0


def _value(limbs) -> np.ndarray:
    """The float64 value of whole-number ``limbs`` ``(LIMBS, ...)``; NaN where a cell could not be counted."""
    value = sum(limbs[n].astype(np.float64) * unit for n, unit in enumerate(_UNITS))
    return np.where(limbs[3] == 0, value, np.nan)


def _split(words) -> dict:
    """Name -> limbs ``(LIMBS, nz)`` of every row and of the residual, which is formed in whole numbers."""
    rows = {name: words[:, index] for index, name in enumerate(ROWS)}
    sources = sum(rows[name] for name in SOURCE_TERMS)
    rows["residual"] = np.concatenate([rows["storage"][:3] - sources[:3], (rows["storage"][3] + sources[3])[None]])
    return rows


def history_rows(words, steps) -> dict[str, np.ndarray]:
    """The frame's rows on the host from the sums and the step counter, wherever those lie.

    Zeros before the first step, as WRF starts an accumulated row."""
    rows = _split(_host(words))
    mass = _value(rows["mass"])
    begun = mass != 0.0
    out = {}
    for name, term_name in HISTORY.items():
        value = _value(rows[term_name])
        out[name] = np.divide(value, mass, out=np.zeros_like(value), where=begun).astype(np.float32)
    out[HISTORY_STEPS] = np.asarray(_host(steps).reshape(-1)[0], dtype=np.float32)
    return out


def state_history_rows(state) -> dict:
    """:func:`history_rows` of a state that carries the budget, as arrays of the state's own kind; {} of any other."""
    existing = getattr(state, "existing_scratch", None)
    words = existing("tke_budget_sums") if callable(existing) else None
    steps = existing("tke_budget_steps") if words is not None else None
    if steps is None:
        return {}
    rows = history_rows(words, steps)
    if isinstance(words, np.ndarray):
        return rows
    import cupy as cp
    return {name: cp.asarray(value) for name, value in rows.items()}


def drain(state, cfg, *, reset_window: bool = True) -> dict | None:
    """Read the window's mean per-step budget to the host, then reset.

    Returns per-level profiles (``(nz,)`` each, coupled units divided by the
    accumulated step count) plus their volume sums and the closure residual.
    ``None`` when the budget is off or no step has been accumulated yet.
    """
    if not enabled(cfg):
        return None
    out = report(accumulator(state, cfg), state.scratch((1,), "tke_budget_steps", dtype=np.float64))
    if out is not None and reset_window:
        reset(state, cfg)
    return out


def report(words, steps) -> dict | None:
    """:func:`drain`'s answer from the sums and the step counter themselves (a store's, a checkpoint's)."""
    steps = float(_host(steps).reshape(-1)[0])
    if steps <= 0.0:
        return None
    rows = _split(_host(words))
    profiles = {name: _value(rows[name]) / steps for name in TERMS}
    volume = {name: float(values.sum())
              for name, values in profiles.items()}
    residual_profile = _value(rows["residual"]) / steps
    residual = float(residual_profile.sum())
    scale = max(
        max(abs(volume[name]) for name in SOURCE_TERMS),
        abs(volume["storage"]),
    )
    return {
        "steps": steps,
        "terms": TERMS,
        "profiles": profiles,
        "volume": volume,
        "residual": residual,
        "residual_profile": residual_profile,
        "residual_rel": (residual / scale) if scale > 0.0 else 0.0,
    }


def _host(value) -> np.ndarray:
    if hasattr(value, "get"):
        value = value.get()
    return np.asarray(value)


__all__ = [
    "DERIVED_TERMS", "HISTORY", "HISTORY_STEPS", "LIMBS", "ROWS", "SOURCE_TERMS", "TERMS", "TERM_FIELDS",
    "accumulate", "accumulator", "clear_fields", "drain", "enabled", "history_rows", "initialize",
    "raw_carrier", "report", "reset", "state_history_rows", "term", "term_buffer",
]
