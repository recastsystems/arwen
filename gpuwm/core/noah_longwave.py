"""The ground's true longwave in Noah: the tangent about its own temperature, in place of WRF's line about the air's.

WRF's Noah writes what the ground radiates as a straight line about the air temperature, eps*sigma*(Ta^4 + 4 Ta^3 (Ts - Ta)).
That is close while the ground stays near the air. THE BREAKAGE THIS PREVENTS: bare, dry, high ground in calm sun stands far over
the air, and there the line leaves out hundreds of W/m2 that such ground really gives off, so the skin climbs on. A dry peak of
7 km reached 404 K and the health check ended the run. In a column at 420 hPa WRF's line goes to 401 K and the true curve to 361;
WRF's own residual NOAHRES, which adds the budget up with the full sigma*Ts^4, is 580 W/m2 short with the line and 0.1 without.

The tangent is taken about the skin temperature of the last call instead: one Newton step a call, so a few calls after any change
the balance is the true one. The correction only ever cools: the true curve lies above every straight line. Penman's evaporation,
bare ground, snow and the residual all take it from the same two words, ``t24`` and ``rr`` (the latter with the moist density that
``rch`` has), so the surface budget closes. Canopy resistance keeps its own small use of the air temperature.

Off unless ``GPUWM_NOAH_TRUE_LONGWAVE=1``: it changes digits everywhere over land. Grass in the noon sun is 0.1 C cooler, a hot
desert 0.3 C, a cloudy day or a windy night the same to 0.02 C.
The kernel files hold WRF's text; ``noah`` and ``noah_mosaic`` (plain and with UA physics) are changed by :data:`EDITS`. The
switch is read when the kernels are built, and again by :func:`settle` when a domain's physics is made. Strict numerics, ``GPUWM_WRF_EXACT=1`` and a run with the regional adjoint refuse it.
"""
from __future__ import annotations

import os

ENV = "GPUWM_NOAH_TRUE_LONGWAVE"
UNITS = frozenset({"noah", "noah_ua", "noah_mosaic", "noah_mosaic_ua"})

#: (WRF's text, the text with the option). The signature and the call read the same in both kernel files.
_SAME = (("void noah_penman(real sfctmp, real sfcprs,", "void noah_penman(real sfctmp, real tskin, real sfcprs,"),
         ("    noah_penman(sfctmp, sfcprs, chk,", "    noah_penman(sfctmp, t1, sfcprs, chk,"))
_MARK = "    // gpuwm.core.noah_longwave: the tangent about the ground's last temperature, whose value at sfctmp is t24.\n"
#: The arithmetic of each file. A skin that is not a number stays one: the health check must see it.
EDITS = {
    "noah": ("""    t24 = sfctmp * sfctmp * sfctmp * sfctmp;
    rr = emissi * t24 * 6.48e-8f / (sfcprs * ch) + 1.0f;
""",
             _MARK + """    const real lo = sfctmp - 60.0f;
    const real hi = sfctmp + 120.0f;
    const real t0 = tskin < lo ? lo : (tskin > hi ? hi : tskin);
    const real t03 = t0 * t0 * t0;
    t24 = t03 * (4.0f * sfctmp - 3.0f * t0);
    rr = emissi * (t03 * t2v) * 6.48e-8f / (sfcprs * ch) + 1.0f;
"""),
    "noah_mosaic": ("""    t24 = FMUL(FMUL(FMUL(sfctmp, sfctmp), sfctmp), sfctmp);
    rr = FADD(FDIV(FMUL(FMUL(emissi, t24), 6.48e-8f), (FMUL(sfcprs, ch))), 1.0f);
""",
                    _MARK + """    const real lo = FSUB(sfctmp, 60.0f);
    const real hi = FADD(sfctmp, 120.0f);
    const real t0 = tskin < lo ? lo : (tskin > hi ? hi : tskin);
    const real t03 = FMUL(FMUL(t0, t0), t0);
    t24 = FMUL(t03, FSUB(FMUL(4.0f, sfctmp), FMUL(3.0f, t0)));
    rr = FADD(FDIV(FMUL(FMUL(emissi, FMUL(t03, t2v)), 6.48e-8f), FMUL(sfcprs, ch)), 1.0f);
"""),
}


#: The settings of the switch Noah's units were composed under since this process last let go of its kernels.
_composed: set[bool] = set()


def settle() -> None:
    """Let go of kernels that were composed under the other setting of the switch.

    THE BREAKAGE THIS PREVENTS: a process keeps each kernel it has loaded. A forecast behind a live session that had the
    tangent on kept the session's Noah with the variable long gone: 275 of 470 arrays were other ones after 40 steps.
    """
    if not _composed - {applies()}:
        return
    import cupy as cp
    from gpuwm.core import kernels, noah_mosaic
    if cp.cuda.is_available():                  # without a card only their texts were composed
        cp.cuda.Device().synchronize()          # none of them may still be running
    for module in (kernels, noah_mosaic):
        for held in list(vars(module).values()):
            if callable(clear := getattr(held, "cache_clear", None)):
                clear()
    _composed.clear()


def applies() -> bool:
    """Whether this process compiles the tangent: only where ``GPUWM_NOAH_TRUE_LONGWAVE=1`` asks for it."""
    raw = os.environ.get(ENV, "").strip()
    if raw not in ("", "0", "1"):
        raise ValueError(f"{ENV} takes 1 or 0, got {raw!r}")
    if raw != "1":
        return False
    from gpuwm import numerics
    from gpuwm.core.regional_speed import _adjoint_attached
    from gpuwm.wrf_exact import ENABLED
    if ENABLED or numerics.peek() == "strict" or _adjoint_attached():
        raise ValueError(f"{ENV}=1 is refused under strict numerics, WRF-exact and the regional adjoint: those runs are WRF's "
                         "Noah word for word")
    return True


def true_longwave(name: str, source: str) -> str:
    """The composed text of the unit ``name`` with the tangent, where :func:`applies` says so."""
    if name not in UNITS:
        return source
    on = applies()
    _composed.add(on)
    if not on:
        return source
    there = [source.count(old) for old, _ in EDITS.values()]
    same = [source.count(old) for old, _ in _SAME]
    if not sum(there) or max(there) > 1 or set(same) != {sum(there)}:      # the UA unit holds both files
        raise RuntimeError(f"{name}: Noah's longwave text is there {there} times, its signature and call {same} times")
    for old, new in (*EDITS.values(), *_SAME):
        source = source.replace(old, new)
    return source
