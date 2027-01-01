"""Default fast numerics compiles in binary32 the kernels measured to give the same fields that way.

Strict numerics exists to match WRF and keeps WRF's binary64 words.  A default run has no use for them: its state
is binary32, and on cards of compute capability 12.0 a binary64 instruction runs at 1/64 of the binary32 rate.
Each compile route of the engine passes its composed source through :func:`source_for` before a cache key is
formed or a prebuilt image is looked up, so an image of the binary64 text is never served to a binary32 run.
:mod:`gpuwm.fp32_source` does the rewrite; no ``.cu`` file changes on disk.

A unit is rewritten only when :mod:`gpuwm.fp32_named` names every kernel it holds; any other unit, a new one included,
is compiled as it is written.  ``GPUWM_BINARY32=all`` rewrites every unit: for measuring one that is not named yet.

``GPUWM_BINARY32=0`` keeps the binary64 words, and so does ``GPUWM_FAST_DEFAULTS=0``.  ``GPUWM_BINARY64=uwshcu,cammgmp``
keeps those of the schemes it names (:data:`gpuwm.fp32_named.SCHEMES`) and leaves the rest as it is.  These always keep them,
without a word: strict numerics, ``GPUWM_WRF_EXACT=1``, an attached adjoint (its derivative kernels were derived
from and checked against the binary64 text), the HIP backend, and a program that never entered one of ArWen's
doors (:func:`gpuwm.core.regional_speed.arwen_door_scope`).
"""
from __future__ import annotations

import hashlib
import os
import re
import threading

ENV = "GPUWM_BINARY32"

#: The schemes a run keeps in binary64, by name, with commas between them.
KEEP_ENV = "GPUWM_BINARY64"

#: The word of :data:`ENV` that rewrites every unit, named or not.
EVERY_UNIT = "all"

#: Compile options that mark a unit whose arithmetic is a contract with another program:
#: the adjoints' derivative modules, the preparation units that must equal the CPU preparation byte for byte,
#: and the severe-storm fields of an ensemble member, which are the map renderer's own kernels and give its words.
KEEP_OPTIONS = ("-DGPUWM_AD_NO_CONTRACTION=1", "-DGPUWM_PREPARATION_IDENTITY=1", "-DGPUWM_RENDERER_IDENTITY=1")

#: A unit compiled with this define builds a lookup table whose bytes a digest holds (the old GFS cumulus's, BMJ's, the
#: GFS TKE boundary layer's).  It runs once at the start and keeps binary64; the columns that read the table do not.
#: THE BREAKAGE THIS PREVENTS (3.0.20's wizard matrix): the table built in binary32 failed its digest and the forecast
#: stopped at its first cumulus call.
TABLE_BUILD = ("GPUWM_TABLE_BUILD", 1)
_BUILDS_A_TABLE = f"#define {TABLE_BUILD[0]} {TABLE_BUILD[1]}\n"

#: A unit compiled with this define has chosen its own widths: REAL32 but for the few places where binary32 cannot
#: give native WRF's answer.
#: THE BREAKAGE THIS PREVENTS (3.0.20's card tests): fast CAM shortwave evaluates a layer on the delta-Eddington zero
#: divisor, and picks a solar band's cloud optics, in binary64 (gpuwm.core.cam3_fast); rewritten to binary32 the ground
#: under an overcast sky got up to 12 W m-2 of sun that native WRF does not give it.
OWN_WIDTHS = ("GPUWM_OWN_WIDTHS", 1)
_CHOSE_ITS_WIDTHS = f"#define {OWN_WIDTHS[0]} {OWN_WIDTHS[1]}\n"

#: Units with their own widths whose text stays as it is (the GFS v17 adjoint pins its radiation twin byte for byte),
#: known by a kernel they hold.
#: THE BREAKAGE THIS PREVENTS (3.0.20, 112 real columns under 36 suns, clouds and albedos): GFS v17's RRTMGP is REAL32
#: with a binary64 two-stream solver and binary64 random numbers.  In binary32 throughout, the sun at the ground moved by
#: up to 74 W m-2 (5.6 on average) and the longwave by up to 34; as written, both stay within 0.05 of strict numerics.
#: The CLM lake is REAL*8 inside a REAL*4 driver.  In binary32 a lake column's sensible heat flux at one call, from a real
#: HRRR start, came out up to 7 W m-2 from the written form's (-30.5 for -37.8).
#: The GFS v17 start door bins tile points and takes the nearest one, once per run and in binary64 by the caller's own
#: option; a program that takes it from a kernel pack and one that compiles it here give the same start.
_PINNED_OWN_WIDTHS = re.compile(r"__global__\s+void\s+(?:gfs_rad_sw\s*\([^)]*\bSwPrecip\b|lake_step_columns\b"
                                r"|remap_gauss_masked\b|chessboard_horiz_pass\b)")

#: Kernels whose unit was run in both widths and is WRONG in binary32: the unit is compiled as it is written, whatever
#: :data:`ENV` says.  Each line is what a default run gave before the unit was held (3.0.20, 21 Dec 2026).
WRONG_IN_BINARY32 = {
    "polar_scale": "reads the host's binary64 pairs as binary32 pairs: a global run was not finite after its first step",
    "ice_step": "open water at exactly the freezing point, 271.35 K, grew ice: 21 % cover after a day",
    "rrtmgp_mcica_maxran": "the seed of each column's cloud sample is a product above 2**24: another random cloud",
    "gfs_rad_seeds": "GFS v17's seeds, the same product: another random cloud",
    "gfs_rad_seeds_coop": "GFS v17's seeds, the same product: another random cloud",
    "wave_clock": "seconds since 1970 move in steps of 128 s: the wave model's clock stood still at 60 s steps",
    "chem_sulfur_gocart": "a rate constant of 1.7e-42 is below binary32's range: dimethyl sulfide was gone in minutes",
    "wind_locate_cells": "the cosine of a distance cannot tell cells 3 km apart: 40 % of turbines in the wrong cell",
    "real_base_residual": "the residual is what binary32 loses of the base geopotential: it was zero everywhere",
    "real_split_opt1": "splits the geopotential with the residual of real_base_residual: the two go together",
    "real_split_opt2": "splits the geopotential with the residual of real_base_residual: the two go together",
    "camzm_columns": "one hour of CAM deep convection moved the mean boundary layer depth 5.7 m, against a chance of 3 m",
    "cu_osas_columns": "one hour of the old SAS convection moved the mean boundary layer depth 1.0 m, against 0.2 m",
    "samf_deep_ccpp": "GFS v17's deep convection: 104 of 128 real columns lost the convection the public Fortran has",
    "samf_deep32_ccpp": "GFS v17's deep convection in its own mixed widths: 20 of the same 128 columns lost it",
    "samf_shal_ccpp": "GFS v17's shallow convection: runs with samf_deep_ccpp, whose columns lost it",
    "samf_shal32_ccpp": "GFS v17's shallow convection: runs with samf_deep32_ccpp, whose columns lost it",
    "satmedmf_column": "TKE-EDMF solves for the temperature itself: in binary32 the air cooled 0.005 K a day on average, "
                       "0.02 to 0.05 at levels far above the boundary layer",
    "samf_cnv_post": "adds GFS v17's convection to its binary64 state: rounded to binary32 there, 1e-5 K a call",
}
_HOLDS_A_WRONG_ONE = re.compile(r"\b(?:" + "|".join(WRONG_IN_BINARY32) + r")\s*\("
                                # the RUC snow energy closure solves to 1e-7 W m-2 between terms of hundreds: no snow
                                # column converged and the run stopped
                                r"|^#define GPUWM_RUC_SNOW_CLOSURE\b", re.MULTILINE)

#: CuPy's generated kernels take their argument types from the host's arrays, so their text is not rewritten: a
#: binary64 one is fixed where the array is made.
_CUPY_OWN = re.compile(r"#\s*include\s*<cupy/|\bCArray\s*<")

_LOCK = threading.Lock()
_CACHE: dict[str, str] = {}
_GIVEN: dict[str, tuple[str, str]] = {}      # the binary32 text's digest -> the text it was made from, and its key
_REPORT: dict[str, dict] = {}
#: What :func:`source_for` gave for a text, its options and the state of the process (:func:`_state`); None: the text
#: itself.
_FORMED: dict[tuple, str | None] = {}
#: ``noted`` is set by a pass that left a text as it was written and said so: the line belongs to every run.
_PASS = threading.local()
_HELD: list[str] = []


def hold_binary64(why: str) -> None:
    """Keep the binary64 words in this process from here on (the regional adjoint calls it before it loads a kernel).

    There is no way back: a hold put on for one kernel is not seen by a thread that compiles the same text ahead of the
    run.  A unit that needs its own widths says so in its text (:data:`OWN_WIDTHS`)."""
    if why not in _HELD:
        _HELD.append(why)


def active() -> bool:
    """Whether a kernel compiled now takes its binary32 form."""
    from gpuwm.core import regional_speed
    raw = os.environ.get(ENV, "").strip().lower()
    if raw in regional_speed._FALSY:
        return False
    asked = raw in regional_speed._TRUTHY or raw == EVERY_UNIT
    if regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict":
        if asked:
            raise ValueError(f"{ENV}={raw} is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")
        return False
    if _HELD or regional_speed._adjoint_attached():
        return False
    if not asked and not regional_speed.fast_defaults_active():
        return False
    from gpuwm.hip_backend import active as hip_active
    return not hip_active()


def chooses_widths(source: str) -> bool:
    """Whether a unit is REAL32 with a few named binary64 places, and is compiled as it is written."""
    return (_CHOSE_ITS_WIDTHS in source or bool(_PINNED_OWN_WIDTHS.search(source))
            or bool(_HOLDS_A_WRONG_ONE.search(source)))


#: A kernel's name, whatever stands between ``__global__`` and it: launch bounds may stand before or behind ``void``.
_ENTRY = re.compile(r"__global__\b[^;{]*?\bvoid\s+(?:__launch_bounds__\s*\((?:[^()]|\([^()]*\))*\)\s*)?(\w+)\s*\(")


#: Names another program gave this process (:func:`also_named`).
_ALSO: set[str] = set()


def also_named(kernels) -> None:
    """Take ``kernels`` as measured in this process too: a program that drives these kernels with inputs of its own
    (gpuwm-hex) holds its own list and gives it here before its first kernel is compiled, once in each process.

    Everything that keeps a unit as it is written stands in front of the names: strict numerics, the adjoint, a table
    build, a unit with its own widths and the kernels of :data:`WRONG_IN_BINARY32`."""
    if isinstance(kernels, str):
        raise TypeError("also_named takes the kernels' names in a list, not one string")
    _ALSO.update(kernels)


#: The schemes the run that this process carries on began in binary64 (:func:`carry_on`).
_BEGUN: tuple[str, ...] = ()


def carry_on(names=()) -> None:
    """Keep the schemes ``names`` in binary64 in this process: the run it carries on began so
    (:func:`gpuwm.io.restart_continuation.keep_widths`). A new run gives none, and ``GPUWM_BINARY32=1`` goes over them."""
    global _BEGUN
    _BEGUN = tuple(names)


def begun() -> tuple[str, ...]:
    """The schemes that stay in binary64 because the run began so and nobody has asked for another width."""
    from gpuwm.core import regional_speed
    asked = os.environ.get(ENV, "").strip().lower()
    if not _BEGUN or asked in regional_speed._TRUTHY or asked in regional_speed._FALSY or not active():
        return ()
    named_too = os.environ.get(KEEP_ENV, "").lower().replace(",", " ").split()
    return tuple(name for name in _BEGUN if name not in named_too)


def kept(environ=None) -> tuple[str, ...]:
    """The schemes that stay in binary64, by their names in :data:`gpuwm.fp32_named.SCHEMES`: those the user names
    (:data:`KEEP_ENV`) and, in this process's own environment, those its run began so (:func:`carry_on`).

    A word that names none is refused: the run would go on in binary32 while its user reads it as a binary64 one."""
    from gpuwm.core import regional_speed
    from gpuwm.fp32_named import SCHEMES
    env = os.environ if environ is None else environ
    words = tuple(dict.fromkeys(env.get(KEEP_ENV, "").lower().replace(",", " ").split()))
    strange = [word for word in words if word not in SCHEMES]
    if strange:
        raise ValueError(f"{KEEP_ENV}={env[KEEP_ENV].strip()}: no scheme is called {', '.join(strange)}. It takes "
                         f"{', '.join(sorted(SCHEMES))}, with commas between them; {ENV}=0 keeps every kernel in 64 bits")
    if environ is None and env.get(ENV, "").strip().lower() not in regional_speed._TRUTHY:
        words = tuple(dict.fromkeys((*words, *_BEGUN)))
    return words


def _kept_kernels() -> frozenset:
    from gpuwm.fp32_named import SCHEMES
    return frozenset().union(*(SCHEMES[word].kernels for word in kept()))


def scheme_in_binary32(name: str) -> bool:
    """Whether this process computes the scheme ``name`` of :data:`gpuwm.fp32_named.SCHEMES` in binary32."""
    from gpuwm.fp32_named import SCHEMES
    return name in SCHEMES and active() and name not in kept()


def schemes_in_binary32(settings) -> list[str]:
    """Which of those schemes a run with these ``settings`` computes in binary32 in this process."""
    from gpuwm.fp32_named import SCHEMES
    return sorted(name for name, scheme in SCHEMES.items()
                  if settings.get(scheme.setting) == scheme.value and scheme_in_binary32(name))


def named(source: str) -> bool:
    """Whether every kernel of a unit is one that was measured in both widths (:mod:`gpuwm.fp32_named`), or that this
    process's program names (:func:`also_named`), and none is of a scheme the user keeps in binary64 (:func:`kept`)."""
    from gpuwm.fp32_named import BESIDE, MEASURED, NOT_LAUNCHED
    held = set(_ENTRY.findall(source))
    return (bool(held & (MEASURED | _ALSO)) and held <= MEASURED | BESIDE | NOT_LAUNCHED | _ALSO
            and not held & _kept_kernels())


def takes(kernel: str) -> bool:
    """Whether this process runs ``kernel`` in binary32: for a launcher that holds a text of its own for each width."""
    from gpuwm.fp32_named import BESIDE, MEASURED
    return active() and (kernel in (MEASURED | BESIDE | _ALSO) - _kept_kernels()
                         or os.environ.get(ENV, "").strip().lower() == EVERY_UNIT)


def _plain() -> bool:
    """Whether this process may leave the native words: not strict, not exact, and no adjoint is on them."""
    from gpuwm.core import regional_speed
    return not (regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict"
                or _HELD or regional_speed._adjoint_attached())


def _state() -> tuple:
    """What the form of a text depends on besides the text, its options and the code of the passes."""
    from gpuwm.cold_saturation import ENV as COLD
    return (active(), _plain(), os.environ.get(ENV, "").strip().lower(), os.environ.get(COLD, "").strip(),
            tuple(sorted(_ALSO)))


def source_for(source, options=()):
    """``source`` as this process compiles it: its binary32 form when :func:`active`, in every plain run the saturation
    fits its binary32 words hold (:mod:`gpuwm.cold_saturation`), and in every run its searches with one way out
    (:mod:`gpuwm.loop_exits`).

    THE COST THIS REMOVES.  Counted in a start of 200 x 160 x 49 with mp 30, the programs on disk: 324 calls, 15 MB of
    text, 2.3 s of processor time on a fast desktop, 1.0 s of it on the thread that steps; 0.1 s in all now.  A text is
    formed once in a process, and once on a machine (:func:`gpuwm.fp32_source_cache.formed`) for as long as the passes
    are the same.  A text that stays as it is written is given back itself, not an equal one: callers ask ``is``."""
    if not isinstance(source, str):
        return source
    asked = (source, tuple(map(str, options or ())), _state())
    text = _FORMED.get(asked, asked)
    if text is asked:
        text = _form(source, asked[1], asked[2])
        text = _FORMED[asked] = None if text == source else text
    return source if text is None else text


def _form(source: str, options: tuple, state: tuple) -> str:
    from gpuwm import fp32_source_cache as kept
    key = _key(source, options)
    with _LOCK:
        here = key in _CACHE        # formed in this process, or refused by the compiler: what stands there holds
    known = None if here else kept.formed(source, options, state)
    if known is not None:
        text, report, given = known
        with _LOCK:
            if report is not None:
                _REPORT[key] = report
            if given:
                _GIVEN[hashlib.sha256(text.encode("utf-8")).hexdigest()] = (source, key)
        return text
    _PASS.noted = False
    text = _passed(source, options)
    with _LOCK:
        report = _REPORT.get(key)
        given = _GIVEN.get(hashlib.sha256(text.encode("utf-8")).hexdigest()) == (source, key)
    if not here and not _PASS.noted:
        kept.keep_formed(source, options, state, text, report, given)
    return text


def _passed(source: str, options=()) -> str:
    text = _binary32_for(source, options)
    if any(option in KEEP_OPTIONS for option in (options or ())) or _BUILDS_A_TABLE in text:
        return text
    cold = one_test(cold_fits(text))
    if cold is not text:
        with _LOCK:                                 # a failed compile of the new text falls back as the first would
            given = _GIVEN.get(hashlib.sha256(text.encode("utf-8")).hexdigest())
            if given is not None:
                _GIVEN[hashlib.sha256(cold.encode("utf-8")).hexdigest()] = given
    return cold


def one_test(text: str) -> str:
    """``text`` with the melting-level search of the reflectivity in one test and the searches of the units an adjoint is
    built from ended by a flag (:mod:`gpuwm.loop_exits`): in every run, strict and exact too, since no value changes and the
    columns of a group can part on the card in any of them.  A search it cannot read is compiled as it is written, with a line
    that says so: the text may be another package's, and it ran before."""
    from gpuwm.loop_exits import one_test_exits, one_way_out
    if "melti" in text:
        try:
            text = one_test_exits(text)
        except ValueError as error:
            from gpuwm.core.regional_speed import note_slow_path
            _PASS.noted = True
            note_slow_path("loop exits", f"a melting-level search stays as it is written ({str(error)[:160]})")
    return one_way_out(text)


def cold_fits(text: str) -> str:
    """``text`` with the saturation fits a plain run takes (:mod:`gpuwm.cold_saturation`); in any other run as it is."""
    from gpuwm.cold_saturation import ENV as COLD, cold_saturation, holds_the_fit_about_0c
    if not holds_the_fit_about_0c(text) or not _plain() or os.environ.get(COLD, "").strip() == "0":
        return text
    try:
        return cold_saturation(text)
    except ValueError as error:
        from gpuwm.core.regional_speed import note_slow_path
        _PASS.noted = True
        note_slow_path("cold saturation", f"a saturation fit stays as WRF writes it ({str(error)[:160]})")
        return text


def _key(source: str, options=()) -> str:
    folders = [str(o) for o in (options or ()) if str(o).startswith(("-I", "--include-path"))]
    return hashlib.sha256("\0".join((source, *folders)).encode("utf-8")).hexdigest()


def _binary32_for(source: str, options=()) -> str:
    from gpuwm import fp32_source
    if fp32_source.MARKER in source or not active():
        return source
    if any(option in KEEP_OPTIONS for option in (options or ())) or _CUPY_OWN.search(source):
        return source
    if _BUILDS_A_TABLE in source or chooses_widths(source):
        return source
    if os.environ.get(ENV, "").strip().lower() != EVERY_UNIT and not named(source):
        return source
    key = _key(source, options)
    with _LOCK:
        found = _CACHE.get(key)
    if found is not None:
        return found
    try:
        from gpuwm import fp32_source_cache
        text, report = fp32_source_cache.rewrite(source, options or ())
    except (ValueError, IndexError, KeyError) as error:
        # a text this pass cannot turn into binary32 with the same meaning is compiled as it is written
        names = re.findall(r"__global__\s+void\s+(\w+)", source)
        from gpuwm.core.regional_speed import note_slow_path
        _PASS.noted = True
        note_slow_path(ENV, f"{', '.join(names[:3]) or 'a kernel'} stays in binary64 ({str(error)[:160]})")
        text, report = source, {"tricks_left": names[:1] or ["unnamed"]}
    with _LOCK:
        _CACHE[key] = text
        if text is not source or report.get("tricks_left"):
            _REPORT[key] = report
        if text is not source:
            _GIVEN[hashlib.sha256(text.encode("utf-8")).hexdigest()] = (source, key)
    return text


def as_written(text, error) -> str | None:
    """The source a binary32 ``text`` was made from, once its compile has failed with ``error``; None when the text is
    not this pass's or the failure is not the compiler's.

    THE BREAKAGE THIS PREVENTS: one kernel this pass gets wrong would end a forecast that runs well in binary64.  The
    run says which kernel it is, and its report lists it."""
    if type(error).__name__ != "CompileException" or not isinstance(text, str):
        return None
    with _LOCK:
        found = _GIVEN.pop(hashlib.sha256(text.encode("utf-8")).hexdigest(), None)
    if found is None:
        return None
    source, key = found
    names = re.findall(r"__global__\s+void\s+(\w+)", source)
    first = next((line.split("error:", 1)[1].strip() for line in str(error).splitlines() if "error:" in line), "")
    from gpuwm.core.regional_speed import note_slow_path
    note_slow_path(ENV, f"{', '.join(names[:3]) or 'a kernel'} stays in binary64 (its binary32 form does not compile: "
                        f"{first[:160]})")
    with _LOCK:
        _CACHE[key] = source
        _REPORT[key] = {"tricks_left": names[:1] or ["unnamed"]}
        _FORMED.clear()
    return source


def table_builder(name: str, defines=()):
    """The kernel module ``name`` as its table builder runs it: in binary64 on a default run, and the ordinary module
    in every other mode.  Never with CUDA's binary32 library, which moves a table as binary32 words do: a fast run that
    keeps its 64 bits (GPUWM_BINARY32=0) stopped on the Betts-Miller-Janjic table."""
    from gpuwm.core.kernels import _CAPTURED_FAST_LIBM, load_module, load_module_int_defines
    if active():
        defines = (*defines, TABLE_BUILD)
    token = _CAPTURED_FAST_LIBM.set(False)
    try:
        return load_module_int_defines(name, tuple(defines)) if defines else load_module(name)
    finally:
        _CAPTURED_FAST_LIBM.reset(token)


def record() -> dict:
    """What the run's report says: whether kernels were compiled in binary32, and how many units that changed."""
    with _LOCK:
        rows = list(_REPORT.values())
    return {"binary32_kernels": active(), **({"kept_in_binary64": list(kept())} if kept() else {}),
            "units_rewritten": sum(not row.get("tricks_left") for row in rows),
            "libm_replaced": sorted({name for row in rows for name in row.get("shims", ())}),
            "units_left_in_binary64": sorted({name for row in rows for name in row.get("tricks_left", ())})}


def install(compiler) -> None:
    """Pass CuPy's direct compile call through :func:`source_for` (the cached route is wrapped by gpuwm.numerics)."""
    import functools
    original = getattr(compiler, "compile_using_nvrtc", None)
    if original is None or getattr(original, "_gpuwm_binary32", False):
        return

    @functools.wraps(original)
    def direct(source, options=(), *args, **kwargs):
        return original(source_for(source, options), options, *args, **kwargs)
    direct._gpuwm_binary32 = True
    compiler.compile_using_nvrtc = direct
