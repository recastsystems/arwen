"""Severe weather fields computed on the card each step (``enable_severe_diagnostics``).

Rotation (UH25, UH03_NOW and the minima UH25_MIN, UH03_MIN, UH02_MIN), a derived 10 m gust (GUST10,
MAX_GUST10), lightning (LTG_LPI, LTG_RATE, LTG_MAX, LTG_JUMP), hail size (HAIL_DIAM_2D,
HAIL_DIAM_MAX) and the extremes of sea-level pressure (MSLP_MIN, MSLP_MAX).
Each has a name no other package writes; the maxima of 2-5 km helicity and of
vertical velocity stay with ``nwp_diagnostics = 1`` and those of the low layers with
``uh_layers = 1``. All five are made as WRF makes UP_HELI_MAX (:mod:`gpuwm.core.uh_diag`), its nine-point
smoother included, so UH25 is what this step adds to that maximum. Helicity is positive for the
cyclonic sense of the cell's own hemisphere, as there, and the minima, the same with the sign turned,
hold the anticyclonic updrafts of either hemisphere.

The gust is derived, not a wind of the model: the boundary layer's part is the formula of the maps'
10 m gust (rw-post ``group_e::gust``), and a downdraft that reaches the ground adds the wind of the
air it sinks from, by no more than three quarters of its own speed. It is never above the fastest
wind of the layers it comes from. Only the surface drag, virtual heat flux and ground virtual
potential temperature use a 5 by 5 neighbourhood. The wind and downdraft stay local.

Sea-level pressure starts from the lowest level's pressure on every grid; the maps' does on grids
finer than 2 km, and on coarser ones starts from the column's weight. It is reduced with the virtual
temperature 100 hPa higher at 6.5 K/km (:mod:`gpuwm.core.mslp`) at the end of every step. A pressure
is never 0, so 0 says that no step has counted yet: a step's value replaces a 0 and is never compared
with it. Over high ground the reduction swings with the temperature of the ground, and a low there
need not be a storm's.

Maxima cover the time since the last history write. They begin
``severe_diagnostics_start_minutes`` after a domain's cold start, because the first minutes of a
forecast hold the shock of the start, and a restart does not begin them again. Before that they
read 0, MAX_GUST10 the gust of the moment, and the history file says from when they count
(``SEVERE_DIAGNOSTICS_START_MINUTES``). The file at the start is written before any step: its gusts
are the maps' (:func:`fill_start`), its pressure extremes 0.

Off by default; nothing is allocated, launched or written then.
"""
from __future__ import annotations

import numpy as np

_MAX = " since last history output"
_UH = ", smoothed as UP_HELI_MAX"
_HIGH = "; over high ground it swings with the surface temperature; 0: no step counted yet"

#: Every plane the kernels write, those of severe_diagnostics_step in the order of its arguments:
#: slot -> (name, units, description)
HISTORY: dict[str, tuple[str, str, str]] = {
    "sv_uh25": ("UH25", "m2 s-2", "Updraft helicity 2-5 km AGL" + _UH),
    "sv_uh03": ("UH03_NOW", "m2 s-2", "Updraft helicity 0-3 km AGL" + _UH),
    "sv_uh25_min": ("UH25_MIN", "m2 s-2", "Minimum updraft helicity 2-5 km AGL" + _UH + "," + _MAX),
    "sv_uh03_min": ("UH03_MIN", "m2 s-2", "Minimum updraft helicity 0-3 km AGL" + _UH + "," + _MAX),
    "sv_uh02_min": ("UH02_MIN", "m2 s-2", "Minimum updraft helicity 0-2 km AGL" + _UH + "," + _MAX),
    "sv_gust10": ("GUST10", "m s-1", "Derived 10 m wind gust"),
    "sv_max_gust10": ("MAX_GUST10", "m s-1", "Maximum derived 10 m wind gust" + _MAX),
    "sv_ltg_lpi": ("LTG_LPI", "J kg-1", "Lightning potential index, 0 to -20 C"),
    "sv_ltg_rate": ("LTG_RATE", "km-2 min-1", "Lightning flash rate"),
    "sv_ltg_max": ("LTG_MAX", "km-2 min-1", "Maximum lightning flash rate" + _MAX),
    "sv_ltg_jump": ("LTG_JUMP", "1", "Largest lightning jump, in standard deviations," + _MAX),
    "sv_hail_diam_2d": ("HAIL_DIAM_2D", "mm", "Diameter of the largest hail in the column"),
    "sv_hail_diam_max": ("HAIL_DIAM_MAX", "mm", "Maximum diameter of the largest hail in the column" + _MAX),
    "sv_mslp_min": ("MSLP_MIN", "Pa", "Minimum sea-level pressure" + _MAX + _HIGH),
    "sv_mslp_max": ("MSLP_MAX", "Pa", "Maximum sea-level pressure" + _MAX + _HIGH),
}

#: The extremes of sea-level pressure, which a launch of their own folds.
PRESSURE_SLOTS: tuple[str, ...] = ("sv_mslp_min", "sv_mslp_max")

#: The mean and the variance LTG_JUMP is judged by: carried like the rest, written only to checkpoints.
FILTER_SLOTS: tuple[str, ...] = ("sv_ltg_ema", "sv_ltg_dvar")

#: Extremes, zeroed after every history write.
RESET_SLOTS: tuple[str, ...] = tuple(slot for slot, (_, _, text) in HISTORY.items() if _MAX in text)

NAMES: frozenset[str] = frozenset(name for name, _, _ in HISTORY.values())
PERSISTENT: tuple[str, ...] = (*HISTORY, *FILTER_SLOTS)
PERSISTENT_SET: frozenset[str] = frozenset(PERSISTENT)

#: Boundary-layer schemes (MYNN) whose own turbulence energy can exceed the surface estimate.
QKE_SCHEMES = (5, 6)

START_ATTRIBUTE = "SEVERE_DIAGNOSTICS_START_MINUTES"

#: Planes the step works in: the three layers' helicity before the smoother, which of them rise, and the two filter
#: planes as they stood before the step.
WORK_PLANES = 6


def active(cfg=None) -> bool:
    """Use the same configuration as checkpointing and memory admission."""
    return bool(getattr(cfg, "enable_severe_diagnostics", False))


def global_attrs(cfg) -> dict[str, np.float32]:
    """From when the maxima count, so that their zeros are not read as "no storm"."""
    return {START_ATTRIBUTE: np.float32(cfg.severe_diagnostics_start_minutes)} if active(cfg) else {}


def scratch_shapes(cfg) -> dict[str, tuple[int, int]]:
    """2D persistent planes allocated with DomainState when enabled; empty when off."""
    if not active(cfg):
        return {}
    plane = (int(cfg.ny), int(cfg.nx))
    return {slot: plane for slot in PERSISTENT}


def _work(state):
    """The step's work planes, at no memory of their own: the lowest levels of the vertical momentum tendency, which the
    last RK stage has consumed and the next step's first stage zeroes (restart.py lists it among the rebuilt arrays)."""
    if state.rw_t.shape[0] < WORK_PLANES:
        raise ValueError(f"enable_severe_diagnostics works in {WORK_PLANES} levels of the vertical momentum tendency and "
                         f"needs nz >= {WORK_PLANES - 1}; got nz = {state.rw_t.shape[0] - 1}")
    return state.rw_t[:WORK_PLANES]


def counting(state, cfg) -> bool:
    """Whether this step counts toward the maxima, by the model time since the domain's cold start."""
    since = float(state.elapsed_seconds) - float(getattr(state, "domain_start_offset", 0.0) or 0.0)
    return since + ran_before(cfg) >= 60.0 * float(cfg.severe_diagnostics_start_minutes)


def ran_before(cfg) -> float:
    """How long the forecast of this nest had run when its own clock began (``RunConfig.ran_before``); 0 for every ordinary run.

    THE BREAKAGE: a segment of a following child (``gpuwm downscale --follow``) starts its clock at 0
    and carries the segment before it on.  Counted from the segment's own start, the maxima of every
    segment held nothing for its first ``severe_diagnostics_start_minutes``, and a segment no longer
    than that (15 minutes by default) wrote zeros in every frame, a quiet map over a storm.
    It stood in this module, one number for the process, so of two following nests in one process each counted from the
    start of the one that began last, and the first to end set it to 0 for the other.  It goes with the configuration: a
    tile, a slab and the domain itself all ask :func:`counting` with that.
    """
    return float(getattr(cfg, "ran_before", 0.0) or 0.0)


#: Schemes with graupel or hail that gpuwm.core.hail.PSD_ROWS does not list: RCON and TEMPO hold
#: Thompson's graupel (TEMPO with its number and volume, except under GFS v17), the spectral bins and
#: NTU carry the number.
_STONES = {29: {"thompson": True}, 30: {"density_g": 400.0}, 56: {}, 900: {"thompson": True}}


def stones(state, cfg):
    """``(mass, number, volume)`` and ``(density, intercept, shape)`` of the category hail is sized from.

    Hail where the scheme has it, graupel else, in the scheme's own distribution. THE BREAKAGE THIS PREVENTS (28 Dec
    2026): every scheme without NSSL's hail was read as Thompson graupel of a guessed number, and a 3 km TEMPO run
    from HRRR showed hail above 20 mm in 13 % of its domain, where TEMPO's own number gives a few millimetres.
    """
    from gpuwm.core.hail import psd_parameters
    kind = "g" if getattr(state, "qh", None) is None else "h"
    row = psd_parameters(cfg) or _STONES.get(int(getattr(cfg, "mp_physics", 0) or 0), {})

    def first(*names):
        return next((getattr(state, name) for name in names if getattr(state, name, None) is not None), None)
    number = first("qn" + kind, "n" + kind)
    volume = first("qvol" + kind, "vol" + kind, "v" + kind)
    intercept = float(row.get("intercept" if kind == "g" else "intercept_h", 0.0))
    mass = first("q" + kind)
    if number is None and not intercept and not (kind == "g" and row.get("thompson")):
        mass = None  # neither a number nor an intercept: the scheme states no size
    return ((mass, number, volume),
            (float(row.get("density_" + kind, 500.0 if kind == "g" else 900.0)), intercept,
             int(row.get("alpha_" + kind, 0.0) == 1.0)))


def _ptr(arr) -> np.uint64:
    if arr is None:
        return np.uint64(0)
    return np.uint64(int(arr.data.ptr))


def helicity_columns(state, cfg, out, low=None) -> None:
    """The helicity of the completed step before the smoother, in the four planes ``out``; 0-1 km in ``low`` if given.

    1/dx in FP32, and the state's own winds, as UP_HELI_MAX takes them."""
    from gpuwm.core.kernels import get_kernel
    nx, ny, nz = int(cfg.nx), int(cfg.ny), int(cfg.nz)
    i32, f32, phb = np.int32, np.float32, state.phb
    get_kernel("severe_diagnostics", "severe_helicity_columns")(
        ((nx * ny + 127) // 128,), (128,), (
            state.u, state.v, state.w, state.php, phb, i32(phb.ndim == 3), state.msfu, state.msfv, state.ht,
            state.dn, state.dnw, state.fnm, state.fnp, f32(state.cf1), f32(state.cf2), f32(state.cf3),
            f32(1.0) / f32(cfg.dx), f32(1.0) / f32(cfg.dy), i32(nx), i32(ny), i32(nz), out, _ptr(low)))


def helicity_maxima(state, cfg, out, low, *targets) -> None:
    """Fold them into ``targets``: two windows of 2-5 km, then 0-1, 0-2 and 0-3 km, each may be None."""
    from gpuwm.core.kernels import get_kernel
    from gpuwm.core.uh_diag import own_hemisphere
    nx, ny = int(cfg.nx), int(cfg.ny)
    get_kernel("severe_diagnostics", "severe_helicity_maxima")(
        ((nx * ny + 127) // 128,), (128,), (
            out, _ptr(low), _ptr(state.f if own_hemisphere() else None), *map(_ptr, targets), np.int32(nx), np.int32(ny)))


def fold_pressure(state, planes, *, counted_only=False, file_t=None) -> None:
    """Fold the sea-level pressure of ``state`` into ``planes``, its least and its most value.

    ``counted_only``: only where a step has counted already (:func:`after_feedback`).
    ``file_t``: the T a strict file writes where it is not the state's own: dry theta less 300 K, which strict numerics
    holds as the base."""
    from gpuwm.core.kernels import get_kernel
    nz, ny, nx = state.p.shape
    i32, phb, thb = np.int32, state.phb, state.thb
    thp, moist = (state.thp, bool(getattr(state, "use_theta_m", 0))) if file_t is None else (file_t, False)
    get_kernel("severe_diagnostics", "severe_sea_level_pressure")(
        ((nx * ny + 127) // 128,), (128,), (
            state.p, state.php, phb, i32(phb.ndim == 3), thp, thb, i32(thb.ndim == 3),
            i32(moist), _ptr(getattr(state, "qv", None)),
            i32(nx), i32(ny), i32(nz), i32(counted_only), *planes))


def after_feedback(state) -> None:
    """Fold the pressure once more where a nest has written into its parent, which has made its own step already.

    THE BREAKAGE THIS PREVENTS: a file is written behind the feedback, and the pressure made from a parent's file lay
    outside its own extremes under the nest. A column the nest left alone gives its last value again and changes
    nothing. A parent in tiles is folded with its windows (nest_operands.fold_sea_level_pressure).

    A strict parent's file keeps the T of the end of its step beside vapour and heights from behind the feedback, and so
    does this fold: with the temperature from behind the feedback all cells under the nest lay outside."""
    planes = [state.existing_scratch(slot) for slot in PRESSURE_SLOTS]
    if all(plane is not None for plane in planes):
        # Not through gpuwm.io.wrfout: the preparation's own wheel carries this module and not the writer.
        from gpuwm import wrf_exact
        from gpuwm.state_serialization_contract import strict_history_t
        file_t = strict_history_t(state) if wrf_exact.ENABLED else None
        if file_t is not None:
            import cupy as cp
            file_t = cp.asarray(file_t)
        fold_pressure(state, planes, counted_only=True, file_t=file_t)


def update(state, cfg, helicity=None) -> None:
    """Compute this step's fields and fold the maxima: the helicity columns, then everything else.

    ``helicity``: the columns of this step where :mod:`gpuwm.core.uh_diag` has made them already."""
    if not active(cfg):
        return
    from gpuwm.core.kernels import get_kernel
    from gpuwm.core.uh_diag import own_hemisphere
    from tilestream.autoplan import is_periodic_x, is_periodic_y

    nx, ny, nz = int(cfg.nx), int(cfg.ny), int(cfg.nz)
    existing = getattr(state, "existing_scratch", None)
    planes = {}
    for slot in PERSISTENT:
        held = existing(slot) if existing is not None else None
        planes[slot] = state.scratch((ny, nx), slot) if held is None else held
    work = _work(state)
    before = [work[4], work[5]]
    for held, slot in zip(before, FILTER_SLOTS):
        held[...] = planes[slot]

    u, v, frame = state.u, state.v, (0.0, 0.0)
    if getattr(state, "_moving_frame_velocity", None):
        from gpuwm.moving_frame import ground_relative_winds
        u, v = ground_relative_winds(state)
        frame = state._moving_frame_velocity

    fields = getattr(getattr(state, "physics", None), "fields", None)
    surface = fields.get if isinstance(fields, dict) else (lambda name: None)
    phb, thb = state.phb, state.thb
    i32, f32 = np.int32, np.float32
    category, (density, intercept, shape) = stones(state, cfg)
    fold = counting(state, cfg)
    if helicity is None:
        helicity = work[:4]
        helicity_columns(state, cfg, helicity)
    get_kernel("severe_diagnostics", "severe_diagnostics_step")(
        ((nx + 31) // 32, (ny + 7) // 8), (32, 8), (
            u, v, state.w, state.php, phb, i32(phb.ndim == 3), state.thp, thb, i32(thb.ndim == 3),
            i32(bool(getattr(state, "use_theta_m", 0))), state.p, state.alt, state.ht,
            _ptr(getattr(state, "msft", None)), _ptr(getattr(state, "f", None)),
            *(_ptr(getattr(state, name, None))
              for name in ("qv", "qc", "qr", "qi", "qs", "qg", "qh")),
            *(_ptr(field) for field in category),
            *(_ptr(surface(name)) for name in ("u10", "v10", "ust", "t2", "q2", "hfx", "qfx")),
            _ptr(surface("qke") if int(getattr(cfg, "bl_pbl_physics", 0)) in QKE_SCHEMES else None),
            f32(density), f32(intercept), i32(shape),
            i32(nx), i32(ny), i32(nz), f32(1.0 / float(cfg.dx)), f32(1.0 / float(cfg.dy)), f32(float(cfg.dt)),
            f32(frame[0]), f32(frame[1]), i32(is_periodic_x(cfg)), i32(is_periodic_y(cfg)),
            i32(fold), i32(own_hemisphere()), helicity,
            *(plane for slot, plane in planes.items() if slot not in PRESSURE_SLOTS), *before))
    if fold:
        fold_pressure(state, [planes[slot] for slot in PRESSURE_SLOTS])


#: Columns whose start gust is made at once: a card can be nearly full at its first frame.
START_COLUMNS = 1 << 16


def _start_ground(rows, part, xp):
    """Area drag, ground theta_v and virtual heat flux for one output band, including real neighbours across cuts."""
    from gpuwm.ensemble import gust
    ny, nx = rows["U10"].shape
    lo, hi = max(0, part.start - 2), min(ny, part.stop + 2)
    core = slice(part.start - lo, part.stop - lo)

    def field(name):
        return xp.asarray(rows[name][lo:hi], dtype=xp.float64)

    def box(a):
        # Two short sums keep the order independent of the band's height.
        pad = xp.pad(a, ((0, 0), (2, 2)))
        along = sum(pad[:, i:i+nx] for i in range(5))
        pad = xp.pad(along, ((2, 2), (0, 0)))
        return sum(pad[i:i+hi-lo] for i in range(5))[core]

    speed2 = field("U10")**2 + field("V10")**2
    us = xp.sqrt(speed2[core] * box(field("UST")**2) / box(xp.maximum(speed2, .25)))
    q = xp.maximum(field("Q2"), 0)
    ps, t = field("PSFC"), field("T2")
    vf = (1 + gust.RV / gust.RD * q) / (1 + q)
    th = t * (gust.P0 / ps)**(gust.RD / gust.CP)
    rho = ps / (gust.RD * t * vf)
    flux = field("QFX") if rows["QFX"] is not None else field("LH") / gust.LV
    heat = (field("HFX") * vf / gust.CP + (gust.RV / gust.RD - 1) * th * flux) / rho
    count = box(xp.ones_like(ps))
    return us, box(th * vf) / count, box(heat) / count


def fill_start(frame, cfg) -> dict:
    """The gusts of a domain's first history frame, written before the first step has made any.

    THE BREAKAGE THIS PREVENTS (28 Dec 2026): GUST10 and MAX_GUST10 were 0 in the file at the start of every run, a
    calm over a 10 m wind of 15 m/s in the same file.

    Both use the map calculation (:mod:`gpuwm.ensemble.gust`) with the same area ground as the step, never below the
    10 m wind, or that wind where the frame lacks a row the gust needs. Only the frame gets them. Helicity, lightning
    and hail stay 0 until the first step.

    A later segment of a following child starts its clock at 0 too, but its first file is not the start of the
    forecast (:func:`ran_before`): it gets nothing here.
    """
    if ran_before(cfg) or any(name not in frame for name in ("GUST10", "MAX_GUST10", "U10", "V10")) or bool(frame["GUST10"].any()):
        return frame                                   # a resumed run brings the gusts of its last step
    import cupy as cp
    from gpuwm.ensemble import gust

    host = isinstance(frame["GUST10"], np.ndarray)
    made = cp.hypot(cp.asarray(frame["U10"], dtype=cp.float32), cp.asarray(frame["V10"], dtype=cp.float32))
    rows = {name: frame.get(name) for name in gust.INPUTS + gust.OPTIONAL}
    complete = all(rows[name] is not None for name in gust.INPUTS)
    # A written energy field may be constant within one band. Select it once on the full frame.
    tke, factor = gust.turbulence(rows) if complete else (None, 0.0)
    if complete and tke is None:
        rows.update(QKE=None, TKE_PBL=None)
        complete = gust._fluxes(rows)
    if complete:
        ny, nx = made.shape
        step = max(1, START_COLUMNS // nx)
        for top in range(0, ny, step):
            part = slice(top, min(top + step, ny))
            inputs = {}
            for name, value in rows.items():
                if value is None or np.ndim(value) == 1:
                    inputs[name] = value               # not in the frame, or one number per level
                else:
                    inputs[name] = value[..., slice(top, part.stop + (name == "V")), :]
            work = {spec.name: cp.empty(spec.shape, dtype=spec.dtype)
                    for spec in gust.memory_plan((part.stop - top, nx)).arrays}
            ground = _start_ground(rows, part, cp) if gust._fluxes(rows) else None
            energy = (tke[:, part, :] if tke is not None else None, factor)
            band = gust.diagnose(inputs, workspace=work, array_module=cp, ground=ground, scheme=energy)
            made[part] = cp.fmax(made[part], band)
    made = cp.asnumpy(made) if host else made
    return {**frame, "GUST10": made, "MAX_GUST10": made.copy()}


def at_start(state) -> bool:
    """Whether this domain has not taken its first step."""
    return float(state.elapsed_seconds) <= float(getattr(state, "domain_start_offset", 0.0) or 0.0)


def reset(state) -> None:
    """Zero the extremes after a durable history write; the filter planes stay.

    Works across resident, device-tiled, host-RAM tile-streamed, and ranked runs.
    """
    existing = getattr(state, "existing_scratch", None)
    if existing is None:
        return
    # Fast no-op when severe diagnostics were never allocated on this state.
    if existing(RESET_SLOTS[0]) is None and getattr(state, "_streamed_domain", None) is None:
        return
    from gpuwm.core.uh_diag import _zero_domain_slot
    for slot in RESET_SLOTS:
        _zero_domain_slot(state, slot)
