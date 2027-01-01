"""Which runs move the spectral bins in groups behind the stages (fast_sbm_transport.py), and what they hold for it.

No card and no dynamics here: the memory plan and the preparation read it too.
"""
from __future__ import annotations

import weakref
from contextlib import contextmanager

from gpuwm.core.fast_sbm_contract import BIN_SPECIES, EXTRA_SPECIES

#: Bins of a group, and what a step takes instead where the physics block holds more than it needs anyway (:func:`widest`): the fewer
#: launches, the less of the card waits for the last columns of one. 8, 24 and 32 bins: 22.8, 21.8 and 21.9 ms (RTX 5070 Ti, 200x160x49).
GROUP, WIDER = 8, (32, 24, 16)
#: Bins side by side in a group, and padding of its rows: a stencil's reach, on a cache line in the row's direction.
SIDE, ROWS, LEAD, TAIL, LINE = 4, 3, 8, 3, 32
#: Block of the last stage; its outer ring gives neighbours their scale only.
LAST_ROWS = 16
#: Rows and levels of a block of the first two stages: whole columns are too few blocks to keep a card busy to the end.
WALK_ROWS, WALK_LEVELS = 8, 8
#: One slot for a group's values, mixing rates and next values.
BUFFERS = "sbm_group_buffers"
#: Which blocks of 32 x 8 cells hold something of a pack of bins: at time t, after the first and after the second stage; in the block at
#: all and in its outer three columns and rows (kernels/fast_sbm_transport.cu, KINDS).
MARKS, KINDS = "sbm_group_marks", 5
#: What the mixing in real space under moist theta reads of time t, and where a step keeps it for the bins.
MIXED_WITH = (("alt", "sbm_group_alt"), ("qv0", "sbm_group_qv"), ("php0", "sbm_group_php"))
OTHERS = tuple(name for name in EXTRA_SPECIES if name not in BIN_SPECIES)

_STEPS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def buffers_shape(shape, bins: int = GROUP) -> tuple:
    """Words of the three group buffers."""
    nz, ny, nx = shape
    return (3, bins // SIDE, nz, ny + 2 * ROWS, -(-(LEAD + nx + TAIL) // LINE) * LINE * SIDE)


def blocks(shape) -> tuple:
    """Columns of blocks along x and y, and 64-bit words of one."""
    nz, ny, nx = shape
    return -(-nx // 32), -(-ny // 8), -(-nz // 64)


def marks_shape(shape, bins: int = GROUP) -> tuple:
    """32-bit words of the marks of a whole step."""
    across, along, words = blocks(shape)
    return (3, -(-len(BIN_SPECIES) // bins), bins // SIDE, along, across, KINDS, 2 * words)


def species(state) -> tuple:
    """What the stages move beside vapor, cloud and rain: without the bins while they wait."""
    return OTHERS if state in _STEPS else EXTRA_SPECIES


def waiting(state) -> bool:
    return state in _STEPS


def step_of(state):
    return _STEPS.get(state)


@contextmanager
def without_bins(state, step=None):
    """The stages in here leave the bins where they are; ``step`` takes them along behind."""
    _STEPS[state] = step
    try:
        yield step
    finally:
        _STEPS.pop(state, None)


def planned(cfg) -> bool:
    """Whether a run with these options moves its bins in groups; the state then holds no time-t copy of them."""
    if cfg.mp_physics != 30:
        return False
    from gpuwm.core import arwen_plus, dycore_fast
    from gpuwm.numerics import is_strict
    from gpuwm.wrf_exact import ENABLED
    return (not ENABLED and not is_strict() and cfg.specified and not cfg.nested and cfg.rk_ord == 3
            and cfg.spec_zone >= 1 and cfg.moist_adv_opt == cfg.scalar_adv_opt == 1 and cfg.dt >= 0
            and cfg.h_sca_adv_order == 5 and cfg.v_sca_adv_order in (3, 5)
            and min(cfg.nx, cfg.ny) >= 8 and not cfg.scalar_pblmix and not cfg.chem_sets and not cfg.dfi_opt
            and not cfg.obs_nudge_opt and not cfg.m_opt and cfg.cu_physics != 16
            and (arwen_plus.on("ARWEN_PLUS_SCALARS", cfg) or arwen_plus.moist_part("ARWEN_PLUS_SCALARS", cfg))
            and dycore_fast.advection_enabled() and (_real_space(cfg) or _coordinate(cfg)))


def _real_space(cfg) -> bool:
    """diff_opt = 2 on the launches that form their metrics once for every scalar."""
    from gpuwm.core import arwen_plus
    return cfg.diff_opt == 2 and cfg.km_opt == 4 and arwen_plus.on("ARWEN_PLUS_MIXING", cfg) and cfg.bl_pbl_physics != 0


def _coordinate(cfg) -> bool:
    """diff_opt = 1, with the sixth-order filter in the same launch or without one."""
    from gpuwm.core import arwen_plus
    return (cfg.diff_opt == 1 and cfg.km_opt == 4 and (cfg.diff_6th_opt <= 0 or (
        arwen_plus.moist_part("ARWEN_PLUS_MIXING", cfg) and cfg.diff_6th_opt == 2 and not cfg.diff_6th_slopeopt
        and cfg.diff_6th_form != "noaa_wrf39" and not cfg.moist_mix6_off and not cfg.rain_mix6_off)))


def saved_species(cfg) -> tuple:
    """The transported species that hold a time-t copy and a mixing rate of their own through a step."""
    return OTHERS if planned(cfg) else EXTRA_SPECIES


def scratch_slots(cfg, bins: int = GROUP) -> dict:
    """The work arrays of a step in groups, by slot."""
    if not planned(cfg):
        return {}
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    slots = {BUFFERS: buffers_shape((nz, ny, nx), bins), MARKS: marks_shape((nz, ny, nx), bins)}
    for stage in (1, 2):
        slots.update({f"sbm_group_ru_{stage}": (nz, ny, nx + 1), f"sbm_group_rv_{stage}": (nz, ny + 1, nx),
                      f"sbm_group_ww_{stage}": (nz + 1, ny, nx)})
    if cfg.diff_opt == 2 and cfg.use_theta_m:
        slots.update({slot: (nz + (name == "php0"), ny, nx) for name, slot in MIXED_WITH})
    return slots


def loan_bytes(cfg, bins: int = GROUP) -> int:
    """What a step in groups takes of the physics block."""
    from gpuwm.core.fast_sbm_room import loan_bytes as total
    return total(scratch_slots(cfg, bins).values())


def widest(cfg, room: int) -> int:
    """Bins of a group for a step that finds ``room`` bytes there already."""
    return next((bins for bins in WIDER if loan_bytes(cfg, bins) <= room), GROUP)
