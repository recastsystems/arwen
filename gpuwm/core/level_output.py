"""Resident native PLD/ZLD driver; no device reads in the step seam."""
from __future__ import annotations
import math
import numpy as np
from gpuwm.correct_mode import STRICT
from gpuwm.level_output_config import active, alarm_rings


def scratch_shapes(cfg):
    if not active(cfg):
        return {}
    m = (cfg.nz, cfg.ny, cfg.nx)
    w = (cfg.nz+1, cfg.ny, cfg.nx)
    shapes = dict(level_theta=m, level_pressure=m, level_pw=w, level_phb=w,
                  level_zero=m, level_pressure_bounds=(2, cfg.ny, cfg.nx))
    if cfg.p_lev_diags:
        shapes.update(level_press_targets=(len(cfg.press_levels),),
                      level_pl=(8, len(cfg.press_levels), cfg.ny, cfg.nx))
    if cfg.z_lev_diags:
        shapes.update(level_z_targets=(len(cfg.z_levels),),
                      level_zl=(9, len(cfg.z_levels), cfg.ny, cfg.nx))
    return shapes


def initialize(state, cfg):
    if not active(cfg):
        return
    from gpuwm.core.state import _array_module_for
    for name, shape in scratch_shapes(cfg).items():
        state.scratch(shape, name)
    # The target's own array module: a prepared-cache restore builds a host
    # (NumPy) setup state, and a CuPy right-hand side cannot be stored into
    # it ("Implicit conversion to a NumPy array is not allowed").
    for flag, slot, levels in ((cfg.p_lev_diags, 'level_press_targets', cfg.press_levels),
                               (cfg.z_lev_diags, 'level_z_targets', cfg.z_levels)):
        if flag:
            target = state.existing_scratch(slot)
            target[...] = _array_module_for(target).asarray(levels, dtype=np.float32)


def capture_atmosphere(state, cfg, atmosphere):
    """Hydrostatic pressures held from phy_prep, as native diagnostics read."""
    from gpuwm.core.domain_step import domain_elapsed
    if 'p' not in _due(cfg, domain_elapsed(state) + cfg.dt):
        return
    s = state.existing_scratch
    from gpuwm.core.kernels import get_kernel
    n = cfg.nx*cfg.ny
    get_kernel('level_diagnostics', 'level_capture_pressure')(((n+127)//128,), (128,),
        (atmosphere['pressure'], atmosphere['p_interface'], s('level_pressure'),
         s('level_pw'), s('level_pressure_bounds'), np.int32(cfg.nz), np.int32(n)))


def _written_on(cfg, stream, seconds):
    """Whether the stream writes the step that ends at ``seconds`` (a step early or late within 1 ms counts)."""
    begin = getattr(cfg, f'auxhist{stream}_begin_s')
    return alarm_rings(seconds-cfg.dt-1e-3, seconds+1e-3, begin, getattr(cfg, f'auxhist{stream}_interval_s'))


def _due(cfg, seconds, *, initial=False):
    """The level sets the step that ends at ``seconds`` computes.

    WRF computes them where NINT(seconds) is a whole number of intervals and
    writes them on the first step at or after the stream's alarm.  THE
    BREAKAGE: with a 7 or 18 s step on a 600 s stream, or a stream that begins
    between two intervals, the two are different steps, and the files held the
    levels of an earlier time, often of the start, under the new time's name.
    Levels are therefore computed on the written step too; an exact run
    (GPUWM_WRF_EXACT=1) keeps WRF's steps, as does a namelist whose
    calculation interval differs from its stream's.
    """
    due = []
    for prefix, stream in (('p', 23), ('z', 22)):
        if not getattr(cfg, prefix+'_lev_diags'):
            continue
        interval = (getattr(cfg, prefix+'_lev_interval_s')
                    or getattr(cfg, f'auxhist{stream}_interval_s'))
        written = (not STRICT and interval == getattr(cfg, f'auxhist{stream}_interval_s')
                   and _written_on(cfg, stream, seconds))
        if initial or cfg.use_adaptive_time_step or written or (
                int(math.floor(seconds+.5)) % int(math.floor(interval+.5)) == 0):
            due.append(prefix)
    return due


def compute(state, cfg, seconds, *, initial=False):
    from gpuwm.core.level_diagnostics import LevelInputs, pressure_levels, height_levels
    due = _due(cfg, seconds, initial=initial)
    if not due:
        return
    s = state.existing_scratch
    s('level_phb')[...] = (state.phb[:, None, None] if state.phb.ndim == 1 else state.phb)
    if not initial:
        # diagnostics_driver calls update_phys_fields first. Its dry
        # theta is the final state, while P_HYD still comes from phy_prep.
        s('level_theta')[...] = state.total_theta() - np.float32(300.)
    inputs = LevelInputs(state.u, state.v, s('level_theta'),
        state.qv if state.qv is not None else s('level_zero'),
        state.php, s('level_phb'), state.p, s('level_zero'))
    for prefix in due:
        if prefix == 'p':
            pressure_levels(inputs, s('level_pressure'), s('level_pw'),
                s('level_press_targets'), s('level_pl'),
                pressure_kind=cfg.use_tot_or_hyd_p, extrapolate=cfg.extrap_below_grnd,
                missing=cfg.p_lev_missing, bounds=s('level_pressure_bounds'))
        else:
            height_levels(inputs, state.ht, s('level_z_targets'), s('level_zl'),
                          missing=cfg.z_lev_missing)


def reference_constants(cfg, metadata):
    """(P00, T00, TLP) as float32: the input file's when its frame carries
    them, else the base state the run is built on: WRF's Registry defaults
    base_pres = 1e5 Pa and base_lapse = 50 K with the run's base_temp, the
    values gpuwm.core.grid builds the base state from.  A ``gpuwm go``
    preparation and every nest have no input-file frame.  THE BREAKAGE:
    p_lev_diags or z_lev_diags on a real-data ``gpuwm go`` case stopped
    before step 1 with 'requires input reference constant P00'."""
    defaults = {'P00': 100000.0, 'T00': float(cfg.base_temp), 'TLP': 50.0}
    return [np.float32(np.asarray(metadata[name]).reshape(-1)[0]) if name in metadata
            else np.float32(defaults[name]) for name in ('P00', 'T00', 'TLP')]


def initial_diagnostics(state, cfg, metadata):
    """start_em initializes p_hyd from total P, then recurs upward for PW.

    Returns None where the levels stand in the state's own scratch, and the
    arrays themselves for a domain that steps in tiles out of main memory.
    """
    if getattr(state, '_streamed_domain', None) is not None or isinstance(state.p, np.ndarray):
        return first_levels_in_bands(state, cfg, metadata)
    from gpuwm.core.kernels import get_kernel
    from gpuwm.core.ieva import theta_minus_t0
    s = state.existing_scratch
    s('level_theta')[...] = theta_minus_t0(state)
    s('level_pressure')[...] = state.p
    s('level_phb')[...] = (state.phb[:, None, None] if state.phb.ndim == 1 else state.phb)
    # These are the actual file's reference-profile constants, not a new
    # case-specific reference profile. Prepared non-file inputs supply their
    # own constants through the same metadata frame.
    constants = reference_constants(cfg, metadata)
    n = cfg.nx*cfg.ny
    get_kernel('level_diagnostics', 'level_initial_pressure')(((n+127)//128,), (128,),
        (state.p, state.pb, state.ht, state.c3f, state.c4f, s('level_pw'), s('level_pressure_bounds'),
         *constants, np.float32(state.p_top), np.int32(cfg.nz), np.int32(n),
         np.int32(state.pb.ndim == 3)))
    compute(state, cfg, 0., initial=True)


_START_FIELDS = ('u', 'v', 'thp', 'qv', 'php', 'p')
_START_SETUP = ('thb', 'phb', 'pb', 'ht', 'c3f', 'c4f')


def _levels_of_band(state, cfg, metadata, fields):
    """The first levels of whole rows whose ``fields`` are handed over, computed on the card."""
    from types import SimpleNamespace
    import cupy as cp
    held = {name: cp.zeros(shape, dtype=cp.float32) for name, shape in scratch_shapes(cfg).items()}
    for flag, slot, levels in ((cfg.p_lev_diags, 'level_press_targets', cfg.press_levels),
                               (cfg.z_lev_diags, 'level_z_targets', cfg.z_levels)):
        if flag:
            held[slot][...] = cp.asarray(levels, dtype=np.float32)
    band = SimpleNamespace(**{name: None if value is None else cp.ascontiguousarray(cp.asarray(value))
                              for name, value in fields.items()},
                           p_top=state.p_top, existing_scratch=held.get)
    initial_diagnostics(band, cfg, metadata)
    return {name: cp.asnumpy(held[name]) for name in ('level_pl', 'level_zl') if name in held}


def first_levels_in_bands(state, cfg, metadata, *, rows=None):
    """The levels of the start of a domain held in main memory, some rows at a time.

    Every column stands alone and the winds need one row more, so the bands
    together are the whole domain's word for word.  THE BREAKAGE: the kernel
    was handed the addresses of main memory, and a run in tiles with
    p_lev_diags or z_lev_diags stopped before its first step with
    CUDA_ERROR_ILLEGAL_ADDRESS.
    """
    from dataclasses import replace
    from gpuwm.config import piece_of
    from gpuwm.core.streaming import domain_field
    whole = {**{name: domain_field(state, name) for name in _START_FIELDS},
             **{name: domain_field(state, name, setup=True) for name in _START_SETUP}}
    if rows is None:        # about a quarter of a GiB on the card at a time
        rows = max(1, 2**28 // (16*4*(cfg.nz+1)*(cfg.nx+1)))
    out = {}
    for first in range(0, cfg.ny, rows):
        last = min(first+rows, cfg.ny)
        band = {name: value if value is None or value.ndim < 2 else
                value[..., first:last+(name == 'v'), :] for name, value in whole.items()}
        for name, part in _levels_of_band(state, piece_of(cfg, ny=last-first), metadata, band).items():
            if name not in out:
                out[name] = np.empty((*part.shape[:-2], cfg.ny, part.shape[-1]), np.float32)
            out[name][..., first:last, :] = part
    return out


def device_fields(state, cfg, prefix, *, held=None):
    """One stream's fields: from ``held`` (:func:`initial_diagnostics`), the domain's store, or its scratch."""
    from gpuwm.core.level_diagnostics import FIELDS
    stream = getattr(state, '_streamed_domain', None)
    if held is not None:
        stream, s = held, held.__getitem__
    elif stream is not None:
        from gpuwm.core.streaming import domain_field       # lands the last window's fields first
        s = lambda name: domain_field(state, 'scratch/'+name)
    else:
        s = state.existing_scratch
    suffix = 'PL' if prefix == 'p' else 'ZL'
    names = FIELDS if prefix == 'p' else (*FIELDS, 'P')
    out = s('level_pl' if prefix == 'p' else 'level_zl')
    result = {name+'_'+suffix: out[i] for i, name in enumerate(names)}
    result['P_PL' if prefix == 'p' else 'Z_ZL'] = (
        s('level_press_targets' if prefix == 'p' else 'level_z_targets')
        if stream is None else np.asarray(
            cfg.press_levels if prefix == 'p' else cfg.z_levels,
            dtype=np.float32))
    return result
