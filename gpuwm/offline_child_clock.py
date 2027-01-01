"""The variable step of a downscaled child whose own file says ``use_adaptive_time_step = true``.

A child is the root of its own run, so its step is chosen as an ordinary run's is: once per step, from the Courant
numbers of the step before, by :class:`gpuwm.core.adaptive_clock.AdaptiveClockDriver`.  The step lands on every history
file, checkpoint, physics call and boundary record, and on the end.

MARKS.  The child's loop keeps its dates as whole numbers of steps.  Under the variable step they are whole numbers of
clock marks instead, a hundredth of a second or a whole part of it (WRF rounds every variable step to hundredths), and a
step's number is the mark it ends on.  A date is then met by the same comparison as under a fixed step.

THE CLOCK AFTER A STOP OR A MOVE.  How many steps were taken, how long the last one was and what the controller
remembers cannot be worked out from the time; the checkpoint holds them, as an ordinary run's does.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
import math
from types import SimpleNamespace

import numpy as np


def mark_seconds(cfg) -> Fraction | None:
    """The unit this child's dates are counted in, or ``None`` when that is its own fixed step."""
    if not getattr(cfg, "use_adaptive_time_step", False):
        return None
    from gpuwm.core.clock import _ADAPTIVE_TICK_DEN

    dates = (cfg.dt, cfg.run_seconds, cfg.output_interval_s, getattr(cfg, "restart_interval_s", 0.0) or 0.0)
    return Fraction(1, math.lcm(_ADAPTIVE_TICK_DEN, *(
        Fraction(value).limit_denominator(1_000_000).denominator for value in dates)))


def mark_at(ticks: int, count_ticks: int):
    """The mark ``ticks`` stands on; a boundary record, and so a step's end, may lie between two."""
    whole, rest = divmod(int(ticks), int(count_ticks))
    return Fraction(int(ticks), int(count_ticks)) if rest else whole


def calendars(cfg, dt: Fraction, step_ticks: int, tick_den: int) -> dict:
    """The exact deadlines of radiation, cumulus, and surface and boundary layer, as the ordinary run's clock has them."""
    from gpuwm.core.clock import _physics_calendar
    from gpuwm.core.physics import _physics_interval_steps
    from gpuwm.config import radiation_enabled

    rows = {}
    if radiation_enabled(cfg):
        rows["radt"] = cfg.radt if cfg.radt > 0.0 else cfg.radt_minutes
    if cfg.cu_physics:
        rows["cudt"] = cfg.cudt_minutes
    if cfg.bl_pbl_physics or cfg.sf_sfclay_physics or cfg.sf_surface_physics:
        rows["bldt"] = cfg.bldt
    made = {}
    for label, minutes in rows.items():
        ticks, steps = _physics_calendar(label, minutes, dt, step_ticks, tick_den, int(cfg.grid_id), float(cfg.dt),
                                         _physics_interval_steps, adaptive=True)
        made.update({f"{label}_ticks": ticks, {"radt": "stepra", "cudt": "stepcu", "bldt": "stepbl"}[label]: steps})
    return made


def box_map_factor(frame_path, placement) -> float:
    """The largest map factor under the child, from its parent's file: the child's tiles are planned before it exists.

    A map factor is smooth, so the child's own differs from its parent's by far less than the thousandth added here.
    """
    from gpuwm import netcdf_bridge
    from gpuwm.core.adaptive_clock import maximum_map_factor

    i, j = int(placement.i_parent_start) - 1, int(placement.j_parent_start) - 1
    ratio = int(placement.parent_grid_ratio)
    nx, ny = int(placement.child_nx) // ratio + 1, int(placement.child_ny) // ratio + 1
    with netcdf_bridge.open_dataset(frame_path) as frame:
        window = np.s_[0, max(j - 1, 0):j + ny + 1, max(i - 1, 0):i + nx + 1]
        faces = {name: np.asarray(frame.variables[source][window], dtype=np.float32)
                 for name, source in (("msfu", "MAPFAC_U"), ("msfv", "MAPFAC_V"))}
    return 1.001 * float(maximum_map_factor(geography=faces))


def tiles_for_the_step(options, cfg, frame_path, placement):
    """The child's tile options with the map factor a variable step's halo is planned at; the same ones otherwise.

    A halo planned at a map factor of one is too narrow for the sound steps the child's own ground asks for, and its
    tiles were then refused after the parent's files had been read.
    """
    if not options.enabled or mark_seconds(cfg) is None:
        return options
    return replace(options, acoustic_map_factor=box_map_factor(frame_path, placement))


class ParentWinds:
    """The winds and heights of the parent's files under the child: its start and its edges, and the best word there is
    on the weather it will make.  One file is held at a time."""

    kind = "parent history"

    def __init__(self, frames, placement, start_time):
        self.source, self._jet = "the parent's files", None
        self._frames, self._start = tuple(frames), start_time
        i, j = int(placement.i_parent_start) - 1, int(placement.j_parent_start) - 1
        ratio = int(placement.parent_grid_ratio)
        nx, ny = -(-int(placement.child_nx) // ratio), -(-int(placement.child_ny) // ratio)
        self._rows, self._cols = (j, j + ny), (i, i + nx)

    def _read(self, dataset, name, *, rows=0, cols=0):
        window = np.s_[0, ..., self._rows[0]:self._rows[1] + rows, self._cols[0]:self._cols[1] + cols]
        return np.asarray(dataset.variables[name][window], dtype=np.float32)

    def terrain(self):
        from gpuwm import netcdf_bridge
        with netcdf_bridge.open_dataset(self._frames[0].path) as dataset:
            return self._read(dataset, "HGT")

    def strongest(self, crest_height):
        from gpuwm import netcdf_bridge
        from gpuwm.terrain_clock import StartWinds

        best = None
        for frame in self._frames:
            with netcdf_bridge.open_dataset(frame.path) as dataset:
                winds = StartWinds.from_fields(
                    self.source, self._read(dataset, "U", cols=1), self._read(dataset, "V", rows=1),
                    self._read(dataset, "PH"), self._read(dataset, "PHB"))
            jet, found = winds.jet(), winds.strongest(crest_height)
            self._jet = max(jet, self._jet or 0.0)
            if found is not None and (best is None or found[0] > best[0]):
                minutes = (frame.valid_time - self._start).total_seconds() / 60.0
                best = (found[0], found[1], "start" if minutes <= 0 else f"+{minutes:g} min")
        return best

    def jet(self):
        """The largest ``|u| + |v|`` of the files :meth:`strongest` has read."""
        return self._jet


def clock_on_the_ground(cfg, acoustic, contract, placement, *, geography=None, asked=None):
    """``(cfg, adaptations)``: the variable step of a child held to what its ground and wind allow.

    The rule every prepared door applies to its domains (:mod:`gpuwm.terrain_clock`).  THE BREAKAGE: a child's variable
    step had WRF's bounds or the longer ones of its file and nothing over steep ground.  The wind is the parent's in each
    file the child reads; the ground is the parent's under the child (:func:`gpuwm.offline_child.child_terrain_reading`),
    and in the run then the child's own where that is steeper (``geography``, with the settings ``asked`` for before the
    first reading): the dates are counted by then, so ``dt`` stays.  A child on a fixed step is left as it is.
    """
    if mark_seconds(cfg) is None:
        return cfg, ()
    from datetime import timedelta

    from gpuwm.acoustic_adaptation import readings_from_static
    from gpuwm.core.model import ADAPTIVE_POLICY_RUN_FIELDS
    from gpuwm.experiment import experiment_from_run_config
    from gpuwm.offline_child import _warn_resolution_once
    from gpuwm.explain import tell
    from gpuwm.terrain_clock import _WHY, adapt_experiment_clock, crest_heights, tree_crest_winds

    grid_id, steps = int(cfg.grid_id), {"dt": cfg.dt, "time_step_sound": cfg.time_step_sound}
    if geography is not None:
        run = replace(cfg, **{name: getattr(asked, name) for name in ADAPTIVE_POLICY_RUN_FIELDS})
        own = readings_from_static(experiment_from_run_config(run, contract.start_time), {grid_id: geography.fields})
        slope = float(own[grid_id].slope) if grid_id in own else 0.0
        if slope <= float(acoustic.reading.slope):
            return cfg, ()
        cfg = run
    exp = experiment_from_run_config(cfg, contract.start_time)
    end = contract.start_time + timedelta(seconds=float(cfg.run_seconds))
    frames = [frame for before, frame in zip((None, *contract.frames), contract.frames)
              if before is None or before.valid_time < end]
    winds = ParentWinds(frames, placement, contract.start_time)
    if geography is None:
        slope, ground = float(acoustic.reading.slope), winds.terrain()
    else:
        ground = geography.terrain
    found = tree_crest_winds(exp, crest_heights({grid_id: ground}), {grid_id: [winds]})
    say = lambda sentence: _warn_resolution_once(sentence, why=_WHY)
    held, adaptations = adapt_experiment_clock(
        exp, {grid_id: slope}, found, announce=say, caution=say, record=tell,
        local=({grid_id: "a downscaled child's wind is read from its parent's files"}
               if str(getattr(cfg, "terrain_clock", "")) == "local_face" else None))
    run = held.domains[0].run
    return (run if geography is None else replace(run, **steps)), adaptations


def clock_block(clock) -> dict:
    """What a checkpoint keeps of a variable clock beside the time, under the ordinary checkpoint's names."""
    return {"adaptive_clock": {
                "step_ticks": int(clock.step_ticks), "tick_den": int(clock.tick_den),
                "dt_fp32_bits": int(np.float32(clock.dt_fp32).view(np.uint32)),
                "step_count": int(clock.step_count), "controller": clock.adaptive_state},
            "dtbc_fp32_bits": int(np.float32(clock.dtbc_fp32).view(np.uint32))}


def set_clock(clock, ticks: int, header) -> None:
    """Put a fresh clock where the checkpoint ``header`` left a variable one."""
    from gpuwm.offline_child import OfflineChildContractError

    kept = (header or {}).get("adaptive_clock")
    if kept is None:
        raise OfflineChildContractError(
            "the checkpoint does not say how the child's variable clock stood, so the step after it cannot be the one "
            "an unbroken run takes; it was written by a child on a fixed step.  Continue it with "
            "--clock fixed (use_adaptive_time_step = false in a child file), as it ran")
    if clock.ticks or clock.step_count:
        raise ValueError("set_clock needs a clock at the child's start")
    clock.ticks = int(ticks)
    clock.step_count = int(kept["step_count"])
    clock.step_ticks = int(Fraction(int(kept["step_ticks"]), int(kept["tick_den"])) * clock.tick_den)
    clock.dt_fp32 = np.uint32(kept["dt_fp32_bits"]).view(np.float32)
    clock.adaptive_state = kept["controller"]
    clock.dtbc_fp32 = np.uint32(header["dtbc_fp32_bits"]).view(np.float32)


@dataclass(frozen=True)
class _Domain:
    grid_id: int
    run: object
    parent_time_step_ratio: int = 1


class LiveSteps:
    """The steps of one child on its variable clock, one after the other."""

    def __init__(self, clock, child, cfg, stepper, *, unit: Fraction, dates=()):
        from gpuwm.core.adaptive_clock import AdaptiveClockDriver
        from gpuwm.core.dycore import enable_wrf_cfl_recording, reset_wrf_cfl_recording, take_adaptive_cfl
        from gpuwm.core.multihost import cfl_source
        from gpuwm.core.streaming import is_streaming

        # A segment before this one, in the same process, left the Courant numbers of a grid of the same number.
        reset_wrf_cfl_recording()
        enable_wrf_cfl_recording()
        self.clock, self.unit = clock, unit
        self._ticks = int(unit * clock.tick_den)
        self._dates = sorted(int(date) * self._ticks for date in dates)
        self._begun = clock.step_count
        self._start = clock.ticks
        node = self._node = SimpleNamespace(
            cfg=_Domain(int(cfg.grid_id), cfg), clock=clock, state=child, children=(), parent=None)
        tiles = stepper if is_streaming(stepper) else None
        self._driver = AdaptiveClockDriver(
            SimpleNamespace(root=node, node=lambda grid_id: node), cfl_source=cfl_source(take_adaptive_cfl),
            tick_den=clock.tick_den,
            carrier_source=lambda grid_id: None if tiles is None else tiles.carrier_provenance(),
            map_factor_source=lambda grid_id: None if tiles is None else tiles.maximum_map_factor(),
            deadline_source=self._next_date)

    def _next_date(self, clocks):
        return next((date for date in self._dates if date > self.clock.ticks), None)

    @property
    def cfg(self):
        """The child's configuration with the step now taken."""
        return self._node.cfg.run

    def numbers(self):
        """The mark each step ends on, its length set on the clock and in :attr:`cfg` before it is given out."""
        while self.clock.ticks < self.clock.run_ticks:
            self._start = self.clock.ticks
            self._driver(self.clock.step_count, {self._node.cfg.grid_id: self.clock})
            self._driver.before_step(self._node.cfg.grid_id)
            yield mark_at(self.clock.ticks + self.clock.step_ticks, self._ticks)

    def passes(self, every: int) -> bool:
        """Whether the step now taken reaches or passes a whole number of ``every`` marks."""
        every *= self._ticks
        return (self._start + self.clock.step_ticks) // every > self._start // every

    def told(self, mark) -> int:
        """The number of the step ending at ``mark`` as a reader counts: from this run's start, the future estimated."""
        taken = self.clock.step_count - self._begun
        left = mark * self._ticks - self.clock.ticks
        return taken if left <= 0 else taken + math.ceil(Fraction(left) / int(self.clock.step_ticks))

    def close(self) -> None:
        from gpuwm.core.dycore import reset_wrf_cfl_recording
        reset_wrf_cfl_recording()


__all__ = ["LiveSteps", "ParentWinds", "box_map_factor", "calendars", "clock_block", "clock_on_the_ground", "mark_at",
           "mark_seconds", "set_clock", "tiles_for_the_step"]
