"""The files one stepped domain writes beside its history.

Station time series (``tslist``), pressure and height levels (``p_lev_diags``,
``z_lev_diags``: auxhist23 and 22) and WRF's own streams of extremes and means
(``output_diagnostics``, ``mean_diag``, ``diurnal_diag``: auxhist3, 5 and 6).
The domain tree's executor writes them from inside its schedule. The two loops
that step one domain by themselves, ``gpuwm run`` of a single domain on a fixed
step and the child of ``gpuwm downscale``, write them through
:class:`SideFiles`, with the same writers, and the forecast is the same word
for word with and without them.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
from types import SimpleNamespace


def writes_stations(cfg) -> bool:
    from gpuwm.core.tslist import enabled
    return bool(enabled(cfg))


def writes_levels(cfg) -> bool:
    return bool(getattr(cfg, "p_lev_diags", 0) or getattr(cfg, "z_lev_diags", 0))


def writes_means(cfg) -> bool:
    return bool(getattr(cfg, "mean_diag", 0) or getattr(cfg, "diurnal_diag", 0)
                or getattr(cfg, "output_diagnostics", 0) and getattr(cfg, "auxhist3_interval", 0))


class LoopClock:
    """The time a loop without a ``DomainClock`` has reached, as these writers read one."""

    def __init__(self, step, done=0):
        step = Fraction(step).limit_denominator(1_000_000)
        self.tick_den, self.step_ticks = step.denominator, step.numerator
        self.ticks = int(done) * self.step_ticks

    @property
    def elapsed_seconds(self):
        return self.ticks / self.tick_den

    def advance(self):
        self.ticks += self.step_ticks


class SideFiles:
    """The files of one domain. ``begin_step`` and ``end_step`` stand on both sides of each step, before the clock
    moves on; ``bind`` names the state and the stepper of the steps to come.
    """

    def __init__(self, cfg, state, clock, outdir, start_time, *, grid, attrs, metadata, restored=False, title=""):
        self.outdir, self.start, self.clock = Path(outdir), start_time, clock
        self.stations, gid = writes_stations(cfg), int(cfg.grid_id)
        self.node = SimpleNamespace(cfg=SimpleNamespace(run=cfg, grid_id=gid), state=state,
                                    grid=grid() if self.stations else None, clock=clock)
        self.stepper = self._levels = self._stations = self._means = None
        self._resume = getattr(state, "_tslist_resume", None)
        if writes_levels(cfg):
            from gpuwm.io.level_output import LevelOutputWriters
            self._levels = LevelOutputWriters(SimpleNamespace(
                model=SimpleNamespace(walk_parent_first=lambda: (self.node,), node=lambda _: self.node),
                _metadata_by_grid_id={gid: metadata}, _writers={gid: SimpleNamespace(global_attrs=attrs)}, title=title,
                start_time=start_time, output_dir=self.outdir), restored_checkpoint=bool(restored))
        if writes_means(cfg):
            from gpuwm.io.wrfout import AsyncDomainWrfoutWriter
            from gpuwm.config import soil_layer_count
            self._means = SimpleNamespace(
                start_time=start_time, output_dir=self.outdir, _published_paths=set(),
                _fixed_words=lambda node: metadata, _writers={gid: AsyncDomainWrfoutWriter(
                    nx=cfg.nx, ny=cfg.ny, nz=cfg.nz, dx=cfg.dx, dy=cfg.dy, title=title, global_attrs=attrs,
                    soil_layers=soil_layer_count(cfg), grid_id=gid)})
            if not restored:
                self._submit_means(clock.ticks, initial=True)

    @classmethod
    def of(cls, cfg, *args, **kwargs):
        """This domain's files, or None for one that writes none of them."""
        if not (writes_stations(cfg) or writes_levels(cfg) or writes_means(cfg)):
            return None
        kwargs.update({name: kwargs[name]() for name in ("attrs", "metadata") if callable(kwargs[name])})
        return cls(cfg, *args, **kwargs)

    def bind(self, state, stepper):
        from gpuwm.core import streaming
        self.node.state = state
        self.stepper = stepper if streaming.is_streaming(stepper) else None
        if self.stations:
            from gpuwm.core.tslist import attach
            kept = None if self.stepper is None else self.stepper._nest_archive_state()     # what a checkpoint asks
            if state._tslist_resume is None:
                state._tslist_resume = self._resume or getattr(kept, "_tslist_resume", None)
            self._stations = attach(self.node, self.outdir, self.start.strftime("%Y-%m-%d_%H:%M:%S"),
                                    streamed=self.stepper)
            if kept is not None:
                kept._tslist_output = self._stations

    def begin_step(self):
        if self._stations is not None:
            self._stations.prepare(self.clock)

    def end_step(self):
        """After the solve, before the clock moves on."""
        ticks = self.clock.ticks + self.clock.step_ticks
        if self._levels is not None:
            self._levels.submit(self.node, ticks)
        if self._means is not None:
            self._submit_means(ticks)
        if self._stations is not None:
            self._stations.sample(self.clock)

    def _submit_means(self, ticks, *, initial=False):
        from gpuwm.io.wrfout import PerDomainWrfoutWriters
        PerDomainWrfoutWriters.submit_native_auxiliary(self._means, self.node, ticks, initial=initial)

    def drain(self):
        """Every file handed over so far is on the disk: before a checkpoint that would not write it again."""
        if self._levels is not None:
            self._levels.drain()
        if self._means is not None:
            for writer in self._means._writers.values():
                writer.drain()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        """Close them however the loop ends. A step that failed keeps its own error."""
        try:
            self.close()
        except Exception as late:  # noqa: BLE001 - the loop's own failure is the one to raise
            if error is None:
                raise
            print(f"warning: {late}", file=sys.stderr, flush=True)
        return False

    def close(self):
        stations, levels, means = self._stations, self._levels, self._means
        self._stations = self._levels = self._means = None
        try:
            if stations is not None:
                stations.close()
                if self.stepper is not None:
                    self.stepper._nest_archive_state()._tslist_output = None
        finally:
            try:
                if levels is not None:
                    levels.close()
            finally:
                if means is not None:
                    for writer in means._writers.values():
                        writer.close()
