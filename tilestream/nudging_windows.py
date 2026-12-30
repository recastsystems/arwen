"""Nudging of a domain in tiles: each window is drawn to its own part of the analyses.

The operator closes a step, column by column.  On a whole domain it is one captured graph
on the domain's own arrays (:mod:`gpuwm.spectral_nudging`).  In tiles every buffer has its
own, and before a window's step it gets three things of the domain: the two analyses that
stand around this time, cut to the window; which of its cells lie in the strip along the
domain's edge that nudging leaves alone; and the clock the step starts from, which the
operator moves on by itself and would move once for every window.

A face of the wind takes the height of the two columns beside it.  The rim of a window is
two columns wider than any step reads (tilestream.harness.halo_radius), so the column
outside the window's own cells is right at the end of the step too.

The analyses stay in host memory, two times at once.  A new pair goes into new arrays, after
every queued copy of the old ones.

Spectral nudging draws the model to the long waves of the difference, and a wave is one of
the whole domain.  The operator stands in the middle of a step, behind the dynamics and
ahead of the microphysics, so on a step that asks for the analyses every window steps up to
that place first and leaves what it has in host memory (:meth:`NudgingWindows.look`).  The
waves are worked out from that, a few levels of the whole domain at a time
(:meth:`NudgingWindows.waves_of_the_domain`), and the windows step again, now to the end,
each with its part of the waves.  A step in between, which holds what it was given
(``fgdt``), goes over the windows once.

On a domain split over several cards every card holds one window and all step at once, so
they meet at that place and go on from it (:meth:`NudgingWindows.meet`): one step, once.

Several cards that stream one domain (:mod:`tilestream.cards`) each have operators of
their own over one pair of analyses.  With spectral nudging they leave their windows in
one place and meet between the two passes, where the waves are worked out for all of them
(:class:`NudgingOverCards`).
"""
from __future__ import annotations

from contextlib import nullcontext
import threading
from types import SimpleNamespace

import numpy as np

#: The mass, u and v planes a nudged field lies on.
PLACES = {"u": "u", "v": "v", "temperature": "mass", "geopotential": "mass", "qv": "mass"}


def _strip(ny, nx, cells):
    """1 where nudging acts, 0 in the strip of ``cells`` along the edge."""
    keep = np.zeros((ny, nx), np.float32)
    keep[cells:ny - cells, cells:nx - cells] = 1.0
    return keep


class NudgingWindows:
    """The operators of one tiled run's buffers, and what each window brings them."""

    def __init__(self, run, cfg, controls, frames, interval, elapsed, *, others=None):
        import cupy as cp

        from gpuwm.spectral_nudging.forecast import attach
        from tilestream import gather

        self.run, self.cfg, self.controls = run, cfg, controls
        #: The cards that stream this domain together; ``run`` is one of them.
        self.others = others
        #: One window on every card, all of them at once (tilestream.ranks).
        self.split = hasattr(run, "compute_streams")
        self._pinned = gather.pinned_empty
        self.names = tuple(name for name in PLACES if controls.coefficient(name) > 0)
        self.spectral = controls.mode == "spectral"
        ny, nx = int(cfg.ny), int(cfg.nx)
        controls.validate_grid((int(cfg.nz), ny, nx))
        shapes = {"mass": (ny, nx), "u": (ny, nx + 1), "v": (ny + 1, nx)}
        self._keep = {}
        for place in sorted({PLACES[name] for name in self.names}):
            plane = self._keep["keep_" + place] = self._pinned(shapes[place], np.float32)
            plane[...] = _strip(*shapes[place], controls.boundary_cells)
        self.interval = None
        self.plans, self._to = [], []
        for buffer, tile in enumerate(run.tiles):
            tile_cfg = run_config(cfg, tile)
            with self.card(buffer):
                shape = {"u": tile.u.shape, "v": tile.v.shape, "temperature": tile.thp.shape,
                         "geopotential": tile.php.shape, "qv": tile.thp.shape}
                blank = {name: (cp.zeros(shape[name], cp.float32),) * 2 for name in self.names}
                keep = {place: cp.empty(shape[at][-2:], cp.float32) for place, at in
                        (("keep_mass", "temperature"), ("keep_u", "u"), ("keep_v", "v")) if place in self._keep}
                plan = attach(tile, tile_cfg, controls, blank, interval_start=interval.start_seconds,
                              interval_end=interval.end_seconds, elapsed_seconds=elapsed,
                              keep={name: keep["keep_" + PLACES[name]] for name in self.names}, given=self.spectral)
                self.plans.append(plan)
                self._to.append({**keep, **{f"{name}_{end}": getattr(plan.bindings[name], f"analysis_{end}")
                                            for name in self.names for end in (("start",) if self.spectral
                                                                               else ("start", "end"))}})
        self._copies = {}
        self._begun = [None] * len(self.plans)
        self._waves, self._filter, self._asked, self._at_rest = {}, None, True, False
        if self.spectral and others is not None and others.cards:
            self._waves = others.cards[0]._waves          # one place for the windows of all cards
        elif self.spectral:
            nz = int(cfg.nz)
            self._waves = {name: self._pinned((nz + (name == "geopotential"), *shapes[PLACES[name]]), np.float32)
                           for name in self.names}
            with self.card(0):
                self._filter = _Waves(controls, self.plans[0],
                                      {name: value.shape for name, value in self._waves.items()})
            if self.split:
                self._now, self._afresh = (0.0, 0.0), True
                self._met = threading.Barrier(len(run.tiles), action=self._all_are_here)
                for rank, tile in enumerate(run.tiles):
                    tile._spectral_nudging_graph = tile._spectral_nudging_owner = _AtTheMeeting(self, rank)
        self.steps = 0
        self.set_interval(frames, interval, elapsed)

    def card(self, buffer):
        """The card and the queue of one buffer; one card needs no word about it."""
        if not self.split:
            return nullcontext()
        import cupy as cp
        from contextlib import ExitStack

        both = ExitStack()
        both.enter_context(cp.cuda.Device(self.run.devices[buffer]))
        both.enter_context(self.run.compute_streams[buffer])
        return both

    def set_interval(self, frames, interval, elapsed) -> None:
        """The pair of analyses from here on; every copy of the last pair has arrived."""
        import cupy as cp

        self._frames = frames
        self._from = {**self._keep, **({f"{name}_start": self._waves[name] for name in self.names} if self.spectral
                                       else {f"{name}_{end}": frame[name] for name in self.names
                                             for end, frame in zip(("start", "end"), frames)})}
        self.interval = (interval.start_seconds, interval.end_seconds)
        clock = np.asarray([elapsed, float(self.cfg.dt), *self.interval], np.float64)
        for buffer, plan in enumerate(self.plans):
            with self.card(buffer):
                plan.clock[:4] = cp.asarray(clock)
            plan.clock_metadata = tuple(float(value) for value in clock)

    def begin(self, looks_ahead=False) -> None:
        """The windows start on a step of the domain."""
        self._begun = [None] * len(self.plans)
        self.steps += not looks_ahead

    def looks_ahead(self, elapsed, dt) -> bool:
        """Whether the step from ``elapsed`` asks for the waves of the whole domain."""
        self._asked = not self.spectral or self._due(elapsed, dt)
        if not self.spectral or not self._asked:
            return False
        # Behind its last hour the nudging draws nothing: the zeros of the first such step serve them all.
        rest = _weight(self.controls, elapsed) == 0.0
        again, self._at_rest = not (rest and self._at_rest), rest
        return again

    def asks(self, elapsed, dt) -> None:
        """A split domain starts the step from ``elapsed``."""
        self._now, self._afresh = (float(elapsed), float(dt)), self.looks_ahead(elapsed, dt)
        if self.spectral and self._met.broken:
            self._met.reset()

    def meet(self, rank) -> None:
        """This card has come to its nudging: it leaves its own cells and takes its part of the waves."""
        if not self._asked:
            return
        stream = self.run.compute_streams[rank]
        if self._afresh:
            self.plans[rank].pack()
            self._leave(rank, self.run.specs[rank], stream)
            stream.synchronize()
            try:
                self._met.wait(WAIT_SECONDS)
            except threading.BrokenBarrierError as exc:
                raise MeetingAborted(f"card {rank} of the split waited at its nudging for another that did not come") from exc
        self._bring(rank, rank, self.run.specs[rank], stream, waves=True)

    def _all_are_here(self) -> None:
        with self.card(0):
            self.make_waves(*self._now)

    def abort(self) -> None:
        """A card of a split failed: the others at the meeting go on to say so."""
        if self.spectral and self.split:
            self._met.abort()

    def _due(self, elapsed, dt) -> bool:
        from gpuwm.spectral_nudging.live_clock import schedule

        if self.plans[0].live:
            return schedule(elapsed, dt, self.controls.fgdt, self.plans[0]._last_dt)[0]
        step = int(np.floor(elapsed / dt + 0.5)) + 1
        return step == 1 or step % self.controls.cadence_steps(float(self.cfg.dt)) == 0

    def look(self, tile, cfg, buffer, spec, stream, step, given) -> None:
        """Step a window up to its nudging and keep what stands there of its own cells."""
        plan = self.plans[buffer]
        held = tile._spectral_nudging_graph, tile._spectral_nudging_owner
        tile._spectral_nudging_graph = tile._spectral_nudging_owner = _UpToHere(plan)
        try:
            # What counts over a step counts in the one that goes to its end.
            step(tile, cfg, **{name: value for name, value in given.items()
                               if name not in ("mass_flux_observer", "mass_flux_accumulator")})
            raise RuntimeError("a step of a nudged window came to its end without its nudging")
        except _Reached:
            pass
        finally:
            tile._spectral_nudging_graph, tile._spectral_nudging_owner = held
        self._leave(buffer, spec, stream)

    def _leave(self, buffer, spec, stream) -> None:
        """The window's own cells as they stand at its nudging, into host memory."""
        from tilestream import gather

        here = {name: self.plans[buffer].bindings[name].values for name in self.names}
        gather.make_plan(here, self._waves, spec, "scatter", nz=int(self.cfg.nz),
                         domain_shape=(int(self.cfg.ny), int(self.cfg.nx))).execute(here, self._waves, stream)

    def waves_of_the_domain(self, elapsed, dt) -> None:
        """What the windows left becomes the long waves they are drawn along.  Every queue is empty."""
        if self.others is not None:
            self.others.meet(elapsed, dt)
        else:
            self.make_waves(elapsed, dt)

    def make_waves(self, elapsed, dt) -> None:
        import cupy as cp

        from gpuwm.spectral_nudging.live_clock import bracketed, schedule

        plan = self.plans[0]
        clock = plan.clock.copy()
        if plan.live:
            clock[:2] = cp.asarray(np.asarray(bracketed(elapsed, dt, *self.interval), np.float64))
            if self.controls.fgdt > 0.0:
                clock[4:] = cp.asarray(np.asarray(schedule(elapsed, dt, self.controls.fgdt, plan._last_dt), np.float64))
        self._filter(clock, float(self.cfg.dt), self._waves, self._frames)

    def before(self, buffer, window, spec, stream) -> None:
        """The next window of ``buffer``, in that buffer's queue."""
        plan = self.plans[buffer]
        begun = self._begun[buffer]
        if begun is None:
            self._begun[buffer] = plan.clock.copy(), plan._last_dt
        else:
            plan.clock[...], plan._last_dt = begun
        # A step that holds what the last one was given takes no waves, and cards of a split take them where they meet.
        self._bring(buffer, window, spec, stream, waves=self._asked and not (self.split and self.spectral))

    def _bring(self, buffer, window, spec, stream, *, waves) -> None:
        from tilestream import gather

        source, target = self._from, self._to[buffer]
        if not waves:
            source, target = self._keep, {name: target[name] for name in self._keep}
        copies = self._copies.get((buffer, window, waves))
        if copies is None:
            copies = self._copies[buffer, window, waves] = gather.make_plan(
                source, target, spec, "gather", nz=int(self.cfg.nz),
                domain_shape=(int(self.cfg.ny), int(self.cfg.nx)))
        copies.execute(source, target, stream)

    def check_at_seam(self) -> None:
        self.quiet()
        for buffer, plan in enumerate(self.plans):
            with self.card(buffer):
                plan.check_at_seam()
        if self._filter is not None:
            with self.card(0):
                self._filter.check()

    def quiet(self) -> None:
        """Nothing of a step is still on its way."""
        if self.split:
            self.run.sync_all()
        else:
            self.run.drain()

    def nbytes(self) -> int:
        """The analyses in host memory."""
        return sum(int(array.nbytes) for part in (self._keep, self._waves, *self._frames) for array in part.values())

    def release(self) -> None:
        for tile in self.run.tiles or ():
            tile._spectral_nudging_graph = tile._spectral_nudging_owner = None
        self.plans, self._to, self._from, self._frames, self._waves, self._filter = [], [], {}, (), {}, None


#: How long a card waits for the others of a split (as tilestream.cloud_shadow_gather).
WAIT_SECONDS = 900.0


class NudgingOverCards:
    """The nudging of one domain that several cards stream (:class:`tilestream.cards.CardsTiledRun`)."""

    def __init__(self, run, cfg, controls, frames, interval, elapsed):
        self.run, self.cards = run, []
        for device, each in zip(run.devices, run.runs):
            with _on(device):
                self.cards.append(NudgingWindows(each, cfg, controls, frames, interval, elapsed, others=self))
            # What the card's own sweep asks (tilestream.driver).
            each._nudging_lease = SimpleNamespace(windows=self.cards[-1])
        self.spectral, self._asked_at = self.cards[0].spectral, None
        self._met = threading.Barrier(len(self.cards), action=self._all_are_here)

    @property
    def interval(self):
        return self.cards[0].interval

    @property
    def steps(self) -> int:
        return self.cards[0].steps

    def _each(self):
        for device, windows in zip(self.run.devices, self.cards):
            with _on(device):
                yield windows

    def step_begins(self) -> None:
        if self._met.broken:
            self._met.reset()

    def meet(self, elapsed, dt) -> None:
        """A card's windows have left what they have; it goes on when the waves of the domain are there."""
        self._asked_at = float(elapsed), float(dt)
        try:
            self._met.wait(WAIT_SECONDS)
        except threading.BrokenBarrierError as exc:
            raise MeetingAborted("a card waited at the nudging for another that did not come") from exc

    def _all_are_here(self) -> None:
        with _on(self.run.devices[0]):
            self.cards[0].make_waves(*self._asked_at)

    def abort(self) -> None:
        """A card failed: the others at the meeting go on to say so."""
        self._met.abort()

    def set_interval(self, frames, interval, elapsed) -> None:
        for windows in self._each():
            windows.set_interval(frames, interval, elapsed)

    def check_at_seam(self) -> None:
        for windows in self._each():
            windows.check_at_seam()

    def quiet(self) -> None:
        self.run.drain()

    def nbytes(self) -> int:
        """The analyses in host memory, which all cards read."""
        return self.cards[0].nbytes()

    def release(self) -> None:
        for windows in self._each():
            windows.release()
        for each in self.run.runs:
            each._nudging_lease = None


def _on(device):
    import cupy as cp

    return cp.cuda.Device(int(device))


class MeetingAborted(RuntimeError):
    """Another card failed, or never came, before this one's nudging; that card's own error is the one to report."""


class _AtTheMeeting:
    """In the operator's place on a card of a split: the cards meet, then the operator runs."""

    def __init__(self, windows, rank):
        self.windows, self.rank, self.plan = windows, rank, windows.plans[rank]

    def launch(self, stream=None):
        self.windows.meet(self.rank)
        self.plan.graph.launch()

    def launch_step(self, state, cfg):
        self.windows.meet(self.rank)
        self.plan.launch_step(state, cfg)

    def check_at_seam(self):
        self.plan.check_at_seam()


class _Reached(Exception):
    """A window's step stands at its nudging."""


class _UpToHere:
    """In the operator's place: the fields as the operator would find them, and no step further."""

    def __init__(self, plan):
        self.plan = plan

    def launch(self, stream=None):
        self.plan.pack()
        raise _Reached

    def launch_step(self, state, cfg):
        self.launch()


def _weight(controls, elapsed) -> float:
    """How much the nudging still counts (kernels.cu: time_weight)."""
    if controls.gfdda_end_h is None:
        return 1.0
    end = controls.gfdda_end_h * 3600.0
    ramp = controls.dtramp_min * 60.0 if controls.if_ramping else 0.0
    if ramp:
        return float(np.float32(min(1.0, max(0.0, (end + max(0.0, ramp) - elapsed) / abs(ramp)))))
    return float(elapsed <= end)


#: Card memory of the long waves of one domain: as many levels at once as fit, and at least one.
WAVE_BYTES = 128 << 20


def wave_levels(cells) -> tuple[int, int]:
    """``(levels, bytes)`` of the pass over the whole domain, for planes of ``cells`` points: three fields, their
    transform with both results, and one plan for each of the three places of a field.  A plan is priced at eight
    complex values a point, the most the library asks for."""
    level = cells * (3 * 4 + 3 * 8 + 3 * 8 * 8)
    levels = max(1, min(8, WAVE_BYTES // level))
    return levels, levels * level


class _Waves:
    """The long waves of a difference over the whole domain, a few levels at a time."""

    def __init__(self, controls, plan, shapes):
        import cupy as cp
        from cupyx.scipy.fft import get_fft_plan

        self.controls, self.kernels, self.shapes = controls, plan.kernels, shapes
        self.levels = wave_levels(max(int(np.prod(shape[1:])) for shape in shapes.values()))[0]
        self.error = cp.zeros(1, cp.uint32)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.plans, self._held = {}, {}
        for shape in sorted({shape[1:] for shape in shapes.values()}):
            work = cp.zeros((self.levels, *shape), cp.complex64)
            self.plans[shape] = get_fft_plan(work, axes=(-2, -1), value_type="C2C")
        cells = self.levels * max(int(np.prod(shape)) for shape in self.plans)
        self._held = {name: cp.zeros(cells * size, cp.float32)
                      for name, size in (("value", 1), ("start", 1), ("end", 1), ("work", 2))}
        cp.cuda.get_current_stream().synchronize()

    def _part(self, name, shape):
        import cupy as cp

        size = self.levels * shape[0] * shape[1]
        if name == "work":
            return self._held[name][:2 * size].view(cp.complex64).reshape(self.levels, *shape)
        return self._held[name][:size].reshape(self.levels, *shape)

    def __call__(self, clock, dt, fields, frames) -> None:
        import cupy as cp

        from gpuwm.spectral_nudging.gpu import drawn_to

        cadence = np.int32(self.controls.cadence_steps(dt))
        if clock.size > 4:
            cadence = np.int32(2 if self.controls.fgdt > 0.0 else 1)
        cp.cuda.get_current_stream().synchronize()
        with self.stream:
            for name, field in fields.items():
                shape = field.shape[1:]
                value, start, end, work = (self._part(part, shape) for part in ("value", "start", "end", "work"))
                for low in range(0, field.shape[0], self.levels):
                    part = slice(low, min(field.shape[0], low + self.levels))
                    count = part.stop - low
                    for array, source in ((value, field), (start, frames[0][name]), (end, frames[1][name])):
                        array[:count].set(source[part])
                    waves = drawn_to(self.kernels, self.controls, value, start, end, work, clock, self.error,
                                     cadence, self.plans[shape])
                    value[:count] = waves[:count].real
                    value[:count].get(out=field[part])
            self.stream.synchronize()

    def check(self) -> None:
        if int(self.error.get()[0]):
            raise RuntimeError("a nudged step in tiles left its pair of analyses")


class NudgingLease:
    """What the tiled step asks at its start: do the analyses in hand still stand around this time?"""

    def __init__(self, prepared, streamed):
        self.prepared, self.run = prepared, streamed._run
        elapsed = float(streamed.scalars["elapsed_seconds"])
        interval = prepared.analysis_interval(elapsed)
        self._frames = {}
        # Several cards that stream the domain have each its own windows (tilestream.cards).
        make = NudgingOverCards if hasattr(self.run, "tile_devices") else NudgingWindows
        self.windows = make(self.run, prepared.cfg, prepared.controls, self._pair(interval), interval, elapsed)
        prepared.active_interval = self.windows.interval

    def _pair(self, interval):
        prepared = self.prepared
        prepared.wait_prepared(interval.end_seconds)
        wanted = [prepared.offsets.index(at) for at in (interval.start_seconds, interval.end_seconds)]
        self._frames = {index: frame for index, frame in self._frames.items() if index in wanted}
        for index in wanted:
            if index not in self._frames:
                self._frames[index] = host_analysis(prepared, index)
        return [self._frames[index] for index in wanted]

    def advance(self, elapsed) -> None:
        """The step from ``elapsed`` is next."""
        import time

        from gpuwm.spectral_nudging.live_clock import on_record

        prepared = self.prepared
        interval = prepared.analysis_interval(on_record(float(elapsed), prepared.offsets))
        if (interval.start_seconds, interval.end_seconds) == self.windows.interval:
            return
        started = time.perf_counter()
        self.windows.check_at_seam()
        self.windows.set_interval(self._pair(interval), interval, interval.start_seconds)
        prepared.active_interval = self.windows.interval
        prepared.loads += 1
        prepared.refresh_seconds += time.perf_counter() - started

    def release(self) -> None:
        self.windows.quiet()
        self.windows.release()
        self._frames = {}


def host_analysis(prepared, index):
    """The nudged quantities of one analysis time in host memory, worked out on the card by the whole domain's own
    arithmetic, a few levels at a time."""
    import cupy as cp

    from tilestream.gather import pinned_empty

    raw = prepared.host_frame(index)
    names = [name for name in PLACES if prepared.controls.coefficient(name) > 0]
    nz, ny, nx = (int(getattr(prepared.cfg, name)) for name in ("nz", "ny", "nx"))
    # Thirteen planes a level stand on the card together: 64 MiB of them, or one level.
    levels = max(1, min(nz, (64 << 20) // (13 * 4 * (ny + 1) * (nx + 1))))
    shape = {"u": (nz, ny, nx + 1), "v": (nz, ny + 1, nx), "geopotential": (nz + 1, ny, nx)}
    out = {name: pinned_empty(shape.get(name, (nz, ny, nx)), np.float32) for name in names}
    for low in range(0, nz, levels):
        high = min(nz, low + levels)
        top = high + (high == nz)
        part = {name: cp.asarray(np.asarray(value[low:top if name in ("php", "phb") else high]), dtype=cp.float32)
                for name, value in raw.items()}
        made = prepared.compose(part)
        for name in names:
            out[name][low:low + made[name].shape[0]] = cp.asnumpy(made[name])
    return out


def attach_windows(prepared, streamed) -> None:
    """Nudge the tiled domain ``streamed`` to the analyses of ``prepared``."""
    run = streamed._run
    if not (hasattr(run, "compute_streams") or hasattr(run, "tile_cfg")) or getattr(run, "hosts", None) or (
            prepared.controls.mode == "spectral" and getattr(run, "step_mode", "threads") != "threads"):
        raise ValueError(
            "nudging to analyses runs on a whole domain, on one card in tiles, or split over the cards of one machine; "
            "run this domain one of these ways")
    lease = NudgingLease(prepared, streamed)
    prepared.lease, prepared.windows = lease, lease.windows
    streamed._run._nudging_lease = lease
    # What the history and the start ask for on every road (gpuwm.spectral_nudging).
    prepared.state._spectral_nudging_owner = lease.windows
    if lease.windows.spectral:
        print("[tiles] " + price_line(prepared.controls, getattr(prepared.cfg, "grid_id", 1)), flush=True)


def price_line(controls, grid_id) -> str:
    """What spectral nudging costs a domain in tiles, for the reader to know before the run."""
    asks = ("fgdt = 0 asks for them at every step; fgdt = N asks every N minutes and holds the nudging in between"
            if controls.fgdt <= 0.0 else f"fgdt = {controls.fgdt:g} asks for them every {controls.fgdt:g} minutes")
    return (f"d{int(grid_id):02d} takes spectral nudging in tiles: a step that asks for the analyses runs the dynamics "
            f"twice in each tile, and {asks}")


def price_lines(exp, phases) -> list[str]:
    """:func:`price_line` of every domain that ``phases`` (gpuwm.core.preflight) puts in tiles."""
    nudging = getattr(exp, "nudging", None)
    if nudging is None or phases is None or not getattr(phases, "streamed_forecast", False):
        return []
    rows = getattr(phases.streamed, "rows", None)
    grids = ([exp.root.grid_id] if rows is None
             else [row["grid_id"] for row in rows if row["road"] == "streamed"])
    lines = []
    for grid in grids:
        controls = nudging.for_domain(int(grid))
        if controls is not None and controls.mode == "spectral":
            lines.append(price_line(controls, grid))
    return lines


def leased(run) -> bool:
    """Whether a step of ``run`` does what no recorded list of a step's fields knows of."""
    return any(getattr(run, name, None) is not None
               for name in ("_ensemble_stochastic_lease", "_iau_sweep_lease", "_nudging_lease",
                            "_surface_nudging_lease", "_radar_lease"))


def nudged(run, controls) -> bool:
    """Whether the domain ``run`` is drawn to analyses at all: those of ``[nudging]``, or of its soil."""
    from tilestream.surface_windows import nudges_soil

    return controls is not None or nudges_soil(run)


def _of_the_air(controls) -> bool:
    return controls is not None and (not controls.grid_sfdda or any(controls.coefficient(name) > 0 for name in PLACES))


def buffer_bytes(run, controls) -> int:
    """What nudging adds to one buffer on the card; ``run`` has the size of its window."""
    from tilestream import surface_windows

    return surface_windows.buffer_bytes(run, controls) + (_air_bytes(run, controls) if _of_the_air(controls) else 0)


def _air_bytes(run, controls) -> int:
    from gpuwm.spectral_nudging.memory import memory_inventory

    spectral = controls.mode == "spectral"
    # A window of a spectral run takes its part of the waves: one field for two, and no transform.
    elsewhere = ("nudging/analysis_end/", "nudging/spectrum/", "nudging/filtered/", "nudging/fft_workspace")
    held = sum(int(np.prod(shape)) * size for name, kind, shape, size, _type in memory_inventory(run, controls)
               if kind == "nudging" and not (spectral and name.startswith(elsewhere)))
    return held + 3 * 4 * (int(run.ny) + 1) * (int(run.nx) + 1)


def cell_bytes(run, controls) -> tuple[float, float]:
    """``(card, host)`` bytes of nudging: a cell of a window, a cell of the domain."""
    from gpuwm.config import piece_of
    from tilestream import surface_windows

    nz = int(run.nz)
    side = 64
    host = surface_windows.host_bytes(run, controls)
    if _of_the_air(controls):
        names = [name for name in PLACES if controls.coefficient(name) > 0]
        held = sum(4 for _name in names) if controls.holds(run) else 0
        host += ((12 if controls.mode == "spectral" else 8) * len(names) + held) * (nz + 1) / nz
    return buffer_bytes(piece_of(run, nx=side, ny=side), controls) / (side * side * nz), host


def domain_bytes(run, controls) -> int:
    """What the waves of the whole domain hold on the card, whatever the windows."""
    waves = controls is not None and controls.mode == "spectral"
    return wave_levels((int(run.ny) + 1) * (int(run.nx) + 1))[1] if waves else 0


def run_config(cfg, tile):
    from tilestream.harness import tile_config

    return tile_config(cfg, int(tile.thp.shape[-1]), int(tile.thp.shape[-2]))
