"""Surface analyses of a domain in tiles or split over cards: grid_sfdda = 1 and 2, and the soil nudging of Pleim-Xiu.

Both work column by column on the fields of a step, so every buffer has an operator of its own
(:class:`gpuwm.spectral_nudging.surface_forecast.SurfaceForecast`, :class:`gpuwm.spectral_nudging.px_inputs.PxInputs`).
Before a window's step it gets what is the domain's: the record that stands around this time, cut to the window; how
much the observations weigh, which is worked out once on the whole domain because their distances are smoothed over
their neighbours; and the clock the step starts from, which an operator moves on by itself and would move once for
every window.  What the operators hold from one call to the next lies in the domain's store like any other field.

The records stay in host memory: every plane of the surface, and of the volumes above it (auxinput10) the one record in
use.  A new one goes into new arrays, after every queued copy of the old.

Several cards that stream one domain (:mod:`tilestream.cards`) each have operators of their own over the same records in
host memory (:class:`SurfaceOverCards`).
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
import threading

import numpy as np


def _record_at(times, now) -> int:
    """The kernels' own search: the last record that has begun."""
    at = 0
    for index, time in enumerate(times):
        if index and time <= now:
            at = index
    return at


class _Kind:
    """One kind of record: what a window takes of it, and the operators of the buffers."""

    def __init__(self, windows, records):
        self.windows, self.cfg, self.records, self.owners, self.steps = windows, windows.cfg, records, [], 0
        self._copies = {}

    def check_at_seam(self) -> None:
        self.windows.quiet()
        for buffer, owner in enumerate(self.owners):
            with self.windows.card(buffer):
                owner.check_at_seam()

    def receipt(self) -> dict:
        return {**self.owners[0].receipt(), "records": len(self.records.times), "steps": self.steps, "road": "tiles"}

    def detach(self) -> None:
        self.windows.drop(self)

    def _pinned(self, planes):
        from tilestream.gather import pinned_empty

        ny, nx = int(self.windows.cfg.ny), int(self.windows.cfg.nx)
        out = pinned_empty((sum(1 if plane.ndim == 2 else plane.shape[0] for plane in planes), ny, nx), np.float32)
        at = 0
        for plane in planes:
            part = plane[None] if plane.ndim == 2 else plane
            # The row and the column past the last mass point are never drawn anywhere (surface.cu: sfc_tendencies).
            out[at:at + part.shape[0]] = np.asarray(part[..., :ny, :nx])
            at += part.shape[0]
        return out

    def _bring(self, name, source, target, buffer, window, spec, stream) -> None:
        from tilestream import gather

        source, target = {name: source}, {name: target}
        key = name, buffer, window
        if key not in self._copies:
            cfg = self.windows.cfg
            self._copies[key] = gather.make_plan(source, target, spec, "gather", nz=int(cfg.nz),
                                                 domain_shape=(int(cfg.ny), int(cfg.nx)))
        self._copies[key].execute(source, target, stream)


class _InUse:
    """The one record of the volumes in use, read once for all cards; who still copies from the last one keeps it."""

    def __init__(self):
        self._lock, self._at, self._arrays = threading.Lock(), None, None

    def of(self, at, read):
        with self._lock:
            if at != self._at:
                self._arrays, self._at = read(), at
            return self._arrays


class _SurfaceForcing(_Kind):
    """grid_sfdda: the surface record, the weights, and the volumes above them where the file route has them.  ``like``:
    the same on the first of several cards, whose planes in host memory serve this one too."""

    place, part = "_surface_fdda_owner", "surface"

    def __init__(self, windows, state, controls, records, like=None):
        import cupy as cp

        from gpuwm.spectral_nudging.surface_forecast import SurfaceForecast, _padded, allocate, refuse_glaciers
        from gpuwm.spectral_nudging.surface_gpu import SurfaceCoefficients, observation_density

        super().__init__(windows, records)
        cfg, self.controls = windows.cfg, controls
        if like is None and controls.grid_sfdda == 2 and int(getattr(cfg, "sf_surface_physics", 0) or 0) == 2:
            kinds, land = windows.of_the_domain("fields/ivgtyp", "fields/xland")
            refuse_glaciers(cfg, state.physics.noah_params, kinds, land)
        coefficients = SurfaceCoefficients(cfg.dx, controls.rinblw, controls.guv_sfc, controls.gt_sfc, controls.gq_sfc)
        self._planes = [] if like is None else like._planes
        for index in range(len(records.offsets) if like is None else 0):
            analyses, distances = records.surface(index)
            with windows.card(0):
                common = int(cfg.ny) + 1, int(cfg.nx) + 1
                weights = cp.asnumpy(observation_density(coefficients, *(_padded(part, common) for part in distances)))
            self._planes.append(self._pinned([*analyses[0], *analyses[1], *weights]))
        self._volumes, self._volumes_at = None, None
        self._in_use = _InUse() if like is None else like._in_use
        self._stage = []
        for buffer, tile in enumerate(windows.run.tiles):
            with windows.card(buffer):
                allocate(tile, controls.grid_sfdda == 2)
                self.owners.append(SurfaceForecast(tile, windows.tile_cfg(tile), controls, None, None, None, window=records))
                ny, nx = (int(n) for n in tile.thp.shape[-2:])
                self._stage.append((cp.empty((10, ny, nx), cp.float32),
                                    cp.empty((int(cfg.nz), ny, nx), cp.float32) if records.upper_offsets else None))

    def begin(self, now, dt) -> None:
        records = self.records
        self._at = _record_at(records.offsets, now)
        if not records.upper_offsets:
            return
        # The volumes' kernel takes the start of the step off a clock that has moved on already.
        at = _record_at(records.upper_offsets, (now + dt) - dt)
        if at != self._volumes_at:
            self.windows.quiet()
            self._volumes = self._in_use.of(
                at, lambda: [self._pinned([volume]) for end in records.upper(at) for volume in end])
            self._volumes_at = at

    def before(self, buffer, window, spec, stream) -> None:
        owner, (planes, volume) = self.owners[buffer], self._stage[buffer]
        self._bring("planes", self._planes[self._at], planes, buffer, window, spec, stream)
        owner.analyses[0].reshape(8, *owner.analyses.shape[-2:])[:, :-1, :-1] = planes[:8]
        owner.densities[0][:, :-1, :-1] = planes[8:]
        if volume is not None:
            for index, source in enumerate(self._volumes):
                self._bring("volume", source, volume, buffer, window, spec, stream)
                owner.upper_analyses[0, index // 4, index % 4][:, :-1, :-1] = volume


class _SoilForcing(_Kind):
    """pxlsm_soil_nudge: six planes a record."""

    place, part = "_px_inputs_owner", "px_auxinput9"

    def __init__(self, windows, state, controls, records, like=None):
        from gpuwm.spectral_nudging.px_inputs import PxInputs

        super().__init__(windows, records)
        self._planes = ([self._pinned(records.planes(index)) for index in range(len(records.times))] if like is None
                        else like._planes)
        for buffer, tile in enumerate(windows.run.tiles):
            with windows.card(buffer):
                self.owners.append(PxInputs(tile, windows.tile_cfg(tile), None, None, None, window=records))

    def begin(self, now, dt) -> None:
        self._at = _record_at(self.records.times, now)

    def before(self, buffer, window, spec, stream) -> None:
        self._bring("planes", self._planes[self._at], self.owners[buffer].records[0], buffer, window, spec, stream)


class SurfaceWindows:
    """What the windows of one run bring to the surface operators of its buffers."""

    def __init__(self, streamed, cfg, run=None):
        self.run, self.cfg, self.streamed = streamed._run if run is None else run, cfg, streamed
        #: One window on every card, all of them at once (tilestream.ranks).
        self.split = hasattr(self.run, "compute_streams")
        self.live = bool(getattr(cfg, "use_adaptive_time_step", False))
        self.kinds, self.states = [], []
        self._next, self._now, self._stepped, self._last_dt = float(streamed.scalars["elapsed_seconds"]), 0.0, False, None

    def card(self, buffer):
        """The card and the queue of one buffer; one card needs no word about it."""
        if not self.split:
            return nullcontext()
        import cupy as cp

        both = ExitStack()
        both.enter_context(cp.cuda.Device(self.run.devices[buffer]))
        both.enter_context(self.run.compute_streams[buffer])
        return both

    def tile_cfg(self, tile):
        from tilestream.nudging_windows import run_config

        return run_config(self.cfg, tile)

    def of_the_domain(self, *keys):
        """These planes of the domain as its store has them."""
        run = self.run
        if getattr(run, "ranked", False):
            run.download(list(keys))
            run.wait_downloads(run.pending_downloads())
            store = run.raw_store
        else:
            store = self.streamed.read_store()
        return [store.get(key) for key in keys]

    def add(self, state, make, like=None):
        """What ``make`` makes serves every step from here on; the domain's own state names it for the checks and the
        receipt."""
        kind = make(self, like)
        self.kinds.append(kind)
        self.states.append(state)
        for tile, owner in zip(self.run.tiles, kind.owners):
            setattr(tile, kind.place, owner)
        setattr(state, kind.place, kind)
        self.run._surface_nudging_lease = self
        return kind

    def begin(self, elapsed, dt, looks_ahead=False) -> None:
        """The windows start on the step of the domain from ``elapsed``; ``looks_ahead``: they start on it once more."""
        if self._stepped:
            self._last_dt = getattr(self.kinds[0].owners[0], "_last_dt", None)
        self._stepped = not looks_ahead
        dt = float(dt)
        if self.live:
            from gpuwm.spectral_nudging.live_clock import on_record

            for kind in self.kinds:
                kind.begin(on_record(float(elapsed), kind.records.times), dt)
        else:
            # The operators' own sum of the steps, word for word.
            self._now = self._next
            if not looks_ahead:
                self._next = self._now + dt
            for kind in self.kinds:
                kind.begin(self._now, dt)
        for kind in self.kinds:
            kind.steps += not looks_ahead

    def before(self, buffer, window, spec, stream) -> None:
        """The next window of ``buffer``, in that buffer's queue."""
        from gpuwm.spectral_nudging.live_clock import write_clock

        for kind in self.kinds:
            owner = kind.owners[buffer]
            if self.live:
                owner._last_dt = self._last_dt       # the operator writes the rest itself, from the window's own clock
            else:
                write_clock(owner.clock, (self._now,))
            kind.before(buffer, window, spec, stream)

    def quiet(self) -> None:
        """Nothing of a step is still on its way."""
        if self.split:
            self.run.sync_all()
        else:
            self.run.drain()

    def drop(self, kind) -> None:
        self.quiet()
        at = self.kinds.index(kind)
        self.kinds.pop(at)
        setattr(self.states.pop(at), kind.place, None)
        for tile in self.run.tiles or ():
            setattr(tile, kind.place, None)
        if not self.kinds:
            self.run._surface_nudging_lease = None


class _KindOverCards:
    """One kind of record on all cards, as the domain's own state names it."""

    def __init__(self, over, kinds):
        self.over, self.kinds, self.place = over, kinds, kinds[0].place

    def check_at_seam(self) -> None:
        for device, kind in zip(self.over.run.devices, self.kinds):
            with _on(device):
                kind.check_at_seam()

    def receipt(self) -> dict:
        with _on(self.over.run.devices[0]):
            return self.kinds[0].receipt()

    def detach(self) -> None:
        self.over.run.drain()
        for device, kind in zip(self.over.run.devices, self.kinds):
            with _on(device):
                kind.detach()
        self.over.kinds.remove(self)
        if not self.over.kinds:
            self.over.run._surface_nudging_lease = None


class SurfaceOverCards:
    """The surface windows of the cards that stream one domain (:class:`tilestream.cards.CardsTiledRun`)."""

    def __init__(self, streamed, cfg):
        self.run, self.cards, self.kinds = streamed._run, [], []
        for device, each in zip(self.run.devices, self.run.runs):
            with _on(device):
                self.cards.append(SurfaceWindows(streamed, cfg, each))

    def add(self, state, make):
        made = []
        for device, windows in zip(self.run.devices, self.cards):
            with _on(device):
                made.append(windows.add(state, make, like=made[0] if made else None))
        self.kinds.append(_KindOverCards(self, made))
        setattr(state, made[0].place, self.kinds[-1])
        self.run._surface_nudging_lease = self
        return self.kinds[-1]


def _on(device):
    import cupy as cp

    return cp.cuda.Device(int(device))


def _attach(streamed, state, cfg, make, records, controls=None):
    run = streamed._run
    if not (hasattr(run, "compute_streams") or hasattr(run, "tile_cfg")) or getattr(run, "hosts", None):
        raise ValueError(
            "nudging to surface analyses runs on a whole domain, on one card in tiles, or split over the cards of one "
            "machine; run this domain one of these ways")
    windows = getattr(run, "_surface_nudging_lease", None) or (
        SurfaceOverCards if hasattr(run, "tile_devices") else SurfaceWindows)(streamed, cfg)
    return windows.add(state, lambda windows, like: make(windows, state, controls, records, like))


def attach_surface(streamed, state, cfg, controls, path, start_time, run_seconds, *, upper_path=None):
    """Draw the tiled domain ``streamed`` to its surface analyses; the counterpart of ``SurfaceForecast``."""
    from gpuwm.spectral_nudging.surface_forecast import SurfaceRecords

    return _attach(streamed, state, cfg, _SurfaceForcing,
                   SurfaceRecords(cfg, controls, path, start_time, run_seconds, upper_path=upper_path), controls)


def attach_soil(streamed, state, cfg, path, start_time, run_seconds):
    """Draw the soil of the tiled domain ``streamed`` to its analyses; the counterpart of ``PxInputs``."""
    from gpuwm.spectral_nudging.px_inputs import PxRecords

    return _attach(streamed, state, cfg, _SoilForcing, PxRecords(cfg, path, start_time, run_seconds))


def buffer_bytes(run, controls=None) -> int:
    """What the surface operators add to one buffer on the card; ``run`` has the size of its window."""
    nz, ny, nx = int(run.nz), int(run.ny), int(run.nx)
    total = 0
    if controls is not None and controls.grid_sfdda:
        from gpuwm.spectral_nudging.surface_forecast import memory_shapes, upper_enabled

        total += sum(4 * int(np.prod(shape)) for shape in memory_shapes(run, controls, 0.0, window=True).values())
        total += 4 * ny * nx * (10 + (nz if upper_enabled(controls) else 0))
    if nudges_soil(run):
        total += 4 * 6 * ny * nx
    return total


def host_bytes(run, controls=None) -> float:
    """Host memory of the surface operators for a cell of the domain: what is held between calls (four volumes and the
    heat flux), and the record of the volumes in use."""
    if controls is None or not controls.grid_sfdda:
        return 0.0
    from gpuwm.spectral_nudging.surface_forecast import upper_enabled

    return 4.0 * 5 + (32.0 if upper_enabled(controls) else 0.0)


def nudges_soil(run) -> bool:
    return int(getattr(run, "sf_surface_physics", 0) or 0) == 7 and bool(getattr(run, "pxlsm_soil_nudge", 0))
