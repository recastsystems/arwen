"""Radar latent heating of a domain in tiles: ``[radar_heating]`` and ``mp_tend_radar = 1``.

On a step the radar's rate replaces, column by column, what the microphysics did to theta
(:class:`gpuwm.da.radar_tten.RadarTtenForcing`).  Every buffer has a forcing of its own with room for one slot; before
its window's scheme runs, it takes that window's part of the slot in use out of the whole slots, which stay in host
memory.  The clock and the counts are the domain's: every window starts from them as the step found them, and those of
the last window stand after the step.

Several cards that stream one domain (:mod:`tilestream.cards`) read the same slots.
"""
from __future__ import annotations

from functools import partial

import numpy as np

#: What a forcing counts over a run.
WORDS = ("elapsed_seconds", "calls_by_slot", "calls_skipped_no_mp_heating", "calls_after_active", "case_mp_tend_lim")


def _of_a_window(kind):
    class RadarWindow(kind):
        """The forcing of one buffer; :class:`RadarWindows` says which window the buffer holds."""

        bring = None

        def before_microphysics(self, state, cfg, dt):
            super().before_microphysics(state, cfg, dt)
            if self._pending != -1:
                self.bring(self._pending)

    return RadarWindow


class RadarWindows:
    """The forcings of one card's buffers."""

    def __init__(self, run, slots, make):
        import cupy as cp

        from gpuwm.da import radar_tten

        self.run, self.slots, self._copies = run, slots, {}
        self.nz, self.ny, self.nx = (int(n) for n in slots[0].shape)
        self.buffers, self.parts = [], []
        for tile in run.tiles:
            self.parts.append(cp.empty(tile.thp.shape, cp.float32))
            forcing = make(_of_a_window, [self.parts[-1]] * len(slots))
            self.buffers.append(forcing)
            if getattr(tile, radar_tten.STATE_ATTRIBUTE, None) is not None:
                raise radar_tten.RadarTtenError("this domain carries a radar forcing already; detach it first")
            setattr(tile, radar_tten.STATE_ATTRIBUTE, forcing)
        self._of_the_domain = self._words(self.buffers[0])
        self._last = None
        run._radar_lease = self

    @staticmethod
    def _words(forcing) -> dict:
        return {name: list(value) if isinstance(value, list) else value
                for name, value in ((name, getattr(forcing, name)) for name in WORDS)}

    def _tell(self, forcing) -> None:
        for name, value in self._of_the_domain.items():
            setattr(forcing, name, list(value) if isinstance(value, list) else value)

    def before(self, buffer, window, spec) -> None:
        """The next window of ``buffer``."""
        from gpuwm.da import radar_tten

        forcing = self.buffers[buffer]
        self._tell(forcing)
        forcing.extent = radar_tten.slab_extent((spec.cj0, spec.ci0, self.ny, self.nx), forcing.shape)
        setattr(self.run.tiles[buffer], radar_tten.SLAB_ATTRIBUTE, forcing.extent[:2])
        forcing.bring = partial(self._bring, buffer, window, spec)
        self._last = forcing

    def _bring(self, buffer, window, spec, slot) -> None:
        import cupy as cp

        from tilestream import gather

        source, target = {"slot": self.slots[slot]}, {"slot": self.parts[buffer]}
        key = buffer, window
        if key not in self._copies:
            self._copies[key] = gather.make_plan(source, target, spec, "gather", nz=self.nz,
                                                 domain_shape=(self.ny, self.nx))
        self._copies[key].execute(source, target, cp.cuda.get_current_stream())

    def finish(self) -> None:
        """Every window has made the step."""
        self._of_the_domain = self._words(self._last)

    def receipt(self) -> dict:
        forcing = self.buffers[0]
        self._tell(forcing)
        return {**forcing.receipt(), "extent": None}

    def detach(self) -> None:
        from gpuwm.da import radar_tten

        self.run.drain()
        for tile in self.run.tiles or ():
            radar_tten.detach(tile)
            if radar_tten.SLAB_ATTRIBUTE in vars(tile):
                delattr(tile, radar_tten.SLAB_ATTRIBUTE)
        self.run._radar_lease = None


class RadarOverCards:
    """The same on every card that streams the domain."""

    def __init__(self, run, slots, make):
        import cupy as cp

        self.cards = []
        for device, each in zip(run.devices, run.runs):
            with cp.cuda.Device(int(device)):
                self.cards.append(RadarWindows(each, slots, make))

    def receipt(self) -> dict:
        said = [card.receipt() for card in self.cards]
        if any(other != said[0] for other in said[1:]):
            raise RuntimeError("the cards of one domain count its radar heating differently")
        return said[0]

    def detach(self) -> None:
        for card in self.cards:
            card.detach()


def pinned(slot) -> np.ndarray:
    """A whole slot in the host memory that the windows' copies read."""
    from tilestream.gather import pinned_copy

    return pinned_copy(np.asarray(slot, np.float32))


def pinned_empty_volume(cfg) -> np.ndarray:
    from tilestream.gather import pinned_empty

    return pinned_empty((int(cfg.nz), int(cfg.ny), int(cfg.nx)), np.float32)


def whole_field(stepper, state, name):
    """A field of the setup as the windows read it: the domain's own, or a column that is the same everywhere."""
    held = getattr(stepper, "_geography", None)
    held = None if held is None else (held if isinstance(held, dict) else held.as_dict()).get("setup/" + name)
    if held is not None:
        return held
    run = tiled_run(stepper)
    here = getattr(getattr(run, "runs", (run,))[0].tiles[0], name)
    return here if here.ndim == 1 else getattr(state, name)


def tiled_run(stepper):
    """The run of a stepper in tiles, on one card or several; None for any other."""
    run = getattr(stepper, "_run", None)
    return run if hasattr(run, "tile_devices") or hasattr(run, "tile_cfg") else None


def attach(run, slots, make):
    """``make(kind_of, slots)`` builds a forcing whose class is ``kind_of(its class)``; ``slots``: :func:`pinned`."""
    if any(spec.periodic_x or spec.periodic_y for spec in run.specs):
        from gpuwm.da.radar_tten import RadarTtenError
        raise RadarTtenError("a radar's heating lies at places on a map; a domain that wraps around has none")
    return (RadarOverCards if hasattr(run, "tile_devices") else RadarWindows)(run, slots, make)


def cell_bytes(slots: int) -> tuple[float, float]:
    """``(card, host)`` bytes: a cell of a window, a cell of the domain.  On the card a slot, theta before the scheme
    and, for a moist theta, the dry one."""
    return (12.0, 4.0 * slots) if slots else (0.0, 0.0)
