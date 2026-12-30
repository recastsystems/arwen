"""Keep the resident forecast between adjacent checks of one following child.

The ordinary segment still owns its parent cut, plan, admission, boundary
tables, outputs and checkpoint. A live state has exactly one possible
consumer, the immediately following segment in the same command.
"""
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path


def same_window(a, b):
    if b is None or a.end != b.start or b.index != a.index + 1:
        return False
    keys = ("child_i", "child_j", "span_i", "span_j",
            "window_i", "window_j", "window_nx", "window_ny")
    return (all(getattr(a, k) == getattr(b, k) for k in keys)
            and bool(a.frames and b.frames and a.frames[-1] == b.frames[0]))


def _signature(cfg):
    # Only the endpoint of the simulation advances. In particular keep the
    # acoustic settings, the physics clock and the archived ladder.
    return replace(cfg, run_seconds=0.0)


def _ground(geography, initial):
    import hashlib
    import numpy as np

    h = hashlib.sha256()
    for fields, names in ((geography.fields, sorted(geography.fields)),
                          (initial.fields, ("XLAT", "XLONG", "HGT", "MAPFAC_M", "ZNW"))):
        for key in names:
            if key in fields:
                a = np.ascontiguousarray(fields[key])
                h.update(repr((key, a.shape, a.dtype.str)).encode())
                h.update(a.view(np.uint8))
    return h.digest()


def supported(cfg):
    return (cfg.mp_physics == 18 and cfg.sf_surface_physics == 3
            and not (cfg.umove or cfg.vmove or cfg.tslist
                     or cfg.sf_lake_physics or cfg.mosaic_lu or cfg.mosaic_soil))


@dataclass
class Resident:
    cfg: object
    geometry: bytes
    child: object
    driver: object
    stepper: object
    origin: object
    elapsed: float
    steps: int
    version: tuple
    epoch: object
    pool_base: int
    pool_limit: int
    profile: object
    live_clock: dict | None = None


@dataclass
class Turn:
    keep: bool = False
    state: Resident | None = None
    pool_base: int = 0
    geometry: bytes | None = None
    reusable: int = 0

    def fallback(self, why):
        had = self.state is not None
        self.state = None
        self.reusable = 0
        print(f"gpuwm downscale --follow: unchanged box uses the checkpoint ({why})", flush=True)
        if had:
            from gpuwm import card_release
            card_release.free_between_runs()

    def advance(self, segment, following, whole):
        from gpuwm.core.regional_speed import fast_defaults_active
        self.keep = same_window(segment, following)
        if (not self.keep and following is not None and segment.child_i == following.child_i
                and segment.child_j == following.child_j):
            self.fallback("different source window or times")
        if self.keep and (not whole or not fast_defaults_active()):
            self.keep = False
            self.fallback("this mode requires a fresh start")
        self.geometry = None
        self.reusable = 0

    def prepare(self, path):
        if not self.matches(path):
            self.fallback("checkpoint identity changed")
            return
        from gpuwm.core.device_probe import pool_lease_budget_bytes
        if pool_lease_budget_bytes(0) is not None:
            self.fallback("a memory lease requires its own admission")
            return
        import cupy as cp
        pool = cp.get_default_memory_pool()
        # Keep the live arrays, release unused slabs. The next estimate
        # already includes the same resident workspace. Count only the
        # observed net allocation of this child, capped at the last price.
        pool.free_all_blocks()
        self.pool_base = self.state.pool_base
        self.reusable = max(0, min(pool.used_bytes() - self.pool_base, self.state.pool_limit))

    def price_input(self, tiles, cfg):
        """Refresh free memory at each gate, reusing only the live compiler identity."""
        from gpuwm import downscale_pricing as pricing
        old = self.state.profile
        card = pricing.cold_card(tiles)
        if (card.machine is None or old is None or old.compile_platform is None
                or replace(old, compile_platform=None) != card.profile):
            card = pricing.cold_card(tiles, cfg=cfg)
        else:
            card = replace(card, profile=old, machine=replace(card.machine, device_profile=old))
        if card.machine is None:
            return card
        return replace(card, machine=card.machine.with_vram(card.machine.vram_bytes + self.reusable))

    def matches(self, path):
        from gpuwm.moving_restart import _version
        try:
            return self.state is not None and _version(Path(path)) == self.state.version
        except OSError:
            return False

    def carry(self, warm, cfg, start, exact):
        from gpuwm.offline_child_carry import Carry
        from gpuwm.offline_child_resume import checkpoint_step
        from fractions import Fraction
        if self.state is None:
            return None
        old = self.state
        dt = exact if exact is not None else Fraction(cfg.dt).limit_denominator(1_000_000)
        if (tuple(warm["shift"]) != (0, 0) or warm.get("strip") is not None
                or not self.matches(warm["checkpoint"]) or old.cfg != _signature(cfg)
                or old.epoch != warm.get("epoch")
                or old.origin + timedelta(seconds=old.elapsed) != start
                or checkpoint_step(old.elapsed, dt) != old.steps):
            del old
            self.fallback("configuration, clock or checkpoint changed")
            return None
        return Carry(Path(warm["checkpoint"]), (0, 0), None, old.steps, old.elapsed,
                     old.origin, old.epoch, old.live_clock)

    def accept(self, cfg, geography, initial, carry, eligible):
        if not self.keep and self.state is None:
            return False
        if not eligible or geography is None or not supported(cfg):
            self.keep = False
            self.fallback("execution route requires restart")
            return False
        self.geometry = _ground(geography, initial)
        if self.state is None:
            import cupy as cp
            self.pool_base = cp.get_default_memory_pool().used_bytes()
            return False
        if (carry is None or self.geometry != self.state.geometry
                or not self.matches(carry.checkpoint)):
            self.keep = False
            self.fallback("ground, placement or checkpoint changed")
            return False
        return True

    def save(self, child, driver, stepper, cfg, origin, steps, clock, restart, epoch, limit, profile):
        from gpuwm.moving_restart import _version
        from gpuwm.offline_child_clock import clock_block
        if self.keep:
            self.state = Resident(_signature(cfg), self.geometry, child, driver, stepper,
                                  origin, float(clock.elapsed_seconds), steps, _version(restart),
                                  epoch, self.pool_base, limit, profile,
                                  clock_block(clock) if cfg.use_adaptive_time_step else None)
        else:
            self.state = None
        self.reusable = 0


def resume(child, driver, cfg, carry):
    """The zero-shift carry contract, with a verified in-process producer."""
    from gpuwm.offline_child_carry import CARRY_CONTRACT, live_arrays
    from gpuwm.core.microphysics import normalize_spec_zone_ring_after_restore
    from gpuwm.core.lightning import invalidate_host_clock

    normalize_spec_zone_ring_after_restore(child, cfg, relocated=False)
    invalidate_host_clock(child)
    print("gpuwm downscale --follow: unchanged box, continuing on the resident state", flush=True)
    return {"contract": CARRY_CONTRACT, "checkpoint": str(carry.checkpoint),
            "shift_child_cells": [0, 0], "clock_seconds": carry.seconds,
            "clock_steps": carry.steps, "physics_epoch_seconds": carry.epoch,
            "strip_accumulations": None, "start": "carried", "arrays": len(live_arrays(child, driver)),
            "overlap_fraction": 1.0, "overlap_cells": cfg.nx * cfg.ny, "strip_cells": 0,
            "strip_arrays_from": {}, "ground_settings_changed": {}, "rk_seeds_refreshed": [],
            "resident_continuation": True}
