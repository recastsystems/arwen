"""A downscaled child that starts warm from an earlier child of itself.

``gpuwm downscale --warm-from CHECKPOINT --warm-shift DI,DJ`` builds the
child at its placement from the parent exactly as a cold start does, then
carries what an earlier child at a nearby placement had integrated over the
ground both share.  It is the offline counterpart of a moving nest's move
(:mod:`gpuwm.core.nest_relocation`), and it uses the same pieces:

* the restart layer's serialised state (:func:`gpuwm.core.nest_relocation.
  relocatable_attrs`) is stamped bitwise onto the overlap by
  :func:`gpuwm.core.nest_relocation.transplant_overlap`, with the same
  index-space window (``dst[d] <- src[d + shift]``);
* the land-surface continuation fields (:data:`gpuwm.ingest.relocation_init.
  LAND_SURFACE_CONTINUATION_FIELDS`) and the accumulated-precipitation slots
  (:data:`gpuwm.core.physics_continuation.STRIP_ACCUMULATORS`) follow the
  same window;
* the EOS diagnostics are re-derived against the child's own base state,
  as :func:`gpuwm.ingest.relocation_init.rederive_after_transplant` does
  after a move, and the RK time-t copies are re-seeded.

The freshly covered strip keeps the cold start from the parent.  Its
accumulated precipitation is the parent's since the first segment began
(the moving runner writes it, :func:`gpuwm.moving_downscale.
strip_accumulations`), so a rain total has no band of too little rain along
the leading edge, the rule WRF applies to a moving nest's exposed cells; the
earlier child's specified ring, where it lands inside the new one, takes the
parent's too (its microphysics never ran there).

``DI,DJ`` is the move in CHILD cells, new placement minus old: a child that
moved one parent cell east at ratio 3 is ``3,0``.  The earlier checkpoint
must have this child's shape; anything else is refused by name.  A move
larger than the child shares no ground with it, so nothing is carried: the
child keeps its cold start from the parent, and every cell takes the
parent's rain since the child began.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gpuwm.io import npfiles

#: The parent history variable each accumulated-precipitation slot is
#: seeded from on fresh ground (WRF Registry names).
STRIP_ACCUMULATOR_HISTORY = {
    "mp_rainnc": "RAINNC",
    "cu_rainc": "RAINC",
    "mp_snownc": "SNOWNC",
    "mp_graupelnc": "GRAUPELNC",
    "mp_hailnc": "HAILNC",
}

#: RUC's vapour, cloud water and temperature at the ground.  Its first step,
#: which every segment has, goes on from them when they are given and takes
#: saturated ground when they are not.
GROUND_FIELDS = ("qvg", "qcg", "soilt1")

WARM_START_CONTRACT = "gpuwm.offline-child-warm-start.v1"


class WarmStartRefusal(ValueError):
    """A warm start that cannot be applied, with the reason."""


def parse_warm_shift(raw) -> tuple[int, int]:
    parts = str(raw).split(",")
    if len(parts) != 2:
        raise ValueError(f"--warm-shift must be DI,DJ in child cells, got {raw!r}")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(
            f"--warm-shift must be two whole numbers of child cells, got {raw!r}"
        ) from None


def _load(path: Path):
    from gpuwm.io.restart import _HEADER_KEY, _decode_header

    with npfiles.load(path, allow_pickle=False) as data:
        header = _decode_header(data, path)
        stored = {key: data[key] for key in data.files if key != _HEADER_KEY}
    return header, stored


def _stamp(target, source, plan) -> int:
    """Overlap copy of one (…, ny, nx) field; returns the cells stamped."""
    window = plan.window(source.shape)
    if window is None:
        return 0
    (dst_j, src_j), (dst_i, src_i) = window
    chunk = np.ascontiguousarray(source[..., src_j, src_i])
    if hasattr(target, "__cuda_array_interface__"):
        import cupy as cp

        chunk = cp.asarray(chunk)
    target[..., dst_j, dst_i] = chunk
    return int((dst_j.stop - dst_j.start) * (dst_i.stop - dst_i.start))


def carry_ground(fields, stored, plan, names, own, checkpoint) -> dict:
    """The earlier child's ``fields/`` arrays ``names`` on shared ground; ``own`` cells keep this child's start."""
    land = {}
    for name in names:
        source = stored.get(f"fields/{name}")
        target = fields.get(name) if hasattr(fields, "get") else None
        if source is None or target is None:
            continue
        if tuple(source.shape) != tuple(target.shape):
            raise WarmStartRefusal(
                f"land field {name} is {tuple(source.shape)} in {checkpoint} "
                f"and {tuple(target.shape)} on this child")
        kept = None if own is None else target[..., own].copy()
        land[name] = _stamp(target, source, plan)
        if kept is not None:
            target[..., own] = kept
    return land


def _lakes_of_another_ice(fields, stored, plan, cfg):
    """Lake cells the earlier child ran as ice and this one starts as water, or the reverse.

    A segment binds the newest lake analysis at its own start, so a lake can
    freeze or open between two of them.  Such a cell keeps its own start: the
    earlier child's XICE and soil column would contradict its land-use category.
    ``None`` when there is none.
    """
    carried = stored.get("fields/xice")
    if carried is None or any(fields.get(name) is None for name in ("lakemask", "xland", "xice")):
        return None
    from gpuwm.ingest.lake_ice_surface import ice_threshold
    ice = fields["xice"].copy()
    _stamp(ice, carried, plan)
    differ = ((fields["lakemask"] == 1)
              & ((ice >= np.float32(ice_threshold(cfg))) != (fields["xland"] < 1.5)))
    return differ if bool(differ.any()) else None


def _strip_mask(plan, shape, ring: int = 0) -> np.ndarray:
    """True on the cells of a (ny, nx) field that take the parent's rain.

    The cells the overlap did NOT cover, and -- WRF's rule for a moving
    nest, :mod:`gpuwm.core.physics_continuation` -- the earlier child's
    specified ring (``ring`` cells wide) where it lands inside the new
    footprint: the earlier child's microphysics never ran there, so its rain
    total is not a total, and kept it drew a line of too little rain inside
    the new child, one per move.
    """
    from gpuwm.ingest.host_arrays import carry_strip

    return carry_strip(shape, plan.window(shape), (int(plan.shift_j), int(plan.shift_i)), max(0, int(ring)))


def _seed_strip(target, mask, seeded) -> None:
    """``target[..., mask] = seeded[mask]`` for a total on the card or the host."""
    from gpuwm.ingest.host_arrays import choose, contiguous

    host = np.asarray(target.get() if hasattr(target, "get") else target)
    value = choose(mask, contiguous(seeded, host.dtype), host)
    if hasattr(target, "__cuda_array_interface__"):
        import cupy as cp

        value = cp.asarray(value)
    target[...] = value


def _start_cold(child, cfg, *, checkpoint, header, plan, shift, strip) -> dict:
    """The receipt of a move that shares no ground: nothing is carried, and
    the strip -- every cell -- takes the parent's rain since the child began.
    """
    strip_values = {}
    if strip is not None:
        with npfiles.load(strip, allow_pickle=False) as data:
            strip_values = {key: data[key] for key in data.files}
    existing = getattr(child, "existing_scratch", None)
    accumulators = {}
    for slot in STRIP_ACCUMULATOR_HISTORY:
        target = existing(slot) if callable(existing) else None
        if target is None:
            continue
        entry = {"overlap_cells": 0, "strip_cells": 0}
        seeded = strip_values.get(slot)
        if seeded is not None:
            if tuple(seeded.shape) != tuple(target.shape[-2:]):
                raise WarmStartRefusal(
                    f"strip accumulation {slot} is {tuple(seeded.shape)}, the "
                    f"child's is {tuple(target.shape)}")
            mask = _strip_mask(plan, tuple(target.shape[-2:]),
                               ring=int(getattr(cfg, "spec_zone", 1) or 0))
            _seed_strip(target, mask, seeded)
            entry["strip_cells"] = int(mask.sum())
        accumulators[slot] = entry
    return {
        "contract": WARM_START_CONTRACT,
        "checkpoint": str(checkpoint),
        "checkpoint_valid_time": header.get("valid_time"),
        "shift_child_cells": [int(shift[0]), int(shift[1])],
        "start": "cold",
        "cold_reason": (
            f"a move of ({int(shift[0])}, {int(shift[1])}) child cells is "
            f"larger than this {cfg.nx}x{cfg.ny} child, so it shares no "
            "ground with the earlier one; it starts from the parent here"),
        "overlap_fraction": 0.0,
        "overlap_cells": 0,
        "strip_cells": int(plan.child_cells),
        "state_fields_stamped": 0,
        "state_fields_skipped": {},
        "land_fields_stamped": [],
        "accumulators": accumulators,
        "strip_accumulations": None if strip is None else str(strip),
        "rk_seeds_refreshed": [],
    }


def _carry_lightning(existing, child, cfg, stored, header, plan) -> dict:
    """The flash counts since the start, the held rates, and the time of the next lightning call.

    THE BREAKAGE THIS PREVENTS: with ``gpuwm downscale --follow`` of a parent
    that runs ``lightning_option``, IC_FLASHCOUNT and CG_FLASHCOUNT started
    from zero at every move, and ``lightning_start_seconds`` silenced each
    segment's lightning again.  This child's clock starts at zero, so the
    earlier one's next call comes that much sooner.
    """
    option = int(getattr(cfg, "lightning_option", 0) or 0)
    clock = existing("ltng_ltngacttime") if option and callable(existing) else None
    due = stored.get("scratch/ltng_ltngacttime")
    if clock is None or due is None:
        return {}
    from gpuwm.core.lightning import invalidate_host_clock
    from gpuwm.lightning_contract import LIGHTNING_OPTIONS
    carried = {}
    for name in LIGHTNING_OPTIONS[option]["fields"]:
        target, source = existing(f"ltng_{name}"), stored.get(f"scratch/ltng_{name}")
        if target is not None and source is not None and tuple(source.shape) == tuple(target.shape):
            carried[name] = _stamp(target, source, plan)
    clock[0] = np.float32(max(float(due[0]) - float(header["elapsed_seconds"]), 0.0))
    invalidate_host_clock(child)
    return carried


def _carry_interval_rain(existing, cfg, stored, header, plan) -> dict:
    """The sums of ``prec_acc_dt`` so far, and the instant their intervals count from.

    THE BREAKAGE THIS PREVENTS: a child that ``gpuwm downscale --follow``
    moves every hour, with ``prec_acc_dt = 180``, began its three-hour
    PREC_ACC_NC again at every move, so it never held more than one hour.
    """
    epoch = (existing("prec_acc_epoch") if callable(existing)
             and float(getattr(cfg, "prec_acc_dt", 0.0) or 0.0) > 0 else None)
    since = stored.get("scratch/prec_acc_epoch")
    if epoch is None or since is None:
        return {}
    carried = {}
    for slot in ("prec_acc_c", "prec_acc_nc", "snow_acc_nc", "graup_acc_nc"):
        target, source = existing(slot), stored.get(f"scratch/{slot}")
        if target is not None and source is not None and tuple(source.shape) == tuple(target.shape):
            carried[slot] = _stamp(target, source, plan)
    # This child's clock starts at zero where the earlier one's stood at its last step.
    origin = float(since[0]) + float(since[1]) - float(header["elapsed_seconds"])
    epoch[0] = np.float32(origin)
    epoch[1] = np.float32(origin - float(np.float32(origin)))
    return carried


def apply_warm_start(child, cfg, driver, *, checkpoint, shift,
                     strip=None, ground=False) -> dict:
    """Carry ``checkpoint``'s state onto ``child`` where the two overlap.

    Called by the offline runner after the cold-start child and its physics
    driver are built and before the stepper is made, so a streamed child's
    store is filled from the warmed state.  ``ground`` carries RUC's
    ``GROUND_FIELDS`` too (offline_child_run.takes_parent_ground).
    """
    from gpuwm.core.diagnostics import update_diagnostics
    from gpuwm.core.bucket_totals import MM_SLOTS, whole
    from gpuwm.core.severe_diagnostics import FILTER_SLOTS, active as severe_active
    from gpuwm.core.nest_relocation import (
        HostStateSnapshot, Placement, plan_relocation, relocatable_attrs,
        transplant_overlap)
    from gpuwm.ingest.nest_init import seed_rk_time_t_copies
    from gpuwm.ingest.relocation_init import LAND_SURFACE_CONTINUATION_FIELDS

    checkpoint = Path(checkpoint)
    shift_i, shift_j = (int(shift[0]), int(shift[1]))
    from gpuwm.moving_restart import load_at_seam
    header, stored = load_at_seam(_load, checkpoint)
    from gpuwm.offline_child_resume import wrong_strict_child
    wrong = wrong_strict_child(checkpoint, header)
    if wrong:
        raise WarmStartRefusal(
            f"--warm-from {checkpoint} cannot be used: {wrong}. Run the earlier child again, or start this one "
            "without --warm-from")
    config = header.get("config") or {}
    for key, live in (("nx", cfg.nx), ("ny", cfg.ny), ("nz", cfg.nz)):
        if key in config and int(config[key]) != int(live):
            raise WarmStartRefusal(
                f"{checkpoint} is a {config.get('nx')}x{config.get('ny')}x"
                f"{config.get('nz')} child and this one is {cfg.nx}x{cfg.ny}x"
                f"{cfg.nz}; a warm start carries state between placements of "
                "one child, never between two shapes")
    for key, live in (("dx", cfg.dx), ("dy", cfg.dy)):
        if key in config and not np.isclose(float(config[key]), float(live),
                                            rtol=1e-6):
            raise WarmStartRefusal(
                f"{checkpoint} was written at {key}={config[key]} and this "
                f"child runs {key}={live}; the overlap would not be the same "
                "ground")
    # The shift is in child cells, so the plan is taken at ratio 1 between
    # two placements that differ by exactly it (both kept 1-based).
    base = 1 + max(abs(shift_i), abs(shift_j))
    plan = plan_relocation(
        placement_from=Placement(grid_id=int(cfg.grid_id),
                                 i_parent_start=base, j_parent_start=base),
        placement_to=Placement(grid_id=int(cfg.grid_id),
                               i_parent_start=base + shift_i,
                               j_parent_start=base + shift_j),
        parent_grid_ratio=1, child_nx=int(cfg.nx), child_ny=int(cfg.ny))
    if plan.disjoint:
        # A move larger than the grid: no ground is shared, so there is no
        # state to carry, and the child keeps its cold start from the parent
        # at the new place -- the start its first segment had.  The whole
        # grid is fresh ground, so every cell takes the parent's rain since
        # the child began (the strip is the whole grid, as
        # moving_downscale.reseeded_after already counts it).  This used to
        # refuse, which ended a storm-following run at the first move longer
        # than its inner grid: a 1 km grid can jump 60 km at one move, and a
        # 96-cell 333 m grid inside it is 32 km across.
        return _start_cold(child, cfg, checkpoint=checkpoint, header=header,
                           plan=plan, shift=(shift_i, shift_j), strip=strip)

    names = [name for name in relocatable_attrs(child)
             if f"state/{name}" in stored]
    snapshot = HostStateSnapshot(
        {name: stored[f"state/{name}"] for name in names}, pinned=False)
    transplant = transplant_overlap(source_state=snapshot, target_state=child,
                                    plan=plan, attrs=names)

    fields = getattr(driver, "fields", None) or {}
    continuation = [*LAND_SURFACE_CONTINUATION_FIELDS, *(GROUND_FIELDS if ground else ())]
    if "ruc_hail_pack" in fields:
        continuation.append("ruc_hail_pack")
    if getattr(cfg, "sf_surface_mosaic", 0):
        # Tile identity, weights and prognostics move together. Newly exposed
        # ground keeps the cold start built from the new land-use fractions.
        from gpuwm.core.noah_mosaic import mosaic_array_shapes
        tiles = mosaic_array_shapes(cfg.mosaic_cat, cfg.ny, cfg.nx,
                                    urban=bool(cfg.sf_urban_physics))
        missing = [name for name in tiles if f"fields/{name}" not in stored
                   or name not in fields]
        if missing:
            raise WarmStartRefusal(
                f"Noah mosaic warm start lacks tile state {missing}. "
                "Use a checkpoint from a child with the same mosaic settings.")
        continuation.extend(tiles)
    own = _lakes_of_another_ice(fields, stored, plan, cfg)
    land = carry_ground(fields, stored, plan, continuation, own, checkpoint)
    # THE BREAKAGE THIS PREVENTS: ACHFX, ACLHF, the runoff and the melted snow of a following child began again
    # at every move, beside a rain total that counts from the start of the forecast.
    from gpuwm.core.physics_continuation import relocated_totals
    totals = {f"fields/{name}": whole(stored.get(f"fields/{name}"), stored.get(f"scratch/i_{name}"),
                                      config.get("bucket_j")) for name in relocated_totals()}
    land |= carry_ground(fields, totals, plan, relocated_totals(), None, checkpoint)

    accumulators = {}
    strip_values = {}
    if strip is not None:
        with npfiles.load(strip, allow_pickle=False) as data:
            strip_values = {key: data[key] for key in data.files}
    existing = getattr(child, "existing_scratch", None)
    for slot in STRIP_ACCUMULATOR_HISTORY:
        target = existing(slot) if callable(existing) else None
        source = stored.get(f"scratch/{slot}")
        # This child starts with empty bucket counters, so what the earlier
        # one emptied into its own (bucket_mm) goes back into the amount.
        if source is not None and slot in MM_SLOTS:
            source = whole(source, stored.get(f"scratch/{MM_SLOTS[slot]}"),
                           config.get("bucket_mm"))
        if target is None:
            continue
        entry = {"overlap_cells": 0, "strip_cells": 0}
        if source is not None and tuple(source.shape) == tuple(target.shape):
            entry["overlap_cells"] = _stamp(target, source, plan)
        seeded = strip_values.get(slot)
        if seeded is not None:
            if tuple(seeded.shape) != tuple(target.shape[-2:]):
                raise WarmStartRefusal(
                    f"strip accumulation {slot} is {tuple(seeded.shape)}, the "
                    f"child's is {tuple(target.shape)}")
            mask = _strip_mask(plan, tuple(target.shape[-2:]),
                               ring=int(getattr(cfg, "spec_zone", 1) or 0))
            _seed_strip(target, mask, seeded)
            entry["strip_cells"] = int(mask.sum())
        accumulators[slot] = entry

    # The running mean and variance a lightning jump is judged by.  Started
    # again at every segment they held nothing to compare with, and LTG_JUMP
    # differed from the unbroken run's.  The extremes themselves are zeroed by
    # the frame every segment ends on, so there is nothing of them to carry.
    filters = {}
    for slot in FILTER_SLOTS if severe_active(cfg) else ():
        target = existing(slot) if callable(existing) else None
        source = stored.get(f"scratch/{slot}")
        if target is not None and source is not None and tuple(source.shape) == tuple(target.shape):
            filters[slot] = _stamp(target, source, plan)

    # The hail planes no frame starts again: the run's largest stones and how long each column's updraft has
    # stood.  THE BREAKAGE THIS PREVENTS: with gpuwm downscale --follow the "entire-run" HAIL_MAX2D_RUN and
    # HAILCAST_RUNMAX started from zero at every move, and HAILCAST grew its stones in a storm just begun.
    from gpuwm.core import hail
    hail_run = {}
    for slot in hail.PERSISTENT:
        target = existing(slot) if callable(existing) and slot not in hail.WINDOW else None
        source = stored.get(f"scratch/{slot}")
        if target is not None and source is not None and tuple(source.shape) == tuple(target.shape):
            hail_run[slot] = _stamp(target, source, plan)

    lightning = _carry_lightning(existing, child, cfg, stored, header, plan)
    interval_rain = _carry_interval_rain(existing, cfg, stored, header, plan)

    update_diagnostics(child, int(getattr(cfg, "hypsometric_opt", 1)))
    seeded = seed_rk_time_t_copies(child)
    return {
        "contract": WARM_START_CONTRACT,
        "checkpoint": str(checkpoint),
        "checkpoint_valid_time": header.get("valid_time"),
        "shift_child_cells": [shift_i, shift_j],
        "overlap_fraction": float(plan.overlap_fraction),
        "overlap_cells": int(plan.overlap_cells),
        "strip_cells": int(plan.child_cells - plan.overlap_cells),
        "state_fields_stamped": int(transplant["stamped_field_count"]),
        "state_fields_skipped": dict(transplant["skipped"]),
        "land_fields_stamped": sorted(land),
        "accumulators": accumulators,
        **({"severe_filters": filters} if filters else {}),
        **({"hail_since_the_start": hail_run} if hail_run else {}),
        **({"lightning": lightning} if lightning else {}),
        **({"interval_precipitation": interval_rain} if interval_rain else {}),
        "strip_accumulations": None if strip is None else str(strip),
        "rk_seeds_refreshed": list(seeded),
    }


__all__ = ["STRIP_ACCUMULATOR_HISTORY", "WARM_START_CONTRACT",
           "WarmStartRefusal", "apply_warm_start", "parse_warm_shift"]
