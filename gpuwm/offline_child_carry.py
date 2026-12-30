"""A following child with its own configuration, carried whole over a move.

``gpuwm downscale --follow MODE --child-config FILE`` runs a following child
whose physics, levels and clock are its own file's.  Its segments are one
forecast: every move is a restart of the child onto a moved grid, not a new
start warmed by the old one (:mod:`gpuwm.offline_child_warm`, the seam of a
following child derived from its parent).

* **The clock goes on.**  Model time, the step count, the radiation, PBL and
  history alarms and the severe weather start-up minutes count from the first
  segment's start, so a move is not a cold start of any scheme.
* **Ground both places share keeps every word the checkpoint holds**: the
  state, the subgrid turbulence energy, the land, the held tendencies and
  fluxes, the running means and maxima, the rain.  A child that does not move
  at a seam is the unbroken child, word for word.
* **Freshly covered ground** starts as the child's first segment did, from
  the parent at this moment, on the child's own levels and terrain: the air,
  the water, the turbulence energy a cold start gives, the land.  What a
  parent file does not hold and a cold start leaves at zero until its scheme
  runs (the fluxes, the ground's vapour, the radiation at the ground, the held
  tendencies, the PBL turbulence) comes from the nearest column the child had, land from land and
  water from water: with a radiation call many minutes away a strip without
  sun and sky would cool like a night.  Rain is the parent's since the start.
* A move larger than the child shares no ground.  Everything then comes from
  the parent, the clock still goes on, and the schemes start cold there
  (``domain_start_offset``, as a nest born in a running forecast has).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

import numpy as np

from gpuwm.ingest import host_arrays
from gpuwm.ingest.field_formula import compute, count
from gpuwm.io import npfiles
from gpuwm.offline_child_warm import (
    STRIP_ACCUMULATOR_HISTORY, WarmStartRefusal, _strip_mask)

CARRY_CONTRACT = "gpuwm.offline-child-whole-carry.v1"

#: Settings the child's own ground decides (gpuwm.acoustic_adaptation): they
#: may differ between two places of one child, and the new place's are used.
GROUND_SETTINGS = ("epssm", "time_step_sound")

#: Surface fields a cold start gives a whole value: the ground itself and the
#: land state, which belongs to the parent's soil, skin and snow at this
#: moment.  Every other surface field of a new column is the nearest old one's.
LAND_START = frozenset({
    "smfr3d", "keepfr3dflag", "sst", "sstsk", "tsk_save", "xicem",
    "xice_save", "albedo", "albsol", "emiss", "embck", "znt", "mavail",
    "tyr", "tyra", "tdly", "tlag",
    # Fresh ground has its own snow, with no hail history in a parent file.
    "ruc_hail_pack",
    # A lake on fresh ground starts as the first segment's lakes did: the
    # nearest old column can be land, which holds no water at all.
    "lake_columns", "lake_static", "lake_latitude",
    # Noah-MP's snow layers, laid out for the snow that lies there
    "isnowxy", "snicexy", "snliqxy", "tsnoxy", "zsnsoxy", "sneqvoxy", "alboldxy"})

#: The water on the leaves: where it rained the parent knows, not the nearest
#: old column.  A parent whose files hold none leaves the start dry, and only
#: then a new column takes the nearest old one's.
LEAF_WATER = frozenset({"canwat", "canliqxy", "canicexy"})

#: Land and near-surface fields a scheme works out in its first step and only
#: goes on from later (RUC's ktau == 1 block, the surface layer's
#: itimestep == 1).  A start leaves them empty and a move is no first step, so
#: a new column takes the nearest old one's: with RUC's ground vapour left at
#: 0 the strip took up latent heat and its skin fell 7 K in a minute.
FIRST_STEP = frozenset({
    "soilt1", "tsnav", "qvg", "qcg", "qsg", "dew", "rhosnf", "precipfr", "sfcexc",
    "qsfc", "ust", "psfc", "t2", "q2", "th2", "u10", "v10"})

#: Driver arrays that are rain on its way to the ground or a convective
#: scheme's memory: nothing of the kind has happened on new ground.
STARTS_EMPTY = ("cumulus/", "driver/cumulus_tendencies/", "driver/pending_rainbl")

#: Namespaces filled from the nearest old column.
FROM_THE_NEAREST = ("driver/", "held/", "pbl/", "diag/", "radiation/")


@dataclass(frozen=True)
class Carry:
    """One seam: what the earlier segment left, and where its clock stands."""

    checkpoint: Path
    shift: tuple[int, int]
    strip: Path | None
    steps: int
    seconds: float
    origin: datetime
    #: Model seconds at which the child's schemes last started cold; None
    #: when that was the first segment's start.
    epoch: float | None
    #: How a variable clock stood there (gpuwm.offline_child_clock); None under a fixed step.
    live_clock: dict | None = None

    def apply(self, child, cfg, driver, state=None) -> dict:
        return apply_carry(child, cfg, driver, self, state)


def open_carry(warm, cfg, *, start_time, step=None, header=None) -> Carry:
    """The seam ``warm`` names, its clock held to this segment's start.

    ``header`` is the checkpoint's own while its file is still written
    (gpuwm.moving_close).
    """
    from gpuwm.io.restart import read_restart_header
    from gpuwm.offline_child_resume import checkpoint_step

    path = Path(warm["checkpoint"])
    header = read_restart_header(path) if header is None else header
    exact = step if step is not None else Fraction(cfg.dt).limit_denominator(1_000_000)
    steps = checkpoint_step(header["elapsed_seconds"], exact)
    if steps is None:
        raise WarmStartRefusal(
            f"{path} stands at {header['elapsed_seconds']} s, which is no whole "
            f"number of this child's {cfg.dt:g} s steps")
    seconds = Fraction(exact) * steps
    origin = start_time - timedelta(microseconds=round(seconds * 1_000_000))
    written = header.get("domain_start_time")
    if written is not None and datetime.fromisoformat(written) != origin:
        raise WarmStartRefusal(
            f"{path} belongs to a child that began at {written}; a segment "
            f"from {start_time.isoformat()} that goes on after {float(seconds):g} s "
            f"began at {origin.isoformat()}")
    return Carry(checkpoint=path, shift=tuple(int(n) for n in warm["shift"]),
                 strip=None if warm.get("strip") is None else Path(warm["strip"]),
                 steps=steps, seconds=float(seconds), origin=origin,
                 epoch=warm.get("epoch"), live_clock=header if "adaptive_clock" in header else None)


def _plan(cfg, shift):
    """The move at ratio 1, between two placements that differ by ``shift``."""
    from gpuwm.core.nest_relocation import Placement, plan_relocation

    base = 1 + max(abs(shift[0]), abs(shift[1]))
    return plan_relocation(
        placement_from=Placement(grid_id=int(cfg.grid_id), i_parent_start=base,
                                 j_parent_start=base),
        placement_to=Placement(grid_id=int(cfg.grid_id),
                               i_parent_start=base + shift[0],
                               j_parent_start=base + shift[1]),
        parent_grid_ratio=1, child_nx=int(cfg.nx), child_ny=int(cfg.ny))


def _host(value) -> np.ndarray:
    return value.get() if hasattr(value, "__cuda_array_interface__") else np.asarray(value)


def live_arrays(child, driver) -> dict:
    """The new child's own arrays under the checkpoint's names."""
    from gpuwm.io.restart import (_driver_manifest, _scratch_manifest,
                                  held_output_scratch_manifest, state_manifest)

    return {**state_manifest(child), **_scratch_manifest(child),
            **held_output_scratch_manifest(child),
            **({} if driver is None else _driver_manifest(driver))}


def _source(key: str) -> str:
    """Where a new column's value of ``key`` comes from: "start", "empty" or "nearest"."""
    from gpuwm.ingest.moved_ground import STATICS
    from gpuwm.ingest.relocation_init import LAND_SURFACE_CONTINUATION_FIELDS

    if key.startswith(STARTS_EMPTY):
        return "empty"
    if key.startswith("fields/"):
        name = key[len("fields/"):]
        own = name not in FIRST_STEP and (name in STATICS or name in LAND_START or name in LEAF_WATER
                                          or name in LAND_SURFACE_CONTINUATION_FIELDS or name.startswith("mosaic"))
        return "start" if own else "nearest"
    return "nearest" if key.startswith(FROM_THE_NEAREST) else "start"


class _Nearest:
    """The nearest old interior column of every new cell, by land and water."""

    def __init__(self, plan, *, nx: int, ny: int, ring: int, land):
        self.shift, self.ring = (int(plan.shift_j), int(plan.shift_i)), int(ring)
        self.nx, self.ny = nx, ny
        self.inside = host_arrays.neither(_strip_mask(plan, (ny, nx), ring=ring))
        self.donors = host_arrays.carry_donors(self.inside, land)
        self.plan = plan
        self.maps = {}

    def _places(self, ny, nx, keep_ring):
        # The window's own words lie in the map itself. The donor map
        # already maps each old interior cell to itself. Only mass-grid
        # physics fields keep donor values on the old ring.
        window = None if keep_ring else self.plan.window((ny, nx))
        donors = self.donors if (ny, nx) == (self.ny, self.nx) else None
        return host_arrays.carry_places((ny, nx), window, self.shift, self.ring, donors)

    def gather(self, old, keep_ring):
        """The old columns of a field side by side, and which one every new cell takes."""
        ny, nx = old.shape[-2:]
        key = (ny, nx, keep_ring)
        if key not in self.maps:
            self.maps[key] = self._places(*key)
        return old.reshape(old.shape[:-2] + (ny * nx,)), self.maps[key]


def _kept_rectangle(window, inside):
    """The rows and columns of the new place that take the old child's words: ``window``'s, or with ``inside`` (flags)
    the cells flagged there; None when those are no rectangle."""
    if inside is None:
        return None if window is None else (window[0][0], window[1][0])
    box = host_arrays.flag_box(inside)
    if box is None:
        return None
    rows, columns = slice(box[0], box[1] + 1), slice(box[2], box[3] + 1)
    whole = (rows.stop - rows.start) * (columns.stop - columns.start)
    return (rows, columns) if host_arrays.flagged(inside) == whole else None


def _start_around(target, old, kept):
    """A start's array on the host, in ``old``'s type: from the card come only the bands around ``kept``, which the
    caller fills; None when that saves nothing.

    THE COST THIS REMOVES: a move fetched the newborn child whole, 0.3 s for 270 x 270 x 64, and wrote the old
    child's words over all of it but a strip.
    """
    if kept is None or not hasattr(target, "__cuda_array_interface__"):
        return None
    (rows, columns), (ny, nx) = kept, old.shape[-2:]
    if 2 * (rows.stop - rows.start) * (columns.stop - columns.start) < ny * nx:
        return None
    bands = ((slice(0, rows.start), slice(0, nx)), (slice(rows.stop, ny), slice(0, nx)),
             (rows, slice(0, columns.start)), (rows, slice(columns.stop, nx)))
    return host_arrays.paste_windows(np.empty(old.shape, old.dtype), [
        (host_arrays.contiguous(_host(target[(..., *band)]), old.dtype), band)
        for band in bands if band[0].stop > band[0].start and band[1].stop > band[1].start])


def merge_payload(stored: dict, live: dict, plan, cfg, *, strip_values=None) -> tuple[dict, dict]:
    """The moved child's checkpoint arrays: old words on shared ground.

    ``stored`` is the earlier child's arrays, ``live`` the newborn child's at
    the new place, both under the checkpoint's names.  Returns the merged
    arrays and what filled the strip, key by key.  ``stored`` is emptied on
    the way: a large child's checkpoint is held once, not twice.
    """
    nx, ny = int(cfg.nx), int(cfg.ny)
    planes = {(ny, nx), (ny, nx + 1), (ny + 1, nx)}
    ring = int(getattr(cfg, "spec_zone", 1) or 0)
    xland = live.get("fields/xland")
    land = np.ones((ny, nx), bool) if xland is None else compute("xland < 1.5", xland=_host(xland))
    nearest = _Nearest(plan, nx=nx, ny=ny, ring=ring, land=land)
    unmoved = nearest.inside
    from gpuwm.child_inputs import read_beside

    def finish(key):
        shape, future = pending.pop(key)
        merged[key] = future.result().reshape(shape)

    merged, filled, pending = {}, {}, {}
    interior = _kept_rectangle(None, unmoved)
    for key in list(stored):
        old = stored.pop(key)
        if old.ndim < 2 or tuple(old.shape[-2:]) not in planes:
            if old.size >= nx * ny:
                raise WarmStartRefusal(
                    f"{key} is {tuple(old.shape)}, which is no {ny} x {nx} plane of "
                    "columns, so it cannot follow the ground of a moving child; run "
                    "this configuration without --follow")
            merged[key] = old
            continue
        source = _source(key)
        target = live.get(key)
        if source == "start" and key[len("fields/"):] in LEAF_WATER and target is not None and not count(
                "value != 0", value=_host(target)):
            source = "nearest"
        if source == "start" and target is not None and tuple(target.shape) == tuple(old.shape):
            on_ring = key.startswith("fields/") and tuple(old.shape[-2:]) == (ny, nx)
            value = _start_around(target, old, interior if on_ring else _kept_rectangle(plan.window(old.shape), None))
            if value is None:
                value = host_arrays.contiguous(_host(target), old.dtype)
            if value is target:
                value = host_arrays.duplicate(value)
        elif source == "nearest":
            keep_ring = key.startswith("fields/") and old.shape[-2:] == (ny, nx)
            flat, places = nearest.gather(old, keep_ring)
            # Use the current run's bounded reader pool for large host
            # gathers. All device reads stay on the owning thread.
            if pending:
                first = next(iter(pending))
                if pending[first][1].done():
                    finish(first)
            future = (read_beside(host_arrays.take_columns, flat, places)
                      if old.nbytes >= 1 << 20 and len(pending) < 3 else None)
            if future is not None:
                merged[key] = None  # preserve checkpoint order
                pending[key] = old.shape, future
            else:
                merged[key] = host_arrays.take_columns(flat, places).reshape(old.shape)
            filled[key] = source
            continue
        else:
            source, value = "empty", np.zeros_like(old)
        # Physics never ran on the old child's specified ring, so its
        # surface is still the start's: the new value, not that one.
        ours = unmoved if key.startswith("fields/") and value.shape[-2:] == (ny, nx) else None
        merged[key] = host_arrays.carry_window(value, old, plan.window(old.shape), ours)
        filled[key] = source
    for key in list(pending):
        finish(key)
    for slot in STRIP_ACCUMULATOR_HISTORY:
        key, seeded = f"scratch/{slot}", (strip_values or {}).get(slot)
        if key not in merged or seeded is None:
            continue
        if tuple(seeded.shape) != (ny, nx):
            raise WarmStartRefusal(
                f"strip accumulation {slot} is {tuple(seeded.shape)}, the child's is {(ny, nx)}")
        dtype = merged[key].dtype
        merged[key] = host_arrays.choose(unmoved, merged[key], host_arrays.contiguous(seeded, dtype), dtype=dtype)
        filled[key] = "parent"
    _new_ground_after_its_first_step(merged, unmoved, cfg)
    return merged, filled


def _new_ground_after_its_first_step(merged, inside, cfg) -> None:
    """What the first step does to the land of a start, done on the new ground: a move is no first step.

    * ``alb_sol = 1``: the albedo of bare and planted ground at this height of the sun, worked out at a radiation call.
      Until the next one, up to twelve minutes on, the strip had the overhead sun's 0.19 beside 0.23.  ``coszen`` is
      the sun of the last call, so this gives the word that call would have given.
    * Noah and Noah-MP mark the soil under water with 1 and 273.16 K; the strip's lakes kept the shore's soil for good.
    """
    solar = ("albedo", "albbck", "xland", "snow", "xice", "ivgtyp", "albsol", "albbcksol")
    if all(f"fields/{name}" in merged for name in (*solar, "coszen")):
        from gpuwm.core.solar_albedo import update_solar_albedo_host

        fields = {name: host_arrays.duplicate(host_arrays.contiguous(
            merged[f"fields/{name}"], np.int32 if name == "ivgtyp" else np.float32)) for name in solar}
        update_solar_albedo_host(fields, host_arrays.contiguous(merged["fields/coszen"], np.float32), initialize=True)
        for name in ("albsol", "albbcksol"):
            old = merged[f"fields/{name}"]
            merged[f"fields/{name}"] = host_arrays.choose(inside, old, fields[name], dtype=old.dtype)
    if int(getattr(cfg, "sf_surface_physics", 0)) in (2, 4) and "fields/xland" in merged:
        dry = compute("inside | (xland < 1.5)", inside=inside, xland=merged["fields/xland"])
        for name, value in (("smois", 1.0), ("tslb", 273.16), ("smstav", 1.0), ("smstot", 1.0)):
            old = merged.get(f"fields/{name}")
            if old is not None:
                merged[f"fields/{name}"] = host_arrays.choose(dry, old, old.dtype.type(value), dtype=old.dtype)


def _what_a_first_step_makes(child, cfg, stored) -> None:
    """Give a newborn child the arrays its first step would make, where the earlier child's checkpoint holds them.

    THE BREAKAGE: a start has none of them, so new ground took 0.  Under ``GPUWM_WRF_EXACT=1`` the held radiative
    heating is divided by the carried column mass: with no mass it was 10,000 times too strong at the lowest level of
    the strip, the air there stood at 88 K a minute after the second move and the run ended.  With ``diff_opt = 1`` the
    mixing works on theta less its base state, which jumped by the whole base state at the old edge.
    """
    from gpuwm.core.dycore import WRF_MU_HALO_SLOT, WRF_MUTS_SLOT, initialize_coordinate_reference

    for slot, value in ((WRF_MUTS_SLOT, lambda: child.total_mu()), (WRF_MU_HALO_SLOT, lambda: child.mup)):
        if f"scratch/{slot}" in stored and child.existing_scratch(slot) is None:
            child.scratch(child.mup.shape, slot)[...] = value()
    if "scratch/diff1_theta_initial" in stored:
        initialize_coordinate_reference(child, cfg, evolved=False)


def _strip_values(strip) -> dict:
    if strip is None:
        return {}
    with npfiles.load(strip, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _settled(cfg) -> dict:
    """The ground's settings as this place chose them."""
    values = dataclasses.asdict(cfg)
    # A variable clock chooses the acoustic steps of every step itself.
    return {name: values[name] for name in GROUND_SETTINGS if name in values
            and not (name == "time_step_sound" and values.get("use_adaptive_time_step"))}


def _start_on_new_ground(child, cfg, carry, receipt) -> dict:
    """A move that shares no ground: the parent's state, the forecast's clock."""
    rain = _strip_values(carry.strip)
    for slot in STRIP_ACCUMULATOR_HISTORY:
        target, seeded = child.existing_scratch(slot), rain.get(slot)
        if target is not None and seeded is not None:
            value = np.broadcast_to(host_arrays.contiguous(seeded, np.float32), target.shape)
            if hasattr(target, "__cuda_array_interface__"):
                import cupy as cp
                value = cp.asarray(value)
            target[...] = value
    from gpuwm.core.dycore import initialize_coordinate_reference
    initialize_coordinate_reference(child, cfg, evolved=False)   # the clock has run, this state never stepped
    child.domain_start_offset = carry.seconds
    return {**receipt, "start": "cold", "physics_epoch_seconds": carry.seconds,
            "overlap_fraction": 0.0, "overlap_cells": 0,
            "strip_cells": int(cfg.nx) * int(cfg.ny),
            "cold_reason": (
                f"a move of {carry.shift} child cells is larger than this "
                f"{cfg.nx}x{cfg.ny} child, so it shares no ground with the earlier "
                "one; it starts from the parent here")}


def apply_carry(child, cfg, driver, carry: Carry, state=None) -> dict:
    """Continue the earlier segment's child in ``child``, at its new place.

    Every refusal comes before the first array is written. ``state`` is the
    checkpoint's ``(header, arrays)`` when its writer still holds them
    (gpuwm.moving_close); otherwise the file is read.
    """
    from gpuwm.io import restart
    from gpuwm.offline_child_resume import wrong_strict_child

    path = carry.checkpoint
    plan = _plan(cfg, carry.shift)
    receipt = {"contract": CARRY_CONTRACT, "checkpoint": str(path),
               "shift_child_cells": list(carry.shift), "clock_seconds": carry.seconds,
               "clock_steps": carry.steps, "physics_epoch_seconds": carry.epoch,
               "strip_accumulations": None if carry.strip is None else str(carry.strip)}
    if plan.disjoint:
        return _start_on_new_ground(child, cfg, carry, receipt)
    # Consume the bounded read started at admission. The file identity,
    # loader and options must still match. All validation stays below.
    from gpuwm.moving_restart import load_at_seam
    header, stored = (load_at_seam(restart._load_restart, path, with_arrays=True)
                      if state is None else state)
    wrong = wrong_strict_child(path, header)
    if wrong:
        raise WarmStartRefusal(f"{path} cannot be continued: {wrong}")
    ground = _settled(cfg)
    changed = {name: [header["config"].get(name), value] for name, value in ground.items()
               if header["config"].get(name) != value}
    try:
        restart._require_rrtmg_variant_match(header, cfg, path)
        restart._require_current_algorithm_identities(header, cfg, path)
        restart._require_config_match({**header["config"], **ground}, cfg, path)
        hailcast = restart.resume_hailcast_version(header, cfg, path)
        restart._require_nssl2_restart_contract(header, cfg, path)
    except restart.RestartMismatchError as error:
        raise WarmStartRefusal(f"{path} is no earlier segment of this child: {error}") from error
    expected = {f"state/{name}" for name in restart.serialized_state_attrs(child)
                if getattr(child, name, None) is not None}
    held = {key for key in stored if key.startswith("state/")}
    if held != expected:
        raise WarmStartRefusal(
            f"{path} does not hold this child's state (missing {sorted(expected - held)}, "
            f"extra {sorted(held - expected)})")
    filled = {}
    if any(carry.shift):
        _what_a_first_step_makes(child, cfg, stored)
        stored, filled = merge_payload(stored, live_arrays(child, driver), plan, cfg,
                                       strip_values=_strip_values(carry.strip))
        gid = int(cfg.grid_id)
        # The rain a move left on the ring is history, not a leftover of an
        # old release (restart._grid_relocated).
        header = {**header, "relocation": {**(header.get("relocation") or {}),
                                           "moved_grid_ids": [gid]}}
    elapsed = float(header["elapsed_seconds"])
    version = int(header["format_version"])
    try:
        for key, value in stored.items():
            if key.startswith("state/"):
                restart._check_array(value, getattr(child, key[len("state/"):]), key)
            elif key.startswith("scratch/"):
                restart._validate_scratch_target(child, key[len("scratch/"):], value, key)
        restart._validate_member_namespaces(stored, child, driver, path, version, cfg=cfg)
        if driver is not None:
            restart._validate_driver_payload(stored, header, child, driver, elapsed, version, cfg=cfg)
    except restart.RestartMismatchError as error:
        raise WarmStartRefusal(f"{path} does not fit the child at its new place: {error}") from error
    restart._apply_validated_restart(restart._ValidatedRestart(
        path=path, header=header, stored=stored, format_version=version, elapsed=elapsed,
        hailcast_version=hailcast, severe_note=None), child, cfg)
    if carry.epoch is not None:
        child.domain_start_offset = float(carry.epoch)
    seeded = []
    if any(carry.shift):
        from gpuwm.core.diagnostics import update_diagnostics
        from gpuwm.ingest.nest_init import seed_rk_time_t_copies
        update_diagnostics(child, int(getattr(cfg, "hypsometric_opt", 1)))
        # thp0 of a moist-theta child is carried, not a copy to renew.
        carried_t0 = {name: getattr(child, name).copy() for name in ("thp0",)
                      if f"state/{name}" in stored and getattr(child, name, None) is not None}
        seeded = list(seed_rk_time_t_copies(child))
        for name, value in carried_t0.items():
            getattr(child, name)[...] = value
    by_source: dict[str, int] = {}
    for source in filled.values():
        by_source[source] = by_source.get(source, 0) + 1
    return {**receipt, "start": "carried", "arrays": len(stored),
            "overlap_fraction": float(plan.overlap_fraction),
            "overlap_cells": int(plan.overlap_cells),
            "strip_cells": int(plan.child_cells - plan.overlap_cells),
            "strip_arrays_from": by_source,
            "strip_arrays_empty": sorted(key for key, source in filled.items() if source == "empty"),
            "ground_settings_changed": changed,
            "rk_seeds_refreshed": seeded}


__all__ = ["CARRY_CONTRACT", "Carry", "apply_carry", "live_arrays",
           "merge_payload", "open_carry"]
