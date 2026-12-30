"""Storm-following nests on command or automatically: the ``[storm_nests]`` key.

One table on any configuration (the HRRR v4 recipe is the headline; on a
tree with fixed nests they hang off the finest one) asks for fine nests that spawn on storms, follow them and stop on
their own.  It is authoring, not a new engine path: the table expands into
dormant ``[[domain]]`` slots that the existing lifecycle machinery runs
(``spawn`` / ``follow`` / ``retire`` / ``rearm``, docs/nest-lifecycle.md),
so every slot is priced before the first step and the prepared tree route
walks the run in legs (gpuwm.runtime.walk_spawn_legs).

Two ways a nest is born:

* **automatic** -- ``slots`` dormant slots watch the parent's 2-5 km updraft
  helicity (the running maximum since the last look, the consumer-owned
  ``uh_spawn_window``).  A slot fires on the strongest rotating storm in
  the parent that no live nest already covers, follows that storm's UH
  centroid, and retires when the UH under it stays quiet (the storm died
  or left the domain) or when it merges into an older nest's storm.
* **on command** -- each ``points`` entry (``{lat, lon, at}``) is one slot
  born at that point at that time (``at`` is an ISO time or seconds into
  the run), which then follows and retires exactly like an automatic one.

The defaults are the convection-allowing verification standard rather than
tuned numbers: 75 m2 s-2 of 2-5 km UH is the 3 km surrogate-severe
threshold (Sobash et al. 2011, 2016; the HRRR/HREF UH guidance), a nest is
kept while its storm stays above 25 m2 s-2, and it is retired after 30 min
below that once it has lived an hour.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path
from gpuwm.config_authority import read_config_tables

TABLE = "storm_nests"
SCHEMA = "gpuwm-storm-nests.v1"

#: Every key the table takes; any other is refused by name.
KEYS = frozenset({
    "slots", "max_slots", "dx_km", "size_km", "detector",
    "spawn_threshold", "follow_threshold", "fallback_threshold",
    "retire_threshold", "retire_sustained_s", "min_lifetime_s",
    "merge_overlap", "earliest_s", "latest_s", "cadence_s",
    "follow_cadence_s", "history_interval_s", "radt", "points",
    "max_firings", "rearm_cooldown_s", "vram_gib", "parent",
})
POINT_KEYS = frozenset({"lat", "lon", "at", "at_s", "name"})

DEFAULTS = {
    "slots": 3,
    "max_slots": 8,
    "dx_km": 1.0,
    "size_km": 240.0,
    "detector": "uh",
    "spawn_threshold": 75.0,
    "follow_threshold": 50.0,
    "fallback_threshold": 25.0,
    "retire_threshold": 25.0,
    "retire_sustained_s": 1800.0,
    "min_lifetime_s": 3600.0,
    "merge_overlap": 0.5,
    "cadence_s": 900.0,
    "follow_cadence_s": 900.0,
    "history_interval_s": 900.0,
    "radt": 5.0,
    "max_firings": 4,
    "rearm_cooldown_s": 1800.0,
}
#: Detector -> (spawn/follow/retire field, units).  ``reflectivity`` reads
#: the composite refl_10cm the parent stashes at its history cadence.
DETECTORS = {"uh": "m2 s-2", "reflectivity": "dBZ"}


class StormNestsRefusal(ValueError):
    """A ``[storm_nests]`` request this module will not author."""


def _number(table, key, *, positive=True):
    value = table[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(float(value)) or (positive and float(value) <= 0):
        raise StormNestsRefusal(
            f"[{TABLE}] {key} must be a finite {'positive ' if positive else ''}"
            f"number, got {value!r}")
    return float(value)


def resolve_options(table: dict) -> dict:
    """The table with defaults filled in, validated; unknown keys refused."""
    if not isinstance(table, dict):
        raise StormNestsRefusal(f"[{TABLE}] must be a table")
    unknown = sorted(set(table) - KEYS)
    if unknown:
        raise StormNestsRefusal(
            f"[{TABLE}] does not have key(s) {unknown}; it takes {sorted(KEYS)}")
    out = dict(DEFAULTS)
    out.update(table)
    if out["detector"] not in DETECTORS:
        raise StormNestsRefusal(
            f"[{TABLE}] detector must be one of {sorted(DETECTORS)}, got "
            f"{out['detector']!r}")
    slots = out["slots"]
    if slots != "auto" and (isinstance(slots, bool) or not isinstance(slots, int)
                            or slots < 0):
        raise StormNestsRefusal(
            f"[{TABLE}] slots must be a whole number >= 0 or \"auto\" "
            f"(priced from the card), got {slots!r}")
    for key in ("dx_km", "size_km", "spawn_threshold", "follow_threshold",
                "fallback_threshold", "retire_threshold", "cadence_s",
                "follow_cadence_s", "history_interval_s", "radt"):
        out[key] = _number(out, key)
    for key in ("retire_sustained_s", "min_lifetime_s", "rearm_cooldown_s"):
        out[key] = _number(out, key, positive=False)
    if not 0.0 < float(out["merge_overlap"]) <= 1.0:
        raise StormNestsRefusal(
            f"[{TABLE}] merge_overlap must be a fraction in (0, 1], got "
            f"{out['merge_overlap']!r}")
    for key in ("max_slots", "max_firings"):
        if isinstance(out[key], bool) or not isinstance(out[key], int) or out[key] < 1:
            raise StormNestsRefusal(f"[{TABLE}] {key} must be a whole number >= 1")
    points = out.get("points") or []
    if not isinstance(points, list):
        raise StormNestsRefusal(f"[{TABLE}] points must be an array of tables")
    for index, point in enumerate(points):
        if not isinstance(point, dict):
            raise StormNestsRefusal(f"[{TABLE}] points[{index}] must be a table")
        bad = sorted(set(point) - POINT_KEYS)
        if bad:
            raise StormNestsRefusal(
                f"[{TABLE}] points[{index}] does not have key(s) {bad}; it takes "
                f"{sorted(POINT_KEYS)}")
        for key in ("lat", "lon"):
            if key not in point:
                raise StormNestsRefusal(f"[{TABLE}] points[{index}] needs {key}")
    out["points"] = points
    return out


def _root(raw: dict) -> dict:
    domains = raw.get("domain")
    if isinstance(domains, dict):
        domains = [domains]
    if not isinstance(domains, list) or not domains:
        raise StormNestsRefusal(f"[{TABLE}] needs a configuration with a root [[domain]]")
    roots = [d for d in domains if int(d.get("parent_id", 0)) == 0]
    if len(roots) != 1:
        raise StormNestsRefusal(f"[{TABLE}] needs exactly one root domain")
    if any(d.get("spawn") is not None for d in domains):
        raise StormNestsRefusal(
            f"[{TABLE}] authors the dormant slots itself; this configuration "
            "already declares spawn tables. Use one or the other")
    return roots[0]


def _domains(raw: dict) -> list[dict]:
    domains = raw.get("domain")
    return [domains] if isinstance(domains, dict) else list(domains or [])


def _grid_id(domain: dict) -> int:
    return int(domain.get("grid_id", 1))


def _chain(raw: dict, options: dict | None = None) -> list[dict]:
    """The domains from the root down to the one the slots hang off.

    ``parent`` names it; by default it is the finest domain of the
    configuration's chain of fixed nests (the root when there are none), so
    a 12-3 km configuration gets its storm nests inside the 3 km grid.  A
    tree that branches needs ``parent``: the slots would otherwise land in
    one branch by accident.
    """
    root = _root(raw)
    domains = _domains(raw)
    by_id = {_grid_id(d): d for d in domains}

    def children(domain):
        return [d for d in domains if d is not domain
                and int(d.get("parent_id", 0)) == _grid_id(domain)]

    want = (options or {}).get("parent")
    if want is not None:
        if isinstance(want, bool) or not isinstance(want, int) or want not in by_id:
            raise StormNestsRefusal(
                f"[{TABLE}] parent = {want!r} names no [[domain]] of this "
                f"configuration (grids {sorted(by_id)})")
        chain = [by_id[want]]
        while chain[0] is not root:
            parent_id = int(chain[0].get("parent_id", 0))
            if parent_id not in by_id:
                raise StormNestsRefusal(
                    f"[{TABLE}] grid {_grid_id(chain[0])} names parent "
                    f"{parent_id}, which is not a [[domain]] of this configuration")
            chain.insert(0, by_id[parent_id])
        return chain
    chain = [root]
    while len(children(chain[-1])) == 1:
        chain.append(children(chain[-1])[0])
    if children(chain[-1]):
        raise StormNestsRefusal(
            f"[{TABLE}] grid {_grid_id(chain[-1])} has "
            f"{len(children(chain[-1]))} fixed nests; name the grid the storm "
            "nests hang off with [storm_nests] parent = <grid_id>")
    return chain


def _start_time(raw: dict) -> datetime:
    value = raw.get("experiment", {}).get("start_time")
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    if isinstance(value, str):
        return datetime.fromisoformat(value.replace("Z", "")).replace(tzinfo=None)
    raise StormNestsRefusal(f"[{TABLE}] needs [experiment] start_time to place timed points")


def _host_grid(raw: dict, chain: list[dict]):
    """The grid of the last domain of ``chain``, nested down from the root's."""
    grid = _root_grid(raw, chain[0])
    for domain in chain[1:]:
        grid = grid.nest(int(domain["i_parent_start"]), int(domain["j_parent_start"]),
                         int(domain["parent_grid_ratio"]),
                         int(domain["nx"]) + 1, int(domain["ny"]) + 1)
    return grid


def _host_dx_m(chain: list[dict]) -> float:
    dx = float(chain[0]["dx"])
    for domain in chain[1:]:
        dx /= int(domain["parent_grid_ratio"])
    return dx


def _root_grid(raw: dict, root: dict):
    from gpuwm.static.projection import projection_class

    projection = raw.get("projection")
    if not isinstance(projection, dict):
        raise StormNestsRefusal(f"[{TABLE}] needs a [projection] table to place points")
    cls = projection_class(str(projection.get("map_proj", "lambert")))
    dx = float(root["dx"])
    return cls(ref_lat=float(projection["ref_lat"]), ref_lon=float(projection["ref_lon"]),
               truelat1=float(projection.get("truelat1", projection["ref_lat"])),
               truelat2=float(projection.get("truelat2", projection.get("truelat1", projection["ref_lat"]))),
               stand_lon=float(projection.get("stand_lon", projection["ref_lon"])),
               dx=dx, dy=float(root.get("dy", dx)),
               e_we=int(root["nx"]) + 1, e_sn=int(root["ny"]) + 1)


def slot_shape(raw: dict, options: dict) -> dict:
    """Ratio, child size and the admissible placement band on the parent.

    The parent is the domain the slots hang off (:func:`_chain`); the keys
    keep their ``root_`` names, which the receipt has always carried.
    """
    chain = _chain(raw, options)
    root, host = chain[0], chain[-1]
    root_dx_km = _host_dx_m(chain) / 1000.0
    ratio = int(round(root_dx_km / float(options["dx_km"])))
    if ratio < 2 or abs(root_dx_km / ratio - float(options["dx_km"])) > 1e-6 * root_dx_km:
        raise StormNestsRefusal(
            f"[{TABLE}] dx_km = {options['dx_km']:g} is not a whole fraction "
            f"(>= 2) of grid {_grid_id(host)}'s {root_dx_km:g} km")
    parent_cells = max(2, int(round(float(options["size_km"]) / root_dx_km)))
    child_n = parent_cells * ratio
    experiment = raw.get("experiment", {})
    clear = int(experiment.get("spec_bdy_width", 5)) + int(experiment.get("blend_width", 5)) + 1
    nx, ny = int(host["nx"]), int(host["ny"])
    if parent_cells + 2 * clear >= min(nx, ny):
        raise StormNestsRefusal(
            f"[{TABLE}] a {options['size_km']:g} km nest does not fit inside "
            f"the {nx}x{ny} grid {_grid_id(host)} with its {clear}-cell "
            "boundary clearance")
    return {"ratio": ratio, "parent_cells": parent_cells, "child_n": child_n,
            "clear": clear, "root_nx": nx, "root_ny": ny,
            "root_dt": float(root.get("time_step", 0) or 0),
            "root_dx_km": root_dx_km, "parent_id": _grid_id(host)}


def _placement(shape: dict, i_center: float, j_center: float) -> tuple[int, int]:
    half = shape["parent_cells"] / 2.0
    lo = shape["clear"]
    hi_i = shape["root_nx"] - shape["clear"] - shape["parent_cells"]
    hi_j = shape["root_ny"] - shape["clear"] - shape["parent_cells"]
    i = int(round(i_center - half))
    j = int(round(j_center - half))
    return max(lo, min(hi_i, i)), max(lo, min(hi_j, j))


def _point_placement(shape: dict, grid, point: dict) -> tuple[tuple[int, int], dict | None]:
    """Where a nest asked for at a point is born, and its shift when that is not the point.

    A nest takes its start and its edges from the grid it is born in, so a
    point outside that grid stops the start.  Near the grid's edge the nest
    keeps its boundary clearance and is moved inwards; that is said, in km.
    THE DEFECT THIS CLOSES: both were moved into the grid without a word, so
    a nest asked for over one state could run over another.
    """
    lat, lon = float(point["lat"]), float(point["lon"])
    x, y = (float(v) for v in grid.latlon_to_ij(lat, lon))
    nx, ny = shape["root_nx"], shape["root_ny"]
    where = f"grid {shape['parent_id']}"
    # Cell 1 reaches from 0.5 to 1.5 (WPS counts cell centres).
    past = {"west": 0.5 - x, "east": x - (nx + 0.5), "south": 0.5 - y, "north": y - (ny + 0.5)}
    outside = {side: cells for side, cells in past.items() if not cells <= 0.0}
    if outside:
        mid_lat, mid_lon = (float(v) for v in grid.ij_to_latlon((nx + 1) / 2.0, (ny + 1) / 2.0))
        far = " and ".join(
            f"{cells * shape['root_dx_km']:.0f} km past its {side} edge"
            if math.isfinite(cells) else f"past its {side} edge"
            for side, cells in outside.items())
        raise StormNestsRefusal(
            f"[{TABLE}] a nest was asked for at {lat:g},{lon:g}, which is outside {where}, the "
            f"domain it would be born in: {far}. That domain is "
            f"{nx * shape['root_dx_km']:.0f} x {ny * shape['root_dx_km']:.0f} km around "
            f"{mid_lat:.2f},{mid_lon:.2f}. A nest takes its start and its edges from it. Give a "
            "point inside, or a domain that holds this one")
    placement = _placement(shape, x, y)
    half = shape["parent_cells"] / 2.0
    di, dj = (got - int(round(centre - half)) for got, centre in zip(placement, (x, y)))
    if not (di or dj):
        return placement, None
    sides = " and ".join(
        f"{abs(cells) * shape['root_dx_km']:g} km {side}"
        for cells, side in ((di, "east" if di > 0 else "west"),
                            (dj, "north" if dj > 0 else "south")) if cells)
    from gpuwm.explain import warn
    warn(f"the nest asked for at {lat:g},{lon:g} is born {sides} of that point: "
         f"{shape['parent_cells'] * shape['root_dx_km']:g} km across, it has to stay "
         f"{shape['clear']} cells inside the edge of {where}. A smaller [{TABLE}] size_km "
         "brings it nearer", once=True)
    return placement, {
        "lat": lat, "lon": lon, "east_km": di * shape["root_dx_km"],
        "north_km": dj * shape["root_dx_km"],
        "shift_km": math.hypot(di, dj) * shape["root_dx_km"]}


def _follow(options: dict, shape: dict) -> dict:
    from gpuwm.core.nest_relocation import max_parent_cells_for_overlap

    overlap = 0.7
    bound = max_parent_cells_for_overlap(
        overlap, parent_grid_ratio=shape["ratio"], child_nx=shape["child_n"],
        child_ny=shape["child_n"])
    max_move = max(1, min(8, 8 if bound is None else int(bound)))
    return {
        "field": options["detector"],
        "threshold": float(options["follow_threshold"]),
        # The echo a rotation tracker falls back on; one that follows the echo has none, and the loader refuses it there.
        **({"fallback_threshold": float(options["fallback_threshold"])} if options["detector"] == "uh" else {}),
        "search_margin_cells": 12,
        # A nest under about 13 parent cells may move one at a time. THE BREAKAGE THIS PREVENTS: size_km = 30 in a 3 km
        # parent was refused for "max_shift_cells = 1 is below min_shift_cells = 2", two keys nobody had written.
        "min_shift_cells": min(2, max_move),
        "max_shift_cells": max_move,
        "cooldown_seconds": float(options["follow_cadence_s"]),
        "cadence_seconds": float(options["follow_cadence_s"]),
        "max_move_parent_cells": max_move,
        "min_overlap_fraction": overlap,
    }


def _retire(options: dict) -> dict:
    return {"trigger": options["detector"],
            "threshold": float(options["retire_threshold"]),
            "sustained_s": float(options["retire_sustained_s"]),
            "min_lifetime_s": float(options["min_lifetime_s"]),
            "merge_overlap": float(options["merge_overlap"])}


def _on_lattice(seconds: float, step: float) -> float:
    if step <= 0:
        return float(seconds)
    return float(math.ceil(round(seconds / step, 9)) * step)


def _slot_domain(grid_id: int, shape: dict, placement, options: dict, *, spawn: dict,
                 rearm: dict | None) -> dict:
    domain = {
        "grid_id": int(grid_id), "parent_id": int(shape.get("parent_id", 1)),
        "i_parent_start": int(placement[0]), "j_parent_start": int(placement[1]),
        "parent_grid_ratio": shape["ratio"], "parent_time_step_ratio": shape["ratio"],
        "nx": shape["child_n"], "ny": shape["child_n"],
        "specified": False, "nested": True,
        "history_interval_s": float(options["history_interval_s"]),
        "radt": float(options["radt"]), "cu_physics": 0,
        # A slot's ground is its whole-parent corridor, whose steepest slope
        # (the Rockies at 1 km: 35 degrees on the HRRR grid) needs more
        # acoustic off-centering than the parent's epssm; "auto" takes the
        # measured floor for that slope (gpuwm.acoustic_adaptation).
        "epssm": "auto",
        # The terrain drag and the lake model the suite runs it keeps, as a
        # fixed nest does: each birth and move builds the sub-grid orographic
        # statistics of the new ground, and brings the lakes their columns
        # (gpuwm.ingest.moved_lakes).
        "spawn": spawn, "follow": _follow(options, shape), "retire": _retire(options),
    }
    if rearm is not None:
        domain["rearm"] = rearm
    return domain


def author_slots(raw: dict, options: dict, *, slots: int | None = None,
                 shifts: list | None = None) -> list[dict]:
    """The dormant ``[[domain]]`` slots the table asks for, in grid order.

    ``shifts`` takes one row for each point whose nest is not born at it.
    """
    shape = slot_shape(raw, options)
    run_seconds = float(raw.get("experiment", {}).get("run_seconds", 0.0) or 0.0)
    if run_seconds <= 0:
        raise StormNestsRefusal(f"[{TABLE}] needs [experiment] run_seconds")
    count = int(options["slots"] if slots is None else slots)
    domains: list[dict] = []
    # Slots are numbered after the configuration's own grids.
    grid_id = max(_grid_id(d) for d in _domains(raw)) + 1
    if options["points"]:
        grid = _host_grid(raw, _chain(raw, options))
        start = _start_time(raw)
    for point in options["points"]:
        placement, shift = _point_placement(shape, grid, point)
        if shift is not None and shifts is not None:
            shifts.append({"grid_id": grid_id, **shift})
        if "at_s" in point:
            at_s = float(point["at_s"])
        elif "at" in point:
            when = point["at"]
            when = (when if isinstance(when, datetime)
                    else datetime.fromisoformat(str(when).replace("Z", "")))
            at_s = (when.replace(tzinfo=None) - start).total_seconds()
        else:
            at_s = 0.0
        # A spawn is a leg-boundary operation: at least one root step in,
        # on the root-step lattice.  No time given is the first step.
        asked_s = at_s
        at_s = _on_lattice(max(at_s, shape["root_dt"] or 1.0), shape["root_dt"])
        if asked_s > 0.0 and at_s - asked_s > 1.0e-6:
            from gpuwm.explain import warn
            warn(f"the nest asked for at {point['lat']:g},{point['lon']:g} at {asked_s:g} s "
                 f"is born at {at_s:g} s, the next step of the outer domain "
                 f"({shape['root_dt']:g} s)", once=True)
        if not 0.0 < at_s < run_seconds:
            raise StormNestsRefusal(
                f"[{TABLE}] point {point} spawns at {at_s:g} s, outside the "
                f"{run_seconds:g} s run")
        domains.append(_slot_domain(
            grid_id, shape, placement, options,
            spawn={"trigger": "time", "at_s": at_s}, rearm=None))
        grid_id += 1
    centre = (shape["root_nx"] / 2.0, shape["root_ny"] / 2.0)
    box = [shape["clear"] + 1, shape["clear"] + 1,
           shape["root_nx"] - shape["clear"], shape["root_ny"] - shape["clear"]]
    earliest = float(options.get("earliest_s", shape["root_dt"] or 0.0))
    latest = float(options.get("latest_s", run_seconds))
    cadence = _on_lattice(float(options["cadence_s"]), shape["root_dt"])
    if count and cadence - float(options["cadence_s"]) > 1.0e-6:
        from gpuwm.explain import warn
        warn(f"[{TABLE}] cadence_s = {options['cadence_s']:g} s is no whole number of steps "
             f"of the outer domain ({shape['root_dt']:g} s): storms are looked for every "
             f"{cadence:g} s", once=True)
    for _ in range(count):
        domains.append(_slot_domain(
            grid_id, shape, _placement(shape, *centre), options,
            spawn={"trigger": options["detector"],
                   "threshold": float(options["spawn_threshold"]),
                   "earliest_s": earliest, "latest_s": latest,
                   "search_box": box, "cadence_s": cadence},
            rearm={"max_firings": int(options["max_firings"]),
                   "cooldown_s": float(options["rearm_cooldown_s"])}))
        grid_id += 1
    return domains


def slot_bytes(raw: dict, options: dict) -> int:
    """Device bytes one slot reserves, from the planner's own estimate.

    The difference between the planner's estimate of the tree with one
    slot and without any: the cost a slot's reservation adds.
    """
    import copy

    from gpuwm.core.preflight import estimate_experiment
    from gpuwm.domain_wizard import _render_table, experiment_from_text

    def priced(n):
        doc = copy.deepcopy(raw)
        doc.pop(TABLE, None)
        doc["domain"] = _domains(doc) + author_slots(doc, {**options, "points": []}, slots=n)
        text = _emit(doc, _render_table)
        return estimate_experiment(experiment_from_text(text, source="storm-nests"))

    # Two slots against one: a lone root prices on the single-domain basis
    # (no shared arena), so the first slot's difference is not a slot's cost.
    return max(0, int(priced(2).alloc_estimate_bytes)
               - int(priced(1).alloc_estimate_bytes))



def _emit(doc: dict, render_table=None) -> str:
    """The canonical TOML of ``doc`` (inline lifecycle tables included)."""
    del render_table
    from gpuwm.toml_document import emit_experiment_toml
    return emit_experiment_toml(doc)


def priced_slot_count(raw: dict, options: dict, *, free_bytes: int,
                      base_bytes: int) -> int:
    """How many automatic slots fit what the card has left after the parent."""
    per = slot_bytes(raw, options)
    if per <= 0:
        return int(options["max_slots"])
    spare = int(free_bytes) - int(base_bytes)
    return max(0, min(int(options["max_slots"]), spare // per))


def _terrain_beside_slots(*, own, slot_m: float, default, slot_ids) -> tuple[dict, str]:
    """``([static.highres] of a tree with storm nests, what it says)``.

    ``own`` are the spacings of the configuration's own domains, ``slot_m`` that of its storm nests, ``slot_ids``
    their grid ids.
    """
    from gpuwm.static.highres_production import default_highres_cache_root

    fine = default(own)
    root = str(default_highres_cache_root() if fine is None else fine.cache_root)
    nests = (f"storm nests ({slot_m:g} m) take the WPS 30-arc-second terrain (gmted2010_30s): one may start anywhere in "
             "its parent, and 30 m terrain for all of that is a very large download. A [static.highres] table with "
             f"enabled = true and cache_root = {root!r} gives it to them, wherever the source has data")
    kept = [] if fine is None else [dx for dx in own if dx <= fine.max_dx_m]
    if not kept:
        return {"enabled": False, "cache_root": root}, nests
    table = {"enabled": True, "cache_root": root, "on_refuse": fine.on_refuse,
             "terrain_source": fine.terrain_source, "fields": fine.fields, "max_dx_m": float(fine.max_dx_m)}
    if min(kept) > slot_m * (1 + 1e-6):
        table["min_dx_m"] = float(min(kept))
    else:
        # A domain of the configuration as fine as its storm nests: only the grid ids tell the two apart.
        table["except_domains"] = [int(gid) for gid in slot_ids]
    return table, (f"{nests}. The configuration's own domains of {min(kept):g} m to {fine.max_dx_m:g} m keep their fine "
                   "terrain")


def _boundary_layer_words(doc: dict, slots: list[dict], spacing_m: float) -> list[str]:
    """What boundary layer and closure each nest at 250 m or finer runs with, and how it gets the large-eddy form.

    THE BREAKAGE THIS PREVENTS: ``gpuwm domain`` and ``gpuwm downscale --point`` write the large-eddy closure on such a
    grid, a storm nest keeps the configuration's boundary layer scheme there, and nothing said so.
    """
    from gpuwm.config import RunConfig
    from gpuwm.domain_wizard import DEFAULT_LES_BELOW_M, les_closure_keys, les_surface_layer

    if spacing_m > DEFAULT_LES_BELOW_M * (1 + 1e-6):
        return []
    shared = doc.get("shared") or {}

    def runs(slot, key):
        return int(slot.get(key, shared.get(key, getattr(RunConfig, key))) or 0)

    named = {1: "YSU", 2: "MYJ", 4: "QNSE", 5: "MYNN", 7: "ACM2", 8: "BouLac", 9: "UW", 10: "TEMF", 11: "Shin-Hong", 12: "GBM"}
    words, keep = [], []
    for slot in slots:
        scheme, closure = runs(slot, "bl_pbl_physics"), runs(slot, "km_opt")
        words.append(f"d{int(slot['grid_id']):02d} at {spacing_m:g} m runs " + (
            "without a boundary layer scheme (bl_pbl_physics = 0)" if not scheme else
            f"with the configuration's boundary layer scheme (bl_pbl_physics = {scheme}"
            + (f", {named[scheme]})" if scheme in named else ")")) + f" and km_opt = {closure}")
        if scheme:
            keep.append(slot)
    if keep:
        keys = [*les_closure_keys(None), *((key, 0) for key in ("topo_wind", "gwd_opt") if runs(keep[0], key))]
        if les_surface_layer(runs(keep[0], "sf_sfclay_physics")) is not None:
            keys.append(("sf_sfclay_physics", les_surface_layer(runs(keep[0], "sf_sfclay_physics"))))
        words.append(f"the large-eddy form, which gpuwm domain and gpuwm downscale --point take at {DEFAULT_LES_BELOW_M:g} m and finer, "
                     "has no option here. For it, write " + ", ".join(f"{key} = {value}" for key, value in keys)
                     + " under the [[domain]] of each of these nests in the re-stated configuration and start that file with gpuwm go")
    return words


def expand(raw: dict, *, slots_override=None, points_override=None,
           free_bytes: int | None = None) -> tuple[dict, dict]:
    """``raw`` with ``[storm_nests]`` replaced by its dormant slots, plus a receipt."""
    import copy

    table = dict(raw.get(TABLE) or {})
    if slots_override is not None:
        table["slots"] = slots_override
    if points_override:
        table["points"] = list(table.get("points") or []) + list(points_override)
    options = resolve_options(table)
    doc = copy.deepcopy(raw)
    doc.pop(TABLE, None)
    root = _root(doc)
    count = options["slots"]
    if count != "auto" and "max_slots" in table:
        # An asked number of slots runs.  max_slots limits it only where the
        # table says so; its default (8) is for slots = "auto" alone.  THE
        # DEFECT THIS CLOSES: 12 asked slots became 8 and the receipt said 12.
        count = min(int(count), int(options["max_slots"]))
    pricing = None
    if count == "auto":
        budget = (int(float(options["vram_gib"]) * 2**30) if "vram_gib" in options
                  else free_bytes)
        if budget is None:
            raise StormNestsRefusal(
                f"[{TABLE}] slots = \"auto\" prices slots from the card's free "
                "memory, and none was measured or given; set vram_gib or a number")
        from gpuwm.core.preflight import estimate_experiment
        from gpuwm.domain_wizard import _render_table, experiment_from_text
        bare = copy.deepcopy(doc)
        bare["domain"] = copy.deepcopy(_domains(doc))
        base = estimate_experiment(experiment_from_text(_emit(bare, _render_table),
                                                        source="storm-nests"))
        base_bytes = int(base.alloc_estimate_bytes)
        per = slot_bytes(doc, options)
        # A parent too big to sit resident streams through tiles, and the
        # planner decides its working set later; the slots are then priced
        # against a quarter of the card, and the receipt says so.
        streams = base_bytes >= int(budget)
        spare = int(budget) // 4 if streams else int(budget) - base_bytes
        fits = max(0, spare // max(1, per))
        count = min(int(options["max_slots"]), fits)
        pricing = {"budget_bytes": int(budget), "parent_bytes": base_bytes, "slots_that_fit": fits,
                   "slot_bytes": per, "slots": count,
                   "basis": ("parent streams: slots priced against a quarter of the card"
                             if streams else "card budget minus the resident parent")}
    shifts: list[dict] = []
    slots = (author_slots(doc, options, slots=int(count), shifts=shifts)
             if int(count) or options["points"] else [])
    # A configuration's own fixed nests are kept (this line was `[root] +
    # slots`, and a 3-domain tree was re-stated as 1 domain), and the slots
    # hang off the finest of them, or the grid ``parent`` names: a 12-3 km
    # configuration gets 1 km storm nests inside its 3 km grid.
    fixed = [d for d in _domains(doc) if d is not root]
    # The parent's history interval stands as asked: a nest that looks between
    # two files has its echo computed for it (gpuwm.core.signal_looks).
    doc["domain"] = [root] + fixed + slots
    notes = []
    if slots and options["detector"] == "uh" and not (doc.get("shared") or {}).get("nwp_diagnostics", 0):
        # THE BREAKAGE THIS PREVENTS: WRF's default is 0, a namelist rarely says otherwise, and the run ended at the first
        # look: "the parent state carries no 'uh_spawn_window' plane".
        doc["shared"] = {**(doc.get("shared") or {}), "nwp_diagnostics": 1}
        notes.append("the run takes nwp_diagnostics = 1 (0 asked for): it computes the rotation the storm nests look for. The "
                     "forecast is the same, and the files hold the maxima since the last file as well; "
                     "detector = \"reflectivity\" does without")
    if options["detector"] != "uh" and "fallback_threshold" in table and slots:
        notes.append("fallback_threshold is not used with detector = \"reflectivity\": it is the echo a storm nest follows "
                     "where the rotation is too weak, and these follow the echo itself")
    # A dormant slot can fire anywhere, so its statics corridor spans the
    # whole parent, and the 30 m terrain overlay over that span is a
    # continental 1-arc-second mosaic (~80 GB, most of an hour on one core
    # for CONUS; a rented box, 2026-10-21).  The nests take the WPS 30-arc-second
    # terrain instead, about their own 1 km spacing, unless the
    # configuration declares its own [static.highres].  The configuration's
    # own domains keep the fine terrain they have without storm nests.
    # THE BREAKAGE: it was switched off for the whole tree, so a fixed 1 km
    # nest changed its terrain when storm nests were added inside it.
    terrain = None
    static = doc.get("static")
    if slots and (static is None or (isinstance(static, dict) and "highres" not in static)):
        from gpuwm.static.highres_production import default_static_highres, raw_domain_spacings
        table, terrain = _terrain_beside_slots(
            own=raw_domain_spacings({"domain": [root] + fixed}),
            slot_m=1000.0 * slot_shape(raw, options)["root_dx_km"] / slot_shape(raw, options)["ratio"],
            default=default_static_highres, slot_ids=[d["grid_id"] for d in slots])
        doc["static"] = {**(static or {}), "highres": table}
        notes.append(terrain)
    if slots:
        shape = slot_shape(raw, options)
        notes += _boundary_layer_words(doc, slots, 1000.0 * shape["root_dx_km"] / shape["ratio"])
    receipt = {"schema": SCHEMA, "options": {k: v for k, v in options.items() if k != "points"},
               "points": options["points"], "automatic_slots": int(count),
               "slot_grid_ids": [int(d["grid_id"]) for d in slots],
               "shape": slot_shape(raw, options) if slots else None, "pricing": pricing,
               "nest_terrain": terrain, "notes": notes, "point_shifts": shifts}
    return doc, receipt


def slots_held_back(receipt: dict) -> str:
    """The words for a slot count that ``max_slots`` made smaller, else ``""``."""
    options, count = receipt["options"], int(receipt["automatic_slots"])
    if options["slots"] == "auto":
        fits = int((receipt.get("pricing") or {}).get("slots_that_fit", count))
        return "" if fits <= count else (
            f" (the card has room for {fits}; max_slots = {options['max_slots']} is the "
            "limit of slots = \"auto\", give a number for more)")
    asked = int(options["slots"])
    return "" if asked <= count else (
        f" ({asked} asked for; max_slots = {options['max_slots']} in the configuration "
        "is the limit)")


def parse_point(text: str) -> dict:
    """``LAT,LON`` or ``LAT,LON@TIME`` (ISO time or seconds into the run)."""
    where, _, when = str(text).partition("@")
    try:
        lat, lon = (float(v) for v in where.split(","))
    except ValueError:
        raise StormNestsRefusal(
            f"--nest-at takes LAT,LON or LAT,LON@TIME, got {text!r}") from None
    point = {"lat": lat, "lon": lon}
    when = when.strip()
    if when:
        try:
            point["at_s"] = float(when)
        except ValueError:
            point["at"] = when
    return point


def expand_config_file(config: Path, out: Path, *, slots_override=None,
                       points_override=None, free_bytes=None) -> tuple[Path, dict]:
    """Write ``config`` expanded to ``out`` (the copy ``gpuwm go`` runs)."""
    import json

    from gpuwm.case_data import inputs_named_in_full
    from gpuwm.toml_document import emit_experiment_toml

    raw = read_config_tables(config)
    raw = inputs_named_in_full(raw, config)
    doc, receipt = expand(raw, slots_override=slots_override,
                          points_override=points_override, free_bytes=free_bytes)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(emit_experiment_toml(doc), encoding="utf-8")
    receipt["source_config"] = str(Path(config).resolve())
    receipt["expanded_config"] = str(out.resolve())
    (out.parent / "storm-nests.json").write_text(
        json.dumps(receipt, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return out, receipt


__all__ = ["DEFAULTS", "KEYS", "StormNestsRefusal", "author_slots", "expand",
           "expand_config_file", "parse_point", "priced_slot_count", "resolve_options",
           "slot_bytes", "slot_shape", "slots_held_back"]


from gpuwm.nest_lives import nest_lives, write_nest_lives  # noqa: E402,F401  (re-export)
