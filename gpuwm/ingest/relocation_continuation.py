"""Global continuation decisions shared by resident and slab rebuilds."""
from dataclasses import dataclass, field

import numpy as np

from gpuwm.ingest.host_arrays import duplicate


@dataclass(frozen=True)
class RelocationContinuation:
    captured: dict
    plan: object
    statics_verdict: dict
    fill: object
    land: dict
    #: The parent land interpolator's receipt on a move with no overlap
    #: (``fill`` is then ``None``: there are no donor columns).
    parent_land_receipt: dict | None = None
    #: The parent's columns on the ground the nest reached (moved_ground.ParentGround), None where the route has none.
    ground: object = None
    #: The other per-column driver fields on the new footprint (moved_ground.MovedColumns).
    columns: object = None
    #: Skin temperature and ice as the nest itself held them, for a nest with the lake model, else empty: on the ground it
    #: kept they stand over its own lake columns.
    lake_surface: dict = field(default_factory=dict)

    @property
    def new_placement(self) -> bool:
        return bool(getattr(self.plan, "disjoint", False))


#: The overlap-statics verdict of a move that shares no ground.  ``pass``
#: is ``None``: the equality is defined only on shared cells, so it was
#: not evaluated, and it must not read as a pass.
NEW_PLACEMENT_STATICS_VERDICT = {
    "fields": {}, "compared_cells": 0, "mismatched_fields": {},
    "within_one_ulp": {}, "pass": None,
    "reason": "no overlap: no shared ground to compare statics on",
}


def stage_relocation_continuation(captured, new_dc, static, *, plan=None, parent_node=None,
                                  parent_land=None, parent_ground=None):
    """Shift on the full domain; new ground takes the parent's columns of the same kind.

    ``parent_ground(new)`` builds the parent's side for the cells the nest
    did not hold before (gpuwm.ingest.moved_ground).  Where the parent has
    no cell of the kind, or does not hold the field, the nearest old column
    of the same class stands in.

    The result may be sliced for bounded device construction afterwards.
    Choosing donors separately within slabs would change scientific fill at
    slab boundaries, so no window enters this operation.

    A plan with NO OVERLAP is a new placement of the nest: there is no
    shared ground to assert statics on and no donor column to fill from, so
    the land state comes from the live parent as it does for a newborn nest
    -- ``parent_land()``, the route's masked surface interpolator
    (:func:`gpuwm.ingest.nest_spawn_init.spawn_land_state_from_parent`),
    which is also what WRF runs on every moving nest's leading edge -- and
    the ocean columns from the parent as on an overlap move's fresh strip.
    """
    from gpuwm.core.nest_relocation import Placement, RelocationRefusal, plan_relocation
    from gpuwm.ingest.relocation_init import (
        donor_fill_plan, overlap_mask_for_plan, overlap_statics_mismatches)

    if captured is None or captured["grid_id"] != int(new_dc.grid_id):
        raise RelocationRefusal(
            "RealRelocationChildPreparer.__call__ without a matching "
            "capture_outgoing: the runner drives both seams, and a "
            "rebuild that never saw the outgoing child has no land "
            "state to move")
    if static is None:
        raise RelocationRefusal(
            "the relocation initializer produced no static fields; "
            "the real-data route requires footprint-rebuilt statics")
    cfg = new_dc.run
    # Descendants can move in ground coordinates without changing their
    # placement relative to their parent. The route's override is authority.
    if plan is None:
        plan = plan_relocation(
            placement_from=Placement(
                grid_id=captured["grid_id"],
                i_parent_start=captured["i_parent_start"],
                j_parent_start=captured["j_parent_start"]),
            placement_to=Placement(
                grid_id=int(new_dc.grid_id),
                i_parent_start=int(new_dc.i_parent_start),
                j_parent_start=int(new_dc.j_parent_start), generation=1),
            parent_grid_ratio=int(new_dc.parent_grid_ratio),
            child_nx=int(cfg.nx), child_ny=int(cfg.ny))
    if plan.disjoint:
        return _stage_new_placement(captured, new_dc, static, plan,
                                    parent_node, parent_land, parent_ground)
    if captured["static_fields"] is None:
        raise RelocationRefusal(
            "the outgoing child's statics are not on record, so the "
            "overlap-statics equality cannot be asserted; a move "
            "whose essential claim cannot be checked is refused")
    verdict = overlap_statics_mismatches(captured["static_fields"], static, plan)
    if not verdict["pass"]:
        raise RelocationRefusal(
            "footprint-rebuilt statics differ from the outgoing "
            "child's on shared ground beyond one-ulp rounding; "
            "transplanting would combine the carried "
            "state with different land-surface statics: "
            f"{verdict['mismatched_fields'] or verdict}")
    from gpuwm.core.physics_continuation import _array_module
    new_cells = ~overlap_mask_for_plan(plan, (cfg.ny, cfg.nx))
    # Ground kept under another kind than the nest's own map has, brought by a nest inside it, is new ground too.
    brought = captured.get("ground_brought")
    if brought is not None:
        (dst_j, src_j), (dst_i, src_i) = plan.window(brought.shape)
        new_cells[dst_j, dst_i] = brought[src_j, src_i]
    # The nest's own outermost cells are held to the parent's edge: their
    # ground saw another sky than the nest's.  Inside the new footprint they
    # take the parent's columns too, or a line of them stays behind.
    from gpuwm.core.physics_continuation import _old_ring_inside, accumulation_ring
    edge = _old_ring_inside((cfg.ny, cfg.nx), plan.window((cfg.ny, cfg.nx)), accumulation_ring(cfg))
    ground = None if parent_ground is None else parent_ground(new_cells | edge)
    fill = donor_fill_plan(overlap_mask=~new_cells,
                           landmask=np.asarray(static["LANDMASK"]))
    # Ocean profiles on newly exposed water come from the live parent.
    # The overlap retains the outgoing child bit for bit, including its wake.
    parent_ocean = _parent_ocean(captured, new_dc, static, parent_node)
    from gpuwm.ingest.moved_lakes import SURFACE
    over_lakes = SURFACE if int(getattr(cfg, "sf_lake_physics", 0) or 0) == 1 else ()
    moved, lake_surface = {}, {}
    for name, old in captured["fields"].items():
        window = plan.window(old.shape)
        if window is None:
            continue
        (dst_j, src_j), (dst_i, src_i) = window
        xp = _array_module(old)
        if name in parent_ocean:
            staged = xp.asarray(parent_ocean[name], dtype=old.dtype).copy()
            if staged.shape != old.shape:
                raise RelocationRefusal("parent and child PWP must use the same ocean layers")
            staged[..., dst_j, dst_i] = old[..., src_j, src_i]
            moved[name] = staged
        else:
            staged = xp.zeros_like(old)
            staged[..., dst_j, dst_i] = old[..., src_j, src_i]
            # Never spread an old edge's hail into the parent's snow.
            # With no parent hail history, new cells retain zero.
            if name == "ruc_hail_pack":
                if ground is not None:
                    staged[..., ground.new[0], ground.new[1]] = 0
                moved[name] = staged
            else:
                moved[name] = fill.apply(staged)
            if ground is not None:
                if name in over_lakes:          # before the parent's values go onto the nest's old edge
                    lake_surface[name] = moved[name].copy() if xp is not np else duplicate(moved[name])
                ground.fill(name, moved[name])
    moved.update(_deep_soil(static, captured.get("deep_soil"), plan, ground))
    from gpuwm.ingest.moved_ground import MovedColumns
    columns = MovedColumns(captured.get("columns") or {}, plan, fill, ground, new_cells)
    if int(getattr(cfg, "sf_surface_physics", 0)) == 4:
        from gpuwm.wrf_exact import ENABLED as WRF_EXACT
        if not WRF_EXACT:       # WRF runs NOAHMP_INIT again at a move and keeps what it writes
            columns.keep(moved)
    return RelocationContinuation(captured, plan, verdict, fill, moved, ground=ground, columns=columns,
                                  lake_surface=lake_surface)


def _deep_soil(static, old, plan, ground):
    """What a moved nest's TMN is made of beside its map: its own on kept ground, its parent's on new; 0 elsewhere.

    The rebuild puts them together (gpuwm.ingest.soil.deep_soil_temperature_in_use).
    """
    from gpuwm.core.physics_continuation import _array_module
    out = {}
    if static.get("TMN") is None:
        return out
    if old is not None:
        window = plan.window(old.shape)
        out["deep_soil_held"] = held = _array_module(old).zeros_like(old)
        if window is not None:
            (dst_j, src_j), (dst_i, src_i) = window
            held[dst_j, dst_i] = old[src_j, src_i]
    if ground is not None:
        parent = np.zeros(np.shape(static["TMN"]), np.float32)
        if ground.fill("tmn", parent):
            out["deep_soil_parent"] = parent
    return out


def _parent_ocean(captured, new_dc, static, parent_node):
    """The live parent's ocean columns at the new footprint, or ``{}``."""
    from gpuwm.core.nest_relocation import RelocationRefusal
    from gpuwm.ingest.relocation_init import PWP_CONTINUATION_FIELDS

    ocean = set(captured["fields"]) & set(PWP_CONTINUATION_FIELDS)
    if not ocean:
        return {}
    if ocean != set(PWP_CONTINUATION_FIELDS):
        raise RelocationRefusal("moving PWP requires the outgoing child's complete ocean state")
    from gpuwm.ocean.mixed_layer.nest import parent_columns
    driver = getattr(getattr(parent_node, "state", None), "physics", None)
    if driver is None or not ocean <= set(driver.fields):
        raise RelocationRefusal("moving PWP needs the live parent's complete ocean state")
    return parent_columns(driver.fields, new_dc, np.asarray(static["LANDMASK"]))


def _stage_new_placement(captured, new_dc, static, plan, parent_node,
                         parent_land, parent_ground=None):
    """The land state of a move with no overlap: all of it from the parent.

    Nothing of the outgoing child's land state is on the new ground, so
    nothing of it is used: the masked parent interpolation fills every
    column (the newborn-nest rule), the ocean columns come from the parent
    (the overlap move's fresh-strip rule, on the whole footprint), and a
    field the interpolator does not produce takes the rebuilt driver's
    cold-start value, as it does on a newborn.
    """
    from gpuwm.core.nest_relocation import RelocationRefusal

    if parent_land is None:
        raise RelocationRefusal(
            "a move with no overlap fills the child's land state from its "
            "parent, and this route supplied no parent land interpolator "
            "(parent_land); a rebuild with neither the outgoing child's "
            "ground nor the parent's has no soil, snow or skin state")
    interpolated = parent_land()
    land = dict(interpolated["fields"])
    from gpuwm.ingest.moved_ground import MovedColumns
    new_cells = np.ones((int(new_dc.run.ny), int(new_dc.run.nx)), bool)
    ground = None if parent_ground is None else parent_ground(new_cells)
    for name in land if ground is not None else ():
        land[name] = np.array(land[name])
        ground.fill(name, land[name])
    from gpuwm.core.physics_continuation import _array_module
    for name, value in _parent_ocean(captured, new_dc, static, parent_node).items():
        old = captured["fields"][name]
        staged = _array_module(old).asarray(value, dtype=old.dtype).copy()
        if staged.shape != old.shape:
            raise RelocationRefusal("parent and child PWP must use the same ocean layers")
        land[name] = staged
    return RelocationContinuation(
        captured, plan, dict(NEW_PLACEMENT_STATICS_VERDICT), None, land,
        parent_land_receipt=interpolated.get("receipt"), ground=ground,
        columns=MovedColumns(captured.get("columns") or {}, plan, None, ground, new_cells))
