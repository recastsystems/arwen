"""The ground a moved or newborn nest stands on in a two-way run, for a run that is stopped and carried on.

A nest's outer rows take their terrain from its parent, and every place such a nest has stood on leaves the nest's own
terrain in the parent.  So the ground under a nest that has moved more than once, or was born during the run, depends on
the places before.  THE BREAKAGE THIS PREVENTS (up to 3.1.3): a carried-on run built the nest at its last place on a
parent that had never seen the earlier ones, came out with up to 55 m of other terrain in the outer ten rows, and was
refused as "written on a different model setup".

A checkpoint now holds the base state of every such nest (:func:`header`, :func:`members`), and the reader lays it down
before it compares anything (:func:`lay`).  An older checkpoint holds the moves alone: :func:`put_back` goes through them
in their order, on the terrain only.  Whether that gave the same ground is decided by the same comparison as ever.
"""
from __future__ import annotations

import sys
import zipfile
import zlib
from contextlib import contextmanager

import numpy as np

from gpuwm.state_serialization_contract import FEEDBACK_BASE_ATTRS, FEEDBACK_TERRAIN_ATTRS

HEADER = "nest_ground"
MEMBER = "nest_ground/"
#: What stands on a nest's terrain, as the preparation built it.
FIELDS = FEEDBACK_TERRAIN_ATTRS + FEEDBACK_BASE_ATTRS + ("thb",)
#: What the stored thickness of a layer misses (gpuwm.core.state.set_base_geopotential): not to be had from ``phb``.
RESIDUAL = "dphb_resid"
#: A terrain height and a base state further apart than this, metres, are not the same ground: rounding is under 0.01.
GROUNDS_APART = 0.1
#: What a carry-on does with a ground that a digital filter up to 3.1.3 took back from the outer domain: "kept" as the
#: checkpoint holds it, as before, or "given" again by the nest.  "given" changes the numbers of such a carry-on.
OLDER_FILTERS_GROUND = "kept"


def _fed(state) -> bool:
    return getattr(state, "_setup_feedback_base", None) is not None


def stands_on_fed_ground(node) -> bool:
    """Whether ``node`` was built on a parent whose terrain nests had changed, as no preparation builds it again."""
    parent = node.parent
    if parent is None or not (_fed(parent.state) or stands_on_fed_ground(parent)):
        return False
    return (getattr(node.coupler, "relocation_count", 0) > 0 or getattr(node, "_born_at_ticks", None) is not None
            or (node.clock.spec.start_ticks > 0 and bool(getattr(node, "_started", True))))


def header(node) -> dict:
    """The entry of the nest's checkpoint header, or nothing where a preparation builds the same ground."""
    if not stands_on_fed_ground(node):
        return {}
    # The base of a nest that has nests of its own goes on changing; its residual is made anew from it.
    fields = FIELDS if _fed(node.state) else FIELDS + (RESIDUAL,)
    return {HEADER: {"schema": 1, "fields": list(fields), "relocations": int(getattr(node.coupler, "relocation_count", 0))}}


def _holders(state, source, name) -> list:
    """The arrays that hold ``name`` as the preparation built it: the kept copy of an evolved field, or the live ones."""
    if name == "thb":       # strict numerics carries 300 K there and keeps the prepared one beside it
        kept = [value for value in (getattr(state, "_setup_thb", None), getattr(source.owner, "_original_setup_thb", None))
                if value is not None]
        if kept:
            return kept
    evolved = getattr(state, "_setup_feedback_base", None) or {}
    if name in evolved:
        return [evolved[name]]
    held = [source.array(name)]
    resident = vars(state).get(name)
    if resident is not None and resident is not held[0] and getattr(resident, "shape", None) == held[0].shape:
        held.append(resident)
    return held


def members(state, tree_header) -> dict:
    """The arrays :func:`header` names, for either writer."""
    entry = (tree_header or {}).get(HEADER)
    if entry is None:
        return {}
    from gpuwm.core.nest_operands import NestWindowSource
    source = NestWindowSource(state)
    held = {name: _holders(state, source, name)[0] for name in entry["fields"]}
    # A copy: the writer may still be at it when the nest moves on.
    return {MEMBER + name: value.copy() if isinstance(value, np.ndarray) else value for name, value in held.items()}


def _host(value):
    return value.get() if hasattr(value, "get") else np.asarray(value)


def _same_inside(node, source, ground, blend_width) -> bool:
    """Whether the nest built here is the checkpoint's wherever its parent has no say: inside its blended rows.

    A nest without terrain of its own has its parent's everywhere.
    """
    if getattr(node, "_footprint_static_fields", None) is None:
        return True
    rows = int(node.cfg.run.spec_bdy_width) + blend_width
    inside = (..., slice(rows, -rows), slice(rows, -rows))
    return all(np.array_equal(_host(_holders(node.state, source, name)[0][inside]), value[inside], equal_nan=True)
               for name, value in ground.items() if value.ndim >= 2)


def lay(nodes, paths, *, blend_width=5) -> list:
    """Give every nest the ground its checkpoint holds, parent first; ``nodes`` and ``paths`` by grid id.

    ``blend_width``: the most rows, behind the boundary rows, whose terrain is blended into the parent's.

    Before the readers compare the setup.  A nest whose own terrain differs is left as it is, and they refuse it.
    """
    from gpuwm.core.nest_operands import NestWindowSource
    from gpuwm.io.restart import read_restart_header
    from gpuwm.io.restart_prefetch import restart_archive
    laid = []
    for gid, node in nodes.items():
        entry = read_restart_header(paths[gid]).get(HEADER)
        if entry is None:
            continue
        try:
            with restart_archive(paths[gid]) as archive:
                ground = {name: np.asarray(archive[MEMBER + name]) for name in entry["fields"]}
        except (KeyError, OSError, EOFError, ValueError, zipfile.BadZipFile, zlib.error):
            continue            # the reader opens the file next and says what is wrong with it
        source = NestWindowSource(node.state)
        held = {name: _holders(node.state, source, name) for name in ground}
        if (any(value.shape != ground[name].shape or value.dtype != ground[name].dtype
                for name, values in held.items() for value in values)
                or not _same_inside(node, source, ground, blend_width)):
            continue
        _lay(node.state, source, held, ground)
        # One step brought the nest here; the records of its next moves go on counting from all of them.
        node.coupler.relocation_count = node.coupler.placement_generation = int(entry["relocations"])
        laid.append(gid)
    return laid


def _lay(state, source, held, ground) -> None:
    from gpuwm.io.restart import _asarray_like
    asarray = _asarray_like(state)
    for name, values in held.items():
        for value in values:
            value[...] = ground[name] if isinstance(value, np.ndarray) else asarray(ground[name])
    if source.owner is not None:
        source.owner._setup = source.owner._statics_setup = None
        source.setup_written()
    elif RESIDUAL in ground:
        # set_base_geopotential would make the residual from the rounded profile.
        phb = ground["phb"]
        layers = np.diff(phb, axis=0).astype(np.float64) + ground[RESIDUAL]
        state._phb_host = np.concatenate([phb[:1].astype(np.float64), phb[:1] + np.cumsum(layers, axis=0)])
        half = state.height_half()
        state._dz_min = float(np.diff(half, axis=0).min()) if len(half) > 1 else None
    elif not _fed(state):
        state.set_base_geopotential(state.phb)


def two_way(model) -> bool:
    return any(getattr(node.coupler, "feedback", 0) for node in model.walk_parent_first() if node.parent is not None)


def moves_before(model, path, relocation, followers) -> list:
    """``[(grid id, (i, j)), ...]``: the moves to go through again, in their order, for :func:`put_back`.

    Empty where one step does it: one-way nests, a checkpoint that holds the ground, or one whose moves are not all listed.
    """
    order = [str(sha) for sha in (relocation or {}).get("record_sha256") or ()]
    if not order or not two_way(model):
        return []
    from gpuwm.core.nest_relocation import RelocationSegment
    from gpuwm.io.restart import read_restart_header, tree_restart_members
    if any(HEADER in read_restart_header(member) for member in tree_restart_members(path).values()):
        return []
    made = {}
    for gid, entry in (followers or {}).items():
        if entry.get("segment") is None:
            continue
        for record, row in zip(RelocationSegment.from_json(entry["segment"]).records, entry["segment"]["records"]):
            to = row["placement_to"]
            made[record.sha256] = (int(gid), (int(to["i_parent_start"]), int(to["j_parent_start"])))
    return [made[sha] for sha in order] if all(sha in made for sha in order) else []


def _give_to_parents(model) -> None:
    """Every nest leaves its terrain in its parent, the innermost first, as its first two-way step at this place does."""
    for node in reversed(tuple(model.walk_parent_first())):
        if node.parent is not None and getattr(node, "_started", True) and getattr(node.coupler, "feedback", 0):
            node.coupler.give_ground(node)


@contextmanager
def ice_as_in(checkpoint):
    """While a nest is built again to be carried on: the ice model is on where ``checkpoint``, its file, holds the model's arrays.

    THE BREAKAGE THIS PREVENTS: the ground of such a nest is made from what the run started with, by the rules of this
    version, and the ice under it need not be the ice the stopped run met there.  Up to 3.1.3 land beside a frozen lake
    became sea ice at a move, so a checkpoint of 3.1.2 holds the model's 18 arrays where this version builds none, and the
    carry-on was refused with "surface-field inventory does not match".  The arrays themselves come from the checkpoint.
    """
    from gpuwm.ocean.seaice import CHECKPOINT_ICE
    held = None
    if checkpoint is not None:
        from gpuwm.io.restart import read_restart_header
        manifest = read_restart_header(checkpoint).get("array_manifest")
        held = None if manifest is None else "fields/ice_volume" in manifest
    token = CHECKPOINT_ICE.set(held)
    try:
        yield held
    finally:
        CHECKPOINT_ICE.reset(token)


def put_back(model, runner, places, *, checkpoint=None, moves=(), force=()) -> None:
    """Put the nests of ``places`` (``{grid id: (i, j)}``) where ``checkpoint`` has them, parent first.

    ``moves`` (:func:`moves_before`) are gone through in their order, for a checkpoint that does not hold the ground.
    ``force`` names the nests to be built again even where they already stand at their place.
    """
    from gpuwm.io.restart import tree_restart_members
    files = {} if checkpoint is None else tree_restart_members(checkpoint)

    def adopt(gid, place):
        with ice_as_in(files.get(gid)):
            runner.adopt_placement(model, model.nodes_by_grid_id[gid], i_parent_start=int(place[0]),
                                   j_parent_start=int(place[1]), force=gid in force)

    moves = [(gid, place) for gid, place in moves if gid in places]
    if moves:
        print(f"this checkpoint does not hold the terrain under its moved nests: going through their {len(moves)} "
              "move(s) again, terrain only", file=sys.stderr, flush=True)
    for gid, place in moves:
        _give_to_parents(model)
        adopt(gid, place)
    stand = {gid: place for gid, place in moves}
    for gid in sorted(places):
        if stand.get(gid) != tuple(int(number) for number in places[gid]):
            adopt(gid, places[gid])


def given(node, header, position):
    """The place where ``node`` has given its parent its ground, as its parent's checkpoint ``header`` says, or None.

    THE BREAKAGE THIS PREVENTS (up to 3.1.3): the digital filter put the outer domain's own base state back under a
    two-way nest, the terrain height stayed the nest's, and the checkpoint says the ground is given.  Carried on, the two
    stayed apart, up to 73 m on a 12 km domain, and with them its pressure and heights over the nest.  OLDER_FILTERS_GROUND
    says what is done; with None the nest gives its ground again at its next feedback, as it does at a new place.  Only
    behind a filter, and only where height and base are two different grounds.
    """
    if (header.get("driver") or {}).get("dfi_physics_epoch") is None:
        return list(position)
    from gpuwm.core.constants import G
    from gpuwm.core.nest_operands import NestWindowSource
    source = NestWindowSource(node.parent.state)
    apart = float(np.abs(_host(source.array("ht")) - _host(source.array("phb")[0]) / G).max())
    if not apart > GROUNDS_APART:
        return list(position)
    parent, nest = (f"d{int(domain.cfg.grid_id):02d}" for domain in (node.parent, node))
    again = OLDER_FILTERS_GROUND == "given"
    print(f"the ground of {parent} under {nest} is off by up to {apart:.0f} m in this checkpoint: {nest}'s terrain height with "
          f"{parent}'s own base state, as the digital filter left it up to gpuwm 3.1.3. "
          + (f"{nest} sets it right with the first step, so pressure and height on {parent}'s model levels change there once."
             if again else "It stays so in this run; a new start gives the right ground."), file=sys.stderr, flush=True)
    return None if again else list(position)


def say_ice_on_land(nodes, paths) -> None:
    """One line for each nest whose checkpoint, of an older version, holds sea ice on land of the nest's own map."""
    from gpuwm.io.restart import read_restart_header
    from gpuwm.io.restart_continuation import other_release, writer_version
    from gpuwm.io.restart_prefetch import restart_archive
    for gid, node in nodes.items():
        header, static = read_restart_header(paths[gid]), getattr(node, "_footprint_static_fields", None)
        if (node.parent is None or static is None or not other_release(header)
                or "fields/ice_volume" not in header["array_manifest"]):
            continue
        with restart_archive(paths[gid]) as archive:
            ice, lake = (np.asarray(archive["fields/" + name]) for name in ("xice", "lakemask"))
        cells = int(np.count_nonzero((ice > 0) & (lake < 0.5) & (np.asarray(static["LANDMASK"]) >= 0.5)))
        if cells:
            # A nest with nests of its own has the ice of their lakes on its land too, and rightly.
            print(f"sea ice on land: this checkpoint holds sea ice on {'up to ' if node.children else ''}{cells:,} cell(s) of "
                  f"d{gid:02d} that are land on its map. gpuwm {writer_version(header)} put it there when the nest moved "
                  "beside a frozen lake. This run goes on with it; a new run does not have it.", file=sys.stderr, flush=True)


def say_what_to_do(error, node, header) -> None:
    """Add to the refusal of a checkpoint without the ground why it is refused and what the user can do."""
    if "different model setup" not in str(error) or HEADER in header or not stands_on_fed_ground(node):
        return
    error.args = (
        f"{error}.  d{int(node.cfg.grid_id):02d} had moved or was born during this two-way run, this checkpoint is of a "
        "version that did not keep the terrain under such a nest, and going through its moves again did not give the same "
        "one: carry on from a checkpoint before that nest's first move, or start the run again",)
