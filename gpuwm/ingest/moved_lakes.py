"""The lake columns of a nest that moves or is born during the run.

WRF's lake model (``sf_lake_physics = 1``) keeps the water temperature of ten layers, the ice, the snow and the heat of
the sediment under every lake cell.  Up to 3.1.3 a nest that moved or was born mid-run was run without the model: the
file's setting was put back to 0, because new ground had no column to start from.

On ground a nest keeps, its own columns move with it, word for word (:class:`gpuwm.ingest.moved_ground.MovedColumns`).
On ground it reaches, and for a newborn everywhere, a lake cell takes the column of the parent's nearest lake cell, the
way every other surface field there comes from the parent's cells of the same kind.  The nest keeps its own lake depth,
which its finer grid knows better: water temperature and ice are put on its own layers by depth, so the heat and the ice
of the water both have are the parent's.  Where the depths agree the column is the parent's, word for word.

A lake the parent does not resolve within :data:`REACH` of its cells, or a parent without the lake model, leaves the
column the rebuilt driver started, as a nest that is there from the start begins.
"""
from __future__ import annotations

import numpy as np

from gpuwm.ingest.host_arrays import contiguous, nearest_of_kind, take_points

#: Parent cells a lake's column is looked for around the nest's cell.
REACH = 12

#: Surface fields the lake column stands under, which the rebuild took from the start's lake analysis.
SURFACE = ("tsk", "xice")


def _host(value):
    return value.get() if hasattr(value, "__cuda_array_interface__") else np.asarray(value)


def on_own_layers(columns, theirs, ours, xp):
    """``columns`` (state words, cells) of lakes with the geometry ``theirs`` on the layers of the geometry ``ours``.

    Temperature and ice are means over each new layer of what the old layers hold at its depth.  Below the old bottom the
    water has the temperature of the old lowest layer and no ice.
    """
    from gpuwm.core.lake import _layout_offsets
    from gpuwm.core.lake_schema import LAKE_STATE_LAYOUT, LAKE_STATIC_LAYOUT

    state, (dz, layers) = _layout_offsets(LAKE_STATE_LAYOUT), _layout_offsets(LAKE_STATIC_LAYOUT)["dz_lake3d"]
    old, own = (part[dz:dz + layers].astype(xp.float64) for part in (theirs, ours))
    top, bottom = (xp.cumsum(own, axis=0) - own), xp.cumsum(own, axis=0)
    old_bottom = xp.cumsum(old, axis=0)
    old_top = old_bottom - old
    out = columns.copy()
    differs = (old != own).any(axis=0)
    for name in ("t_lake3d", "lake_icefrac3d"):
        at = state[name][0]
        total = xp.zeros_like(own)
        for layer in range(layers):
            below = old_bottom[layer]
            if name == "t_lake3d" and layer == layers - 1:
                below = xp.maximum(below, bottom[-1])
            shared = xp.maximum(xp.minimum(bottom, below) - xp.maximum(top, old_top[layer]), 0.0)
            total += shared * columns[at + layer]
        mean = total / own
        if name == "lake_icefrac3d":
            mean = xp.clip(mean, 0.0, 1.0)
        out[at:at + layers] = xp.where(differs, mean, columns[at:at + layers]).astype(columns.dtype)
    return out


def _held(state, name, shape):
    """The parent's whole field, from its store when the parent itself is in tiles."""
    stream = getattr(state, "_streamed_domain", None)
    if stream is not None:
        value = stream.store["fields/" + name] if "fields/" + name in stream.store else None
    else:
        value = (getattr(getattr(state, "physics", None), "fields", None) or {}).get(name)
    return value if value is not None and (shape is None or tuple(value.shape[-2:]) == shape) else None


def _take(value, j, i):
    """``value`` (..., ny, nx) at the cells, in host memory."""
    if not hasattr(value, "__cuda_array_interface__"):
        return np.asarray(take_points(np.asarray(value), j, i))
    import cupy as cp
    with value.device:
        return value[..., cp.asarray(j), cp.asarray(i)].get()


def nearest_lakes(mask, domain, j, i):
    """The parent's lake cell (row, column) nearest to each nest cell, and which of them have one within :data:`REACH`.

    The answer for a cell does not depend on the others asked for with it, so a nest rebuilt in windows gets the columns
    of one rebuilt whole.
    """
    from gpuwm.core.nest_interp import mask_donor_index

    ratio, at = int(domain.parent_grid_ratio), []
    for count, start, cells, last in ((domain.run.ny, domain.j_parent_start, j, mask.shape[0] - 1),
                                      (domain.run.nx, domain.i_parent_start, i, mask.shape[1] - 1)):
        donor, part = mask_donor_index(int(count), ratio, int(start))
        at.append(np.clip(np.floor(np.asarray(donor) + np.asarray(part) + 0.5), 0, last).astype(np.int64)[cells])
    box = [edge for line, count in zip(at, mask.shape)
           for edge in (max(int(line.min()) - REACH, 0), min(int(line.max()) + REACH + 1, count))]
    found = nearest_of_kind(contiguous(mask == 1, np.int8), 1, box, *at)
    if found is None:
        nothing = np.zeros(j.shape, np.int64)
        return nothing, nothing, np.zeros(j.shape, np.bool_)
    row, column = found
    return row, column, (row - at[0]) ** 2 + (column - at[1]) ** 2 <= REACH ** 2


def carry_lakes(driver, parent_node, domain, land, *, new=None, window=None):
    """Settle the lakes of a rebuilt ``driver``: the counts for the receipt, or ``None`` without the lake model.

    ``domain`` is the whole nest where it stands now, ``new`` (ny, nx) the cells it did not hold before (``None``: a
    newborn, all of them), ``window`` the rows and columns this driver covers of it, ``land`` the nest's own surface
    state on kept ground, on the driver's cells.  On kept ground the caller has put the nest's own columns back.

    THE BREAKAGE THIS PREVENTS: ``land`` was the state the driver is rebuilt over, which on the nest's old outermost
    cells is the parent's.  The radiation call and the surface layer of the first step after a move saw the parent's lake
    skin over the nest's own column, and the ice of a frozen lake of a parent without the lake model stayed on the cell.
    """
    model, fields = getattr(driver, "lake", None), getattr(driver, "fields", None) or {}
    if model is None or "lake_columns" not in fields:
        return None
    import cupy as cp
    from gpuwm.ingest.moved_ground import _onto

    lake = fields["lakemask"] == 1
    if new is None:
        fresh = lake
    else:
        fresh = lake & cp.asarray(contiguous(new if window is None else new[window], np.bool_))
        kept = lake & ~fresh
        for name in SURFACE:
            if land.get(name) is not None:
                fields[name][...] = cp.where(kept, _onto(cp, land[name], fields[name].dtype), fields[name])
    # The packed columns were gathered before the nest's own were put back.
    model.invalidate_columns()
    counts = {"lake_cells": int(lake.sum()), "from_parent": 0}
    j, i = (part.get().astype(np.int64) for part in cp.nonzero(fresh))
    counts["on_new_ground"] = int(j.size)
    if not j.size:
        return counts
    state = parent_node.state
    mask = _held(state, "lakemask", None)
    theirs = {} if mask is None else {name: _held(state, name, tuple(mask.shape))
                                      for name in ("lake_columns", "lake_static", *SURFACE)}
    if theirs.get("lake_columns") is None or theirs.get("lake_static") is None:
        counts["reason"] = "the parent runs without the lake model: these columns start as at a run's start"
        return counts
    rows, columns = (0, 0) if window is None else (int(window[0].start or 0), int(window[1].start or 0))
    row, column, near = nearest_lakes(_host(mask), domain, j + rows, i + columns)
    counts["from_parent"] = int(near.sum())
    if not counts["from_parent"]:
        return counts
    row, column, j, i = row[near], column[near], cp.asarray(j[near]), cp.asarray(i[near])
    held = {name: None if value is None else cp.asarray(_take(value, row, column)) for name, value in theirs.items()}
    fields["lake_columns"][:, j, i] = on_own_layers(held["lake_columns"], held["lake_static"],
                                                    fields["lake_static"][:, j, i], cp)
    for name in SURFACE:
        if held[name] is not None:
            fields[name][j, i] = held[name].astype(fields[name].dtype)
    return counts


__all__ = ["REACH", "carry_lakes", "nearest_lakes", "on_own_layers"]


def _runs_without(exp, stored, said):
    """``exp`` with the lake model off on each moving or newborn nest whose settings in ``stored`` have it off."""
    from dataclasses import replace

    from gpuwm.experiment import _rebuilt_mid_run
    from gpuwm.explain import warn

    rebuilt = _rebuilt_mid_run(exp.domains, exp.relocation)
    off = [int(domain.grid_id) for domain in exp.domains
           if int(domain.grid_id) in rebuilt and domain.run.sf_lake_physics
           and int(domain.grid_id) in stored and not stored[int(domain.grid_id)].get("sf_lake_physics", 0)]
    if not off:
        return exp
    warn(f"NO LAKE MODEL ON {', '.join(f'd{grid_id:02d}' for grid_id in off)}: {said}")
    return replace(exp, domains=tuple(
        replace(domain, run=replace(domain.run, sf_lake_physics=0)) if int(domain.grid_id) in off else domain
        for domain in exp.domains))


def lakes_as_checkpoint(exp, restart):
    """``exp`` as the run that wrote ``restart`` ran its moving and newborn nests: without the lake model, where it did.

    THE BREAKAGE THIS PREVENTS: up to 3.1.3 such a nest ran without the model whatever the file said, and its checkpoint
    holds no lake columns.  Carried on under its own unchanged configuration it was refused as another run, by
    sf_lake_physics.  A nest that is not born yet has no member in the set; the identity of the run names its settings.
    """
    from pathlib import Path

    from gpuwm.experiment import _rebuilt_mid_run
    from gpuwm.io.restart import RestartMismatchError, read_restart_header, tree_restart_members

    if restart is None or not any(domain.run.sf_lake_physics for domain in exp.domains) \
            or not _rebuilt_mid_run(exp.domains, exp.relocation):
        return exp
    try:
        header = read_restart_header(Path(restart))
        identity = (header.get("experiment_fingerprint_components") or {}).get("experiment_identity")
        stored = {int(domain["grid_id"]): domain["run"] for domain in identity["domains"]} \
            if isinstance(identity, dict) else {}
        if header.get("domain_ids"):
            stored.update({grid_id: read_restart_header(member).get("config") or {}
                           for grid_id, member in tree_restart_members(restart).items()})
    except (OSError, ValueError, KeyError, RestartMismatchError):
        # The restart guard reads the same files and names what is wrong.
        return exp
    return _runs_without(exp, stored, (
        f"the run that wrote {restart} ran without it there, as gpuwm did up to 3.1.3 on a nest that moves or is born "
        "during the run, and the resumed run goes on so; start a new forecast to have it."))


def lakes_as_prepared(exp, hierarchy_root):
    """``exp`` with the lake model off on each moving or newborn nest whose prepared start was made without it.

    THE BREAKAGE THIS PREVENTS: a start prepared by 3.1.3 or earlier for such a nest was refused, "Prepare again", under
    its own unchanged configuration.
    """
    import json
    from pathlib import Path

    stored = {}
    for domain in exp.domains:
        label = f"d{int(domain.grid_id):02d}"
        header = Path(hierarchy_root) / "domains" / label / "prepared-cache" / "header.json"
        try:
            identity = json.loads(header.read_text(encoding="utf-8")).get("identity") or {}
            stored[int(domain.grid_id)] = identity["domain_config"]["run"]
        except (OSError, ValueError, KeyError, TypeError):
            continue  # the check of each domain's start names what is missing
    return _runs_without(exp, stored, (
        "this start was prepared without it there, as gpuwm did up to 3.1.3 for a nest that moves or is born during "
        "the run, and the run goes on so; prepare the start again to have it."))
