"""A following child's start, made only where its new place reads it.

On the ground the old and the new place share, every array of the checkpoint
replaces the start's before the first step (:mod:`gpuwm.offline_child_carry`).
The vertical work of a start is nearly all of its time, so it is done for the
columns around that ground alone: what the move newly covers, the edge rows the
first boundary frame is cut from, and one column more, which the masses at the
wind's faces ask for.

A checkpoint holds neither the terrain nor the base state, so both are made for
every column.  The shared ground itself starts as air at rest, for the few
operations that run over the whole box before the carry replaces it.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

#: The numbers a scheme's first call looks at over the whole box: where the largest is below a threshold (1 at most) it
#: takes them as not set and writes its own profile everywhere (``ccn_start_fill``, the aerosol profiles).
_SET_BY_THE_LARGEST = ("nn", "qnn", "nwfa", "nifa")


def kept_ground(cfg, shift):
    """``(rows, columns)`` of the new place whose start nobody reads after a move by ``shift`` child cells, or None
    where that is less than half of the box."""
    from gpuwm.offline_child_carry import _plan

    ny, nx = int(cfg.ny), int(cfg.nx)
    window = _plan(cfg, shift).window((ny, nx))
    if window is None:
        return None
    # The old child's specified ring takes the start's land where it lies inside the new place, and the new ring its own.
    ring, edge = int(getattr(cfg, "spec_zone", 1) or 0), int(cfg.spec_bdy_width)
    rows, columns = (slice(max(edge, held.start + ring), min(length - edge, held.stop - ring))
                     for (held, _old), length in zip(window, (ny, nx), strict=True))
    whole = max(0, rows.stop - rows.start) * max(0, columns.stop - columns.start)
    return (rows, columns) if 2 * whole >= ny * nx else None


def _around(kept, ny, nx):
    rows, columns = kept
    bands = ((slice(0, rows.start), slice(0, nx)), (slice(rows.stop, ny), slice(0, nx)),
             (rows, slice(0, columns.start)), (rows, slice(columns.stop, nx)))
    return [(j, i) for j, i in bands if j.stop > j.start and i.stop > i.start]


def _grown(span, length):
    return slice(max(0, span.start - 1), min(length, span.stop + 1))


def _merged(receipts):
    """The bands' receipts of one remapped field as one; the integrals are the sums over the columns made."""
    return replace(
        receipts[0], source_integral=sum(one.source_integral for one in receipts),
        target_integral=sum(one.target_integral for one in receipts),
        max_relative_drift=max(one.max_relative_drift for one in receipts),
        min_source_layer_mass_pa=min(one.min_source_layer_mass_pa for one in receipts),
        min_target_layer_mass_pa=min(one.min_target_layer_mass_pa for one in receipts),
        minimum_value=min(one.minimum_value for one in receipts))


def start_around(fields, mixing, kept, columns, *, terrain, base):
    """``columns`` (the vertical part of a start) for the cells around ``kept``: ``(fields, mixing, remap receipts,
    terrain receipt)`` of the whole box, with air at rest on ``kept``.

    ``terrain`` is the child's blended terrain on the whole box and ``base`` makes the base state of it from the
    finished bands' coordinate.

    Where the bands alone do not show that the numbers of ``_SET_BY_THE_LARGEST`` are set, every column is made.
    """
    from gpuwm.ingest import host_arrays

    ny, nx = terrain.shape

    def on_plane(value):
        return value.ndim >= 2 and value.shape[-2] - ny in (0, 1) and value.shape[-1] - nx in (0, 1)

    def cut(group, rows, across):
        out, planes = dict(group), {}
        for name, value in group.items():
            if on_plane(value):
                planes.setdefault((value.shape[-2] - ny, value.shape[-1] - nx), {})[name] = value
        for (more_j, more_i), some in planes.items():
            out.update(host_arrays.crop_fields(
                some, slice(rows.start, rows.stop + more_j), slice(across.start, across.stop + more_i)))
        return out

    whole, species, copies, remaps, grounds, largest = {}, {}, [], [], [], {}
    for rows, across in _around(kept, ny, nx):
        wide = _grown(rows, ny), _grown(across, nx)
        made, water, remap, ground = columns(
            cut(fields, *wide), cut(mixing, *wide), host_arrays.crop_fields({"terrain": terrain}, *wide)["terrain"])
        remaps.append(remap)
        grounds.append(ground)
        size = wide[0].stop - wide[0].start, wide[1].stop - wide[1].start
        for group, out in ((made, whole), (water, species)):
            for name, value in group.items():
                value = np.asarray(value)
                if value.ndim < 2:
                    out.setdefault(name, value)
                    continue
                more = value.shape[-2] - size[0], value.shape[-1] - size[1]
                if name not in out:
                    out[name] = np.zeros((*value.shape[:-2], ny + more[0], nx + more[1]), value.dtype)
                copies.append((out[name], value,
                               (slice(rows.start, rows.stop + more[0]), slice(across.start, across.stop + more[1])),
                               (slice(rows.start - wide[0].start, rows.stop - wide[0].start + more[0]),
                                slice(across.start - wide[1].start, across.stop - wide[1].start + more[1]))))
                if out is species and name in _SET_BY_THE_LARGEST:
                    largest[name] = max(largest.get(name, 0.0), float(value[(..., *copies[-1][3])].max()))
    if any(value < 1.0 for value in largest.values()):
        return columns(fields, mixing)
    host_arrays.copy_windows(copies)
    # What the vertical work leaves as it was, on every column; the surface pressure of the shared ground is the
    # parent's, interpolated.
    for name, value in fields.items():
        if on_plane(np.asarray(value)) and value.ndim == 2 and name in whole and name not in ("MUB", "HGT", "PSFC"):
            whole[name] = value
    if "PSFC" in whole and "PSFC" in fields:
        pressure = host_arrays.owned(fields["PSFC"], whole["PSFC"].dtype)
        host_arrays.copy_windows([(pressure, whole["PSFC"], band, band) for band in _around(kept, ny, nx)])
        whole["PSFC"] = pressure
    whole["HGT"] = host_arrays.contiguous(terrain, np.float32)
    state = base(whole)
    whole.update(MUB=state.mub, PB=state.pb, PHB=state.phb)
    remap = [_merged(rows) for rows in zip(*remaps, strict=True)]
    rise, drop, mean, before, top = host_arrays.terrain_change(host_arrays.contiguous(fields["HGT"]), terrain)
    ground = dict(grounds[0])
    ground["terrain_change_m"] = {"max_rise": rise, "max_drop": drop, "mean_abs": mean}
    ground["terrain_m"] = {"interpolated_max": before, "child_max": top}
    ground["theta_shift_k"] = {"lowest_level_min": min(row["theta_shift_k"]["lowest_level_min"] for row in grounds),
                               "lowest_level_max": max(row["theta_shift_k"]["lowest_level_max"] for row in grounds)}
    ground["columns_made"] = ny * nx - (kept[0].stop - kept[0].start) * (kept[1].stop - kept[1].start)
    return whole, species, remap, ground
