"""The temperature of water that is not ice: a source's own water, and never below freezing.

A source whose land-sea mask is a fraction (ECMWF's, DWD's, Canada's) publishes one skin temperature for a whole cell,
land and water together.  Taken for water, a cell with a third of winter land in it started a harbour at -4 C and a lake
at -15 C, with no ice, and nothing warmed it afterwards.
"""
from __future__ import annotations

import math

import numpy as np

from gpuwm.ingest import field_formula, host_arrays

#: K.  Water without ice starts no colder than this: a lake at the freezing point of fresh water, the sea at that of
#: sea water.
FRESH_WATER_FREEZES_K, SEA_WATER_FREEZES_K = 273.15, 271.35
#: A source cell is all water up to this land fraction, and all land from the second one.
WATER_CELL, LAND_CELL = 0.05, 0.9
#: How far, in source cells, a shared cell looks for one that is all water, and for one that is all land.
NEAR_CELLS = 3.0


def beyond_wps(policy=None) -> bool:
    """Whether a run takes these rules: not under strict numerics nor ``wrf_compat``, which are WPS's own answer."""

    from gpuwm import numerics

    return numerics.peek() != "strict" and policy not in ("wrf_compat", "wps_water")


def water_skin(skin, landsea, target_y, target_x, *, native, workers=None):
    """``skin`` with the water's own temperature in every source cell that is part land and called water, or None.

    Such a cell takes the nearest cell that is all water within :data:`NEAR_CELLS`.  Where there is none it takes what
    is left of its own temperature without its land's share, the land being the nearest cell that is all land.  Only
    the source cells the targets lie among are looked at.  None means that no such cell is there.
    """

    skin, landsea = host_arrays.contiguous(skin), host_arrays.contiguous(landsea)
    margin = 4
    (first_row, last_row), (first_column, last_column) = (
        (max(math.floor(field_formula.smallest("at", at=at)) - margin, 0),
         math.ceil(field_formula.greatest("at", at=at)) + margin) for at in (target_y, target_x))
    # Each source cell's own row and column.
    rows, columns = np.arange(skin.shape[0], dtype=np.float64)[:, None], np.arange(skin.shape[1], dtype=np.float64)
    shared = field_formula.compute(
        "isfinite(skin) & (land > water) & (land <= 0.5) & (row >= first_row) & (row <= last_row)"
        " & (column >= first_column) & (column <= last_column)", skin=skin, land=landsea, water=WATER_CELL, row=rows,
        column=columns, first_row=first_row, last_row=last_row, first_column=first_column, last_column=last_column)
    if not host_arrays.flagged(shared):
        return None
    where = host_arrays.stack([np.broadcast_to(field, skin.shape) for field in (skin, rows, columns)])
    own, row, column = host_arrays.take_flagged(where, shared)
    part = host_arrays.take_flagged(landsea, shared)

    def nearest(cells):
        if not host_arrays.flagged(cells):
            return np.full(own.size, np.nan)
        values, _ = native.wps_masked_chain(
            where, cells, None, row, column, np.ones(own.size, dtype=bool), ("search",), mode="plain", fill_value=np.nan,
            workers=workers)
        # Whole numbers of cells: the sum of the squares is exact.
        return field_formula.compute(
            "where((y - row) * (y - row) + (x - column) * (x - column) <= reach, value, nothing)", value=values[0],
            y=values[1], x=values[2], row=row, column=column, reach=NEAR_CELLS * NEAR_CELLS, nothing=np.nan)

    water = nearest(field_formula.compute("isfinite(skin) & (land <= most)", skin=skin, land=landsea, most=WATER_CELL))
    land = nearest(field_formula.compute("isfinite(skin) & (land >= least)", skin=skin, land=landsea, least=LAND_CELL))
    left = field_formula.compute("clip((own - part * land) / (1.0 - part), own - 10.0, own + 10.0)", own=own, part=part,
                                 land=land)
    return host_arrays.put_flagged(host_arrays.owned(skin), shared, field_formula.compute(
        "where(isfinite(water), water, where(isfinite(left), left, own))", water=water, left=left, own=own))


def raise_to_freezing(values, water, lake, ice_fraction=None):
    """(values, receipt): open water no colder than it freezes; None when every cell was warm enough."""

    least = field_formula.compute("where(lake, fresh, sea)", lake=lake, fresh=FRESH_WATER_FREEZES_K, sea=SEA_WATER_FREEZES_K)
    cold = field_formula.compute("water & (values < least)", water=water, values=values, least=least)
    if not host_arrays.flagged(cold):
        return values, None
    open_cold = cold if ice_fraction is None else field_formula.compute(
        "cold & (nan_to_num(ice) < 0.5)", cold=cold, ice=ice_fraction)
    cells, _, _, coldest, _, _ = host_arrays.flagged_range(values, open_cold)
    receipt = {"cells": cells, "lake_cells": field_formula.count("cold & lake", cold=open_cold, lake=lake),
               "coldest_K": round(coldest, 2) if cells else None,
               "lake_K": FRESH_WATER_FREEZES_K, "sea_K": SEA_WATER_FREEZES_K}
    return field_formula.compute("where(cold, least, values)", cold=cold, least=least, values=values), receipt
