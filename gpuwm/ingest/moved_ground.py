"""What a moved nest holds in its columns: its own on the ground it kept, its parent's on the ground it reached.

WRF shifts every state array of a moving nest and fills the new cells from the parent
(share/mediation_nest_move.F: shift_domain_em, then med_interp_domain), the surface fields with
interp_mask_field, which takes water from water and land from land.  Until 3.0.20 ArWen took a new cell's soil and
skin from the nearest old column of the nest, so a wet patch or a cloud's shadow on the old edge was drawn out
along the direction of travel at every move, up to 24 cells at a time; and it carried only the land state proper,
so every move set the RUC and MYNN state (turbulence energy, frozen soil, ground humidity) and the runoff and
radiation totals of the whole nest back to their values at a start.

Here every per-column field of the physics driver is carried on the kept ground.  On new ground a field comes from
the parent's cells of the same kind (land, sea, lake, land ice; sea ice apart from open water): the four around the
cell, or the nearest one on a coast.  The nest keeps its own terrain, land use and soil type there, so land
temperatures are moved to its height (WRF adjust_soil_temp_new, 6.5 K/km) and soil moisture keeps its wetness
between air-dry and saturation of the soil type (gpuwm.ingest.soil_downscale).  What the parent does not hold comes
from the nearest old column, as before, or keeps the rebuilt driver's value.

The vegetation fraction is the new ground's own climatology, rebuilt with the statics, unless the run started from an
analyzed one (HRRR's); that one moves with the nest as its land state does.
"""
from __future__ import annotations

import numpy as np

from gpuwm.ingest.field_formula import compute, flags, greatest, smallest
from gpuwm.ingest.host_arrays import (carry_window, cells_of, choose, contiguous, duplicate, either, flagged, neither,
                                      nearest_of_kind, places, put_flagged, stack, take_flagged, take_points)

#: The new ground's own description, rebuilt with the footprint and never carried.
STATICS = frozenset({
    "landmask", "lakemask", "xland", "isltyp", "ivgtyp", "lu_index", "lai", "vegfra", "shdmax", "shdmin", "shdavg",
    "snoalb", "albbck", "embck", "z0", "landusef", "landusef2", "mosaic_cat_index", "soilctop", "soilcbot",
    "lake_depth", "utype_urb2d", "frc_urb2d", "tmn", "albbcksol"})

#: What sea ice changes of a cell's description where the sea temperature and ice follow the forcing (sst_update = 1):
#: carried on the ground the nest keeps; new ground has it from its own statics and the ice it takes.
SEA_ICE_GROUND = frozenset({"xland", "ivgtyp", "isltyp", "vegfra", "tmn", "albbck", "albbcksol", "embck",
                            "lakemask"})

#: On new ground the mean of the parent's same-kind cells around the cell.
SMOOTH = frozenset({
    # the land state every scheme shares (relocation_init.LAND_SURFACE_CONTINUATION_FIELDS)
    "tsk", "tslb", "smois", "sh2o", "smcrel", "canwat", "snow", "snowh", "snowc", "snotime", "xice", "xicem", "qsfc",
    "ust", "psfc", "t2", "q2", "th2", "u10", "v10", "sst", "sstsk", "tsk_save", "tsk_sea", "xice_save", "tmn", "tyr", "tyra",
    "tdly", "tlag",
    # where the source analyzed it (ParentGround._held)
    "vegfra",
    # RUC
    "ruc_hail_pack",
    "soilt1", "tsnav", "qvg", "qcg", "qsg", "dew", "rhosnf", "precipfr", "sfcexc", "smfr3d",
    # Noah-MP; its snow layers are built from the snow above (physics_continuation.NOAHMP_START_COLUMN)
    "tvxy", "tgxy", "tahxy", "eahxy", "canicexy", "canliqxy", "fwetxy", "cmxy", "chxy", "alboldxy", "taussxy",
    "qsnowxy", "qrainxy", "waxy", "wtxy", "zwtxy",
    # what the surface layer hands the next step
    "hfx", "qfx", "lh", "grdflx", "pblh", "rmol", "mol", "zol", "flhc", "flqc", "chs", "chs2", "cqs2", "ch",
    # the sun and sky at the ground, until the radiation call on the nest's next step
    "glw", "gsw", "swdown", "swnorm", "coszen", "diffuse_frac",
    # totals since the start, as WRF's Registry interpolates them
    "snowfallac", "acrunoff", "sfcrunoff", "udrunoff", "acsnow", "acsnom", "sfcevp", "potevp",
    "achfx", "aclhf", "acgrdflx", *("ac" + band + way + top + sky for band in ("sw", "lw") for way in ("up", "dn")
                                   for top in ("t", "b") for sky in ("", "c")),
})

#: On new ground the mean of the parent's four columns, level by level.
LEVELS = frozenset({
    "qke", "tke_pbl", "tsq", "qsq", "cov", "el_pbl", "sh3d", "sm3d", "qc_bl", "qi_bl", "cldfra_bl", "exch_h",
    "exch_m", "tke_myj", "el_myj"})

#: On new ground the parent's nearest same-kind cell: categories, flags and level numbers.
NEAREST = frozenset({"kpbl", "keepfr3dflag", "regime", "sea_ice_cells"})

#: real.exe's soil class of sea ice, module_soil_pre.F adjust_for_seaice_post.
SEA_ICE_SOIL = 16

#: Land temperatures, moved to the new cell's height.
TEMPERATURES = frozenset({"tsk", "tslb", "soilt1", "tsnav", "t2", "tsk_save", "tmn", "tvxy", "tgxy", "tahxy"})

#: Land state the move carries itself and NOAHMP_INIT writes over (gpuwm.core.noahmp_runtime.COLD_START_WRITES).
NOAHMP_START_REWRITES = ("sh2o", "smois", "tslb", "snow", "snowh")

LAPSE = 0.0065
LAND, SEA, LAKE, ICE = range(4)

#: Parent cells searched around the nest for one of a cell's own kind.
REACH = 12


def ground_kind(static, attrs):
    """Land, sea, lake or land ice, from a grid's own land use."""
    kind, given = str(LAND), {}
    for name, value in (("ISWATER", SEA), ("ISLAKE", LAKE), ("ISICE", ICE)):
        if int(attrs.get(name, -1)) > 0:
            kind, given[name] = f"where(round(float64(use)) == {name}, {value}, {kind})", float(int(attrs[name]))
    kind = (compute(kind, use=np.asarray(static["LU_INDEX"]), dtype=np.int8, **given) if given
            else np.full(np.shape(static["LU_INDEX"]), LAND, np.int8))
    mask = static.get("LANDMASK")
    if mask is None:
        return kind
    return compute(f"where((mask < 0.5) & ((kind == {LAND}) | (kind == {ICE})), {SEA}, kind)", mask=np.asarray(mask),
                   kind=kind, dtype=np.int8)


def threshold_sea_ice(cfg, soil, xland, landmask):
    """1 where a cell is sea ice, water on its map that runs as the ice's soil class, or ``None`` where XICE says it.

    ``seaice_threshold`` (271.4 K in the HRRR suite) makes ice of freezing water whose XICE stays at 0.  A driver
    rebuilt from XICE turned those cells into open water at a nest's first move, still as cold as the ice.
    """
    from gpuwm.core.landuse import seaice_threshold_of
    if soil is None or xland is None or landmask is None or seaice_threshold_of(cfg) <= 170.0:
        return None
    return ((_host(soil) == SEA_ICE_SOIL) & (_host(xland) < 1.5) & (_host(landmask) < 0.5)).astype(np.float32)


def _module(value):
    if hasattr(value, "__cuda_array_interface__"):
        import cupy as cp
        return cp
    return np


def _host(value):
    return value.get() if hasattr(value, "__cuda_array_interface__") else np.asarray(value)


def _onto(xp, value, dtype):
    """``value`` as one block of ``dtype`` where ``xp`` keeps its arrays."""
    if _module(value) is np:
        value = contiguous(value, dtype)
        return value if xp is np else xp.asarray(value)
    value = _module(value).ascontiguousarray(value)
    return contiguous(value, dtype) if xp is np else xp.asarray(value, dtype=dtype)


def statics_in_force(static, parent_node, attrs):
    """A parent's statics with the ground its nests have fed back into it, as WRF's two-way feedback leaves them.

    WRF copies LU_INDEX, LANDMASK and LAKEMASK of the nest up with its surface (Registry.EM and .EM_COMMON,
    ``u=(copy_fcnm)``), and so does :mod:`gpuwm.core.nest_surface_fields` in the running parent.  ``static`` is the
    parent's map as it was read, which stays its own, so what stands on a cell is read from its live surface: IVGTYP
    and XLAND, or XICE where it is frozen.  Its soil type is ISLTYP.  A running lake has the category of open water, so
    what tells it from the sea is LAKEMASK.

    THE BREAKAGE THIS PREVENTS: a parent cell that is land in the parent's map held the nest's frozen lake.  New land of
    the moved nest beside it took a share of that ice, the sea-ice model wrote its own snow over the cell's at every
    step, and Noah-MP stopped the run (WaterBalanceError); the other land models went on with the wrong ground.  Read
    without LAKEMASK every lake of the parent was sea, and a lake the nest reached took nothing from it.
    """
    state = parent_node.state
    store = getattr(getattr(state, "_streamed_domain", None), "store", None)
    fields = getattr(getattr(state, "physics", None), "fields", None) or {}
    shape, live = np.shape(static["LU_INDEX"]), {}
    for name in ("ivgtyp", "xland", "xice", "isltyp", "lakemask"):
        value = fields.get(name) if store is None else store["fields/" + name] if "fields/" + name in store else None
        live[name] = None if value is None or tuple(value.shape) != tuple(shape) else np.asarray(_host(value))
    if live["ivgtyp"] is None or live["xland"] is None:
        return static
    codes = {SEA: int(attrs["ISWATER"]), LAKE: int(attrs.get("ISLAKE", -1)), ICE: int(attrs.get("ISICE", -1))}
    mapped = ground_kind(static, attrs)
    wet = (mapped == SEA) | (mapped == LAKE)
    now = ground_kind({"LU_INDEX": live["ivgtyp"], "LANDMASK": live["xland"] < 1.5}, attrs)
    if live["lakemask"] is not None and codes[LAKE] > 0:
        now = np.where((now == SEA) & (live["lakemask"] == 1), LAKE, now)
    # Ice has land ice's category: on the parent's own water it is that water's, on its land the nest's lake.
    now = np.where(wet & (now == ICE), mapped, now)
    if live["xice"] is not None:
        now = np.where(live["xice"] > 0, np.where(wet, mapped, LAKE if codes[LAKE] > 0 else SEA), now)
    other = now != mapped
    out = dict(static)
    use = live["ivgtyp"].astype(np.float32)
    for kind, code in codes.items():
        use[now == kind] = code
    out["LU_INDEX"] = np.where(other, use, np.asarray(static["LU_INDEX"]))
    if static.get("LANDMASK") is not None:
        out["LANDMASK"] = np.where(other, (now == LAND) | (now == ICE), np.asarray(static["LANDMASK"])).astype(np.float32)
    if static.get("SCT_DOM") is not None and live["isltyp"] is not None:
        out["SCT_DOM"] = np.where(now == LAND, live["isltyp"], np.asarray(static["SCT_DOM"])).astype(np.float32)
    return out


def ground_brought_by_nests(static, node, attrs):
    """Cells of ``node`` that stand on another kind of ground than its own map says, because a nest inside it fed its up.

    THE BREAKAGE THIS PREVENTS: a moving nest is rebuilt over its own map.  Where the nest inside it had land and the map
    a lake, the move carried the land's empty lake column (0 K) onto the lake: the lake model stopped the run at the
    second move, and a cell that became land again kept the water's soil.  Such a cell is new ground to the move.
    """
    return ground_kind(statics_in_force(static, node, attrs), attrs) != ground_kind(static, attrs)


def _corners(field, name):
    """The four corners of (..., 4, cells) under the names ``name0`` to ``name3``."""
    return {f"{name}{corner}": field[..., corner, :] for corner in range(4)}


def _summed(weight):
    """The sum of (4, cells) over the four corners."""
    return compute("w0 + w1 + w2 + w3", **_corners(weight, "w"))


def _weighted(value, weight):
    """The sum of ``value`` (..., 4, cells) times ``weight`` (4, cells) over the four corners, in float64."""
    return compute(" + ".join(f"float64(v{corner}) * w{corner}" for corner in range(4)), **_corners(value, "v"),
                   **_corners(weight, "w"))


def _mean_of_four(value, weight):
    """The mean of ``value`` (..., 4, cells) over the four corners by ``weight``, in float64.

    A parent in tiles is in main memory and one that runs whole is on the card, and new ground must not depend on it:
    both add the corners in one order. Where two of four weights are left a mean is often exactly between two numbers
    of the nest's precision, and the order of the sum decides which one it becomes.
    """
    xp, tiny = _module(value), np.finfo(np.float32).tiny      # what is smaller, the card takes for zero, and gives as zero
    if xp is np:
        if value.dtype == np.float32:
            value = np.where(np.abs(value) < tiny, np.float32(0.0), value)
        mean = compute("(0.0 + float64(v0) * w0 + float64(v2) * w2) + (float64(v1) * w1 + float64(v3) * w3)",
                       **_corners(value, "v"), **_corners(weight, "w"))
    else:
        share = value.astype(np.float64) * weight
        mean = (0.0 + share[..., 0, :] + share[..., 2, :]) + (share[..., 1, :] + share[..., 3, :])
    return xp.where(xp.abs(mean) < tiny, 0.0, mean)


class ParentGround:
    """The parent's columns at the cells ``new`` (bool, ny x nx) of a nest at ``new_dc``'s placement."""

    def __init__(self, new_dc, parent_node, static, parent_static, attrs, *, terrain=None, new):
        from gpuwm.core.nest_interp import mask_donor_index
        state = parent_node.state
        stream = getattr(state, "_streamed_domain", None)
        self.store = None if stream is None else stream.store
        self.fields = getattr(getattr(state, "physics", None), "fields", None) or {}
        from gpuwm.ingest import vegetation
        self.vegetation_analyzed = vegetation.of_the_analysis(parent_node)
        self.cfg, self.landmask = new_dc.run, parent_static.get("LANDMASK")
        from gpuwm.core.bucket_totals import nest_size
        self.bucket_j, self.counter = nest_size(new_dc.run, "bucket_j"), getattr(state, "existing_scratch", None)
        self.shape = np.shape(parent_static["LU_INDEX"])
        self.mask = contiguous(flags(new), np.bool_)
        self.new = cells_of(self.mask)
        self.filled = []
        self._on_card = {}
        kind, theirs = take_flagged(ground_kind(static, attrs), self.mask), ground_kind(parent_static, attrs)
        ratio, (ny, nx) = int(new_dc.parent_grid_ratio), self.mask.shape
        (cj, dy), (ci, dx) = (
            tuple(compute("take(line, at)", line=line, at=at) for line in mask_donor_index(count, ratio, int(start)))
            for count, start, at in ((ny, new_dc.j_parent_start, self.new[0]), (nx, new_dc.i_parent_start, self.new[1])))
        self.j, self.i = (stack([compute("clip(at + step, 0, last)", at=at, step=step, last=count - 1, dtype=np.int64)
                                 for step in steps])
                          for at, steps, count in ((cj, (0, 0, 1, 1), self.shape[0]), (ci, (0, 1, 0, 1), self.shape[1])))
        self.plain = stack([compute(rule, dy=dy, dx=dx, dtype=np.float64) for rule in (
            "(1 - dy) * (1 - dx)", "(1 - dy) * dx", "dy * (1 - dx)", "dy * dx")])
        self.around = duplicate(self.j), duplicate(self.i)
        weight = compute("where(theirs == kind, plain, 0.0)", theirs=take_points(theirs, self.j, self.i), kind=kind,
                         plain=self.plain)
        frozen = self._held("xice")
        if frozen is not None:
            icy = compute("ice >= 0.5", ice=self._at(frozen, "around", *self.around))
            mostly = compute("2 * frozen >= maximum(whole, 1e-12)", whole=_summed(weight),
                             frozen=_summed(compute("where(icy, weight, 0.0)", icy=icy, weight=weight)))
            weight = compute(f"where(~((kind == {SEA}) | (kind == {LAKE})) | ~(icy ^ mostly), weight, 0.0)", kind=kind,
                             icy=icy, mostly=mostly, weight=weight)
        self.counts = {"cells": int(kind.size), "same_kind_around": 0, "same_kind_nearest": 0, "no_such_kind": 0}
        weight = self._reach(kind, theirs, compute("at + part", at=cj, part=dy), compute("at + part", at=ci, part=dx), weight)
        total = _summed(weight)
        self.valid = compute("total > 0", total=total)
        self.counts["same_kind_around"] = flagged(self.valid) - self.counts["same_kind_nearest"]
        self.counts["no_such_kind"] = int(kind.size) - flagged(self.valid)
        self.weight = compute("weight / where(valid, total, 1.0)", weight=weight, valid=self.valid, total=total)
        self._height(state, static, parent_static, terrain, kind)
        self._soil(static, parent_static, attrs, kind)

    def _held(self, name):
        """The parent's whole field, from its store when the parent itself is streamed."""
        if name == "vegfra" and not self.vegetation_analyzed:
            return None
        if name == "sea_ice_cells":
            return threshold_sea_ice(self.cfg, self._held("isltyp"), self._held("xland"), self.landmask)
        if self.store is not None:
            value = self.store["fields/" + name] if "fields/" + name in self.store else None
        else:
            value = self.fields.get(name)
        if value is None or tuple(value.shape[-2:]) != self.shape:
            return None
        if self.bucket_j is None or not name.startswith("ac"):
            return value
        # A radiation total with what the parent emptied into its counter: new ground starts with a counter of zero.
        from gpuwm.core.bucket_totals import whole
        counter = "scratch/i_" + name
        counts = (self.counter("i_" + name) if self.store is None and callable(self.counter)
                  else self.store[counter] if self.store is not None and counter in self.store else None)
        return whole(value, counts, self.bucket_j)

    def _reach(self, kind, theirs, y, x, weight):
        """The weights with the nearest parent cell of its kind for a cell with none around it."""
        lost = compute("whole <= 0", whole=_summed(weight))
        if not flagged(lost):
            return weight
        window = [edge for at, count in ((y, self.shape[0]), (x, self.shape[1])) for edge in (
            max(int(smallest("at", at=at)) - REACH, 0), min(int(greatest("at", at=at)) + REACH + 2, count))]
        for value in (LAND, SEA, LAKE, ICE):
            wanted = compute("lost & (kind == value)", lost=lost, kind=kind, value=value)
            cells = flagged(wanted)
            picked = nearest_of_kind(theirs, value, window, *(
                compute("round(at)", at=take_flagged(at, wanted), dtype=np.int64) for at in (y, x))) if cells else None
            if picked is None:
                continue
            for line, place in zip((self.j[0], self.i[0]), picked):
                put_flagged(line, wanted, place)
            weight = compute("where(wanted, alone, weight)", wanted=wanted, alone=np.array([[1.0], [0.0], [0.0], [0.0]]),
                             weight=weight)
            self.counts["same_kind_nearest"] += cells
        return weight

    def _here(self, xp, key, value):
        """The host array ``value`` as ``xp`` holds it.  One upload a card for the whole move: a move fills about a
        hundred fields through the same few index and weight tables."""
        if xp is np:
            return value
        key = key, xp.cuda.runtime.getDevice()
        if key not in self._on_card:
            self._on_card[key] = xp.asarray(value)
        return self._on_card[key]

    def _at(self, value, key, j, i, keep=False):
        """``value`` at parent cells (j, i), read on the card that holds it; ``keep`` leaves the answer there."""
        if not hasattr(value, "__cuda_array_interface__"):
            return take_points(np.asarray(value), j, i)
        import cupy as cp
        with value.device:
            got = value[..., self._here(cp, key + "j", j), self._here(cp, key + "i", i)]
            return got if keep else got.get()

    def _mean(self, value, columns=False, keep=False):
        """The mean of ``value`` (..., parent ny, parent nx) over each cell's same-kind cells, or over the four columns
        around it whatever they stand on; float64."""
        key, (j, i), weight = (("around", self.around, self.plain) if columns
                               else ("kind", (self.j, self.i), self.weight))
        if not hasattr(value, "__cuda_array_interface__"):
            return _mean_of_four(self._at(value, key, j, i), weight)
        import cupy as cp
        with value.device:
            got = _mean_of_four(self._at(value, key, j, i, keep=True), self._here(cp, key, weight))
            return got if keep else got.get()

    def _height(self, state, static, parent_static, terrain, kind):
        ours = take_flagged(contiguous(_host(terrain) if terrain is not None else static["HGT_M"]), self.mask)
        theirs = getattr(state, "ht", None)
        if theirs is None or tuple(theirs.shape) != self.shape:
            theirs = np.asarray(parent_static["HGT_M"])
        self.warmer = compute(
            f"where(((kind == {LAND}) | (kind == {ICE})) & (abs(ours - theirs) <= 3000.0), lapse * (ours - theirs), 0.0)",
            kind=kind, ours=ours, theirs=self._mean(theirs), lapse=-LAPSE)

    def _soil(self, static, parent_static, attrs, kind):
        """Soil moisture at the new cells on the nest's own soil types, and what it was on the parent's."""
        self.moisture = None
        value = self._held("smois")
        if value is None or "SCT_DOM" not in static or "SCT_DOM" not in parent_static:
            return
        from gpuwm.core.noah import load_tables, pack_params
        from gpuwm.ingest.soil_downscale import soil_texture_bounds
        params = pack_params(load_tables(mminlu=str(attrs["MMINLU"])))
        dry, full, known = (take_points(part, self.j, self.i) for part in soil_texture_bounds(
            np.asarray(parent_static["SCT_DOM"]), params))
        our_dry, our_full, our_known = (take_flagged(part, self.mask) for part in soil_texture_bounds(
            np.asarray(static["SCT_DOM"]), params))
        around = self._at(value, "kind", self.j, self.i)                                       # layers, 4, cells
        wetness = compute("clip((float64(around) - dry) / where(known, full - dry, 1.0), 0.0, 1.0)", around=around,
                          dry=dry, full=full, known=known)
        plain = _weighted(around, self.weight)
        fits = compute(f"(kind == {LAND}) & ours & " + " & ".join(f"(~(w{corner} > 0) | k{corner})" for corner in range(4)),
                       kind=kind, ours=our_known, **_corners(self.weight, "w"), **_corners(known, "k"))
        ours = compute("where(fits, dry + wetness * (full - dry), plain)", fits=fits, dry=our_dry, full=our_full,
                       wetness=_weighted(wetness, self.weight), plain=plain)
        self.moisture = ours, compute("where(plain > 0, ours / where(plain > 0, plain, 1.0), 1.0)", plain=plain, ours=ours)

    def holds(self, name, levels) -> bool:
        """Whether the parent has ``name``, with the same levels, among the fields new ground takes from it."""
        value = self._held(name) if name in SMOOTH or name in LEVELS or name in NEAREST else None
        return value is not None and tuple(value.shape[:-2]) == tuple(levels)

    def _heaviest(self, corners):
        """Each cell's entry of (4, cells) at the corner of the greatest weight, the first of several."""
        return compute("where((w0 >= w1) & (w0 >= w2) & (w0 >= w3), c0, where((w1 >= w2) & (w1 >= w3), c1, "
                       "where(w2 >= w3, c2, c3)))", **_corners(self.weight, "w"), **_corners(corners, "c"))

    def values(self, name, levels, *, keep=False):
        """``name`` at the new cells, (levels..., cells), or None when the parent does not hold it; ``keep`` leaves
        the values of a parent on a card there."""
        if not self.holds(name, levels):
            return None
        value = self._held(name)
        if name in LEVELS:
            return self._mean(value, columns=True, keep=keep)
        if name in NEAREST:
            return self._at(value, "nearest", self._heaviest(self.j), self._heaviest(self.i), keep=keep)
        if name == "smois" and self.moisture is not None:
            return self.moisture[0]
        mean = self._mean(value, keep=keep)
        xp = _module(mean)
        if name in TEMPERATURES:
            mean = (compute("mean + warmer", mean=mean, warmer=self.warmer) if xp is np
                    else mean + self._here(xp, "warmer", self.warmer))
        if name in ("sh2o", "smfr3d") and self.moisture is not None and mean.shape == self.moisture[1].shape:
            mean = (compute("mean * share", mean=mean, share=self.moisture[1]) if xp is np
                    else mean * self._here(xp, "wetter", self.moisture[1]))
        return mean

    def reaches(self, name):
        """The new cells ``name`` can be had for: all of them for a level field, else those with a kind to take."""
        return np.ones_like(self.valid) if name in LEVELS else self.valid

    def on_grid(self, name):
        """:meth:`reaches` as a mask of the whole nest."""
        return put_flagged(np.zeros(self.mask.shape, np.bool_), self.mask, self.reaches(name))

    def fill(self, name, target) -> bool:
        """``name`` written into the new cells of ``target`` (..., ny, nx); False when the parent does not hold it."""
        xp = _module(target)
        # A parent on another card than the nest hands its values over the host.
        held = self._held(name)
        keep = xp is not np and getattr(held, "device", None) == target.device
        got = self.values(name, target.shape[:-2], keep=keep)
        if got is None:
            return False
        use = self.reaches(name)
        if xp is np:
            put_flagged(target, self.on_grid(name), contiguous(take_flagged(got, use), target.dtype))
        else:
            whose = "all" if name in LEVELS else "valid"
            every = flagged(use) == use.size
            j, i = (self._here(xp, f"new {whose} {axis}", self.new[axis] if every else take_flagged(self.new[axis], use))
                    for axis in (0, 1))
            if _module(got) is np:
                got = xp.asarray(contiguous(got if every else take_flagged(got, use), target.dtype))
            else:
                got = (got if every else got[..., self._here(xp, "use " + whose, places(use))]).astype(target.dtype)
            target[..., j, i] = got
        self.filled.append(name)
        return True

    def receipt(self) -> dict:
        return {**self.counts, "fields": sorted(set(self.filled)), "lapse_k_per_m": LAPSE,
                "soil_moisture_on_own_soil_type": self.moisture is not None}


def capture_columns(driver, shape, *, skip=(), store=None, on_card=True, sea_moves=False) -> dict:
    """Copies of the driver's per-column fields that nothing else of a move carries, each where the field is, or all in
    host memory (``on_card=False``: the card has no room for a second copy of the nest)."""
    from gpuwm.core.physics_continuation import _capture
    out = {}
    for name, value in (getattr(driver, "fields", None) or {}).items():
        if (name in STATICS and not (sea_moves and name in SEA_ICE_GROUND)) or name in skip or getattr(value, "ndim", 0) < 2:
            continue
        if store is not None:
            if "fields/" + name not in store:
                continue
            value = store["fields/" + name]
        if tuple(value.shape[-2:]) == tuple(shape):
            out[name] = _capture(value, on_card)
    return out


class MovedColumns:
    """The captured columns on the new footprint, each with the cells it is known for."""

    def __init__(self, columns, plan, fill, ground, new):
        """``fill``: the move's nearest-old-column plan, None when the footprints share nothing; ``ground``: the
        :class:`ParentGround`, None when the route has none; ``new``: the cells the nest did not hold before.

        ``ground`` also holds the nest's own old edge, whose snow is the parent's too: Noah-MP's snow layers there are
        the new start's, not the old edge's."""
        from gpuwm.core.physics_continuation import NOAHMP_START_COLUMN
        self.started = new if ground is None else either(new, ground.mask)
        self.values, self.known, self.new = {}, {}, new
        # One mask object for each distinct set of cells, so that installing uploads it once.
        kept, reached_too = neither(new), {}
        every = np.ones(kept.shape, np.bool_)
        for name, old in columns.items():
            window, xp = plan.window(old.shape), _module(old)
            if xp is np:
                moved = carry_window(np.zeros(old.shape, old.dtype), old, window)
            else:
                moved = xp.zeros_like(old)
                if window is not None:
                    (dst_j, src_j), (dst_i, src_i) = window
                    moved[..., dst_j, dst_i] = old[..., src_j, src_i]
            known = kept
            if name not in STATICS and (name in SMOOTH or name in LEVELS or name in NEAREST):
                if fill is not None:
                    known = every
                    if not (ground is not None and ground.holds(name, old.shape[:-2])
                            and flagged(ground.reaches(name)) == ground.valid.size):
                        moved = fill.apply(moved)
                if ground is not None and ground.fill(name, moved):
                    key = known is every, name in LEVELS
                    if key not in reached_too:
                        reached_too[key] = either(known, ground.on_grid(name))
                    known = reached_too[key]
            if name in NOAHMP_START_COLUMN:
                known = neither(self.started)
            if flagged(known):
                self.values[name], self.known[name] = moved, known

    def keep(self, land) -> None:
        """What Noah-MP's own start (NOAHMP_INIT) rewrites in the rebuilt driver goes back onto the kept ground.

        It sets the liquid water of every soil layer from the layer's temperature alone, so half-thawed soil at the
        freezing point lost its ice in the whole nest at every move; and it limits snow and soil moisture."""
        for name in NOAHMP_START_REWRITES:
            if name in land:
                self.values[name], self.known[name] = np.asarray(_host(land[name])), neither(self.started)

    def install(self, driver, window=(slice(None), slice(None))) -> None:
        """Onto the rebuilt driver, or onto the one slab ``window`` of it; unknown cells keep the driver's value."""
        fields = getattr(driver, "fields", None) or {}
        whole = {id(known): flagged(known[window]) == known[window].size for known in self.known.values()}
        masks = {}
        for name, value in self.values.items():
            target, value, known = fields.get(name), value[(..., *window)], self.known[name]
            if target is None or tuple(target.shape) != tuple(value.shape):
                continue
            xp = _module(target)
            if whole[id(known)]:
                target[...] = _onto(xp, value, target.dtype)
            elif xp is np:
                target[...] = choose(known[window], _onto(xp, value, target.dtype), target, dtype=target.dtype)
            else:
                if id(known) not in masks:
                    masks[id(known)] = xp.asarray(contiguous(known[window], np.bool_))
                target[...] = xp.where(masks[id(known)], _onto(xp, value, target.dtype), target)


__all__ = ["LEVELS", "MovedColumns", "NEAREST", "ParentGround", "SMOOTH", "STATICS", "TEMPERATURES",
           "capture_columns", "ground_brought_by_nests", "ground_kind", "statics_in_force", "threshold_sea_ice"]
