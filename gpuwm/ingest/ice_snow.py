"""The start's snow on sea ice and lake ice, the snow the source has on its own ice; that ice's thickness and temperatures.

METGRID.TBL takes SNOW and SNOWH from land points and fills water with 0, and a cell of ice is water to it.  THE BREAKAGE
THIS PREVENTS: every start had bare ice, and Noah put its floor of 10 mm on it, where GFS has 131 mm of water in 0.40 m of
snow (73 S 147 W, 15 September 2025), so the ice gave the air heat that its snow keeps in.
"""
from __future__ import annotations

import sys

import numpy as np

from gpuwm.ingest import field_formula, host_arrays

#: Snow water (kg m-2) and depth (m), each mapped alike, so that a cell keeps the density of the source's pack.
FIELDS = ("SNOW", "SNOWH")
#: The source's sea-ice thickness (m, 0 where it has no ice), by NCEP's own name for the record.
THICKNESS = "ICETK"
#: The source's temperatures down its ice (K, nine levels, 0 where there are none to take).
COLUMN = "ICE_SOILT"
#: What HRRR, RAP and RRFS name so over ice is their RUC land model's ice, on RUC's levels to 3 m. GFS's four layers there
#: are the halves of its ice, whatever its thickness, and no depth: they are not taken.
COLUMN_DEPTHS_M = np.array([0.0, 0.01, 0.04, 0.10, 0.30, 0.60, 1.0, 1.6, 3.0])
#: HRRR keeps small lakes in another model, and their column here is what the ground was when they froze: 5 to 40 C over
#: ice at -17 C. Ice is nowhere above its melting point, and the RUC ice step holds it to 271.4 K.
MELTING_K, ICE_BOTTOM_K = 273.16, 271.4
_REPORTED: set = set()


def _host(value):
    return host_arrays.contiguous(value.get() if hasattr(value, "get") else value)


def _ice(fields, names):
    name = next((name for name in names if name in fields), None)
    return None if name is None else _host(fields[name])


def _ice_cells(land, ice):
    return field_formula.compute("~land & (ice > 0.0) & (ice <= 1.0)", land=field_formula.flags(land), ice=ice)


def thickness(source, mapped, *, source_land, target_land, target_y, target_x, chain, native, workers=None,
              policy=None):
    """``{THICKNESS: values}``: the source's ice thickness on the target's ice cells, 0 where there is none to take.

    Only source points that are ice give any, through the chain the ice itself takes, so open water does not thin it.
    Empty where the source has no thickness, and under strict numerics and the ``wrf_compat`` water policy, whose ice
    is WRF's.
    """
    from gpuwm.ingest.open_water import beyond_wps

    source_ice, ice = _ice(source, ("SEAICE", "XICE")), _ice(mapped, ("XICE", "SEAICE"))
    if THICKNESS not in source or source_ice is None or ice is None or not beyond_wps(policy):
        return {}
    targets = _ice_cells(target_land, ice)
    thick = _host(source[THICKNESS])
    donors = field_formula.compute("ice & isfinite(thick) & (thick > 0.0)", ice=_ice_cells(source_land, source_ice),
                                   thick=thick)
    if host_arrays.flagged(targets) and host_arrays.flagged(donors):
        values, _ = native.wps_masked_chain(
            thick[None], donors, None, target_y, target_x, targets, chain, mode="plain", fill_value=np.nan,
            workers=workers)[:2]
        return {THICKNESS: field_formula.compute(
            "where(targets & isfinite(values), values, 0.0)", targets=targets, values=values.reshape(targets.shape),
            dtype=np.float32)}
    return {THICKNESS: np.zeros(targets.shape, dtype=np.float32)}


def column(source, mapped, *, temperature, source_land, target_land, target_y, target_x, chain, native, workers=None,
           policy=None):
    """``{COLUMN: values}``: the source's temperatures down its ice on the target's ice cells, 0 where there are none.

    THE BREAKAGE THIS PREVENTS: the start drew a line from the skin to 271.4 K, spaced by the level's number and not its
    depth, over the column the source had: 1.0 to 3.3 K too warm from 1 cm to 1 m on the Great Lakes (HRRR, 3 February
    2026 00Z, 5,022 cells). Only source points whose ice is frozen at every level give one. Empty where the source has no
    such column, and under strict numerics and the ``wrf_compat`` water policy, whose ice is WRF's.
    """
    from gpuwm.ingest.open_water import beyond_wps

    source_ice, ice = _ice(source, ("SEAICE", "XICE")), _ice(mapped, ("XICE", "SEAICE"))
    if temperature not in source or source_ice is None or ice is None or not beyond_wps(policy):
        return {}
    layers = source[temperature]
    if getattr(layers, "ndim", 0) != 3 or layers.shape[0] != COLUMN_DEPTHS_M.size:
        return {}
    targets = _ice_cells(target_land, ice)
    donors = _ice_cells(source_land, source_ice)
    if not host_arrays.flagged(targets) or not host_arrays.flagged(donors):
        return {}
    layers = _host(layers)
    donors = host_arrays.without(donors, host_arrays.either(*host_arrays.column_band(layers, 170.0, MELTING_K)))
    if not host_arrays.flagged(donors):
        return {}
    values, _ = native.wps_masked_chain(
        layers, donors, None, target_y, target_x, targets, chain, mode="plain", fill_value=np.nan, workers=workers)[:2]
    values = values.reshape((layers.shape[0], *targets.shape))
    found = host_arrays.without(targets, host_arrays.column_band(values, -np.inf, np.inf)[0])
    if not host_arrays.flagged(found):
        return {}
    return {COLUMN: field_formula.compute("where(found, minimum(values, bottom), 0.0)", found=found, values=values,
                                          bottom=ICE_BOTTOM_K, dtype=np.float32)}


def _on_ruc_levels(contract):
    """Whether the source's soil levels are RUC's. HRRR's native files carry no contract, and theirs are.

    THE BREAKAGE THIS PREVENTS: ICON has nine levels too, at other depths, and over ice they hold the water under it:
    its ice started at 271.4 K at the top, where ICON's own ice surface had 261.6 K (ICON-EU, 22 December 2026 00Z).
    """
    if contract is None:
        return True
    if contract.get("source_nodes") is None:
        return False
    from gpuwm.ingest.soil_contract import soil_node_depths
    depths = np.asarray(soil_node_depths(contract), dtype=np.float64)
    return depths.shape == COLUMN_DEPTHS_M.shape and np.allclose(depths, COLUMN_DEPTHS_M, rtol=0.0, atol=1e-6)


def with_column(state, fields, scheme, contract=None):
    """``state`` (a land surface's start) with the source's ice temperatures on its ice cells.

    ``contract`` is the source's soil contract: only a source on RUC's own levels has temperatures of its ice there.
    RUC takes them at its own levels. Noah, Noah-MP and SSiB keep 3 m of ice in equal layers, and take them at the
    middle of each. The slab and Pleim-Xiu have no ice column.
    """
    import dataclasses

    given = fields.get(COLUMN)
    if given is None or scheme in (0, 1, 7) or not _on_ruc_levels(contract):
        return state
    given, soil = _host(given), host_arrays.duplicate(np.asarray(state.soil_temperature))
    ice = (field_formula.flags(state.sea_ice_cells) if state.sea_ice_cells is not None
           else field_formula.compute("ice > 0.0", ice=np.asarray(state.xice)))
    here = field_formula.compute("ice & (top > 0.0)", ice=ice, top=given[0])
    if not host_arrays.flagged(here):
        return state
    n = soil.shape[0]
    depths = (np.asarray(state.level_depths, dtype=np.float64) if scheme == 3
              else (np.arange(n) + 0.5) * (COLUMN_DEPTHS_M[-1] / n))
    for k, depth in enumerate(depths):
        upper = int(np.clip(np.searchsorted(COLUMN_DEPTHS_M, depth + 1e-6, side="right"), 1, COLUMN_DEPTHS_M.size - 1))
        top, bottom = COLUMN_DEPTHS_M[upper - 1], COLUMN_DEPTHS_M[upper]
        weight = min(max((float(depth) - top) / (bottom - top), 0.0), 1.0)
        soil[k] = field_formula.compute(
            "where(here, (1.0 - weight) * above + weight * below, soil)", here=here, weight=weight, above=given[upper - 1],
            below=given[upper], soil=soil[k], dtype=soil.dtype)
    if soil.shape not in _REPORTED:
        _REPORTED.add(soil.shape)
        print(f"note: ice temperature: {host_arrays.flagged(here)} of {host_arrays.flagged(ice)} ice cells start with the source's own "
              "temperatures below the surface", file=sys.stderr, flush=True)
    return dataclasses.replace(state, soil_temperature=soil)


def taken(source, mapped, *, source_land, target_land, target_y, target_x, chain, native, workers=None,
          policy=None):
    """``{name: values}`` of the snow fields with the source's snow on the target's ice cells; empty with nothing to take.

    Only source points that are ice give snow, through metgrid's own chain for the ice (``chain``), so that a cell beside
    the coast takes none from the land.  Every other cell keeps what it had.  Strict numerics and the ``wrf_compat``
    water policy keep METGRID.TBL's rule.
    """
    from gpuwm.ingest.open_water import beyond_wps

    ice_name = next((name for name in ("SEAICE", "XICE") if name in source), None)
    names = [name for name in FIELDS if name in source and name in mapped]
    if ice_name is None or "SNOW" not in names or not beyond_wps(policy):
        return {}
    ice = next((_host(mapped[name]) for name in ("XICE", "SEAICE") if name in mapped), None)
    targets = None if ice is None else _ice_cells(target_land, ice)
    if targets is None or not host_arrays.flagged(targets):
        return {}
    source_ice, layers = _host(source[ice_name]), host_arrays.stack([_host(source[name]) for name in names])
    donors = host_arrays.without(_ice_cells(source_land, source_ice),
                                 host_arrays.either(*host_arrays.column_band(layers, 0.0, np.inf)))
    if not field_formula.count("donors & (snow > 0.0)", donors=donors, snow=layers[0]):
        return {}
    values, _ = native.wps_masked_chain(
        layers, donors, None, target_y, target_x, targets, chain, mode="plain", fill_value=np.nan, workers=workers)[:2]
    values = values.reshape((len(names), *targets.shape))
    found = host_arrays.without(targets, host_arrays.column_band(values, -np.inf, np.inf)[0])
    out = {name: field_formula.compute("where(found, new, old)", found=found, new=values[k], old=_host(mapped[name]),
                                       dtype=np.float32) for k, name in enumerate(names)}
    if host_arrays.flagged(found) and targets.shape not in _REPORTED:
        _REPORTED.add(targets.shape)
        mean = {name: host_arrays.flagged_range(field, found)[-1] for name, field in out.items()}
        depth = f" in {mean['SNOWH']:.2f} m" if "SNOWH" in out else ""
        print(f"note: snow on ice: {host_arrays.flagged(found)} ice cells start with the source's own snow, "
              f"{mean['SNOW']:.0f} mm of water{depth} on average", file=sys.stderr, flush=True)
    return out


def ice_on_water(landuse, landmask, *, isice: int):
    """The cells a grid runs as sea or lake ice: the ice category on what its map calls water."""
    return (np.asarray(landuse.ivgtyp) == int(isice)) & (np.asarray(landmask) < 0.5)


def keep_start_ground(nodes) -> None:
    """Keep the ground every domain starts the run with, before a nest feeds back into it or a checkpoint is laid over it.

    THE BREAKAGE THIS PREVENTS: a two-way nest leaves its land categories in its parent, so a cell that started as frozen
    lake may run as forest by the time of the first frame.  A carried-on run asked the ground of that time what the cell
    had started as, and wrote LANDMASK 0 and LU_INDEX 21 where the run without a stop wrote 1 and 15.  A nest that has
    moved or was born during the run stands on ground made for the carry-on: it is asked with the checkpoint's, and what
    its own nests change is told from its map (:func:`with_nests_ground`).
    """
    for node in nodes:
        if _start_kept(node):
            continue
        rebuilt = (getattr(getattr(node, "coupler", None), "relocation_count", 0) > 0
                   or getattr(node, "_born_at_ticks", None) is not None)
        ground = None if rebuilt else _ground_of(node.state, None)
        if ground is not None:
            node._start_ground = node.state, tuple(np.array(_host(value)) for value in ground)
        elif rebuilt and getattr(node, "children", None):
            node._start_ground = node.state, None


def _start_kept(node) -> bool:
    kept = getattr(node, "_start_ground", None)
    return kept is not None and kept[0] is node.state


def start_ground(node):
    """What :func:`keep_start_ground` kept for the state ``node`` has now; None for a nest built anew since."""
    return node._start_ground[1] if _start_kept(node) else None


def first_ground(words, node, prepared_case=None):
    """The ground ``node`` started on, for :func:`with_start_ice`; None while it has none of the shape of ``words``."""
    ground, land = start_ground(node) or _ground_of(node.state, prepared_case), words.get("LANDMASK")
    return None if ground is None or land is None or ground[0].shape != land.shape else ground


def fed_ground(node):
    """What nests have given ``node`` of their ground, to be compared with an earlier answer; None where none ever did.

    Every nest's feedback notes the ground it writes (gpuwm.core.noahmp_surface_device.ground_fed_back): it is another
    one after the nest, or one inside it, was born or has moved, and the same at every other step.
    """
    if not _start_kept(node):
        return None
    fed = ((child.cfg.grid_id, getattr(child.coupler, "_ground_fed", None)) for child in getattr(node, "children", ()))
    return tuple((grid_id, record[0]) for grid_id, record in fed if record is not None)


def with_nests_ground(words, node, prepared_case=None):
    """``words`` with LANDMASK and LU_INDEX as they are now in the cells to which a two-way nest gave its ground.

    WRF copies both up with XLAND, IVGTYP and LAKEMASK (Registry.EM: landmask, lu_index, ``u=(copy_fcnm)``).  THE BREAKAGE
    THIS PREVENTS: both are written with the words no step changes, so under a lake that only the nest resolves a file had
    XLAND 2, IVGTYP 17 and LAKEMASK 1 beside LANDMASK 1 and LU_INDEX 5, and gpuwm downscale took such a cell of its parent
    for land.  The forecast itself runs on the land mask that came up with the others.

    ``words`` are the domain's own.  A cell is another one than the start had (:func:`keep_start_ground`), or, for a nest
    built anew, than its map has, where its mask or its category is; ice that comes and goes on water leaves both words as
    they are, as in WRF.  LU_INDEX follows from what the cell runs with: ISICE for what started as ice, ISLAKE for a lake.
    """
    land, kinds = words.get("LANDMASK"), words.get("LU_INDEX")
    now = None if land is None or kinds is None else _ground_of(node.state, prepared_case, current=True)
    if now is None:
        return words
    start = start_ground(node) or (land, kinds)
    names = {"land": land, "kinds": kinds, "land0": start[0], "kind0": start[1], "land1": now[0], "kind1": now[1]}
    names = {name: _host(value) for name, value in names.items()}
    if len({value.shape for value in names.values()}) != 1:
        return words
    identity = _landuse_identity(words, prepared_case)
    ice, water, lake = (int(identity[name]) for name in ("ISICE", "ISWATER", "ISLAKE"))
    wet = "((kind{0} == ice) | (kind{0} == water) | (kind{0} == lake))"
    changed = f"(land0 != land1) | ((kind0 != kind1) & ~({wet.format(0)} & {wet.format(1)}))"
    lakes = len(now) > 2
    if lakes:
        names["lake1"] = _host(now[2])
        changed += " | ((lake0 > 0.5) ^ (lake1 > 0.5))"
        names["lake0"] = (_host(start[2]) if len(start) > 2 else
                          field_formula.compute("where(kind0 == lake, 1, 0)", kind0=names["kind0"], lake=lake, dtype=np.float32))
    changed = field_formula.compute(changed, ice=ice, water=water, lake=lake,
                                    **{name: value for name, value in names.items() if name not in ("land", "kinds")})
    if not host_arrays.flagged(changed):
        return words
    under = "where(lake1 > 0.5, lake, water)" if lakes and lake > 0 else "water"
    values = {name: names[name] for name in ("kinds", "kind1", "land1", *(("lake1",) if lakes and lake > 0 else ()))}
    return {**words,
            "LANDMASK": field_formula.compute("where(changed, land1, land)", changed=changed, land1=names["land1"],
                                              land=names["land"], dtype=np.float32),
            "LU_INDEX": field_formula.compute(
                f"where(changed, where({wet.format(1)}, where(land1 >= 0.5, ice, {under}), kind1), kinds)",
                changed=changed, ice=ice, water=water, lake=lake, dtype=np.float32, **values)}


def with_start_ice(words, state, prepared_case=None, *, identity=None, ground=None):
    """``words`` with LANDMASK and LU_INDEX of a domain that starts with ice on its water as WRF writes them.

    real.exe makes such a cell land of the ice category (share/module_soil_pre.F, adjust_for_seaice_pre: LU_INDEX ISICE,
    LANDMASK 1), and wrf.exe keeps both through the run, also where the ice melts.  THE BREAKAGE THIS PREVENTS:
    our files had LU_INDEX 17 and LANDMASK 0 there beside IVGTYP 15 and XLAND 1, so one and the same start gave two
    answers to the question what a cell is, and WRF's file a third.

    What the domain runs with is asked, wherever it lives: its driver's fields, or its store; ``ground`` (:func:`start_ground`)
    takes its place in a carried-on run.  Readers that want the
    ground under the ice take :func:`ground_under_ice`.
    """
    land, kinds = words.get("LANDMASK"), words.get("LU_INDEX")
    if land is None or kinds is None:
        return words
    ground = _ground_of(state, prepared_case) if ground is None else ground
    if ground is None:
        return words
    land, kinds, started, runs = (_host(value) for value in (land, kinds, *ground[:2]))
    if not land.shape == kinds.shape == started.shape == runs.shape:
        return words
    became_land = field_formula.compute("(land < 0.5) & (started >= 0.5)", land=land, started=started)
    if not host_arrays.flagged(became_land):
        return words
    if identity is None:
        identity = _landuse_identity(words, prepared_case)
    # Ice, or water again where it has melted since; a cell the map itself calls both land and water is neither.
    ice = field_formula.compute("became & ((kind == ice) | (kind == water) | (kind == lake))", became=became_land,
                                kind=runs, ice=int(identity["ISICE"]), water=int(identity["ISWATER"]),
                                lake=int(identity["ISLAKE"]))
    return {**words,
            "LANDMASK": field_formula.compute("where(ice, 1, land)", ice=ice, land=land, dtype=np.float32),
            "LU_INDEX": field_formula.compute("where(ice, category, kind)", ice=ice, category=int(identity["ISICE"]),
                                              kind=kinds, dtype=np.float32)}


def _ground_of(state, prepared_case, *, current=False):
    """``(land mask, categories)`` a domain runs with, and its lake mask where it has one; None without a land surface."""
    names = ("fields/landmask", "fields/ivgtyp", "fields/lakemask")
    stream = getattr(state, "_streamed_domain", None)
    if stream is not None:
        # Only a nest's feedback changes the land mask after the start.  The store of a split domain is asked for what it
        # has to gather from the cards where that is wanted (``current``), and not otherwise.
        run = getattr(stream, "tiled_run", stream)
        ranked = getattr(run, "ranked", False)
        if ranked and current:
            run.read_members(names)
        store = run.raw_store if ranked else run.store
        fields = {name: store[name] for name in names if name in store}
    elif (store := getattr(getattr(prepared_case, "streamed_store", None), "store", None)) is not None:
        fields = {name: store[name] for name in names if name in store}
    else:
        held = getattr(getattr(state, "physics", None), "fields", None) or {}
        fields = {name: held.get(name.removeprefix("fields/")) for name in names}
    found = tuple(value for name in names if (value := fields.get(name)) is not None)
    return found if all(fields.get(name) is not None for name in names[:2]) else None


def _landuse_identity(words, prepared_case):
    selection = getattr(prepared_case, "geog_selection", None)
    if selection is not None:
        return selection.landuse_global_attrs()
    from gpuwm.native_wrf_contract import native_landuse_identity
    return native_landuse_identity(getattr(prepared_case, "static_fields", None))


def ground_under_ice(fields, identity):
    """``(LANDMASK, LU_INDEX)`` of a WRF or gpuwm file as the ground under its sea and lake ice: water, or the lake.

    ``fields`` has LANDMASK and LU_INDEX and, where the file has them, those of :data:`UNDER_ICE_FIELDS`.  A cell of the
    ice category with ice on it, or that runs as water, or on a lake, is no land: WRF's file calls it land
    (:func:`with_start_ice`), and glaciers have the same category.  Water that real.exe froze for its temperature alone
    has none of the three; its deep temperature is the 271.4 K that real.exe gives ice on water and nothing else.  A field
    that is not there comes back as None.
    """
    land, kinds = fields.get("LANDMASK"), fields.get("LU_INDEX")
    ice = fields.get("SEAICE", fields.get("XICE"))
    tests = {name: value for name, value in (
        ("ice > 0.0", ice), ("xland > 1.5", fields.get("XLAND")), ("lakemask > 0.5", fields.get("LAKEMASK")),
        ("deep == freezing", fields.get("TMN")))
        if value is not None}
    if not tests or (land is None and kinds is None):
        return land, kinds
    names = {test.split()[0]: _host(value) for test, value in tests.items()}
    condition = " | ".join(f"({test})" for test in tests)
    if "deep" in names:
        names["freezing"] = np.float32(ICE_BOTTOM_K)
    if kinds is not None:
        names["kind"], condition = _host(kinds), f"(kind == {int(identity['ISICE'])}) & ({condition})"
    frozen = field_formula.compute(condition, **names)
    if not host_arrays.flagged(frozen):
        return land, kinds
    if land is not None:
        land = field_formula.compute("where(frozen, 0, land)", frozen=frozen, land=_host(land), dtype=np.float32)
    if kinds is not None:
        lake, water = int(identity.get("ISLAKE", -1)), int(identity["ISWATER"])
        lakes = fields.get("LAKEMASK")
        under = (f"where(lakes > 0.5, {lake}, {water})" if lakes is not None and lake > 0 else str(water))
        kinds = field_formula.compute(f"where(frozen, {under}, kind)", frozen=frozen, kind=names["kind"], dtype=np.float32,
                                      **({"lakes": _host(lakes)} if "lakes" in under else {}))
    return land, kinds


#: What :func:`ground_under_ice` reads beside LANDMASK and LU_INDEX, where a file has it.
UNDER_ICE_FIELDS = ("SEAICE", "XICE", "XLAND", "LAKEMASK", "TMN")
