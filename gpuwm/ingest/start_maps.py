"""The maps a selected land option reads from the start's own files.

geogrid writes them, metgrid carries them into met_em, and real.exe copies them
into wrfinput (registry.noahmp and Registry.EM_COMMON, streams ``i01``).  The
met_em door read none of them, so ``sf_surf_irr_scheme``, ``opt_soil`` 2 and 3,
``opt_crop`` and ``opt_run = 5`` prepared the whole start and then stopped, or
ran on NaN, for fields the files held.  This table says, on the CPU and from
variable names alone, what a configuration needs.
"""
from __future__ import annotations

#: Noah-MP crop maps and the groundwater scheme's.
CROP_MAPS = ("CROPTYPE", "PLANTING", "HARVEST", "SEASON_GDD")
GROUNDWATER_MAPS = ("FDEPTH", "EQZWT", "RIVERBED", "RECHCLIM")
#: ``opt_soil`` -> its maps (gpuwm.core.noahmp_soil_options.active_soil_inputs,
#: which the preparation-only wheel does not carry; a test holds them equal).
SOIL_MAPS = {
    2: ("SOILCL1", "SOILCL2", "SOILCL3", "SOILCL4"),
    3: ("SOILCOMP",),
    4: ("SMCWLT_3D", "SMCREF_3D", "SMCMAX_3D", "BEXP_3D", "PSISAT_3D",
        "DKSAT_3D", "DWSAT_3D", "SMCDRY_3D", "QUARTZ_3D"),
}


def start_maps(cfg) -> dict[str, tuple[str, ...]]:
    """``{the setting: the maps it reads}`` for one domain, in file names."""
    maps: dict[str, tuple[str, ...]] = {}
    if int(getattr(cfg, "sf_surf_irr_scheme", 0) or 0):
        phase = ("IRR_PH_FIELD",) if int(getattr(cfg, "irr_ph", 0)) == 2 else ()
        maps[f"sf_surf_irr_scheme = {int(cfg.sf_surf_irr_scheme)}"
             + (" with irr_ph = 2" if phase else "")] = ("IRRIGATION", *phase)
    if int(getattr(cfg, "sf_surface_physics", 0) or 0) != 4:
        return maps
    soil = int(getattr(cfg, "opt_soil", 1))
    if soil in SOIL_MAPS:
        maps[f"opt_soil = {soil}"] = SOIL_MAPS[soil]
    if int(getattr(cfg, "opt_crop", 0)):
        maps[f"opt_crop = {int(cfg.opt_crop)}"] = CROP_MAPS
    if 5 in (int(getattr(cfg, "opt_run", 3)), int(getattr(cfg, "opt_runsub", 0) or 0)):
        maps["opt_run = 5"] = GROUNDWATER_MAPS
    return maps


def start_map_names(cfg) -> tuple[str, ...]:
    """Every map ``cfg`` reads, once each."""
    return tuple(dict.fromkeys((*(name for names in start_maps(cfg).values() for name in names),
                                *fraction_map_names(cfg))))


#: Maps no geogrid table writes, and why a start has to bring them itself.
_NOT_FROM_GEOGRID = {
    "IRR_PH_FIELD": "wrf.exe draws this field from random numbers at its start and "
                    "no input file of WRF holds it; use irr_ph = 0 or 1",
}


def missing_start_maps(cfg, held) -> str | None:
    """What the files behind ``held`` (variable names) lack, as one sentence."""
    for setting, names in start_maps(cfg).items():
        missing = [name for name in names if name not in held]
        if not missing:
            continue
        for name, why in _NOT_FROM_GEOGRID.items():
            if missing == [name]:
                return f"{setting} needs {name}: {why}"
        if set(missing) <= set(SOIL_MAPS[4]):
            return (f"{setting} needs {missing}, soil properties no geogrid table writes; put them in "
                    "a wrfinput (gpuwm run --wrfinput), or use opt_soil = 1, 2 or 3")
        return (f"{setting} needs {missing}, which geogrid writes; run geogrid with a GEOGRID.TBL that "
                "has them and then metgrid, or turn the option off")
    return None


#: Noah-MP options that run without their maps, on zeros, and then do nothing:
#: the maps, the one that decides, and what its absence means.
FRACTION_MAPS = {
    "opt_irr": (("IRFRACT", "SIFRACT", "MIFRACT", "FIFRACT", "PLANTING", "HARVEST"), "no cell is irrigated"),
    "opt_tdrn": (("TD_FRACTION",), "no cell is drained")}


def fraction_map_names(cfg) -> tuple[str, ...]:
    """The maps of the selected options in :data:`FRACTION_MAPS`."""
    if int(getattr(cfg, "sf_surface_physics", 0) or 0) != 4:
        return ()
    return tuple(name for key, (names, _) in FRACTION_MAPS.items()
                 if int(getattr(cfg, key, 0) or 0) for name in names)


def idle_option_lines(cfg, held) -> list[str]:
    """One line per selected option whose deciding map the files lack."""
    selected = fraction_map_names(cfg)
    return [f"{key} = {int(getattr(cfg, key))} does nothing here: the files hold no {names[0]}, so {effect}; run "
            "geogrid with a GEOGRID.TBL that has it and then metgrid"
            for key, (names, effect) in FRACTION_MAPS.items() if names[0] in selected and names[0] not in held]


#: What a start without the deciding map says: the map, and what its absence means.
IDLE_MAPS = {key: (names[0], effect) for key, (names, effect) in FRACTION_MAPS.items()}


#: What to set where a start has no maps for the option.
_WITHOUT = {"sf_surf_irr_scheme": "sf_surf_irr_scheme = 0", "opt_soil": "opt_soil = 1",
            "opt_crop": "opt_crop = 0", "opt_run": "opt_run = 3 (opt_runsub not 5)"}


def _domains_by(rows) -> list[tuple[str, object]]:
    """``rows`` of (domain number, item) as ("d01, d02", item), items in first order."""
    where: dict = {}
    for grid_id, item in rows:
        where.setdefault(item, []).append(f"d{int(grid_id):02d}")
    return [(", ".join(ids), item) for item, ids in where.items()]


def source_maps_refusal(experiment) -> str | None:
    """Why a start from a model's own files cannot run the selected land options.

    No source (GFS, ERA5, HRRR, a mapped one or [case_data]) holds these maps
    and the static build makes none, so the answer needs the configuration
    alone.  THE BREAKAGE THIS PREVENTS: opt_crop = 1 with GFS downloaded and
    prepared the whole window and then stopped at the physics start;
    [case_data] ran opt_soil = 2 on NaN soil.
    """
    lacking = _domains_by((domain.grid_id, item) for domain in experiment.domains
                          for item in start_maps(domain.run).items())
    if not lacking:
        return None
    maps = "; ".join(f"{ids}: {setting} needs {', '.join(names)}" for ids, (setting, names) in lacking)
    instead = " and ".join(dict.fromkeys(_WITHOUT[setting.split(" ")[0]] for _, (setting, _names) in lacking))
    asked = {name for _, (_setting, names) in lacking for name in names}
    other = "Or start from met_em files (gpuwm run --met-em) or a wrfinput (gpuwm run --wrfinput) that carry them"
    if asked & set(SOIL_MAPS[4]):
        other += "; geogrid writes none of opt_soil = 4's, so those need a wrfinput"
    if "IRR_PH_FIELD" in asked:
        other += "; no file of WRF holds IRR_PH_FIELD, and irr_ph = 0 or 1 does without it"
    return (f"{maps}. A start from a model's own files has no such maps: neither the source nor the WPS geography "
            f"gpuwm reads holds them. Next: set {instead}. {other}.")


def child_maps_refusal(cfg) -> str | None:
    """:func:`source_maps_refusal` for a downscaled child.

    Its land is its parent's state on its own WPS geography; a parent started
    from met_em or a wrfinput had the maps and hands none of them on.  THE
    BREAKAGE THIS PREVENTS: the child of an opt_crop parent stopped at its
    physics start, after the parent's frames were interpolated.
    """
    lacking = start_maps(cfg)
    if not lacking:
        return None
    maps = "; ".join(f"{setting} needs {', '.join(names)}" for setting, names in lacking.items())
    instead = " and ".join(_WITHOUT[setting.split(" ")[0]] for setting in lacking)
    return (f"{maps}. A downscaled child has no such maps: neither its parent's files nor the WPS geography gpuwm "
            f"reads hands them over. Next: set {instead} in the child's configuration (--child-config); the parent "
            "keeps its own setting.")


def child_idle_lines(cfg) -> list[str]:
    """One line per Noah-MP option a downscaled child runs on an all-zero map."""
    if int(getattr(cfg, "sf_surface_physics", 0) or 0) != 4:
        return []
    return [f"{key} = {int(getattr(cfg, key))} does nothing in a downscaled child: its parent does not hand on "
            f"{name}, so {effect}" for key, (name, effect) in IDLE_MAPS.items() if int(getattr(cfg, key, 0) or 0)]


def source_idle_lines(experiment) -> list[str]:
    """One line per Noah-MP option a start from a model's own files runs on an all-zero map."""
    return [f"{ids}: {key} = {value} does nothing in a start from a model's own files: they hold no "
            f"{IDLE_MAPS[key][0]}, so {IDLE_MAPS[key][1]}; start from met_em files "
            "(gpuwm run --met-em) or a wrfinput (gpuwm run --wrfinput) that hold it for that"
            for ids, (key, value) in _domains_by(
                (domain.grid_id, (key, int(getattr(domain.run, key)))) for domain in experiment.domains
                if int(getattr(domain.run, "sf_surface_physics", 0) or 0) == 4
                for key in IDLE_MAPS if int(getattr(domain.run, key, 0) or 0))]


def noahmp_start_inputs(cfg, static) -> dict:
    """The crop and groundwater maps of a prepared static set, as
    ``initialize_physics`` takes them; empty when neither is selected."""
    named = {name: static[name] for name in start_map_names(cfg) if name in static}
    inputs = {}
    if int(getattr(cfg, "sf_surface_physics", 0) or 0) != 4:
        return inputs
    if all(name in named for name in CROP_MAPS):
        inputs["noahmp_crop_inputs"] = {name.lower(): named[name] for name in CROP_MAPS}
    if all(name in named for name in GROUNDWATER_MAPS):
        inputs["noahmp_groundwater_inputs"] = {
            **{name: named[name] for name in GROUNDWATER_MAPS}, "HGT": static["HGT_M"],
            "MAPFAC_MX": static.get("MAPFAC_MX", static["MAPFAC_M"]),
            "MAPFAC_MY": static.get("MAPFAC_MY", static["MAPFAC_M"])}
    return inputs


def noahmp_field_maps(cfg, static) -> dict:
    """``{surface field: map}`` for opt_irr, opt_tdrn and opt_soil 2, 3 and 4.  Refuses by name a
    static set without them: the fields are allocated as NaN."""
    fractions = {name.lower(): static[name] for name in fraction_map_names(cfg) if name in static}
    if int(getattr(cfg, "sf_surface_physics", 0) or 0) != 4 or int(getattr(cfg, "opt_soil", 1)) not in SOIL_MAPS:
        return fractions
    names = SOIL_MAPS[int(cfg.opt_soil)]
    missing = [name for name in names if name not in static]
    if missing:
        raise ValueError(f"opt_soil = {int(cfg.opt_soil)} (Noah-MP) needs {missing}, and this start's geography "
                         "does not hold them; start from met_em or wrfinput files that carry them, or use opt_soil = 1")
    return {**fractions, **{name.lower(): static[name] for name in names}}
