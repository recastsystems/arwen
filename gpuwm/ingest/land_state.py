"""Soil moisture across land-surface models: index remap and same-model donors.

The defect this module fixes (2026-10-26 cold-start study): a run
started from ERA5 copied ERA5's HTESSEL volumetric soil moisture straight into
RUC.  HTESSEL rates the Oklahoma soils of 2024-05-06 at field capacity (top
level 0.36); HRRR's own cycled RUC analysis puts the same cells at 0.21.  With
that much water evaporation took the afternoon sun (latent heat 438 W/m2,
sensible 5 W/m2 at +1 h), T2 ran 1-2 C cold against ASOS from the first hour
and no storms formed.  Swapping only the soil moisture for HRRR's removed the
cold bias and let the storm line form.

Volumetric soil moisture is specific to each land model's own climate: the
same field is "wet" in one model and "half way" in another.  Two rules follow,
both read from ``gpuwm/data/soil/land-state.v1.json`` so a new source is a
table row, never a code path (the arbitrary acceptance test):

1. **Soil-moisture index remap** (every route, every source whose soil model
   differs from the target's, except a pair the table's ``copy_pairs``
   copies: RUC into Noah, where the remap dried Noah's soil and the 2 m dew
   point against ASOS, WOOF NYC 2026-10-28 12Z).  The source model is recognised by the depth
   ladder its soil fields carry (HTESSEL's 0-7-28-100-289 cm, Noah's
   0-10-40-100-200 cm, RUC's nine nodes).  Each layer is carried across as
   the soil-moisture index ``SMI = (theta - WP_s) / (FC_s - WP_s)`` and
   rebuilt on the target's hydraulics ``theta = WP_t + SMI (FC_t - WP_t)``,
   bounded by the target's air-dry and saturation values.  Layers are mapped
   by depth afterwards by the existing ``init_soil_*_real`` remaps.

   Where the table gives the source model's porosity (HTESSEL), water above
   field capacity is carried as its place between field capacity and
   saturation on both sides, so a column the source holds below saturation
   stays below it.  The source's own soil class is read at the source point
   from the table's class map, never guessed from the target's texture: on a
   1 km Gulf Coast start the target's sandy loam was read as HTESSEL's
   coarse class (porosity 0.403) where ECMWF holds 0.47 in its fine class
   (0.520), and 1,603 of 10,083 land cells started with a saturated top
   level (none now).  A class whose porosity is below the water found at the
   point is impossible and is not used.
2. **Same-model donor** (where one covers the domain).  A cycled analysis
   from the TARGET's own land model -- HRRR's RUC soil for a RUC run over
   CONUS -- replaces the converted moisture on every target land cell it
   covers.  The index remap alone recovered about 14 % of the measured error
   (lane SMI probe); the same-model analysis recovered all of it.  Cells the
   donor does not cover keep the remapped value.

   The donor's water stands on the donor's own soil, and the target's texture
   names another soil at most places (75 % of the land of a Great Lakes start
   on the default geography), so it crosses as the same index, between the
   donor's wilting point and field capacity and the target's.  Copied as a
   volume, HRRR's sand at 0.09 reached cells of sandy loam, whose wilting
   point is 0.095: the top metre held 90 mm of water plants can take where
   HRRR held 114.  Where both soils are the same nothing changes.

``GPUWM_SOIL_LAND_STATE=off`` is the opt-out (the stock-WRF copy).  A donor
that cannot be fetched or decoded falls back to the remapped value for that
run and says so on stderr; it never stops a preparation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Mapping

import numpy as np

from gpuwm import start_files
from gpuwm.io import npfiles

_TABLE = Path(__file__).resolve().parent.parent / "data" / "soil" / "land-state.v1.json"
_SCHEMA = "gpuwm-land-state-v1"
_LAYER_NAME = re.compile(r"^(?P<prefix>(?:[A-Z0-9]+_)?)SM(?P<top>\d{3})(?P<bottom>\d{3})$")
_STAS_WATER = 14
_FORMULA = "theta_t = WP_t + (theta_s - WP_s)/(FC_s - WP_s) * (FC_t - WP_t), bounded by the target air-dry/saturation"
_FORMULA_WET = (_FORMULA + "; above field capacity theta_t = FC_t + (theta_s - FC_s)/(SAT_s - FC_s) * (SAT_t - FC_t)")


@dataclass(frozen=True)
class LandStateContext:
    """Where and when the target domain is, for a donor analysis.

    The mass-point latitudes and longitudes are read from the grid only when
    a donor needs them: a start that copies or remaps its own soil never asks,
    and every preparation door builds this context (2.9.9 pass 1: an eager
    ``grid.latlon_mass()`` refused the doors' own grid stand-ins, 166 tests).
    """

    grid: object
    valid_time: datetime
    cache_dir: Path | None = None
    #: The forcing's folders, where a donor's own file may lie already.
    forcing: tuple[Path, ...] = ()

    @property
    def latitude(self) -> np.ndarray:
        return self._latlon()[0]

    @property
    def longitude(self) -> np.ndarray:
        return self._latlon()[1]

    def _latlon(self):
        cached = self.__dict__.get("_latlon_cache")
        if cached is None:
            lat, lon = self.grid.latlon_mass()
            cached = (np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64))
            object.__setattr__(self, "_latlon_cache", cached)
        return cached


@dataclass(frozen=True)
class SoilClassPosition:
    """Where the target cells are, read for the source's own soil class and nothing else.

    For a door that binds no donor or snow analysis (met_em files).  ``moisture_fields`` names the class map
    (``native``: ERA5's, ``mapped``: the 9 km IFS one) where the field names cannot.
    """

    latitude: np.ndarray
    longitude: np.ndarray
    moisture_fields: str | None = None


def land_state_context(grid, valid_time, cache_dir=None, forcing=()) -> LandStateContext | None:
    """Context from a projected grid (``latlon_mass``, read when a donor needs it) and the start time.

    ``None`` when the valid time is unknown (the donor then says so)."""

    if valid_time is None:
        return None
    return LandStateContext(grid, valid_time, cache_dir, tuple(forcing))


_RULES: dict | None = None


def load_rules(path: Path | None = None) -> dict:
    global _RULES
    if path is None and _RULES is not None:
        return _RULES
    rules = json.loads(Path(path or _TABLE).read_text(encoding="utf-8"))
    if rules.get("schema") != _SCHEMA:
        raise ValueError(f"{path or _TABLE}: schema is not {_SCHEMA}")
    models = rules["soil_models"]
    for target in rules["targets"].values():
        if target not in models:
            raise ValueError(f"land-state target model {target!r} has no soil_models row")
    for donor in rules["donors"]:
        if donor["soil_model"] not in models:
            raise ValueError(f"donor {donor['id']}: unknown soil model {donor['soil_model']!r}")
        if not models[donor["soil_model"]].get("node_ladders_cm"):
            # A donor is written onto the target's own levels unchanged, so
            # only a node model (whose nodes ARE the target levels) can be
            # one; a layer donor would need a vertical remap this seam does
            # not run.
            raise ValueError(f"donor {donor['id']}: soil model {donor['soil_model']!r} "
                             "publishes no node ladder, so it cannot be written "
                             "onto the target levels unchanged")
        if list(donor["fields"]) != ["soil_moisture"]:
            raise ValueError(f"donor {donor['id']}: only soil_moisture is implemented")
    for row in rules.get("soil_temperature_repairs", ()):
        if not 0.0 <= float(row["factor"]) <= 1.0 or not float(row["steepest_c_per_cm"]) > 0.0:
            raise ValueError(f"soil temperature repair {row['id']}: factor must lie in 0..1 and steepest_c_per_cm above 0")
    for pair in rules.get("copy_pairs", ()):
        for side in ("source", "target"):
            if pair[side] not in models:
                raise ValueError(f"copy pair {pair['source']}->{pair['target']}: "
                                 f"unknown soil model {pair[side]!r}")
    for name, model in models.items():
        for row in model.get("soil_class_maps", ()):
            if row["moisture_fields"] not in ("native", "mapped"):
                raise ValueError(f"soil class map {row['id']}: moisture_fields is "
                                 f"{row['moisture_fields']!r}, not 'native' or 'mapped'")
            block = rules["hydraulics"].get(model["hydraulics"], {})
            if any("saturation" not in cls for cls in block.get("classes", {"": {}}).values()):
                raise ValueError(f"soil model {name!r} has a class map, so every class of its "
                                 "hydraulics must carry its saturation")
    if path is None:
        _RULES = rules
    return rules


def _disabled() -> bool:
    return os.environ.get(load_rules()["opt_out_env"], "").strip().lower() in {
        "off", "0", "false", "no", "copy"}


def _host(value) -> np.ndarray:
    from gpuwm.ingest.soil import _host as soil_host
    return soil_host(value)


def _note(message: str, *, warning: bool = False) -> None:
    print(("warning: " if warning else "note: ") + message, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Source and target soil models.
# ---------------------------------------------------------------------------

def _model_for_ladder(rules, *, layers=None, nodes=None) -> str | None:
    for name, row in rules["soil_models"].items():
        if layers is not None:
            for ladder in row.get("layer_ladders_cm", ()):
                if [list(map(int, pair)) for pair in ladder] == [list(pair) for pair in layers]:
                    return name
        if nodes is not None:
            for ladder in row.get("node_ladders_cm", ()):
                if list(ladder) == list(nodes):
                    return name
    return None


def identify_source_soil(fields: Mapping[str, object], soil_layer_contract=None):
    """Return ``(soil_model or None, ladder description, moisture keys)``.

    ``moisture keys`` is a tuple of ``(field name, leading index or None)``:
    a per-layer field (``SM000007``) is one key with ``None``; a stacked
    field (``SOILW`` nodes, the mapped moisture array) is one key whose
    leading axis is the ladder.
    """

    from gpuwm.ingest.soil_contract import (MAPPED_SOIL_MOISTURE,
                                            soil_layer_bounds, soil_node_depths)

    rules = load_rules()
    if soil_layer_contract is not None and MAPPED_SOIL_MOISTURE in fields:
        donor = soil_layer_contract.get("deep_donor_layers")
        if donor is not None:
            # A stacked column (gpuwm/ingest/deep_soil_donor.py): the
            # source's own layers above are kept as published; the donor's
            # layers below are on the donor's soil model.
            bounds = [(int(round(top * 100.0)), int(round(bottom * 100.0)))
                      for top, bottom in soil_layer_bounds(soil_layer_contract, "source_layers")]
            first = int(donor["first_index"])
            return (str(donor["soil_model"]),
                    f"layers {bounds[first:]} cm from deep donor {donor['source_id']} "
                    f"under the source's own {bounds[:first]} cm",
                    ((MAPPED_SOIL_MOISTURE, len(bounds)),))
        if "source_nodes" in soil_layer_contract:
            nodes = [int(round(depth * 100.0)) for depth in soil_node_depths(soil_layer_contract)]
            return (_model_for_ladder(rules, nodes=nodes), f"nodes {nodes} cm",
                    ((MAPPED_SOIL_MOISTURE, len(nodes)),))
        bounds = [(int(round(top * 100.0)), int(round(bottom * 100.0)))
                  for top, bottom in soil_layer_bounds(soil_layer_contract, "source_layers")]
        # Named where the layers are a part of their model's ladder (AIFS
        # without its donor, deep_soil_donor.primary_soil_layer_contract).
        return (soil_layer_contract.get("source_soil_model") or _model_for_ladder(rules, layers=bounds),
                f"layers {bounds} cm", ((MAPPED_SOIL_MOISTURE, len(bounds)),))
    if "SOILW" in fields and "SOILT" in fields:
        from gpuwm.ingest.soil import HRRR_SOIL_NODE_DEPTHS_M
        nodes = [int(round(float(depth) * 100.0)) for depth in HRRR_SOIL_NODE_DEPTHS_M]
        return (_model_for_ladder(rules, nodes=nodes), f"nodes {nodes} cm",
                (("SOILW", len(nodes)),))
    groups: dict[str, list[tuple[int, int, str]]] = {}
    for name in fields:
        match = _LAYER_NAME.match(str(name))
        if match:
            groups.setdefault(match["prefix"], []).append(
                (int(match["top"]), int(match["bottom"]), str(name)))
    if len(groups) == 1:
        layers = sorted(next(iter(groups.values())))
        bounds = [(top, bottom) for top, bottom, _ in layers]
        return (_model_for_ladder(rules, layers=bounds), f"layers {bounds} cm",
                tuple((name, None) for _, _, name in layers))
    return None, "no recognised soil moisture ladder", ()


def target_soil_model(sf_surface_physics: int) -> str | None:
    return load_rules()["targets"].get(str(int(sf_surface_physics)))


def _hydraulics(rules, model: str, soil_class: np.ndarray):
    """Per-cell ``(wilting point, field capacity, air dry, saturation)``.

    ``soil_class`` is the target grid's STAS class.  NaN where the model has
    no value for that class (water, or a class its table does not map).
    """

    spec = rules["soil_models"][model]["hydraulics"]
    if spec.startswith("SOILPARM:"):
        from gpuwm.core.noah import load_tables
        table = load_tables(mminsl=spec.split(":", 1)[1])
        rows = np.full((4, len(table.wltsmc) + 1), np.nan)
        for row, name in zip(rows, ("wltsmc", "refsmc", "drysmc", "maxsmc")):
            row[1:] = getattr(table, name)
            row[_STAS_WATER] = np.nan
        return tuple(_of_class(row, soil_class) for row in rows)
    block = rules["hydraulics"][spec]
    wilting, capacity = (_by_stas(block, lambda cls: block["classes"][str(cls)][key]) for key in ("wilting_point", "field_capacity"))
    nan = np.full(soil_class.shape, np.nan)
    return _of_class(wilting, soil_class), _of_class(capacity, soil_class), nan, nan


def _by_stas(block, value_of) -> np.ndarray:
    """``value_of(class)`` of a hydraulics block for each STAS class number; NaN on numbers it does not map."""

    mapping = {int(stas): cls for stas, cls in block["class_from_stas"].items() if stas != "comment"}
    values = np.full(max(mapping) + 1, np.nan)
    for stas, cls in mapping.items():
        values[stas] = value_of(cls)
    return values


def _of_class(values, soil_class, into=None) -> np.ndarray:
    """``values[class]`` at each cell; NaN for a class outside them."""

    from gpuwm.ingest.field_formula import compute
    return compute("where((soil >= 0) & (soil < classes), take(values, where((soil >= 0) & (soil < classes), soil, 0)), none)",
                   values=values, soil=soil_class, classes=len(values), none=float("nan"), into=into)


# ---------------------------------------------------------------------------
# The source's own soil class at the source point.
# ---------------------------------------------------------------------------

_CLASS_MAPS: dict[str, np.ndarray] = {}


def _class_map(row) -> np.ndarray:
    """A packaged class map: ``(rows, columns)`` from 90N southward and 0E eastward; 0 is no soil."""

    name = row["file"]
    if name not in _CLASS_MAPS:
        with npfiles.load(_TABLE.parent / name) as data:
            classes = np.asarray(data["soil_class"], dtype=np.uint8)
        step = float(row["spacing_deg"])
        expected = (int(round(180.0 / step)) + 1, int(round(360.0 / step)))
        if classes.shape != expected:
            raise ValueError(f"soil class map {name}: {classes.shape} is not the {expected} of {step} deg")
        _CLASS_MAPS[name] = classes
    return _CLASS_MAPS[name]


def _class_values(block) -> np.ndarray:
    """``(class number, (wilting point, field capacity, saturation))``; NaN on numbers the table lacks."""

    values = np.full((max(int(key) for key in block["classes"]) + 1, 3), np.nan)
    for key, row in block["classes"].items():
        values[int(key)] = (row["wilting_point"], row["field_capacity"], row["saturation"])
    return values


def _between_points(row, spacing_deg) -> bool:
    """Whether a source point is read against the soils between it and its neighbours: a file coarser than the map."""

    return bool(row.get("soils_between_points")) and spacing_deg is not None and (
        min(abs(float(v)) for v in spacing_deg) > 1.5 * float(row["spacing_deg"]))


def _mapped_hydraulics(row, values, latitude, longitude, spacing_deg):
    """The source's hydraulics at target points, blended as its water was.

    The water came off the source's mesh between its four nearest points, so
    the wilting point, field capacity and saturation it is measured against
    are the same blend of those points' classes.  With the nearest class
    alone, a point halfway between a half-wet sand and a half-wet clay reads
    as wet sand.  A point with no soil at any of the four takes the nearest
    soil within the row's reach.  Returns ``(values (3, ...), found)``.

    A row with ``soils_between_points`` gives each of the four points a mean
    of the map's soils when the source's mesh is coarser than the map, with
    weights that fall to zero at the next source point: the water of a 0.25
    degree file is itself a mean over the ground round its point, and the
    class of one point read a half-and-half value at a border of sand and loam
    as wet sand or as dry loam (more than 10 mm of plant water off in the top
    metre at 15 % of the land of 20-52N 130-60W).  A file on the map's own
    spacing keeps the class of its point.
    """

    from gpuwm.ingest import host_arrays

    step = float(row["spacing_deg"])
    dlat, dlon = (step, step) if spacing_deg is None else (abs(float(v)) for v in spacing_deg)
    return host_arrays.mapped_hydraulics(_class_map(row), step, values, latitude, longitude, dlat, dlon,
                                         between=_between_points(row, spacing_deg),
                                         reach=int(round(float(row["search_radius_deg"]) / step)))


def _named_class_map(maps, soil_source):
    """The class map whose row names ``soil_source``, else None."""

    return next((row for row in maps
                 if soil_source in (*row.get("mappings", ()), *row.get("map_sources", ()))), None)


def class_map_row(maps, moisture_fields: str = "mapped", soil_source: str | None = None):
    """The class map of a source: the row that names it, else the row of its kind of fields.

    ``soil_source`` is a mapping's name (a row's ``mappings``) or the label a
    WPS intermediate file carries (its ``map_sources``).  ERA5's soil also
    comes through mappings and through WPS files, on the same field names as
    the 9 km IFS's, and was read there against the 9 km map; ERA5's own map
    differs from it on 9 % of land.
    """

    return _named_class_map(maps, soil_source) or next(
        (row for row in maps if row["moisture_fields"] == moisture_fields), maps[0])


def names_class_map(soil_source: str | None) -> bool:
    """Whether a class map of the table names this source."""

    return any(_named_class_map(model.get("soil_class_maps", ()), soil_source)
               for model in load_rules()["soil_models"].values())


def _source_hydraulics(rules, model: str, soil_class, peak, *, latitude=None, longitude=None,
                       spacing_deg=None, moisture_fields="mapped", soil_source=None):
    """``(wilting point, field capacity, saturation, receipt)`` of the source at each cell.

    ``peak`` is the wettest layer of each cell's column.  A source model with
    no class map keeps the target texture's values and no saturation (``None``),
    which is the single-line index remap.  With one, the class comes from the
    map; the target's texture stands in only where the map or the position is
    missing; and a class that cannot hold ``peak`` gives way to the driest
    class that can.
    """

    from gpuwm.ingest import host_arrays
    from gpuwm.ingest.field_formula import compute, count

    wp, fc, _, _ = _hydraulics(rules, model, soil_class)
    spec = rules["soil_models"][model]
    maps = spec.get("soil_class_maps", ())
    if not maps:
        return wp, fc, None, {}
    block = rules["hydraulics"][spec["hydraulics"]]
    values = _class_values(block)
    out = host_arrays.stack([wp, fc, _of_class(_by_stas(block, lambda cls: values[int(cls), 2]), soil_class)])
    row = class_map_row(maps, moisture_fields, soil_source)
    if latitude is not None and longitude is not None:
        mapped, known = _mapped_hydraulics(row, values, latitude, longitude, spacing_deg)
        # A target cell without texture of its own (water) stays without one.
        compute("known & isfinite(wp)", known=known, wp=wp, into=known)
        compute("where(known, mapped, out)", known=known, mapped=mapped, out=out, into=out)
    else:
        known = np.zeros(soil_class.shape, dtype=bool)
    order = [c for c in np.argsort(np.where(np.isfinite(values[:, 2]), values[:, 2], np.inf), kind="stable")
             if np.isfinite(values[c, 2])]
    replaced = host_arrays.class_that_holds(peak, values, order, float(block["porosity_tolerance"]), out)
    near = (f", mean of the soils within {max(abs(float(v)) for v in spacing_deg):g} degrees"
            if _between_points(row, spacing_deg) else "")
    receipt = {
        "source_soil_class": (f"map {row['id']}{near}" if count("known", known=known) else
                              "target texture: this route passed no position"),
        "_known": known, "_replaced": replaced,
    }
    return out[0], out[1], out[2], receipt


def _class_receipt(receipt, cells) -> dict:
    """The class step's counts over the converted cells."""

    if not receipt:
        return {}
    from gpuwm.ingest.field_formula import count

    known, replaced = receipt["_known"], receipt["_replaced"]
    return {"source_soil_class": receipt["source_soil_class"],
            "cells_with_mapped_class": count("cells & known", cells=cells, known=known),
            "cells_with_texture_class": count("cells & ~known", cells=cells, known=known),
            "cells_class_could_not_hold_the_water": count("cells & replaced", cells=cells, replaced=replaced)}


def _classes(soil_type) -> np.ndarray:
    """A field of soil classes as whole numbers."""

    from gpuwm.ingest.field_formula import compute
    soil_type = np.asarray(soil_type)
    return compute("int64(round(float64(soil)))", soil=soil_type)


def _wettest(levels) -> np.ndarray:
    """The greatest value of the levels at each cell, float64."""

    from gpuwm.ingest.field_formula import compute
    peak = compute("float64(level)", level=levels[0])
    for level in levels[1:]:
        compute("maximum(peak, level)", peak=peak, level=level, into=peak)
    return peak


def _usable(wp_s, fc_s, wp_t, fc_t) -> np.ndarray:
    """Where both soil models have a wilting point and a field capacity above it."""

    from gpuwm.ingest.field_formula import compute
    return compute("isfinite(wp_s) & isfinite(fc_s) & (fc_s > wp_s) & isfinite(wp_t) & isfinite(fc_t)",
                   wp_s=wp_s, fc_s=fc_s, wp_t=wp_t, fc_t=fc_t)


def _level_means(values, cells) -> list[float]:
    """Each level's mean over the cells chosen; none where no cell is."""

    from gpuwm.ingest.field_formula import mean
    from gpuwm.ingest.host_arrays import selected
    chosen = [selected(level, cells) for level in values]
    return [mean(level) for level in chosen] if chosen and chosen[0].size else []


def _index_remap(theta, cells, source, target):
    """``theta_t = WP_t + SMI (FC_t - WP_t)``, bounded; the one formula.

    With the source's saturation, water above field capacity keeps its place
    between field capacity and saturation instead of running on along the
    same line, which passed the target's saturation at an index of 1.5 to 2.
    """

    from gpuwm.ingest import host_arrays

    moved, _, bounded = host_arrays.soil_water_remap(theta, cells, source, target, whole=False)
    return moved, bounded


def soil_moisture_index_remap(theta, soil_class, *, source_model: str, target_model: str,
                              land=None, latitude=None, longitude=None,
                              source_spacing_deg=None, soil_source=None):
    """The soil-moisture index remap on one array of levels, for any engine.

    ``theta`` is ``(levels, *cells)`` volumetric moisture on ``source_model``'s
    hydraulics; ``soil_class`` the cells' STAS class.  Returns
    ``(converted float64, receipt)``.  hex calls this on the levels a
    deep-soil donor supplied, so both engines move donor moisture with one
    formula and one table.

    ``latitude`` and ``longitude`` (degrees, one per cell) let a source model
    with a soil class map (HTESSEL) use its own class at each cell;
    ``source_spacing_deg`` is the source mesh's ``(latitude, longitude)``
    spacing, the map's own when omitted.  ``soil_source`` names the source
    (its mapping, or the label its WPS file carries) where the table's class
    maps differ by source: ERA5's soils are not the 9 km IFS's, and its water
    was read against the IFS's map.  Other source models ignore them.
    Without a position the target's texture stands in, and never with a class
    that cannot hold the water found there.
    """

    from gpuwm.ingest.field_formula import compute, count, flags
    from gpuwm.ingest.host_arrays import contiguous, owned

    rules = load_rules()
    if source_model == target_model:
        return owned(np.asarray(theta)), {"moisture": "copied: source and target share a soil model",
                              "source_soil_model": source_model, "target_soil_model": target_model}
    theta, soil_class = contiguous(theta), _classes(soil_class)
    wp_s, fc_s, sat_s, class_receipt = _source_hydraulics(
        rules, source_model, soil_class, _wettest(theta), latitude=latitude,
        longitude=longitude, spacing_deg=source_spacing_deg, soil_source=soil_source)
    wp_t, fc_t, dry_t, sat_t = _hydraulics(rules, target_model, soil_class)
    cells = _usable(wp_s, fc_s, wp_t, fc_t)
    if land is not None:
        compute("cells & land", cells=cells, land=flags(land), into=cells)
    for level in theta:
        compute("cells & isfinite(level)", cells=cells, level=level, into=cells)
    converted, bounded = _index_remap(theta, cells, (wp_s, fc_s, sat_s), (wp_t, fc_t, dry_t, sat_t))
    return converted, {
        "moisture": "soil-moisture index remap",
        "source_soil_model": source_model, "target_soil_model": target_model,
        "table": _TABLE.name,
        "formula": _FORMULA if sat_s is None else _FORMULA_WET,
        **_class_receipt(class_receipt, cells),
        "cells_converted": count("cells", cells=cells),
        "level_mean_before": [round(mean, 4) for mean in _level_means(theta, cells)],
        "level_mean_after": [round(mean, 4) for mean in _level_means(converted, cells)],
        "values_bounded": bounded,
    }


def _note_unknown_soil(ladder: str) -> None:
    _note(f"soil moisture copied without conversion: the source's {ladder} match no soil model in "
          f"gpuwm/data/soil/{_TABLE.name}, so its water may sit wrongly between this land model's wilting point "
          "and field capacity", warning=True)


def _own_layers_above_donor(rules, contract, target, receipt) -> None:
    """Say on whose soil the source's own layers above a deep donor are, and that they are copied."""

    donor = (contract or {}).get("deep_donor_layers")
    if donor is None or target is None:
        return
    from gpuwm.ingest.soil_contract import soil_layer_bounds
    bounds = [(int(round(top * 100.0)), int(round(bottom * 100.0)))
              for top, bottom in soil_layer_bounds(contract, "source_layers")][:int(donor["first_index"])]
    own = _model_for_ladder(rules, layers=bounds)
    known = own is not None and (own == target or any(
        (pair["source"], pair["target"]) == (own, target) for pair in rules.get("copy_pairs", ())))
    receipt["own_layers"] = {"layers_cm": [list(pair) for pair in bounds], "soil_model": own,
                             "moisture": f"copied: the table's copy pair {own} -> {target}" if known and own != target
                             else "copied: source and target share a soil model" if known
                             else "copied: no soil model row for these layers"}
    if not known:
        _note_unknown_soil(f"own layers {bounds} cm")


def convert_source_soil_moisture(fields, *, sf_surface_physics, soil_type,
                                 landmask=None, lake_mask=None,
                                 soil_layer_contract=None, context=None,
                                 source_spacing_deg=None,
                                 source_footprint_cells=None,
                                 soil_source=None):
    """The soil-moisture index remap on the source moisture fields.

    Returns ``(fields, receipt)``.  ``fields`` is the input mapping itself
    when nothing changes (same soil model, unknown model, opt-out), else a
    shallow copy with the moisture arrays replaced.  Temperature fields are
    never touched.  ``context`` (:class:`LandStateContext`) is where the
    domain is and ``source_spacing_deg`` the source mesh's ``(latitude,
    longitude)`` spacing, read only for a source model with a soil class map.
    ``soil_source`` is the mapping's name, for a table row that names it.

    ``receipt["target_texture"]`` is true where the converted moisture already
    stands on each target cell's own texture from a source-scale wetness; the
    horizontal texture step (:mod:`gpuwm.ingest.soil_downscale`) would then
    count that texture a second time, and the router leaves the moisture out
    of it.

    ``source_footprint_cells`` is one source cell measured in target cells,
    ``(x, y)``, given when the texture step will run after this one.  A
    source model with no class map is then converted on the source cell's
    mean texture (the target texture averaged over the footprint, as the
    texture step averages it), so that step places the water on each cell's
    own texture once.  Converted on each cell's own class, a sand cell and a
    clay cell under one GFS value took the texture here and again there, and
    started too far apart in wetness.
    """

    from gpuwm.ingest import host_arrays
    from gpuwm.ingest.field_formula import compute, count, flags

    rules = load_rules()
    target = target_soil_model(sf_surface_physics)
    source, ladder, keys = identify_source_soil(fields, soil_layer_contract)
    receipt: dict[str, object] = {
        "schema": "gpuwm-land-state-receipt-v1",
        "table": _TABLE.name,
        "source_soil_model": source,
        "source_ladder": ladder,
        "target_soil_model": target,
    }
    if _disabled():
        receipt["moisture"] = f"copied ({rules['opt_out_env']}=off)"
        return fields, receipt
    _own_layers_above_donor(rules, soil_layer_contract, target, receipt)
    if target is None or source is None:
        receipt["moisture"] = "copied: no soil model row for " + (
            "the target land surface" if target is None else "this source ladder")
        if source is None and keys == () and target is not None:
            receipt["moisture"] = "copied: no soil moisture ladder in the source fields"
        elif source is None and keys:
            # ICON's and Canada's soil water reached RUC and Noah this way until December 2026 with no word of it.
            _note_unknown_soil(ladder)
        return fields, receipt
    if source == target:
        receipt["moisture"] = "copied: source and target share a soil model"
        return fields, receipt
    if any(pair["source"] == source and pair["target"] == target
           for pair in rules.get("copy_pairs", ())):
        # A pair the table copies (RUC into Noah: the index remap scored worse
        # against ASOS than the stock-WRF copy, WOOF NYC 2026-10-28 12Z).
        receipt["moisture"] = f"copied: the table's copy pair {source} -> {target}"
        return fields, receipt

    soil_class = _classes(_host(soil_type))
    donor_layers = (soil_layer_contract or {}).get("deep_donor_layers")
    first = 0 if donor_layers is None else int(donor_layers["first_index"])
    latitude = longitude = peak = None
    if rules["soil_models"][source].get("soil_class_maps"):
        from gpuwm.ingest.soil_contract import MAPPED_SOIL_MOISTURE
        columns = [np.asarray(_host(fields[name])) for name, _ in keys]
        peak = _wettest([level for c in columns for level in (c[None] if c.ndim == 2 else c[first:])])
        if context is not None:
            latitude, longitude = context.latitude, context.longitude
            if latitude.shape != soil_class.shape:
                raise ValueError(f"land-state context {latitude.shape} is not the soil grid {soil_class.shape}")
        kind = (getattr(context, "moisture_fields", None)
                or ("mapped" if keys[0][0] == MAPPED_SOIL_MOISTURE else "native"))
    else:
        kind = "mapped"
    wp_s, fc_s, sat_s, class_receipt = _source_hydraulics(
        rules, source, soil_class, peak, latitude=latitude, longitude=longitude,
        spacing_deg=source_spacing_deg, moisture_fields=kind, soil_source=soil_source)
    wp_t, fc_t, dry_t, sat_t = _hydraulics(rules, target, soil_class)
    land = np.ones(soil_class.shape, dtype=bool)
    if landmask is not None:
        compute("land & (landmask >= 0.5)", land=land, landmask=_host(landmask), into=land)
    if lake_mask is not None:
        compute("land & ~lake", land=land, lake=flags(_host(lake_mask)), into=land)
    usable = _usable(wp_s, fc_s, wp_t, fc_t)
    compute("usable & land", usable=usable, land=land, into=usable)
    land_cells, usable_cells = count("land", land=land), count("usable", usable=usable)
    if not usable_cells:
        # No cell to remap: the domain is water (the hydraulics are NaN on
        # STAS water by design), so the moisture is copied as on the water
        # cells of every coast domain.  The air-dry/saturation check below
        # read the whole grid before the land mask, and an all-sea domain
        # failed its preparation on it (10 Dec 2026: a 600 km box following
        # a Southern Ocean low, GFS soil into RUC, refused at preparation).
        receipt["moisture"] = ("copied: no land cell in the domain" if not land_cells
                               else "copied: no land cell carries both soil models' hydraulics")
        receipt["land_cells_converted"] = 0
        receipt["land_cells_without_hydraulics"] = land_cells
        return fields, receipt
    if count("usable & (isnan(dry) | isnan(sat))", usable=usable, dry=dry_t, sat=sat_t):
        # A target row without air-dry/saturation values would bound the
        # remapped moisture to NaN on the land it converts.
        raise ValueError(f"target soil model {target!r} must carry air-dry/saturation values")
    source_cell = None
    if not class_receipt and source_footprint_cells is not None:
        width_x, width_y = (float(value) for value in source_footprint_cells)
        if width_x > 1.0 or width_y > 1.0:
            from gpuwm.ingest.soil_downscale import _frac_box_mean

            def cell_mean(values):
                return compute("where(usable, mean, values)", usable=usable, values=values,
                               mean=_frac_box_mean(values, usable, width_x, width_y))

            wp_s, fc_s = cell_mean(wp_s), cell_mean(fc_s)
            wp_t, fc_t, dry_t, sat_t = (cell_mean(v) for v in (wp_t, fc_t, dry_t, sat_t))
            source_cell = [round(width_x, 3), round(width_y, 3)]
    out = dict(fields)
    before, after, clipped = [], [], 0
    # A stacked deep-donor column converts only the donor's layers; the
    # source's own layers above them are kept as published.
    for name, _count in keys:
        values = _host(fields[name])
        if first:
            kept = values[:first]
            values = values[first:]
        dtype = values.dtype if values.dtype.kind == "f" else np.dtype(np.float32)
        theta = host_arrays.contiguous(values, dtype if dtype in (np.float32, np.float64) else np.float64)
        stacked = theta if theta.ndim == 3 else theta[None]
        converted, cells, bounded_count = host_arrays.soil_water_remap(
            stacked, usable, (wp_s, fc_s, sat_s), (wp_t, fc_t, dry_t, sat_t), whole=True)
        clipped += bounded_count
        converted = host_arrays.contiguous(converted, dtype)
        before += _level_means(host_arrays.contiguous(stacked), cells)
        after += _level_means(converted, cells)
        converted = converted.reshape(theta.shape)
        if first:
            whole = np.empty((first + converted.shape[0], *converted.shape[1:]), converted.dtype)
            for into, part in ((whole[:first], kept), (whole[first:], converted)):
                compute("part", part=part, into=into, dtype=converted.dtype)
            converted = whole
        out[name] = converted
    if first:
        receipt["layers_kept_as_published"] = first
    receipt.update({
        "moisture": "soil-moisture index remap",
        "formula": _FORMULA if sat_s is None else _FORMULA_WET,
        "land_cells_converted": usable_cells,
        "land_cells_without_hydraulics": land_cells - usable_cells,
        "layer_mean_before": [round(value, 4) for value in before],
        "layer_mean_after": [round(value, 4) for value in after],
        "values_bounded": clipped,
    })
    if class_receipt:
        receipt.update(_class_receipt(class_receipt, usable), target_texture=True)
    elif source_cell is not None:
        receipt["texture"] = ("converted on the source cell's mean texture "
                              f"({source_cell[0]} x {source_cell[1]} cells); the texture step places it")
    if before:
        classes = ""
        if class_receipt:
            classes = (f"; source soil class from {receipt['source_soil_class']} on "
                       f"{receipt['cells_with_mapped_class']} cell(s), changed on "
                       f"{receipt['cells_class_could_not_hold_the_water']} that hold more water than it can")
        _note(f"soil moisture: {source} -> {target} soil-moisture index remap on "
              f"{receipt['land_cells_converted']} land cell(s); top layer mean "
              f"{before[0]:.3f} -> {after[0]:.3f} (gpuwm/data/soil/land-state.v1.json){classes}")
    return out, receipt


# ---------------------------------------------------------------------------
# Same-model donor analyses.
# ---------------------------------------------------------------------------

def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _cache_root(context: LandStateContext) -> Path:
    if context.cache_dir is not None:
        return Path(context.cache_dir)
    explicit = os.environ.get("GPUWM_LAND_STATE_CACHE")
    if explicit:
        return Path(explicit)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "gpuwm" / "land-state"


def _donor_file(donor, cycle: datetime, root: Path, forcing=()) -> start_files.StartFile:
    from tools import download_hrrr_native_subset as transport

    spec, here = donor["transport"], donor["transport"]["forcing_files"]
    return start_files.StartFile(
        kind="soil", what=spec["what"].format(cycle=cycle), why=spec["why"],
        urls=tuple(url.format(cycle=cycle) for url in (spec["url"], *spec.get("mirrors", ()))),
        path=root / donor["id"] / f"{cycle:%Y%m%d%H}" / "soil.grib2", about_bytes=spec["about_bytes"],
        records=start_files.Records(transport._parse_index, transport._soil_selection,
                                    lambda url: url + spec["index_suffix"]),
        local=start_files.records_from(
            forcing, [name.format(cycle=cycle) for name in here["names"]], cycle,
            {tuple(kind) for kind in here["records"]}, transport.SOIL_RECORD_COUNT))


def _fetch_donor_file(donor, cycle: datetime, root: Path, forcing=()) -> Path:
    return start_files.fetch(_donor_file(donor, cycle, root, forcing))


def wanted_files(context, *, sf_surface_physics, source=None) -> list[start_files.StartFile]:
    """The donor analysis a start asks for (:func:`gpuwm.start_files.wanted`): the first one that covers it."""

    rules, target = load_rules(), target_soil_model(sf_surface_physics)
    start = _utc(context.valid_time)
    model = [word for word in re.split(r"[^a-z0-9]+", str(source or "").lower()) if word != "noaa"][:1]
    for donor in rules["donors"]:
        if donor["soil_model"] != target or _disabled() or model and model[0].startswith(
                tuple(donor["own_sources"])) or _donor_reason(donor, context, start) is not None:
            continue
        return [_donor_file(donor, start.replace(tzinfo=None), _cache_root(context), context.forcing)]
    return []


def _decode_donor(donor, path: Path):
    """``(moisture (L, ny, nx) float32, level depths m, projection)``."""

    from gpuwm.grib2_stack import stack_grib2
    from gpuwm.ingest.host_arrays import contiguous, take_levels

    spec = donor["grib2"]["soil_moisture"]
    selector = dict(key="soil_moisture", discipline=spec["discipline"],
                    category=spec["category"], parameter=spec["parameter"],
                    constituent_type=None, aerosol_type=None,
                    level_type=spec["level_type"], levels=None)
    scratch = Path(tempfile.mkdtemp(prefix=".land-state-", dir=path.parent))
    try:
        (field,) = stack_grib2(path, [selector], scratch / "decoded")
        if field.projection is None:
            raise ValueError(f"donor {donor['id']}: expected a Lambert grid")
        levels = np.asarray(field.levels, dtype=np.float64)
        order = np.argsort(levels)
        values = take_levels(contiguous(field.array, np.float32), order)
        projection = dict(field.projection)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return values, levels[order], projection


def _donor_grid(projection, earth_radius_m: float):
    from gpuwm.source_coverage import source_sphere_radius_m
    from gpuwm.static.lambert import LambertGrid
    from gpuwm.static.projection import EARTH_RADIUS_M

    def wrap(lon):
        return ((float(lon) + 180.0) % 360.0) - 180.0

    scale = EARTH_RADIUS_M / source_sphere_radius_m(earth_radius_m)
    dx = float(projection["dlon"]) * scale
    dy = float(projection["dlat"]) * scale
    return LambertGrid(
        ref_lat=float(projection["lat1"]), ref_lon=wrap(projection["lon1"]),
        truelat1=float(projection["latin1"]), truelat2=float(projection["latin2"]),
        stand_lon=wrap(projection["lov"]), dx=dx, dy=dy,
        e_we=int(projection["nx"]) + 1, e_sn=int(projection["ny"]) + 1,
        known_x=1.0, known_y=1.0)


def _sample_land(values, donor_land, x, y, radius: int):
    """Land-only bilinear, then nearest donor land within ``radius`` cells."""

    from gpuwm.ingest import host_arrays

    return host_arrays.sample_land(values, donor_land, x, y, int(radius))


def _donor_soil(rules, donor, model: str, shape, start):
    """``(wilting point, field capacity, saturation)`` of the donor's own soil
    at its cells, or ``None`` where the row names no class map for ``start``.

    HRRR ran on another soil map before v4 (2 Dec 2020 12Z): the water of
    neighbouring cells steps with v4's classes from that cycle on and does
    not before it.  An older donor's volume is therefore copied.
    ``GPUWM_WRF_EXACT=1`` copies the volume too.
    """

    from gpuwm.wrf_exact import ENABLED as wrf_exact
    row = donor.get("soil_class")
    if row is None or wrf_exact or start < _utc(datetime.fromisoformat(row["valid_from"].replace("Z", "+00:00"))):
        return None
    with npfiles.load(_TABLE.parent / row["file"]) as stored:
        soil_class = _classes(stored["soil_class"])
    if soil_class.shape != tuple(shape):
        raise ValueError(f"{row['file']} is {soil_class.shape}, the donor analysis {tuple(shape)}")
    from gpuwm.ingest.host_arrays import stack
    wp, fc, _, sat = _hydraulics(rules, model, soil_class)
    return stack([wp, fc, sat])


def _donor_on_target_soil(rules, model: str, theta, own_soil, cells, soil_type):
    """The donor's water at the target cells, on the target's soil.

    ``own_soil`` is the donor's hydraulics sampled with the water's own
    weights, so the index is the mean soil's under the point.  Cells whose
    soil is the donor's keep the volume to the bit.  Returns ``(theta, number
    of cells on another soil)``.
    """

    from gpuwm.ingest.field_formula import compute, count
    from gpuwm.ingest.host_arrays import contiguous

    if soil_type is None:
        return theta, 0
    soil_class = _classes(_host(soil_type))
    wp_t, fc_t, dry_t, sat_t = _hydraulics(rules, model, soil_class)
    source = tuple(contiguous(v) for v in own_soil)
    other = compute("cells & isfinite(wp_t) & isfinite(wp) & isfinite(fc) & isfinite(sat)"
                    " & ((abs(wp - wp_t) > 1e-6) | (abs(fc - fc_t) > 1e-6) | (abs(sat - sat_t) > 1e-6))",
                    cells=cells, wp=source[0], fc=source[1], sat=source[2], wp_t=wp_t, fc_t=fc_t, sat_t=sat_t)
    moved_cells = count("other", other=other)
    if not moved_cells:
        return theta, 0
    moved, _ = _index_remap(contiguous(theta), other, source, (wp_t, fc_t, dry_t, sat_t))
    return contiguous(moved, theta.dtype), moved_cells


def _donor_reason(donor, context, start) -> str | None:
    if start < datetime.fromisoformat(donor["valid_from"].replace("Z", "+00:00")):
        return f"start {start:%Y-%m-%d %H}Z is before the donor archive ({donor['valid_from']})"
    if start.minute or start.second or start.microsecond:
        return f"start {start:%H:%M:%S}Z is not on an analysis hour"
    box = donor.get("coverage_box")
    if box is not None:
        from gpuwm.ingest.field_formula import count
        turned = "(lon + 180.0) % 360.0 - 180.0"
        if not count(f"(lat >= south) & (lat <= north) & ({turned} >= west) & ({turned} <= east)",
                     lat=np.asarray(context.latitude), lon=np.asarray(context.longitude),
                     **{side: float(value) for side, value in zip(("south", "north", "west", "east"), (*box["lat"], *box["lon"]))}):
            return "the domain lies outside the donor's coverage"
    return None


def apply_land_state_donor(state, *, sf_surface_physics, context, receipt,
                           landmask=None, lake_mask=None, soil_type=None):
    """Replace converted moisture with a same-model analysis where one covers.

    ``state`` is the router's soil state; its ``level_depths`` must be the
    donor's nodes.  ``soil_type`` is the target's STAS class: the donor's
    water is put on it from the donor's own soil.  Returns ``(state,
    receipt)``.
    """

    import dataclasses

    from gpuwm.ingest import host_arrays
    from gpuwm.ingest.field_formula import compute, count, flags, mean

    rules = load_rules()
    target = target_soil_model(sf_surface_physics)
    receipt = dict(receipt)
    donors = [row for row in rules["donors"] if row["soil_model"] == target]
    if not donors or _disabled() or receipt.get("source_soil_model") == target:
        return state, receipt
    if context is None:
        receipt["donor"] = "none: this route passed no domain context"
        return state, receipt
    start = _utc(context.valid_time)
    level_depths = getattr(state, "level_depths", None)
    land = compute("land >= 0.5", land=_host(landmask if landmask is not None else state.landmask))
    if lake_mask is not None:
        compute("land & ~lake", land=land, lake=flags(_host(lake_mask)), into=land)
    reasons = []
    for donor in donors:
        reason = _donor_reason(donor, context, start)
        if reason is not None:
            reasons.append(f"{donor['id']}: {reason}")
            continue
        nodes = None if level_depths is None else [
            int(round(float(depth) * 100.0)) for depth in level_depths]
        if nodes is not None and nodes not in rules["soil_models"][target]["node_ladders_cm"]:
            # Its water is written onto the run's levels unchanged, so another
            # level table (RUC's six) can never take it: say so and leave the
            # archive alone.  It was downloaded first, and without a network
            # the warning named the network.
            reasons.append(f"{donor['id']}: the run's {len(nodes)} soil levels {nodes} cm are not the donor's")
            _note(f"soil moisture: same-model donor {donor['id']} is not read: this run has {len(nodes)} soil levels "
                  f"({nodes} cm) and the donor's water fits "
                  + " or ".join(str(len(ladder)) for ladder in rules["soil_models"][target]["node_ladders_cm"])
                  + " (num_soil_layers); the index-remapped source moisture stays", warning=True)
            continue
        try:
            forcing = getattr(context, "forcing", ())
            path = _fetch_donor_file(donor, start.replace(tzinfo=None), _cache_root(context),
                                     *((forcing,) if forcing else ()))
            values, depths, projection = _decode_donor(donor, path)
            if level_depths is None or values.shape[0] != len(level_depths) or not np.allclose(
                    depths, np.asarray(level_depths, dtype=np.float64), atol=1e-4):
                raise ValueError(
                    f"donor nodes {depths.tolist()} m are not the target levels "
                    f"{None if level_depths is None else np.asarray(level_depths).tolist()}")
            grid = _donor_grid(projection, donor["grib2"]["earth_radius_m"])
            x, y = grid.latlon_to_ij(context.latitude, context.longitude)
            x, y = compute("x - 1.0", x=np.asarray(x)), compute("y - 1.0", y=np.asarray(y))
            donor_land = np.ones(values.shape[1:], dtype=bool)
            for level in values:
                compute("land & isfinite(level) & (level > 0.0) & (level < water)", land=donor_land, level=level,
                        water=float(donor["water_value"]) - 1e-6, into=donor_land)
            own_soil = _donor_soil(rules, donor, target, donor_land.shape, start)
            if own_soil is not None:
                for part in own_soil:
                    compute("land & isfinite(part)", land=donor_land, part=part, into=donor_land)
                values = host_arrays.stack([*values, *(host_arrays.contiguous(part, values.dtype) for part in own_soil)])
            sampled, found = _sample_land(values, donor_land, x, y,
                                          int(donor["search_radius_cells"]))
            on_target_soil = 0
            if own_soil is not None:
                sampled, on_target_soil = _donor_on_target_soil(
                    rules, target, sampled[:-3], sampled[-3:],
                    compute("land & found", land=land, found=found), soil_type)
        except Exception as error:  # a per-run fallback, loudly
            reasons.append(f"{donor['id']}: {start_files.told(error)}")
            _note(f"soil moisture: same-model donor {donor['id']} unavailable for this run "
                  f"({start_files.told(error)}); the index-remapped source moisture stays",
                  warning=True)
            continue
        covered = compute("land & found", land=land, found=found)
        covered_cells = count("covered", covered=covered)
        if not covered_cells:
            reasons.append(f"{donor['id']}: covers none of this domain's land")
            continue
        before = np.asarray(state.soil_moisture)
        before_top = _level_means(before[:1], covered)[0]
        moisture = compute("where(covered, sampled, before)", covered=covered, before=before,
                           sampled=host_arrays.contiguous(sampled, before.dtype))
        # RUC's SH2O is a copy of SMOIS that ruclsminit recomputes; only the
        # covered land cells change, so a sea-ice column keeps its SH2O = 0.
        liquid = np.asarray(state.liquid_moisture)
        liquid = compute("where(covered, moisture, liquid)", covered=covered, liquid=liquid,
                         moisture=host_arrays.contiguous(moisture, liquid.dtype))
        chosen = [host_arrays.selected(level, covered) for level in moisture]
        receipt["donor"] = {
            "id": donor["id"],
            "cycle": f"{start:%Y-%m-%dT%H}Z",
            "grib": str(path),
            "land_cells_covered": covered_cells,
            "land_cells_not_covered": count("land & ~found", land=land, found=found),
            "top_level_mean_before": round(before_top, 4),
            "top_level_mean_after": round(mean(chosen[0]), 4),
            "column_mean_after": round(mean(host_arrays.stack(chosen)), 4),
            "cells_of_another_soil": on_target_soil,
        }
        _note(f"soil moisture: {donor['id']} {start:%Y-%m-%d %H}Z (the target land model's own "
              f"analysis) on {receipt['donor']['land_cells_covered']} of "
              f"{count('land', land=land)} land cell(s); top level mean "
              f"{before_top:.3f} -> {receipt['donor']['top_level_mean_after']:.3f}"
              + (f"; {on_target_soil} of another soil than the donor's keep its wetness, not its volume"
                 if on_target_soil else ""))
        updates = {"soil_moisture": moisture, "liquid_moisture": liquid}
        return dataclasses.replace(state, **updates), receipt
    receipt["donor"] = "none: " + "; ".join(reasons)
    return state, receipt


__all__ = [
    "LandStateContext",
    "apply_land_state_donor",
    "convert_source_soil_moisture",
    "identify_source_soil",
    "land_state_context",
    "load_rules",
    "soil_moisture_index_remap",
    "target_soil_model",
]
