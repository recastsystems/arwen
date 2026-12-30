"""The ground a nest moves over, made from WRF's own files.

``gpuwm go`` seals a statics corridor at preparation: a moving nest's terrain, land use, soil and monthly fields
over everything it can reach (:mod:`gpuwm.static.corridor`).  A run from wrfinput or met_em files had none, and
moving nests were refused there.  WRF moves them: ``med_nest_move`` (share/mediation_nest_move.F) shifts the nest's
fields and fills the cells it reaches from the parent (``med_interp_domain``), the ground included.

Here the same corridor is laid from the files, in this order:

1. the parent's ground on the nest's cells, each field with the interpolator WRF's Registry names for it;
2. finer ground where there is some, on the nest's own cells (:class:`FineGround`);
3. on the start footprint, the ground the nest starts on.

The start footprint's terrain is blended at its rim into what lies around it, as ``med_nest_initial`` blends it into
the parent's at a start (share/mediation_integrate.F, ``blend_terrain``).  Without that the old rim would stand as a
step inside the nest after its first move.

The ground belongs to the place, as in every prepared run: a nest that comes back to where it started finds that
ground again, and a restart cuts the same ground for the same placement.  wrf.exe gives such cells the parent's.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from gpuwm.config import ConfigurationRefused
from gpuwm.ingest.start_maps import CROP_MAPS, FRACTION_MAPS, GROUNDWATER_MAPS, SOIL_MAPS

#: The maps a land option brings (gpuwm.ingest.start_maps): registry.noahmp gives each the masked interpolator.
LAND_OPTION_MAPS = frozenset({
    *CROP_MAPS, *GROUNDWATER_MAPS, *(name for names in SOIL_MAPS.values() for name in names),
    *(name for names, _ in FRACTION_MAPS.values() for name in names)})
#: interp_fcn (SINT), what the Registry's plain ``d`` means.
SINT = frozenset({"HGT_M", "SNOALB", "LANDUSEF", "SOILCTOP", "SOILCBOT", "EROD", "CLAYFRAC", "SANDFRAC", "VAR", "CON",
                  "IRRIGATION", "VAR_SSO", "ELVMAX",
                  *(f"{name}{side}{scale}" for name in ("OA", "OL") for side in range(1, 5) for scale in ("", "LS", "SS")),
                  *(f"{name}{scale}" for name in ("VAR", "CON") for scale in ("LS", "SS"))})
#: The parent cell the nest's cell lies in: interp_fcnm_lu, interp_fcnm_imask, interp_fcnm, and interp_mask_soil,
#: whose two classes agree here because the land use is that cell's too.
COPY = frozenset({"LU_INDEX", "LANDMASK", "LAKEMASK", "SCT_DOM", "SCB_DOM", "FRC_URB2D", "SLOPECAT",
                  "IRR_PH_FIELD"})
#: interp_mask_field:lu_index,iswater (VEGFRA, SHDMIN, SHDMAX, SHDAVG, TMN; the monthly fields they are made of).
MASKED = frozenset({"GREENFRAC", "LAI12M", "ALBEDO12M", "SOILTEMP", "TMN", "VEGFRA", "SHDMIN", "SHDMAX", "SHDAVG", "LAI",
                    "ALBBCK"}) | LAND_OPTION_MAPS
#: interp_mask_water_field:lu_index,islake.
LAKE = frozenset({"LAKE_DEPTH"})
SHARES = ("LANDUSEF", "SOILCTOP", "SOILCBOT")
GROUND_FIELDS = SINT | COPY | MASKED | LAKE
#: What fine ground may lack: there the parent's stays.
KEPT_COARSE = LAKE | LAND_OPTION_MAPS | {
    "SOILCBOT", "SCB_DOM", "SLOPECAT", "FRC_URB2D", "SOILTEMP", "EROD", "CLAYFRAC", "SANDFRAC", "ELVMAX", "IRRIGATION",
    "IRR_PH_FIELD"} | {
    name for name in SINT if name[:2] in ("OA", "OL") or name[:3] in ("VAR", "CON")}

#: What every relocation receipt says of this ground.
PARENT_PROVENANCE = ("ground from WRF's own files: the parent's, interpolated with the Registry's operators, outside "
                     "the start footprint; the nest's own file on it")
FINE_PROVENANCE = ("ground from WRF's own files: fine ground on the nest's own cells outside the start footprint; the "
                   "nest's own file on it")


@dataclass(frozen=True)
class FineGround:
    """Ground on a nest's own cells beside its start: ``fields`` over ``ny`` x ``nx`` cells from ``(x0, y0)``, counted
    in the nest's cells from the first cell of its corridor's frame."""

    label: str
    x0: int
    y0: int
    fields: Mapping[str, np.ndarray]

    @property
    def shape(self):
        return np.shape(self.fields["HGT_M"])


def on_child_cells(parent, *, ratio, x0, y0, nx, ny, landuse):
    """The parent's ground on ``ny`` x ``nx`` cells of its nest from ``(x0, y0)``, counted from the parent's first cell.

    The interpolators know a cell by its parent cell and its place in it, so a cell has one ground whatever window it
    is asked in.  Beyond the parent's outermost cells its edge goes on.
    """
    from gpuwm.core.nest_interp import containing_donor_index, interp_mask_field, register_nest, sint

    ratio, margin = int(ratio), 3
    px, py = x0 // ratio, y0 // ratio                    # the parent cell of the first cell
    ox, oy = x0 - px * ratio, y0 - py * ratio            # and the place in it
    wide, high = nx + ox, ny + oy
    pny, pnx = np.shape(parent["HGT_M"])
    rows, columns = (np.clip(np.arange(first - margin, first + -(-count // ratio) + margin), 0, last - 1)
                     for first, count, last in ((py, high, pny), (px, wide, pnx)))
    here = {name: np.ascontiguousarray(np.asarray(value)[..., rows[:, None], columns], dtype=np.float32)
            for name, value in parent.items() if name in GROUND_FIELDS}
    inside = (Ellipsis, slice(oy, None), slice(ox, None))
    place = dict(nri=ratio, nrj=ratio, i_parent_start=margin + 1, j_parent_start=margin + 1)
    ci, cj = (containing_donor_index(count, ratio, margin + 1) for count in (wide, high))
    copied = {name: value[..., cj[:, None], ci] for name, value in here.items() if name in COPY}
    stencil = register_nest(**place, child_nx=wide, child_ny=high, parent_nx=columns.size, parent_ny=rows.size)
    lake = int(landuse.get("ISLAKE", -1))
    land = {"child_land": copied["LANDMASK"] > 0.5, "parent_land": here["LANDMASK"] > 0.5} if "LANDMASK" in here else {}
    masks = {**place, **({"child_landuse": copied["LU_INDEX"], "parent_landuse": here["LU_INDEX"]}
                         if "LU_INDEX" in here else {})}
    out = {}
    for name, value in here.items():
        if name in COPY:
            got = copied[name]
        elif name in SINT:
            got = sint(value, stencil)
        elif name in MASKED:
            got, _ = interp_mask_field(value, flag_category=int(landuse["ISWATER"]), **masks, **land)
        else:
            got, _ = interp_mask_field(value, flag_category=lake, **masks)
        got = np.ascontiguousarray(got[inside], dtype=np.float64)
        if name in SHARES:
            # SINT limits each category's plane by itself, so the planes no longer add up to one.
            np.clip(got, 0.0, 1.0, out=got)
            got /= got.sum(axis=0)
        out[name] = got
    return out


def blended_rim(theirs, own, *, spec_bdy_width, blend_width):
    """``own`` terrain with its outermost cells taken over into ``theirs`` (WRF's blend_terrain), float64."""
    from gpuwm.core.nest_interp import blend_terrain
    out = np.array(own, dtype=np.float64)
    blend_terrain(np.array(theirs, dtype=np.float64), out, spec_bdy_width=int(spec_bdy_width),
                  blend_width=int(blend_width))
    # The files, the state and the comparison at a move hold it in single precision.
    return out.astype(np.float32).astype(np.float64)


#: wrfinput's names for what geogrid's have the rebuild of a nest read, and what turns the file's unit into geogrid's.
WRFINPUT_NAMES = {"HGT_M": ("HGT", 1.0), "SCT_DOM": ("ISLTYP", 1.0), "SNOALB": ("SNOALB", 100.0), "TMN": ("TMN", 1.0),
                  "VEGFRA": ("VEGFRA", 1.0), "SHDMIN": ("SHDMIN", 1.0), "SHDMAX": ("SHDMAX", 1.0), "SHDAVG": ("SHDAVG", 1.0),
                  "LAI": ("LAI", 1.0),
                  "ALBBCK": ("ALBBCK", 100.0)}
#: The monthly field each field of the day stands for, and what turns its unit into geogrid's.
OF_THE_DAY = {"VEGFRA": ("GREENFRAC", 0.01), "LAI": ("LAI12M", 1.0), "ALBBCK": ("ALBEDO12M", 1.0)}


#: Those of them an analysis may have written.
ANALYZED = frozenset({"VEGFRA", "LAI"})


def wrfinput_ground(raw):
    """A wrfinput file's ground under geogrid's names and units, without the monthly fields it does not hold."""
    out = {}
    for name in sorted(GROUND_FIELDS):
        source, unit = WRFINPUT_NAMES.get(name, (name, 1.0))
        value = raw.get(source)
        if value is not None and np.ndim(value) in (2, 3):
            out[name] = np.asarray(value, dtype=np.float64) * unit
    return out


def with_months(fields):
    """``fields`` with the months a wrfinput does not hold: every one is the day the file was made for, as WRF keeps
    VEGFRA, LAI and ALBBCK through a run."""
    out = dict(fields)
    for name, (monthly, unit) in OF_THE_DAY.items():
        if name in out and monthly not in out:
            out[monthly] = np.repeat(np.asarray(out[name], dtype=np.float64)[None] * unit, 12, axis=0)
    return out


def sea_to_follow(experiment, manifests, *, directory, domains, fractional):
    """``sst_update = 1`` with nests that move: ``({grid id: its records}, lines for the log)``.

    A nest's wrflowinp or met_em series holds the sea where the nest starts, and wrf.exe lays it on the cells the nest
    stands on later.  Here it follows the outer domain's records from the sea it holds, as in every prepared run.
    ``domains`` maps a grid id to its grid, ground, land-use identity and the coordinates its file holds.
    """
    from gpuwm.surface_series import goes_on_from_its_state, make_followable, write_nest_link
    outer = manifests.get(int(experiment.root.grid_id))
    nests = [dc for dc in experiment.domains[1:]
             if getattr(dc.run, "sst_update", 0) and goes_on_from_its_state(experiment, dc)]
    if outer is None or not nests:
        return {}, []
    make_followable(outer, fractional=fractional)
    links, lines = {}, []
    for dc in nests:
        gid = int(dc.grid_id)
        grid, static, landuse, coordinates = domains[gid]
        links[gid] = write_nest_link(directory, experiment, dc, grid=grid, static=static, landuse_attrs=landuse,
                                     outer=outer, coordinates=coordinates)
        lines.append(f"d{gid:02d} moves: its sea temperature and ice follow d{int(experiment.root.grid_id):02d}'s files; "
                     "its own hold them only where it starts")
    return links, lines


def planned_start(experiment, gid):
    """When nest ``gid`` begins: at its ``start_time``, or at the instant its ``spawn`` by time names."""
    dc = next(dc for dc in experiment.domains if int(dc.grid_id) == int(gid))
    spawn = getattr(dc, "spawn", None)
    if spawn is not None and spawn.trigger == "time":
        return experiment.start_time + timedelta(seconds=float(spawn.at_s))
    return getattr(dc, "start_time", None) or experiment.start_time


def late_nests_left_behind(experiment, *, moved=()):
    """``{nest: the nest around it that has moved by its start}`` of the nests that start later than the run.

    ``moved`` are nests that stand elsewhere already when the run begins (WRF's restart files say so).
    """
    from gpuwm.experiment import delayed_domain_ids
    begins, left = _first_moves(experiment, moved), {}
    for gid in delayed_domain_ids(experiment):
        start = float((experiment.domain_start_time(gid) - experiment.start_time).total_seconds())
        if (around := _inside_one_that_moved(experiment, gid, start, begins)) is not None:
            left[int(gid)] = around
    return left


def _first_moves(experiment, moved=()):
    """``{nest: seconds after the start at which it first may move}``."""
    begins = {}
    for dc in experiment.domains:
        if (follow := getattr(dc, "follow", None)) is not None:
            begins[int(dc.grid_id)] = min((float(move.at_seconds) for move in follow.moves), default=0.0)
    table = getattr(experiment, "relocation", None)
    if table is not None and table.enabled and (table.follow is not None or table.moves):
        first = min((float(move.at_seconds) for move in table.moves), default=0.0)
        begins[int(table.grid_id)] = first
        if table.containment is not None:
            begins[int(table.containment.grid_id)] = first
    return begins | {int(gid): 0.0 for gid in moved}


def _inside_one_that_moved(experiment, gid, start, begins):
    """The innermost nest around ``gid`` that may have moved ``start`` seconds into the run, or ``None``."""
    parents = {int(dc.grid_id): int(dc.parent_id) for dc in experiment.domains}
    around = parents[int(gid)]
    while around in parents:
        if begins.get(around, start + 1.0) <= start:
            return around
        around = parents[around]
    return None


def _placed_as_declared(experiment):
    """``experiment`` for the measuring of ground: a nest that :func:`born_where_the_parent_stands` lets start and that
    moves by a list has a declared place, so its ground ends where the list ends.

    Every other nest keeps the ground it had, one born at a given time inside a nest that stands still among them.
    """
    begins, domains = _first_moves(experiment), []
    for dc in experiment.domains:
        spawn, follow = getattr(dc, "spawn", None), getattr(dc, "follow", None)
        if (spawn is not None and spawn.trigger == "time" and follow is not None and follow.moves
                and _inside_one_that_moved(experiment, dc.grid_id, float(spawn.at_s), begins) is not None):
            dc = replace(dc, spawn=None)
        domains.append(dc)
    if all(a is b for a, b in zip(domains, experiment.domains)):
        return experiment
    return replace(experiment, domains=tuple(domains))


def born_where_the_parent_stands(experiment, text, files, *, running=(), moved=()):
    """``(experiment, text)`` in which a late nest inside one that has moved by then is born from its parent.

    THE BREAKAGE: its ``files`` hold the weather and the ground of the place it was made for.  wrf.exe lays them on the
    cells the nest stands on at its start, which is another place, and so did the run here, without a word.  Now such a
    nest starts as one with ``spawn = { trigger = "time" }`` does: with the weather of its parent at that instant, and
    with the ground of the cells it stands on.  ``text`` is the configuration ``experiment`` was built from; ``running``
    are nests that run already when a run goes on from WRF's restart files.
    """
    import tomllib

    from gpuwm.experiment import build_experiment
    from gpuwm.explain import warn
    left = {gid: around for gid, around in late_nests_left_behind(experiment, moved=moved).items() if gid not in running}
    if not left:
        return experiment, text
    head, *tables = text.split("[[domain]]\n")
    order = [int(row["grid_id"]) for row in tomllib.loads(text)["domain"]]
    if len(order) != len(tables):
        raise ValueError(f"{len(tables)} domain table(s) in the text of {len(order)} domain(s)")
    for gid, around in left.items():
        start = experiment.domain_start_time(gid)
        at_s = float((start - experiment.start_time).total_seconds())
        index = order.index(gid)
        tables[index], found = re.subn(r"(?m)^start_time\s*=.*$", f'spawn = {{ trigger = "time", at_s = {at_s!r} }}',
                                       tables[index], count=1)
        if not found:
            raise ValueError(f"the table of d{gid:02d} names no start_time")
        warn(f"d{gid:02d} starts at {start:%Y-%m-%d %H:%M:%S} inside d{around:02d}, which has moved by then: it is born "
             f"from d{int(experiment.domain(gid).parent_id):02d} where it stands then, with that grid's weather and soil "
             "and the ground of that place",
             why=f"its {files} file holds the weather of the place where d{around:02d} began. The ground in it is used on "
                 "the cells it was made for.", once=True)
    text = head + "".join("[[domain]]\n" + table for table in tables)
    return build_experiment(tomllib.loads(text), source=f"the {files} files"), text


#: ``--nest-ground``'s two words beside a path.
PARENT, GEOG = "parent", "geog"


def add_nest_ground_argument(parser, *, prefix=""):
    """``--nest-ground``, spelled once for every door that starts from WRF's files."""
    if "--nest-ground" not in parser._option_string_actions:
        parser.add_argument(
            "--nest-ground", default=None, metavar="parent|geog|PATH",
            help=prefix + "the ground a moving nest reaches: 'parent' interpolates its parent's, as WRF does without "
                 "finer files; 'geog' builds it at the nest's spacing from this computer's WPS_GEOG tree; PATH is a "
                 "geo_em file of the nest's spacing that reaches further than the nest, a folder of them, or a "
                 "WPS_GEOG tree. Without it geo_em.dNN.nc files beside the input are used where they reach further, "
                 "else 'parent'")


def nest_ground_word(choice):
    """The choice as a worker started elsewhere reads it: a path in full."""
    return str(choice) if choice in (PARENT, GEOG) else str(Path(choice).expanduser().resolve())


def _attributes(path):
    from gpuwm import netcdf_bridge
    with netcdf_bridge.open_dataset(Path(path)) as dataset:
        return {name: dataset.getncattr(name) for name in dataset.ncattrs()}


def _one_table(label, there, gid, here):
    """Refuse ground whose class numbers mean other land than the nest's own."""
    tables = [(str(table.get("MMINLU")).strip(), *(int(table.get(name, -1)) for name in ("ISWATER", "ISICE")))
              for table in (there, here)]
    differ = [f"{name} {one} against {other}" for name, one, other in zip(("MMINLU", "ISWATER", "ISICE"), *tables)
              if one != other]
    if differ:
        raise ConfigurationRefused(
            f"{label} counts its land-use classes by another table than d{gid:02d}'s own file ({', '.join(differ)}): "
            "the same number would be another land on the ground the nest reaches. Give geo_em files made with the "
            "GEOGRID.TBL of the input files, or --nest-ground parent")


def _finished(fields, landuse, when):
    """geogrid's fields with what real.exe makes of them for the input files: TMN, the lake mask, the day's plants."""
    from gpuwm.static.build import deep_soil_temperature_at_terrain, monthly_interp_to_date
    out = dict(fields)
    if "TMN" not in out and "SOILTEMP" in out:
        out["TMN"] = deep_soil_temperature_at_terrain(out["SOILTEMP"], out["HGT_M"], out["LANDMASK"])
    out.setdefault("LAKEMASK", (np.rint(out["LU_INDEX"]) == int(landuse.get("ISLAKE", -1))).astype(np.float64))
    for name, (monthly, unit) in OF_THE_DAY.items():
        if monthly in out and name not in out:
            out[name] = np.asarray(monthly_interp_to_date(out[monthly], when), dtype=np.float64) / unit
    if "GREENFRAC" in out:
        out.setdefault("SHDMIN", 100.0 * np.asarray(out["GREENFRAC"], dtype=np.float64).min(axis=0))
        out.setdefault("SHDMAX", 100.0 * np.asarray(out["GREENFRAC"], dtype=np.float64).max(axis=0))
        out.setdefault("SHDAVG", 100.0 * np.asarray(out["GREENFRAC"], dtype=np.float64).mean(axis=0))
    return out


def _as_the_files_have_it(fields, coarse, files, landuse):
    """Fine ground, in place, in the form real.exe gave the input files.

    It counts lakes as water where no lake model runs (module_initialize_real.F:2820-2890), so files without a lake
    class are given none.  The plants of the day may come from the analysis: a cell takes them from its parent, as
    WRF does, unless its fine ground is land where the parent's is water or water where that is land.  On water
    real.exe has a deep temperature and a snow albedo; geogrid leaves nought there.
    """
    lake, water = int(landuse.get("ISLAKE", -1)), int(landuse["ISWATER"])
    if lake > 0 and not any((np.rint(ground["LU_INDEX"]) == lake).any() for ground in files):
        fields["LU_INDEX"][np.rint(fields["LU_INDEX"]) == lake] = water
        if len(fields.get("LANDUSEF", ())) >= lake:
            fields["LANDUSEF"][water - 1] += fields["LANDUSEF"][lake - 1]
            fields["LANDUSEF"][lake - 1] = 0.0
    same = (fields["LANDMASK"] > 0.5) == (coarse["LANDMASK"] > 0.5)
    if ANALYZED & set(coarse):
        wet = fields["LANDMASK"] <= 0.5
        for name, there in (*((name, same) for name in ANALYZED), ("TMN", wet), ("SNOALB", wet)):
            if name in coarse:
                fields[name][there] = coarse[name][there]


def _geo_em_place(dataset, grid, label):
    """Where a geo_em file's first cell lies, in cells of the nest from its own first cell, or why it fits nowhere."""
    if any(name not in dataset.variables for name in ("XLAT_M", "XLONG_M", "HGT_M", "LU_INDEX", "LANDMASK", "SCT_DOM")):
        return "is no geo_em file (it lacks XLAT_M, XLONG_M, HGT_M, LU_INDEX, LANDMASK or SCT_DOM)"
    spacing = float(dataset.getncattr("DX"))
    if abs(spacing - float(grid.dx)) > 1.0e-3 * float(grid.dx):
        return f"has {spacing:g} m cells and {label} has {float(grid.dx):g} m"
    lat, lon = (np.asarray(dataset.variables[name][0], dtype=np.float64) for name in ("XLAT_M", "XLONG_M"))
    ny, nx = lat.shape
    first = None
    for j, i in ((0, 0), (0, nx - 1), (ny - 1, 0), (ny - 1, nx - 1)):
        x, y = (float(value) - 1.0 for value in grid.latlon_to_ij(float(lat[j, i]), float(lon[j, i])))
        first = first or (round(x), round(y))
        # The files hold latitude and longitude in single precision: about a metre.
        if max(abs(x - first[0] - i), abs(y - first[1] - j)) > 0.05 + 3.0 / float(grid.dx):
            return f"does not lie on {label}'s cells (another projection, or shifted by part of a cell)"
    return (*first, nx, ny)


def _geo_em_ground(path, moving, gid, grid, here, when):
    """The part of a geo_em file nest ``gid`` can reach as :class:`FineGround`, or why there is none."""
    from gpuwm import netcdf_bridge
    label, dc, plan = f"d{gid:02d}", moving.domains[gid], moving.plans[gid]
    with netcdf_bridge.open_dataset(path) as dataset:
        place = _geo_em_place(dataset, grid, label)
        if isinstance(place, str):
            return place
        x, y, nx, ny = place
        if x >= 0 and y >= 0 and x + nx <= int(dc.run.nx) and y + ny <= int(dc.run.ny):
            return f"reaches no further than {label} itself"
        attributes = {name: dataset.getncattr(name) for name in dataset.ncattrs()}
        _one_table(path.name, attributes, gid, here)
        (wx, wy, wnx, wny), (ox, oy) = plan.window, plan.geometry["reference_origin_child_cells"]
        x, y = x + int(ox), y + int(oy)
        left, right, low, high = max(x, wx), min(x + nx, wx + wnx), max(y, wy), min(y + ny, wy + wny)
        if left >= right or low >= high:
            return f"covers none of the ground {label} can reach"
        cut = (Ellipsis, slice(low - y, high - y), slice(left - x, right - x))
        fields = {name: np.asarray(dataset.variables[name][0], dtype=np.float64)[cut]
                  for name in sorted(GROUND_FIELDS) if name in dataset.variables}
    return FineGround(str(path), left, low, _finished(fields, attributes, when))


def _own_ground(root, moving, gid, grid, here, when):
    """Our own static data over everything nest ``gid`` can reach, by the builder of ``gpuwm go`` and ``downscale``."""
    from gpuwm.offline_child_geography import (ChildGeographyError, ChildStaticPolicy, _geog_selection,
                                               stage_child_geography)
    from gpuwm.static.build import build_static
    from gpuwm.static.corridor import corridor_grid
    from gpuwm.static.orographic import with_terrain_drag_statics
    from gpuwm.static.terrain_autosmooth import prepare_fields
    from gpuwm.static.terrain_smoothing import WPS_DEFAULT
    dc, plan = moving.domains[gid], moving.plans[gid]
    wide = corridor_grid(grid, plan.geometry)
    policy = ChildStaticPolicy(geog_root=root[0], smoothing=WPS_DEFAULT, may_fetch=root[1])
    try:
        policy = stage_child_geography(policy, wide, dc.run)
    except ChildGeographyError as error:
        raise ConfigurationRefused(f"--nest-ground {GEOG} for d{gid:02d}: {error}") from error
    selection = with_terrain_drag_statics(_geog_selection(policy, wide), dc.run)
    landuse = selection.landuse_global_attrs()
    _one_table(str(policy.geog_root), landuse, gid, here)
    fields = prepare_fields(build_static(wide, policy.geog_root, selection=selection), wide, domain_id=gid, run=dc.run)
    wx, wy, _, _ = plan.window
    return FineGround(f"the static data in {policy.geog_root}", wx, wy, _finished(fields, landuse, when))


def fine_grounds(moving, choice, *, directory, grids, files):
    """``{grid id: FineGround}`` for ``--nest-ground CHOICE`` (``None``: geo_em files found beside the input files).

    ``files`` is each domain's own input file, whose land-use table the ground has to share.
    """
    if not moving.moves:
        if choice is not None:
            raise ConfigurationRefused(f"--nest-ground {choice} is for a nest that moves, and no domain of this "
                                       "namelist.input moves; take it out")
        return {}
    if choice == PARENT:
        return {}
    from gpuwm.geog_assets import default_geog_root
    named = None if choice in (None, GEOG) else Path(choice).expanduser()
    if named is not None and not named.exists():
        raise ConfigurationRefused(f"--nest-ground {choice}: there is no such file or folder")
    root = (default_geog_root(), True) if choice == GEOG else None
    if named is not None and named.is_dir() and any(named.glob("*/index")):
        root = (named, False)
    papers = [] if root else [named] if named is not None and named.is_file() else sorted(
        path for path in Path(named or directory).glob("geo_em.d*.nc"))
    if named is not None and not root and not papers:
        raise ConfigurationRefused(f"--nest-ground {choice}: the folder holds neither geo_em.dNN.nc files nor a "
                                   "WPS_GEOG tree")
    grid_of = {int(dc.grid_id): grid for dc, grid in zip(moving.experiment.domains, grids)}
    found, why = {}, []
    for gid in moving.plans:
        when = planned_start(moving.experiment, gid)
        here = _attributes(files[gid])
        if root:
            found[gid] = _own_ground(root, moving, gid, grid_of[gid], here, when)
            continue
        fits = []
        for path in papers:
            ground = _geo_em_ground(path, moving, gid, grid_of[gid], here, when)
            if isinstance(ground, str):
                why.append(f"{path.name} {ground}")
            else:
                fits.append(ground)
        if fits:
            found[gid] = max(fits, key=lambda ground: ground.shape[0] * ground.shape[1])
    if named is not None and not found:
        raise ConfigurationRefused(f"--nest-ground {choice} holds no ground a moving nest can use: " + "; ".join(why))
    return found


class MovingGround:
    """What the preparation of a run from WRF's files knows of the ground its nests move over.

    ``fine`` maps a grid id to its :class:`FineGround`.  Empty (:attr:`moves` false) for a run in which nothing moves.
    """

    def __init__(self, experiment, *, fine=None):
        from gpuwm.static.corridor import planned_corridor, relocating_subtree_grid_ids
        self.experiment = experiment
        self.domains = {int(dc.grid_id): dc for dc in experiment.domains}
        self.fine = dict(fine or {})
        moving = set(relocating_subtree_grid_ids(experiment))
        order = []
        for gid in sorted(moving):
            chain = []
            while gid in self.domains and gid not in order and self.domains[gid].parent_id:
                chain.append(gid)
                gid = int(self.domains[gid].parent_id)
            order.extend(reversed(chain))
        measured = _placed_as_declared(experiment)
        places = {int(dc.grid_id): dc for dc in measured.domains}
        self.plans = {gid: planned_corridor(measured, places[gid]) for gid in order if gid in moving}
        self._terrain = {}

    @property
    def moves(self) -> bool:
        return bool(self.plans)

    def _start(self, gid):
        """The start footprint in the corridor, as two slices."""
        geometry, (wx, wy, _, _), run = self.plans[gid].geometry, self.plans[gid].window, self.domains[gid].run
        x, y = geometry["reference_origin_child_cells"]
        x, y = int(x) - wx, int(y) - wy
        return slice(y, y + int(run.ny)), slice(x, x + int(run.nx))

    def _rim(self, gid):
        dc = self.domains[gid]
        return {"spec_bdy_width": int(dc.run.spec_bdy_width), "blend_width": int(getattr(dc, "blend_width", 5))}

    def _over(self, gid, parent, corridor):
        """The parent's fields this corridor is made of and its first cell in them.

        Below a moving ancestor a nest is counted from the outermost domain, and its parent's ground is the parent's own
        ``corridor`` there.
        """
        from gpuwm.static.corridor import geometry_window
        dc, (wx, wy, _, _) = self.domains[gid], self.plans[gid].window
        above, ratio = int(dc.parent_id), int(dc.parent_grid_ratio)
        if int(self.plans[gid].geometry["frame_grid_id"]) == above:
            return parent, wx, wy
        if corridor is None:
            raise ValueError(f"d{gid:02d} is counted from the outermost domain, but d{above:02d} has no corridor there")
        ax, ay, _, _ = geometry_window(self.plans[above].geometry)
        return corridor, wx - ax * ratio, wy - ay * ratio

    def start_terrain(self, gid, own, parent, *, blended=None):
        """The terrain nest ``gid`` starts on: ``own``, its file's, blended at the rim into the ground around it.

        ``parent`` is the terrain its parent starts on.  ``blended`` is ``own`` as WRF's own start has already blended
        it into the parent's, taken where the parent's ground is what lies around.  Asked once a nest, parents first.
        """
        gid = int(gid)
        if gid not in self.plans:
            return own
        dc, fine, (_, _, nx, ny) = self.domains[gid], self.fine.get(gid), self.plans[gid].window
        above = self._terrain.get(int(dc.parent_id))
        source, x0, y0 = self._over(gid, {"HGT_M": parent}, None if above is None else {"HGT_M": above})
        around = on_child_cells(source, ratio=int(dc.parent_grid_ratio), x0=x0, y0=y0, nx=nx, ny=ny,
                                landuse={})["HGT_M"]
        if fine is not None:
            self._lay(gid, "HGT_M", around, fine)
        start = self._start(gid)
        around[start] = (np.asarray(blended, dtype=np.float64) if blended is not None and fine is None
                         else blended_rim(around[start], own, **self._rim(gid)))
        self._terrain[gid] = around
        return around[start].copy()

    def corridors(self, statics, landuse):
        """``({grid id: ChildStaticsCorridor}, receipt)`` from every domain's ground and land-use identity.

        ``statics`` holds the terrain :meth:`start_terrain` gave.
        """
        from gpuwm.static.corridor import ChildStaticsCorridor
        corridors, receipt = {}, {}
        for gid, plan in self.plans.items():
            dc, (wx, wy, nx, ny), fine = self.domains[gid], plan.window, self.fine.get(gid)
            above, own, identity = corridors.get(int(dc.parent_id)), statics[gid], dict(landuse[gid])
            parent, x0, y0 = self._over(gid, statics[int(dc.parent_id)], None if above is None else above.fields)
            names = {name for name in own if name in GROUND_FIELDS}
            # Only the history shows SHDAVG: no reason to refuse files whose outer domain has none.
            names -= {"SHDAVG"} - set(parent)
            lacking = sorted(names - set(parent))
            if lacking:
                raise ValueError(f"d{gid:02d} moves and starts with {lacking}, which d{int(dc.parent_id):02d}'s file "
                                 "does not hold; the ground it reaches would have none. Make both domains' files with one "
                                 "GEOGRID.TBL")
            fields = on_child_cells({name: parent[name] for name in names}, ratio=int(dc.parent_grid_ratio),
                                    x0=x0, y0=y0, nx=nx, ny=ny, landuse=identity)
            share, left_out = 0.0, []
            if fine is not None:
                left_out = sorted(names - set(fine.fields))
                needed = sorted(set(left_out) - KEPT_COARSE)
                if needed:
                    raise ConfigurationRefused(f"{fine.label} holds no {needed}, which d{gid:02d}'s own file has; give "
                                               "one made with the same GEOGRID.TBL, or --nest-ground parent")
                coarse = {name: fields[name].copy() for name in ANALYZED | {"LANDMASK", "TMN", "SNOALB"}
                          if name in fields}
                for name in sorted(names - set(left_out) - {"HGT_M"}):
                    share = self._lay(gid, name, fields[name], fine) / float(nx * ny)
                _as_the_files_have_it(fields, coarse, (own, parent), identity)
            start = self._start(gid)
            for name in names:
                fields[name][(Ellipsis, *start)] = np.asarray(own[name], dtype=np.float64)
            fields["HGT_M"] = self._terrain.pop(gid)
            if not np.array_equal(fields["HGT_M"][start], np.asarray(own["HGT_M"], dtype=np.float64)):
                raise ValueError(f"d{gid:02d} does not start on the terrain its corridor holds")
            digest = hashlib.sha256()
            for name in sorted(fields):
                digest.update(f"{name} {fields[name].shape}\n".encode())
                digest.update(fields[name])
                fields[name].setflags(write=False)
            corridors[gid] = ChildStaticsCorridor(
                geometry=plan.geometry, fields=MappingProxyType(fields), cache_sha256=digest.hexdigest(),
                highres_applied=fine is not None, landuse=MappingProxyType(identity),
                provenance=PARENT_PROVENANCE if fine is None else FINE_PROVENANCE)
            receipt[f"d{gid:02d}"] = {
                "source": "parent" if fine is None else "fine",
                "from": f"d{int(dc.parent_id):02d}" if fine is None else Path(fine.label).name, "fine_share": share,
                **({"from_the_parent": left_out} if left_out else {}),
                "window_child_cells": [wx, wy, nx, ny], "frame_grid_id": int(plan.geometry["frame_grid_id"]),
                "fields": sorted(fields), "sha256": digest.hexdigest()}
        return corridors, receipt

    def _lay(self, gid, name, value, fine):
        """``fine``'s field onto the corridor's, in place; the cells laid.

        Its terrain is blended at an edge beyond which the parent's goes on.
        """
        (wx, wy, nx, ny), (fny, fnx) = self.plans[gid].window, fine.shape
        x, y = fine.x0 - wx, fine.y0 - wy
        left, right, low, high = max(x, 0), min(x + fnx, nx), max(y, 0), min(y + fny, ny)
        if left >= right or low >= high:
            return 0
        there, theirs = (slice(low, high), slice(left, right)), (slice(low - y, high - y), slice(left - x, right - x))
        piece = np.asarray(fine.fields[name], dtype=np.float64)[(Ellipsis, *theirs)]
        if piece.shape != value[(Ellipsis, *there)].shape:
            raise ConfigurationRefused(f"{fine.label} has {piece.shape[0]} planes of {name} and d{gid:02d}'s own file "
                                       f"{value.shape[0]}; give one made with the same GEOGRID.TBL")
        if name == "HGT_M":
            # At the corridor's own edge the fine ground is carried on by a rim's width for the blending and cut again.
            rim = sum(self._rim(gid).values())
            more = ((0 if low > 0 else rim, 0 if high < ny else rim),
                    (0 if left > 0 else rim, 0 if right < nx else rim))
            whole = blended_rim(np.pad(value[there], more, mode="edge"), np.pad(piece, more, mode="edge"),
                                **self._rim(gid))
            piece = whole[tuple(slice(before, size - after) for (before, after), size in zip(more, whole.shape))]
        value[(Ellipsis, *there)] = piece
        return (right - left) * (high - low)

    def highest(self):
        """``(grid id, terrain)`` of every fine ground, for the survey of the vertical coordinate."""
        return [(gid, fine.fields["HGT_M"]) for gid, fine in self.fine.items()]

    def lines(self, receipt):
        """One line a moving nest: which ground it moves over."""
        for label, entry in receipt.items():
            _, _, nx, ny = entry["window_child_cells"]
            fine = self.fine.get(int(label[1:]))
            reach = f"over the {nx} x {ny} cells it can reach"
            if entry["source"] == "parent":
                yield (f"{label} moves: new ground comes from {entry['from']}, interpolated to the nest's cells as WRF "
                       f"does without finer files, {reach}")
            else:
                yield (f"{label} moves: new ground is fine, from {fine.label}, on {100.0 * entry['fine_share']:.0f} % "
                       f"of the {nx} x {ny} cells it can reach")


__all__ = ["FINE_PROVENANCE", "FineGround", "GROUND_FIELDS", "MovingGround", "PARENT_PROVENANCE",
           "add_nest_ground_argument", "blended_rim", "born_where_the_parent_stands", "fine_grounds",
           "late_nests_left_behind", "nest_ground_word", "on_child_cells", "planned_start", "sea_to_follow",
           "with_months", "wrfinput_ground"]
