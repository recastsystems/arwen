"""Which carriers one step of a physics suite reads and writes, found by running it.

A window that is computed out of system memory needs, on the card, only what
the step reads; and the store needs back only what a later step or a reader
will read.  Which fields those are follows from the suite.  :func:`record`
finds it by experiment, one kind of step at a time (:mod:`tilestream.transfer_probe`),
and :func:`find` gives it back to a run whose suite, switches and program are the
ones it was made with.  For any other run there is no record, and every field
travels both ways as it always did.

The state the experiment runs on is mixed on purpose (:func:`mixed_state`):
land of all kinds, open water, sea ice, lakes, snow, day and night, cloud and
ice, inside specified edges.  A scheme takes a branch only where its columns ask for it.

What one state cannot show is guarded in the run itself
(:mod:`tilestream.recorded_transfers`): a field left behind holds +-8.5e37 on the card.

    python -m tilestream.step_record experiment.toml ...  # the suites of a forecast, for its next run
    python -m tilestream.step_record --suite mp8 ...      # suites of tilestream.suite_gate

A run in tiles that lasts long enough records its suites by itself.  A forecast that is started with variables of its own
(GPUWM_NUMERICS, ARWEN_PLUS ..) finds only what was recorded with the same ones.
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import json
import os
import pathlib
import re
import sys
import time

import numpy as np

SCHEMA = 3
FOLDER_ENV = "GPUWM_STEP_RECORDS"
OFF_ENV = "GPUWM_RECORDED_TRANSFERS"
NX, NY = 96, 80

#: Settings that say where, how long and how often, never which code runs.  The
#: cadences are here because a record holds each kind of step by itself.  The grid
#: spacing is not: schemes switch parts on and off by it.
#: ``sst_update``: what the update writes always travels, the suite is the same (:func:`gpuwm.core.sea_windows.moved_by`).
#: ``relax_zone spec_bdy_width``: how many rows from the edge the relaxation reaches.  ``gpuwm downscale`` counts them in
#: cells of the parent, so each ratio had a suite of its own.  A nest whose fast parts ask for them says so in ``child``.
NOT_A_SWITCH = frozenset("""
    sst_update surface_analysis relax_zone spec_bdy_width
    nx ny nz dx dy dt run_seconds clock_dt output_interval_s case map_proj grid_id specified nested
    restart_interval_s radt radt_minutes cudt_minutes haildt eta_levels ztop p_surf base_temp
    aer_auxinput15 aer_auxinput15_interval
    use_adaptive_time_step step_to_output_time adaptation_domain target_cfl target_hcfl
    max_step_increase_pct starting_time_step starting_time_step_den max_time_step max_time_step_den
    min_time_step min_time_step_den min_time_step_sound adaptive_nest_lattice time_step_sound
    adaptive_nest_lattice sr_x sr_y history_interval2_s history_interval_change_s hill_height hill_halfwidth
    thompson_table_dir urban_table_dir wif_climatology_path spec_exp epssm
    severe_diagnostics_start_minutes tslist ts_buf_size max_ts_locs max_ts_level tslist_unstagger_winds smoke_off_reason
    wind_farm_table windfarm_ij traj_opt dm_has_traj num_traj trajectory_input lightning_dt
""".split())

#: Variables read by the engine that choose folders, pools, schedules and messages, not
#: arithmetic.  Every other GPUWM_* name in the engine's sources is part of a suite.
NOT_A_MODE = ("GPUWM_KERNEL_IMAGES", "GPUWM_CACHE", "GPUWM_TILES_", "GPUWM_TILE_", "GPUWM_HOST_",
              "GPUWM_STEP_RECORDS", "GPUWM_RECORDED_TRANSFERS", "GPUWM_DEFER_SWEEP_CHECKS",
              "GPUWM_SHARE_TILE_WORKSPACE", "GPUWM_FAST_DEFAULTS", "GPUWM_NUMERICS", "GPUWM_LOG", "GPUWM_PROGRESS", "GPUWM_DATA", "GPUWM_GPU_POOL",
              "GPUWM_RESTART_", "GPUWM_MULTIHOST_", "GPUWM_OFFLINE", "GPUWM_ALLOW_SHARED_GPU", "GPUWM_CARD_QUEUE",
              "GPUWM_NO_MEMORY_GATE", "GPUWM_NO_LOCAL_GPU", "GPUWM_STEP_TIMING", "GPUWM_ADAPTIVE_TRACE",
              "GPUWM_PREPARATION_", "GPUWM_PROBE_IN_PROCESS", "GPUWM_RELOC_PROBE", "GPUWM_NCCL_LIBRARY",
              "GPUWM_FAST_ARENA_")
#: The same, by the end of the name.
NOT_A_MODE_END = ("_TABLE_ROOT", "_BRIDGE", "_TABLES_LIB")


#: Engine files that plan, price and watch a run and take no part in a step.
NOT_A_STEP = frozenset("""model.py preflight.py child_memory.py les_child_memory.py
    child_price_terms.py prepared_tile_memory.py root_tile_price.py moist_tile_price.py tiles_runtime.py
    relocation_runner.py launch_observer.py gpu_mem_watch.py""".split())
#: The same beside the driver of the tiles: planners, gates, measurements and programs of their own.  A file that is
#: not named here counts, a new one too.
NOT_A_TILE_STEP = frozenset("""autoplan.py bigdomain.py bigdomain_render.py case_crop.py case_wrfout.py conftest.py
    endure.py hosts_gate.py ieva_gate.py last_layout.py link_rates.py linux_probe.py make_output_json.py node_probe.py
    packed_records.py ranks_chem_gate.py ranks_gate.py ranks_shadow_gate.py ranks_smoke_gate.py
    realcase_mg.py realcase_wrfout.py realdata.py real_init.py receipts.py render_case.py render_case_rust.py
    rrtmgp_bench.py run_bigdomain.py run_realcase.py vram.py""".split())
#: Files outside the engine's folder that a step runs through.  tests/test_step_record_files_gpu.py runs steps in tiles
#: and names a file that is missing here.
BESIDE_THE_ENGINE = """boundary_fields.py cold_saturation.py config.py correct_mode.py fp32.py microphysics_schemes.py numerics.py
    physics_compat.py physics_params.py physics_registry.py physics_vertical_contract.py state_serialization_contract.py
    wrf_exact.py ysu_generations.py ingest/edge_copy.py ingest/edge_numbers.py ingest/handover_numbers.py ingest/lateral_bc.py
    ingest/lateral_outflow.py io/history_layout.py io/restart.py ocean/checkpoint.py ocean/seaice/__init__.py""".split()


def _plain(value):
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    return repr(value)


@functools.lru_cache(maxsize=1)
def _defaults():
    from gpuwm.config import RunConfig

    return {f.name: _plain(f.default) for f in dataclasses.fields(RunConfig)
            if f.default is not dataclasses.MISSING}


def spacing_answers(cfg) -> dict:
    """Every yes or no that the engine takes from the grid spacing, asked for the domain itself and not for the small
    one that is recorded.

    A record serves every spacing, size, level count and step length with the same answers.  Whether hail is integrated
    is one of them and has a name of its own in :func:`suite_key`.  tests/test_step_record_key.py reads the engine for
    comparisons of the spacing and names each that is not listed there.
    """
    from gpuwm.core import arwen_plus, les_fast

    answers = {}
    # Only a storm-scale ceiling above the ordinary WRF cap launches
    # the extra wind measurement. A shorter cap can share the old record.
    if getattr(cfg, "use_adaptive_time_step", False):
        from gpuwm.core.adaptive_clock import jet_cfl_weight
        if jet_cfl_weight(cfg):
            answers["jet_cfl"] = True
    if les_fast.inner_nest(cfg) and int(getattr(cfg, "km_opt", 0) or 0) in (2, 3) and not cfg.bl_pbl_physics:
        answers["large_eddy_parts"] = sorted(les_fast._qualified(cfg))
    settled = arwen_plus._own_suite(cfg)
    if settled is not None:     # a downscale child, once its command has settled which fused steps it takes
        # In order: the text of a set has another order in each process, so no later run found the list of such a child.
        parts = settled.parts
        answers["child"] = [settled.word, sorted(settled.off), sorted(parts) if isinstance(parts, (set, frozenset)) else repr(parts), bool(settled.les)]
    if int(getattr(cfg, "km_opt", 0) or 0) == 2 and not cfg.bl_pbl_physics:
        # By the configuration alone, which carries the size of the whole nest: the scope that a downscale command sets
        # is not there yet when a run is planned.
        answers["large_eddy_nest_in_reach"] = bool(les_fast._storm_nest(cfg))
    if int(getattr(cfg, "cu_physics", 0) or 0) == 11:       # kernels/mskf.cu closes a column in another way from 25 km on
        answers["coarse_kain_fritsch"] = float(cfg.dx) >= 24999.0
    return answers


def fused(cfg) -> list:
    """What the door of a run settled for ``cfg``: whether the fused steps are on, and which of their parts are off.

    THE BREAKAGE THIS PREVENTS: a record made without passing a door has the ordinary steps, and every forecast of the
    default suite has the fused ones."""
    from gpuwm.core import arwen_plus

    with arwen_plus.in_nest(cfg):
        word = arwen_plus._word(arwen_plus.ENV)
        return [word, sorted(arwen_plus._off()) if word is not False else []]


def held():
    """What this process settled on, for a process that records in its place (:func:`hold`)."""
    from gpuwm.core import arwen_plus
    return os.environ.get(arwen_plus.ENV), sorted(arwen_plus._RUN_OFF)


def hold(what):
    """Run the steps that another process settled on (:func:`held`)."""
    from gpuwm.core import arwen_plus
    word, off = what
    arwen_plus._hold(word=word, off=off)


def suite_key(cfg) -> dict:
    """The switches of ``cfg`` that differ from the defaults, and the modes of this process."""
    from gpuwm.core import regional_speed
    from gpuwm.wrf_exact import ENABLED

    base = _defaults()
    switches = {}
    for field in dataclasses.fields(cfg):
        if field.name in NOT_A_SWITCH:
            continue
        value = _plain(getattr(cfg, field.name))
        if field.name not in base or value != base[field.name]:
            switches[field.name] = value
    # "edge" changes one constant of the snow number that boundary data get (gpuwm/ingest/edge_numbers.py), not what a step
    # reads or writes: one suite with "wrf_461".  "wrf_470" has a first step and a start of a nest of its own.
    if switches.get("nssl_snow_number") in ("wrf_461", "edge"):
        del switches["nssl_snow_number"]
    switches["bldt_held"] = float(switches.pop("bldt", 0.0) or 0.0) > 0.0
    if switches.pop("relax_timescale_s", 0.0):      # the time itself goes with the spacing of a downscale child
        switches["relaxes_in_seconds"] = True
    if _lightning_held(cfg):
        switches["lightning_held"] = True
    if _table_of_a_farm(cfg):
        switches["wind_farm_table"] = _table_of_a_farm(cfg)
    from gpuwm.core import hail
    switches["hail_steps"] = ("none" if not hail.integrates(cfg)
                              else "every" if float(getattr(cfg, "haildt", 0.0) or 0.0) <= 0.0 else "held")
    switches.update(spacing_answers(cfg))
    switches["on_a_map"] = bool(getattr(cfg, "map_proj", 0))      # which one it is changes no launch
    if getattr(cfg, "aer_auxinput15", ""):
        switches["aerosol_file"] = True
    # Which fused steps the run's door settled on.  Its word stands in ARWEN_PLUS, the parts it turned off do not.
    switches["fused"] = fused(cfg)
    modes = {k: v for k, v in sorted(os.environ.items())
             if v.strip() and k in engine()[1] and not k.startswith(NOT_A_MODE) and not k.endswith(NOT_A_MODE_END)}
    # The first use of the card writes the backend's name into this variable.  A recording has done so when it
    # saves its record, the run that looks for one often not yet: cuda, the default, is the same as no name.
    modes.pop("ARWEN_PLUS", None)
    name = modes.pop("GPUWM_BACKEND", "cuda").strip().lower()
    name = {"amd": "hip", "rocm": "hip", "auto": "cuda"}.get(name, name)
    if name != "cuda":
        modes["GPUWM_BACKEND"] = name
    return {"switches": switches, "modes": modes, "fast": regional_speed.fast_defaults_active(),
            "exact": bool(ENABLED)}


def _lightning_held(cfg) -> bool:
    """Whether lightning has a cadence of its own; without one it is part of every step."""
    return bool(getattr(cfg, "lightning_option", 0)) and float(getattr(cfg, "lightning_dt", 0.0) or 0.0) > float(cfg.dt)


def _table_of_a_farm(cfg):
    """Which kind of turbine table a run with a farm reads: another kind is another kernel, another place is not."""
    table = getattr(cfg, "wind_farm_table", "")
    if not table or getattr(cfg, "wind_farm_scheme", "off") == "off":
        return None
    return "gpuwm" if str(table).lower().endswith(".json") else "wrf"


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def program() -> str:
    """One word for the code a step runs (:func:`step_files`)."""
    return engine()[0]


def step_files():
    """``{name: path}`` of every file that decides what a step reads or writes: the engine, the driver of the tiles with
    the checks beside it, what makes and reads a list, and the files of :data:`BESIDE_THE_ENGINE`."""
    import gpuwm

    root, tiles = pathlib.Path(gpuwm.__file__).parent, pathlib.Path(__file__).parent
    files = [p for p in (root / "core").rglob("*") if p.name not in NOT_A_STEP and p.suffix in (".py", ".cu", ".cuh", ".h", ".hpp", ".inc")]
    files += [root / name for name in BESIDE_THE_ENGINE]
    named = {p.relative_to(root.parent).as_posix(): p for p in files}
    named.update((f"tilestream/{p.name}", p) for p in tiles.glob("*.py")
                 if p.name not in NOT_A_TILE_STEP and not p.name.startswith(("test_", "skeptic_")))
    return dict(sorted(named.items()))


def one_word(files) -> str:
    """The digest of ``{name: path}``."""
    total = hashlib.sha256()
    for name, path in files.items():
        total.update(name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return total.hexdigest()


@functools.lru_cache(maxsize=1)
def engine():
    """``(digest of the files a step runs through, the GPUWM_* names the engine's own mention)``.  A list made by a program
    that differs in one byte of one of them is not taken."""
    files, names = step_files(), set()
    for name, path in files.items():
        # The variables of the files around the engine choose windows, folders and messages, not which code runs.
        if name.endswith(".py") and name.startswith(("gpuwm/core/", "gpuwm/io/restart")) and path.name not in ("streaming.py", "clock.py"):
            names.update(n.decode() for n in re.findall(rb"(?:GPUWM|ARWEN_PLUS)[A-Z0-9_]*", path.read_bytes()))
    return one_word(files), frozenset(names)


# ---------------------------------------------------------------- kinds of step

def kind(due) -> str:
    return "+".join(sorted(due)) or "ordinary"


def _step_number(now, epoch, dt):
    return int(np.floor((float(now) - float(epoch)) / dt + 0.5)) + 1


def chem_cadences(table, cfg):
    """``{name: due(step number, its length, its start)}`` of the chemistry that does not run in every step.

    A new hour of the fires' source needs no name: every step of a window loads the fires, and what tells it
    the hour is one value per column."""
    out = {}
    if table is not None and table.rows_for("plumerise.freitas"):
        from gpuwm.core.chem_plumerise import call_due
        out["plumes"] = lambda n, dt, start: call_due(cfg, n, dt, start)
    if table is not None and table.rows_for("optics.gocart") and not getattr(cfg, "aer_ra_feedback", 0):
        from gpuwm.core.chem_optics import photolysis_step
        out["optics"] = lambda n, dt, start: photolysis_step(cfg, n, dt)
    return out


def due_schemes(cfg, elapsed, epoch, radt, cudt, overrides=None, refl=False, began=None, chem=None, flashes=None):
    """The schemes with a cadence that run in the step starting at ``elapsed``.

    ``began``: the time of day at 0; ``chem``: the table of the chemistry; ``flashes``: the time of the next lightning
    call, for a run where it has a cadence (:func:`_lightning_held`)."""
    from gpuwm.config import radiation_enabled
    from gpuwm.core import hail
    from gpuwm.core.physics import (_cumulus_step_due, _physics_interval_steps,
                                    _radiation_step_due, _surface_pbl_step_due)

    overrides = overrides or {}
    n = _step_number(elapsed, epoch, cfg.dt)
    due = {"refl"} if refl else set()
    if radiation_enabled(cfg):
        forced = overrides.get("radiation_due_override")
        if (bool(forced) if forced is not None else _radiation_step_due(
                n, _physics_interval_steps(radt, cfg.dt), radt, cfg.ra_call_offset)):
            due.add("radiation")
    if getattr(cfg, "cu_physics", 0):
        forced = overrides.get("cumulus_due_override")
        if (bool(forced) if forced is not None else _cumulus_step_due(
                n, _physics_interval_steps(cudt, cfg.dt), cudt)):
            due.add("cumulus")
    bldt = float(getattr(cfg, "bldt", 0.0) or 0.0)
    if bldt > 0.0 and _surface_pbl_step_due(
            n, _physics_interval_steps(bldt, cfg.dt), bldt, overrides.get("surface_pbl_due_override")):
        due.add("pbl")
    if _lightning_held(cfg):
        from gpuwm.core.lightning import next_activation
        from gpuwm.core.nwp_diagnostics import native_window
        at = epoch if epoch > flashes and not native_window() else flashes
        if next_activation(at, elapsed, cfg.dt, cfg.lightning_dt) is not None:
            due.add("lightning")
    interval = float(getattr(cfg, "haildt", 60.0) or 0.0)
    if hail.integrates(cfg) and interval > 0.0:
        start = float(elapsed) - float(epoch)
        if start == 0.0 or int((start + float(cfg.dt)) / interval) > int(start / interval):
            due.add("hail")
    if int(getattr(cfg, "tmn_update", 0) or 0) == 1 and began is not None:
        from gpuwm.core.tmn_update import day_ends
        if day_ends(began, elapsed, cfg.dt):
            due.add("day")
    due.update(name for name, now in chem_cadences(chem, cfg).items() if now(n, float(cfg.dt), float(elapsed)))
    return due


def kind_now(cfg, tile, scalars, control=None, refl=False):
    """The kind of the step a tiled run takes next, from the domain's clock; None without a clock."""
    if scalars is None or "elapsed_seconds" not in scalars:
        return None
    driver = getattr(tile, "physics", None)
    values = dict(control.values) if control is not None else {}
    names = ("radiation_due_override", "cumulus_due_override", "surface_pbl_due_override")
    overrides = {n: values[n] if values.get(n) is not None else getattr(driver, n, None) for n in names}
    if values.get("force_radiation_next_step") or getattr(driver, "force_radiation_next_step", False):
        overrides["radiation_due_override"] = True
    epoch = float(scalars.get("domain_start_offset", getattr(tile, "domain_start_offset", 0.0)) or 0.0)
    flashes = (scalars.get("lightning_clock") or {}).get("activation")
    if _lightning_held(cfg) and flashes is None:
        return None
    return kind(due_schemes(
        cfg, float(scalars["elapsed_seconds"]), epoch, float(getattr(driver, "radt_minutes", 0.0) or 0.0),
        float(getattr(driver, "cudt_minutes", 0.0) or 0.0), overrides, refl, getattr(driver, "tmn_start_time", None),
        getattr(getattr(tile, "chem", None), "table", None), flashes))


# ------------------------------------------------------------- the mixed state

def hills(cfg):
    x, y = np.meshgrid(np.arange(cfg.nx) / cfg.nx, np.arange(cfg.ny) / cfg.ny)
    return 500.0 * (np.sin(2 * np.pi * x) * np.sin(3 * np.pi * y)) ** 2


def mixed_surface(cfg, seed=7):
    """Arguments of ``initialize_physics`` for a surface of every kind, in 6x5 patches."""
    from gpuwm.core.terrain_drag import drag_static_fields

    nx, ny, soil = cfg.nx, cfg.ny, int(cfg.num_soil_layers)
    rng = np.random.default_rng(seed)
    px, py = nx // 6 + 1, ny // 5 + 1

    def patches(values, p=None):
        small = rng.choice(np.asarray(values), size=(py, px), p=p)
        return np.repeat(np.repeat(small, 5, axis=0), 6, axis=1)[:ny, :nx]

    what = patches([0, 1, 2, 3, 4], [0.45, 0.2, 0.2, 0.07, 0.08])  # land, snow, sea, lake, sea ice
    water = np.isin(what, (2, 3))
    land_use = patches([1, 2, 4, 5, 7, 8, 10, 11, 12, 13, 14, 16, 19])
    # Noah-MP's table has no class of its own for lakes.
    lake = 17 if int(cfg.sf_surface_physics) == 4 else 21
    land_use = np.where(what == 2, 17, np.where(what == 3, lake, np.where(what == 4, 15, land_use)))
    soil_type = np.where(water, 14, np.where(what == 4, 16, patches([1, 2, 3, 4, 6, 8, 9, 11, 12])))
    noise = rng.standard_normal((ny, nx))
    warm = 296.0 + 9.0 * noise.clip(-1.5, 1.5)
    skin = np.where(np.isin(what, (1, 4)), 262.0 + 4.0 * noise.clip(-2, 2), warm)
    skin = np.where(water, 287.0 + noise.clip(-2, 2), skin)
    depth = np.linspace(0.0, 1.0, soil)[:, None, None]
    snow = np.where(what == 1, 5.0 + 60.0 * rng.random((ny, nx)), 0.0)
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    moisture = f32(np.where(water, 1.0, 0.08 + 0.32 * rng.random((ny, nx))))[None].repeat(soil, 0)
    parts = lambda main, count: f32(np.where(np.arange(1, count + 1)[:, None, None] == main, 0.76, 0.24 / (count - 1)))
    drag = {}
    if getattr(cfg, "topo_wind", 0) or getattr(cfg, "gwd_opt", 0):
        rough = f32(np.where(water, 0.0, 180.0 * rng.random((ny, nx))))
        for name in drag_static_fields(int(cfg.topo_wind), int(cfg.gwd_opt),
                                       getattr(cfg, "gwdo_version", "wrf_471")):
            drag[name] = (rough if name.startswith(("VAR", "ELV")) else
                          rough / 150.0 if name.startswith("CON") else
                          f32(rng.random((ny, nx)) * (0.6 if name.startswith("OL") else 1.0)))
        drag["HGT_M"] = f32(hills(cfg))
    lon = np.linspace(-180.0, 175.0, nx)[None].repeat(ny, 0)
    lat = np.linspace(20.0, 62.0, ny)[:, None].repeat(nx, 1)
    return dict(
        landmask=f32(~water), xland=f32(np.where(water, 2.0, 1.0)), ivgtyp=land_use.astype(np.int32),
        isltyp=soil_type.astype(np.int32), tsk=f32(skin), tmn=f32(np.where(what == 1, 272.0, 285.0)),
        soil_temperature=f32(skin[None] * (1 - depth) + 283.0 * depth), soil_moisture=moisture,
        vegfra=f32(np.where(water | (what == 4), 0.0, 95.0 * rng.random((ny, nx)))),
        xice=f32(what == 4), snow=f32(snow), snow_depth=f32(snow / 200.0),
        canwat=f32(np.where(water, 0.0, 0.3 * rng.random((ny, nx)))), sst=f32(np.where(what == 4, 271.4, 287.0)),
        lakemask=f32(what == 3), lake_depth=f32(np.where(what == 3, 12.0, 0.0)), lake_iswater=17,
        landusef=parts(land_use, 21), soilctop=parts(soil_type, 16), soilcbot=parts(soil_type, 16),
        terrain_drag_static=drag or None,
        radiation_latitude=lat, radiation_longitude=lon, noahmp_latitude=lat, noahmp_longitude=lon)


#: Pa.  The made-up ground of mp_physics = 11, about 1.3 km high: :func:`mixed_state` says why.
HIGH_GROUND = 85000.0


def mixed_air(state, seed=11, calm=False):
    """Cold and warm ends, and every kind of water the suite carries, in place.

    ``calm``: thin clouds in still air, for a scheme that makes more rain the shorter the step is."""
    import cupy as cp

    from gpuwm.core.diagnostics import update_diagnostics

    if calm:        # the noise of the heights is a few percent of a layer, and with it of the pressure that drives the wind
        state.php *= 0.1
        update_diagnostics(state)
    rng = cp.random.default_rng(seed)
    nz, ny, nx = state.thp.shape
    z = cp.asarray(np.linspace(0.0, 1.0, nz)[:, None, None])
    y = cp.asarray(np.linspace(0.0, 1.0, ny)[None, :, None])
    base = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
    moist = lambda: (base + state.thp) * (1.0 + 1.608 * state.qv if getattr(state, "qv", None) is not None else 1.0)
    before = moist().astype(cp.float64)
    cold = -28.0 * 0.5 * (1.0 - cp.cos(np.pi * y)) * cp.exp(-((z / 0.6) ** 4))
    state.thp += cold.astype(state.thp.dtype)
    wet = cp.asarray(np.repeat(np.repeat(
        np.random.default_rng(seed).random((ny // 8 + 1, nx // 8 + 1)) < 0.4, 8, 0), 8, 1)[:ny, :nx])
    peaks = {"qr": (0.10, 2e-3), "qi": (0.55, 2e-4), "qs": (0.40, 1e-3), "qg": (0.30, 2e-3), "qh": (0.25, 1e-3)}
    for name, (level, amount) in peaks.items():
        field = getattr(state, name, None)
        if field is None:
            continue
        blob = (0.1 * amount if calm else amount) * cp.exp(-(((z - level) / 0.12) ** 2)) * wet[None]
        field[...] = (blob * (0.5 + rng.random(field.shape))).astype(field.dtype)
    for name, amount in {"nwfa": 4e8, "nifa": 2e6, "nwfa2d": 2e4, "nbca": 1e8}.items():
        field = getattr(state, name, None)
        if field is not None:
            field[...] = (amount * (0.3 + rng.random(field.shape))).astype(field.dtype)
    if getattr(state, "chem", None) is not None:        # smoke, dust, gases: some of each everywhere
        for row in state.chem.transported:
            field = getattr(state, row.state_attr)
            field[...] = ((float(row.default_inflow) or 1.0) * (0.3 + rng.random(field.shape))).astype(field.dtype)
    if getattr(state, "qv", None) is not None:
        state.qv *= (1.0 - 0.85 * 0.5 * (1.0 - cp.cos(np.pi * y))).astype(state.qv.dtype)
        if calm:    # one percent above saturation still makes a cloud, and no grams of it at once
            t = (base + state.thp) * (state.p / 1.0e5) ** 0.2857
            vapour = 611.2 * cp.exp(17.67 * (t - 273.15) / (t - 29.65))
            state.qv[...] = cp.minimum(state.qv, 1.01 * 0.622 * vapour / cp.maximum(state.p - vapour, vapour))
    # Colder air of the same mass is shallower: the layers shrink with it, so
    # the pressure stays as it was and the state starts without a shock.
    height = (state.phb if state.phb.ndim == 3 else state.phb[:, None, None]) + state.php
    thick = cp.diff(height.astype(cp.float64), axis=0) * (moist() / before - 1.0)
    state.php[1:] += cp.cumsum(thick, axis=0).astype(state.php.dtype)
    update_diagnostics(state)


def recording_config(cfg):
    """``cfg`` on a small forced domain whose scheduled schemes come due within a few steps.

    It keeps the run's ``map_proj``: a step on a map launches other kernels than one without map factors."""
    dt = float(cfg.dt)
    from gpuwm.core import les_fast
    inner = les_fast.inner_nest(cfg)        # a nest launches other forms of some steps than a main domain
    change = dict(nx=NX, ny=NY, specified=not inner, nested=inner, open_x=False, open_y=False, sst_update=0, surface_analysis="",
                  use_adaptive_time_step=False, grid_id=1, radt_minutes=7 * dt / 60.0, cudt_minutes=4 * dt / 60.0)
    if float(getattr(cfg, "radt", 0.0) or 0.0) > 0.0:
        change["radt"] = change["radt_minutes"]
    if int(cfg.mp_physics) == 11:           # see mixed_state
        change["p_surf"] = HIGH_GROUND
    if getattr(cfg, "bldt", 0.0):
        change["bldt"] = 3 * dt / 60.0
    if getattr(cfg, "aer_auxinput15", ""):  # the user's file of aerosols has the columns of the user's domain
        from tilestream.suite_gate import aerosol_file
        change.update(aer_auxinput15=str(aerosol_file()), aer_auxinput15_interval=0)
    if float(getattr(cfg, "haildt", 0.0) or 0.0) > 0.0:
        change["haildt"] = 5 * dt
    if getattr(cfg, "chem_sets", ""):       # whole minutes, and not in every step
        change["plumerisefire_frq"] = int(np.ceil(5 * dt / 60.0))
        change["ra_call_offset"] = 0        # so that radiation and the aerosol optics come due in steps of their own
        if "haildt" in change:              # nor do the plumes, a whole number of steps apart, always rise in a hail step
            change["haildt"] = 11 * dt
    # Turbines stand on the small domain, whatever the places in the run's own table are.
    if _table_of_a_farm(cfg):
        from tilestream.suite_gate import farm_table
        wrf = _table_of_a_farm(cfg) == "wrf"
        change["wind_farm_table"] = str(farm_table(cfg.wind_farm_scheme, wrf=wrf))
        change["windfarm_ij"] = 1 if wrf else 0
    # What the points read is known by name when the run starts (:meth:`tilestream.recorded_transfers.Lists.also_read`).
    change.update(traj_opt=0, dm_has_traj=False, num_traj=0, trajectory_input="")
    change["lightning_dt"] = 6 * dt if _lightning_held(cfg) else 0.0
    # Maxima that begin later in a run are read, not only written, once they have begun.
    change["severe_diagnostics_start_minutes"] = 0.0
    # A downscale child relaxes over as many rows as a few cells of its parent hold, 60 at 100 m: the small domain keeps an
    # interior beside them.
    widest = min(NX, NY) // 2 - 16
    if cfg.relax_zone > widest:
        change.update(relax_zone=widest, spec_bdy_width=int(cfg.spec_zone) + widest)
    known = {f.name for f in dataclasses.fields(cfg)}
    return dataclasses.replace(cfg, **{k: v for k, v in change.items() if k in known})


#: The recorded step that closes a day under tmn_update = 1: none of the other schemes of :func:`recording_config` is
#: due in it.
DAY_STEP = 11


class Fires:
    """The hours of a fire source for a recording: a third of the columns burns, in every hour others.  Nothing is loaded
    from outside."""
    absence_said, keep = True, 24

    def __init__(self, table, cfg, start):
        from datetime import timedelta
        self.shape, self.reference_time = (cfg.ny, cfg.nx), start
        now = start.replace(minute=0, second=0, microsecond=0)
        self.hours = frozenset(now + timedelta(hours=h) for h in range(-27, 13))
        self.power = {(row.variables[ref["field"]].get("fire") or {}).get("frp") for species in table.rows
                      for ref in species.emissions for row in (table.sources[ref["source"]],)}

    def available_hours(self, source, field):
        return self.hours

    def together(self):
        return contextlib.nullcontext()

    def at(self, source, field, valid_time):
        rng = np.random.default_rng(valid_time.hour)
        burns = rng.random(self.shape) < 0.33
        return np.where(burns, (300.0 if field in self.power else 900.0) * (0.1 + rng.random(self.shape)), 0.0)


def mixed_state(cfg, start_time=None):
    """A whole domain with the suite of ``cfg``, forced edges and columns of every kind."""
    from gpuwm.core.streaming import prime_lazy_carriers
    from gpuwm.ingest.lateral_bc import (
        attach_lateral_boundaries, bind_state_clock, build_lateral_boundaries, domain_boundary_snapshot)
    from tilestream import harness, physics_inventory as inv

    surface = mixed_surface(cfg)
    if start_time is not None:
        surface.update(radiation_start_time=start_time, noahmp_start_time=start_time)
    ground = hills(cfg) if int(getattr(cfg, "terrain_opt", 0) or 0) else None

    def prepare(state):
        if int(getattr(cfg, "map_proj", 0) or 0):       # map factors, Coriolis and rotation that change from cell to cell
            harness.install_geography(state, harness.make_geography(cfg, terrain=False, periodic_faces=False))
        # CAM 5.1 takes what forms in a step for steady rain.  In the few seconds of a step here that weighed up to 4 t on a
        # square metre, and the pressure left the range of the radiation's gas tables: the gate and the recording stopped.
        # Its air is calmer and its ground lies higher (HIGH_GROUND), so the weight stays inside; no other scheme needs it.
        mixed_air(state, calm=int(cfg.mp_physics) == 11)
        if int(cfg.sf_sfclay_physics) == 7 and int(cfg.bl_pbl_physics) == 7:
            state.u += 8.0      # the Pleim-Xiu surface layer over hot ground without wind: the first step stopped

    state, driver = inv.default_builder(cfg, physics=surface, prepare=prepare, terrain=ground)
    if driver is not None:      # the recording may take no more of the card than the tiles
        from gpuwm.core.radiation_composition import at_tile_width
        at_tile_width(driver.radiation_callable)
    if getattr(cfg, "rdlai2d", False) and driver is not None and "lai" in driver.fields:
        import cupy as cp
        driver.fields["lai"][...] = cp.asarray(0.2 + 0.05 * surface["vegfra"], dtype=cp.float32)
    prime_lazy_carriers(state, cfg)
    now = {k: np.asarray(v) for k, v in domain_boundary_snapshot(state).items()}
    if cfg.nested or getattr(cfg, "relax_w", False):        # a downscale child takes it from its parent's history
        now["w"] = state.w.get()
    if getattr(state, "chem", None) is not None:
        # The forcing of a main domain brings the smoke and dust of its source, a parent every one its nest carries.
        # Without them the first step stops, and a forecast with smoke in tiles moved every field in every step.
        from gpuwm.chem_source_init import chem_boundary_fields
        brought = ([row.state_attr for row in state.chem.transported] if cfg.nested
                   else chem_boundary_fields(state.chem.table, cfg))
        now.update({name: getattr(state, name).get() for name in brought})
        if state.chem.table.rows_for("emission.fire"):
            from datetime import datetime, timezone
            state.chem.start_time = getattr(state.chem, "start_time", None) or datetime(2011, 4, 27, 20, tzinfo=timezone.utc)
            state.chem.emission_frames = Fires(state.chem.table, cfg, state.chem.start_time)
    later = {k: v * v.dtype.type(1.002) for k, v in now.items()}
    attach_lateral_boundaries(state, build_lateral_boundaries(
        [now, later], [0.0, 3600.0], spec_bdy_width=cfg.spec_bdy_width))
    bind_state_clock(state, cfg)        # with a clock, as in a forecast, the model's own air leaves through the edges
    if cfg.nested:
        _parent_edges(state, cfg)
    return state


def _parent_edges(state, cfg):
    """The edge tables of ``state`` as a parent hands them to its nest, which reads them by its own clock."""
    from types import SimpleNamespace

    from gpuwm.ingest.lateral_bc import attach_nest_boundaries

    width = min(max(int(cfg.spec_zone), int(cfg.relax_zone) + 1), int(cfg.spec_bdy_width))
    ring = dict(west=np.s_[..., :width], east=np.s_[..., :width], south=np.s_[..., :width, :], north=np.s_[..., :width, :])
    tables = {name: {side: tuple(getattr(getattr(field, side), part)[rows].copy() for part in ("value", "tendency"))
                     for side, rows in ring.items()}
              for name, field in state._lateral_boundary_device.intervals[0].fields.items()}
    clock = SimpleNamespace(dtbc_launch_fp32=np.float32(0.0), dt_fp32=np.float32(cfg.dt))
    attach_nest_boundaries(state, tables, clock=clock, spec_bdy_width=cfg.spec_bdy_width, spec_zone=cfg.spec_zone,
                           relax_zone=cfg.relax_zone)


# -------------------------------------------------------------------- recording

def _takes_refl(cfg):
    from gpuwm.core.physics_inventory import REFL_10CM_MICROPHYSICS

    return cfg.mp_physics in REFL_10CM_MICROPHYSICS


def wanted_kinds(cfg):
    """An ordinary step, and one step for each scheme that does not run in every step.

    Steps in which several of them run are put together from these
    (:class:`tilestream.recorded_transfers.Lists`).
    """
    from gpuwm.chem_table import load
    from gpuwm.config import radiation_enabled
    from gpuwm.core import hail

    return ({"ordinary"} | set(chem_cadences(load(cfg) if getattr(cfg, "chem_sets", "") else None, cfg)) | ({"radiation"} if radiation_enabled(cfg) else set())
            | ({"cumulus"} if getattr(cfg, "cu_physics", 0) else set())
            | ({"pbl"} if float(getattr(cfg, "bldt", 0.0) or 0.0) > 0.0 else set())
            | ({"lightning"} if _lightning_held(cfg) else set())
            | ({"hail"} if hail.integrates(cfg) and float(cfg.haildt or 0.0) > 0.0 else set())
            | ({"day"} if int(getattr(cfg, "tmn_update", 0) or 0) == 1 else set())
            | ({"refl"} if _takes_refl(cfg) else set()))


def handed_rates(driver, carriers, *, cumulus=False):
    """The held rates that a scheme which does not act in every column gives, also where they are zero.

    THE BREAKAGE THIS PREVENTS: a rate that was zero all through the recording stays behind while it is zero, and a scheme
    whose first cloud with ice comes later than that writes it without a word (:meth:`RecordedInventory._held_zero` stops
    such a run)."""
    found = set()
    for key in carriers:
        if not key.startswith("driver/") or "_tendencies/" not in key:
            continue
        _, group, name = key.split("/", 2)
        if group == "pbl_tendencies":       # it acts in every column of the recording
            continue
        handed = getattr(getattr(driver, group, None), "handed", None)
        if handed is None and cumulus and group == "cumulus_tendencies":
            found.add(key)                  # it does not say what it gives
        elif name.startswith("extra_scalars/") or handed is not None and name in handed:
            found.add(key)
    return found


def as_settled(cfg, small):
    """``small``, to be recorded for ``cfg``, with the parts that ``cfg`` settled on as a downscale child.

    A part that looks at the size, the clock or the spacing may answer otherwise for the small domain: then its step is not
    the step of ``cfg``, and there is no record."""
    from gpuwm.core import arwen_plus, les_fast

    if role(cfg) == "child":
        arwen_plus.settle_child(small)
    parts = [(les_fast.selection_report(c), spacing_answers(c), sorted(p for p in arwen_plus.PARTS if arwen_plus.on(p, c)))
             for c in (cfg, small)]
    # The jet limit is the clock's, and the small domain runs without one. It reads the winds and the map factors, which
    # every step reads, and writes a number of the clock alone: the list is the same. Compared here it left every nest on
    # the storm-scale step without a record.
    parts[0][1].pop("jet_cfl", None)
    if parts[0] != parts[1]:
        raise RuntimeError(f"the small domain of the recording takes other fast parts, {parts[1]}, than the run, {parts[0]}")
    return small


#: Why a fused step gives way to the ordinary one for the sake of the domain it is asked for, not of the run's settings.
OF_THE_DOMAIN = ("no map factors", "these fields are not contiguous", "held tendencies of type")


def _settings_rule_out(part, cfg) -> bool:
    """Whether the settings leave ``part`` without a fused form on a domain where it is on: the step's own function says it.

    Along the coordinate surfaces (diff_opt = 1) the mixing's one fused form is the one with the sixth-order filter in it,
    and that filter has none for a slope limit, the NOAA form or nudging."""
    from types import SimpleNamespace

    from gpuwm.core import dycore

    return (part == "ARWEN_PLUS_MIXING" and cfg.diff_opt == 1
            and not dycore._filter_mass(SimpleNamespace(p=SimpleNamespace(size=1)), cfg))


@contextlib.contextmanager
def ordinary_steps(cfg):
    """The fused steps that a forecast with ``cfg`` takes and the steps in here did not.  One that the settings themselves
    rule out is none of them: the forecast goes without it too.

    THE BREAKAGE THIS PREVENTS (30 Dec 2026): the small domain had no map factors, so a recording took the ordinary slow
    tendencies and small steps, and every forecast that used the list the fused ones."""
    from gpuwm.core import arwen_plus, regional_speed
    from tilestream import suite_gate

    found, before = [], dict(regional_speed._SLOW_PATHS)
    regional_speed._SLOW_PATHS.clear()
    try:
        with suite_gate.fused_launches() as seen:
            yield found
        gave = {part.split(" ")[0] for part, _ in regional_speed._SLOW_PATHS}
        found += [f"{part}: {why}" for part, why in regional_speed._SLOW_PATHS
                  if why.startswith(OF_THE_DOMAIN) and (cfg.map_proj or why != "no map factors")]
        found += [f"{part}: no launch, and no reason given" for part in sorted(suite_gate.FUSED)
                  if arwen_plus.on(part, cfg) and part not in seen | gave and not _settings_rule_out(part, cfg)]
    finally:
        regional_speed._SLOW_PATHS.update(before)


def record(cfg, *, steps=60, say=print, room=None) -> dict:
    """Step a small domain with the suite of ``cfg`` and record every kind of step it takes, within ``room`` of the card."""
    small = as_settled(cfg, recording_config(cfg))
    with ordinary_steps(small) as ordinary:
        row = _record(cfg, small, steps=steps, say=say, room=room)
    return {**row, "ordinary": ordinary}


def _record(cfg, small, *, steps, say, room) -> dict:
    from gpuwm.core import streaming
    from tilestream import harness, transfer_probe

    began = time.perf_counter()
    start = None
    if "day" in wanted_kinds(small):
        from datetime import datetime, timedelta, timezone
        start = datetime(2011, 4, 28, tzinfo=timezone.utc) - timedelta(seconds=(DAY_STEP - 1) * float(small.dt))
    state = mixed_state(small, start)
    take = streaming.streamed_store_inventory()
    kinds, done, sizes, wanted, handed = {}, 0, None, wanted_kinds(small), set()
    epoch = float(getattr(state, "domain_start_offset", 0.0) or 0.0)
    if "plumes" in wanted:      # once in so many whole minutes, which are many short steps
        steps = max(steps, int(4 * 60 * small.plumerisefire_frq / small.dt))
    for number in range(3, steps + 1):
        if wanted == set(kinds):
            break
        harness.run_steps(state, small, number - 1 - done)
        if room is not None:
            room.stepped()
        done = number - 1
        flashes = None
        if _lightning_held(small):
            from gpuwm.core.lightning import host_clock
            flashes = float(host_clock(state)["activation"])
        due = due_schemes(small, state.elapsed_seconds, epoch, float(state.physics.radt_minutes),
                          float(getattr(state.physics, "cudt_minutes", 0.0) or 0.0),
                          began=getattr(state.physics, "tmn_start_time", None),
                          chem=getattr(getattr(state, "chem", None), "table", None), flashes=flashes)
        for refl in (False, True) if _takes_refl(small) else (False,):
            name = kind(due | ({"refl"} if refl else set()))
            if name in kinds or name not in wanted:
                continue
            probe = transfer_probe.Probe(state, small, take, {"refl_10cm_due": True} if refl else {})
            for scheme in ("radiation", "cumulus"):
                if (scheme in probe.ran) != (scheme in due):
                    raise RuntimeError(f"step {number} is taken for a step of the kind {name}, but "
                                       f"{scheme} {'ran' if scheme in probe.ran else 'did not run'}")
            # Field by field only where it pays: in the frequent kinds of step.
            # A rare one proves what the frequent one leaves behind, and moves the rest.
            first = kinds.get("ordinary") or next(iter(kinds.values()), None)
            row = probe.classify(guess=first, search=first is None or name == "cumulus")
            sizes = row.pop("bytes")
            kinds[name] = {k: row[k] for k in ("unread", "untouched", "own", "unchanged")}
            total = sum(sizes.values())
            up = 1 - sum(sizes[k] for k in row["unread"] + row["untouched"]) / total
            say(f"step {number:3d} {name:24s} needs {100 * up:4.1f} percent of the bytes up, "
                f"changes {100 * (1 - sum(sizes[k] for k in row['unchanged']) / total):4.1f}; "
                f"{probe.runs} runs, {time.perf_counter() - began:.0f} s", flush=True)
            handed |= handed_rates(state.physics, sizes, cumulus="cumulus" in name.split("+"))
            probe.restore()
    if wanted != set(kinds):
        raise RuntimeError(f"no step of the kind {sorted(wanted - set(kinds))} in {steps} steps")
    key = suite_key(cfg)
    return {"schema": SCHEMA, "suite": key, "key": _digest(key), "program": program(), "nz": int(cfg.nz),
            "forms": [form(cfg)],
            "carriers": {k: n / (NX * NY) for k, n in sizes.items()}, "kinds": kinds,
            "handed": sorted(handed),
            # What tilestream.packed_records makes the record anew of, for another version of the engine.
            "held": held(),
            "config": {f.name: _plain(getattr(cfg, f.name)) for f in dataclasses.fields(cfg)}}


# --------------------------------------------------------------- keeping records

#: The records of the default suites, which come with the program (tilestream/packed_records.py).
PACKED = pathlib.Path(__file__).with_name("step_records")


def _folders():
    """Where this machine keeps its records, and the ones that came with the program."""
    own = os.environ.get(FOLDER_ENV, "").strip()
    cache = pathlib.Path(os.environ.get("XDG_CACHE_HOME") or pathlib.Path.home() / ".cache")
    return [pathlib.Path(own) if own else cache / "gpuwm" / "step_records", PACKED]


#: The two halves of a record that serves every card (:func:`serves`): made with every fast part of the engine that a
#: card can open, and with none, on a card without the launches of the newest generation.
EVERY_CARD = ("every fast part", "no fast part")
#: What tilestream.packed_records says this process records for: one of :data:`EVERY_CARD`.
_declared = None


def role(cfg) -> str:
    """A main domain, a nest inside a running forecast and a downscale child launch different forms of some steps."""
    from gpuwm.core import arwen_plus, les_fast
    return "nest" if les_fast.inner_nest(cfg) else "child" if arwen_plus._OFFLINE_CHILD.get()[0] else "domain"


def form(cfg):
    """Which forms of its kernels ``cfg`` runs here, as words: its role, and the card's generation and compiler, which
    open the fast parts (gpuwm/core/storm_platform.py).  None without a card."""
    from gpuwm.core.preflight import live_device_local_memory_profile
    profile = live_device_local_memory_profile()
    if profile is None:
        return None
    return f"{role(cfg)}, " + (_declared or f"{profile.backend} " + "/".join(profile.compile_platform or ("unknown",)))


def serves(row, cfg, card=None) -> bool:
    """Whether the record ``row`` holds for the kernels that ``cfg`` launches on this card.

    THE BREAKAGE THIS PREVENTS: two forms of a kernel give the same numbers and need not read the same fields.  A list
    made on an RTX 50 left out, on another card, a field that the form of that card reads.  A record holds for the forms it
    was made with; one joined from both halves of :data:`EVERY_CARD` leaves out only what neither touches, and holds for
    every card.  A plan made without a card takes any.  ``card``: another one than this, "cuda 89/12.9.86"."""
    forms, here = set(row.get("forms") or ()), f"{role(cfg)}, {card}" if card else form(cfg)
    return here is None or here in forms or {f"{role(cfg)}, {half}" for half in EVERY_CARD} <= forms


def serves_cards(row, cfg, devices):
    """Check each target's architecture, without assuming card zero's profile."""
    import cupy as cp

    from gpuwm.core.preflight import local_memory_profile_from_device
    for dev in set(devices):
        with cp.cuda.Device(dev):
            profile = local_memory_profile_from_device(cp, device_id=dev)
            card = f"{profile.backend} " + "/".join(profile.compile_platform or ("unknown",))
            if not serves(row, cfg, card=card):
                return False
    return True


def joined(one, other):
    """The record of one suite that holds wherever ``one`` or ``other`` does: a field stays behind only if both allow it."""
    if any(one[k] != other[k] for k in ("schema", "key", "program")):
        raise ValueError("records of two suites or two versions of the program")
    other = at_levels(other, one["nz"])
    both = lambda kind, part: sorted(set(one["kinds"][kind][part]) & set(other["kinds"][kind][part]))
    return {**one, "forms": sorted({*one["forms"], *other["forms"]}),
            "carriers": {**other["carriers"], **one["carriers"]}, "handed": sorted({*one["handed"], *other["handed"]}),
            "kinds": {kind: {part: both(kind, part) for part in one["kinds"][kind]}
                      for kind in one["kinds"].keys() & other["kinds"].keys()}}


def at_levels(row, nz):
    """``row`` with the bytes of its carriers for a domain of ``nz`` levels; the record is of ``row["nz"]``."""
    made = int(row.get("nz", nz))
    if made == int(nz):
        return row
    bytes_at = {4.0 * made: 4.0 * nz, 4.0 * (made + 1): 4.0 * (nz + 1)}
    sizes = {}
    for name, size in row["carriers"].items():
        # A staggered field has a row or a column more, so its bytes for each column are a little above the round number.
        level = max((k for k in bytes_at if k <= size < k * (1 + 1 / NX) * (1 + 1 / NY) + 1e-9), default=None)
        sizes[name] = size if level is None else size * bytes_at[level] / level
    return {**row, "carriers": sizes}


#: What a run waits for a recording: 7 to 31 s were measured on a quiet computer and 52 s on a loaded one, with the
#: kernels at hand.  Without them it took 180 s once.
SECONDS = 60.0
#: What a run waits for a recording that began beside its preparation (:func:`begin_where_it_pays`): 0 to 30 s measured.
SECONDS_BESIDE = 30.0
#: After this many seconds a recording is given up.
LONGEST = 600.0


def seconds_saved(steps, store_bytes, bus=25e9) -> float:
    """What the lists save over ``steps`` steps of a domain with ``store_bytes`` of fields.

    A recorded suite leaves about two fifths of the store behind each way."""
    return steps * 0.8 * store_bytes / bus


def pays(steps, store_bytes, seconds=SECONDS) -> bool:
    """Whether the copies that a record saves over ``steps`` steps are worth making it.  A later run finds it made."""
    return seconds_saved(steps, store_bytes) > seconds


def _gain(cfg, store_bytes):
    """``(steps, seconds)`` of one domain, counted in its own steps: a nest takes several in one of its parent's."""
    steps = float(cfg.run_seconds or 0.0) / float(cfg.dt)
    return steps, seconds_saved(steps, store_bytes)


def _failure(cfg, reason=None):
    """Remember a failed recording until the run ends, under the same key as its lists."""
    from gpuwm.core.sea_windows import without_updates
    from gpuwm.core.streaming import recording_failures
    failures = recording_failures()
    if failures is None or (not failures and reason is None):
        return reason
    key = _digest(suite_key(without_updates(cfg)))
    if reason is not None:
        failures[key] = reason
    return failures.get(key)


def why_not(cfg, decision, store_bytes, seconds=SECONDS, beside=0.0):
    """Why a run in tiles goes without the record it does not have, or None where it should make one.

    ``beside``: the seconds that other domains of the run save with the same record."""
    from gpuwm.core.streaming import host_duplex_enabled
    from tilestream.whole_values import without_lists
    if switched_off():
        return f"{OFF_ENV}=0"
    failed = _failure(cfg)
    if failed:
        return failed
    if without_lists(cfg):
        return without_lists(cfg)
    if not (cfg.specified or cfg.nested) or cfg.open_x or cfg.open_y:
        return "the lists are made for domains with given edges, not for open or periodic ones"
    # One buffer has nothing to hide its copies behind and three do not overlap them, so a list saves them no less.
    pair = decision if decision.nbuffers == 2 else dataclasses.replace(decision, nbuffers=2)
    if not host_duplex_enabled(cfg, pair):
        return "the lists require fast steps with overlapped host transfers"
    steps, gain = _gain(cfg, store_bytes)
    if gain + beside > seconds:
        return None
    return (f"no list came with the program for this physics, and a run of {steps:.0f} steps is too short to record one: "
            f"it would save {gain + beside:.0f} s and the recording takes about {seconds:.0f}")


def wanted(cfg, decision, store_bytes, seconds=SECONDS, beside=0.0) -> bool:
    """Whether a run in tiles out of host memory should make the record it does not have."""
    return why_not(cfg, decision, store_bytes, seconds, beside) is None


def card_limit(decisions):
    """The bytes of the card that the plan of a run may use: the user's limit or what is free, None where none says."""
    given = [int(d.budget_bytes) for d in (decisions or {}).values() if getattr(d, "budget_bytes", None)]
    return max(given, default=None)


def missing(domains, decisions, seconds=SECONDS):
    """The configurations whose record is worth making for this run, the one that saves most first, each suite once.

    A nest and its parent, or two nests, that run the same suite share one record, so what it saves them is added up."""
    asked = {}
    for domain in domains:
        cfg = getattr(domain, "run", domain)
        decision = (decisions or {}).get(int(domain.grid_id))
        if decision is None or not (cfg.mp_physics or cfg.bl_pbl_physics or cfg.ra_physics) or any(known(cfg)):
            continue
        size = int((decision.detail or {}).get("host_claim_bytes") or 0)
        if (not size and decision.stream and decision.store == "host" and decision.write_mode == "ring"
                and decision.tile_nx and decision.tile_ny):
            # Before admission a pinned layout may carry the geometry
            # alone. Recording after building the store can exhaust VRAM.
            from gpuwm.core.streaming import pinned_host_claim_bytes
            size = pinned_host_claim_bytes(cfg, decision)
        asked.setdefault(_digest(suite_key(cfg)), []).append((_gain(cfg, size)[1], cfg, decision, size))
    out = []
    for rows in asked.values():
        total = sum(row[0] for row in rows)
        fits = next((row for row in rows if wanted(*row[1:], seconds=seconds, beside=total - row[0])), None)
        if fits is not None:
            out.append((total, fits[1]))
    return [cfg for _, cfg in sorted(out, key=lambda row: -row[0])]


def known(cfg):
    """``(the suite's own row, its record)``, None where there is none."""
    from tilestream.suite_transfers import suite_for
    from tilestream.thompson_transfers import eligible
    return suite_for(cfg) or (True if eligible(cfg) else None), find(cfg)[0]


#: The recording that runs now: its process, its folder, the file of what it says, when it began and its suite.
_running = None


def begin(cfg, limit=None):
    """Record the suite of ``cfg`` in a process of its own, beside what this one does next.  :func:`finish` waits for it.

    ``limit``: the bytes of the card this run may take.  The recording keeps within them, or ends and says so."""
    global _running
    import atexit
    from gpuwm.core.sea_windows import without_updates
    cfg = without_updates(cfg)
    import pickle
    import subprocess
    import tempfile

    finish()
    folder = tempfile.TemporaryDirectory()
    path = pathlib.Path(folder.name) / "run.pkl"
    path.write_bytes(pickle.dumps((cfg, limit, role(cfg) == "child", held())))
    said = open(path.with_suffix(".txt"), "w+", encoding="utf-8", errors="replace")
    # With -m Python looks for every module in the folder it is started in first: a random.py of the user's there ended the
    # recording.  So that folder is left out, unless this process looks there itself.
    apart = [] if {"", os.getcwd()} & set(sys.path) else ["-P"]
    _running = (subprocess.Popen([sys.executable, *apart, "-m", "tilestream.step_record", "--run", str(path)],
                                 # Unbuffered, so that the last line of the file is the last thing said: the reason of a stop.
                                 env={**os.environ, "PYTHONUNBUFFERED": "1"},
                                 stdin=subprocess.DEVNULL, stdout=said, stderr=said), folder, said, time.monotonic(), cfg)
    atexit.unregister(stop)
    atexit.register(stop)


def finish():
    """Wait for the recording that runs, if any.  Why it made no record, or None."""
    global _running
    import subprocess

    if _running is None:
        return None
    process, folder, said, began, cfg = _running
    try:
        code = process.wait(timeout=max(1.0, LONGEST - (time.monotonic() - began)))
        said.seek(0)
        last = ([line for line in said.read().splitlines() if line.strip()] or ["no message"])[-1]
        return _failure(cfg, f"the recording failed: {last.strip()[:300]}") if code else None
    except subprocess.TimeoutExpired:
        return _failure(cfg, f"the recording did not finish in {LONGEST:.0f} s")
    finally:
        stop()


def stop():
    """End the recording that runs, if any, and remove what it wrote for this process."""
    global _running
    if _running is None:
        return
    (process, folder, said, _, _), _running = _running, None
    if process.poll() is None:
        process.kill()
        process.wait()
    said.close()
    folder.cleanup()


def make(cfg, limit=None):
    """Record the suite of ``cfg`` within ``limit`` bytes of the card and wait for it.  ``(record, why not)``."""
    finish()
    row, _ = find(cfg)
    if row is not None:
        return row, None
    why = _failure(cfg)
    if why:
        return None, why
    print("tiles: recording once which fields this physics suite needs in each step "
          "(one or two minutes; kept for later runs)", file=sys.stderr, flush=True)
    try:
        begin(cfg, limit)
    except OSError as error:
        return None, _failure(cfg, f"the recording did not start: {type(error).__name__}: {error}")
    why = finish()
    return (None, why) if why else find(cfg)


def begin_where_it_pays(domains, decisions) -> bool:
    """Start the recording that saves the domains in ``decisions`` most, where one of them runs in tiles without lists.

    For a door whose preparation leaves the card free: the recording runs beside it, so the run waits only for what is
    left of it.  Whether one began."""
    for cfg in missing(domains, decisions, SECONDS_BESIDE)[:1]:
        try:
            begin(cfg, card_limit(decisions))
        except OSError as error:
            print(f"tiles: the recording did not start: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
            return False
        print("tiles: recording once which fields this physics suite needs in each step, beside the preparation "
              "(kept for later runs)", file=sys.stderr, flush=True)
        return True
    return False


def save(row, folder=None):
    folder = pathlib.Path(folder or _folders()[0])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{row['key'][:20]}.json"
    # A folder that two cards use, and a suite of a main domain and its nest, keep one record for both.
    with contextlib.suppress(OSError, ValueError, KeyError):
        old = json.loads(path.read_text())
        if old["kinds"].keys() == row["kinds"].keys():
            row = joined(row, old)
    part = path.with_suffix(f".{os.getpid()}.part")
    part.write_text(json.dumps(row, indent=0, sort_keys=True))
    os.replace(part, path)
    return path


class TooFew(MemoryError):
    """The card memory that a run may take is too little for a recording."""


class Room:
    """What a recording may take of the card: ``limit`` bytes, the user's or the plan's, and never more than is free.

    THE BREAKAGE THIS PREVENTS: a run that was given 4 GiB of a shared card recorded in 5.  Beside its arrays a process
    holds its context and the stack of its kernels.  The driver takes the stack at the first launch, and its price is
    two to three times too high for a small domain, so it is read off the card after the steps and the arrays get what
    it leaves.  Another process may take memory at that moment, so the price bounds what is read.  The windows of the
    run launch the same kernels, so the stack alone always fits the plan."""

    def __init__(self, cfg, limit=None):
        from types import SimpleNamespace

        import cupy as cp
        from gpuwm.core import preflight

        self.pool, self.read = cp.get_default_memory_pool(), lambda: cp.cuda.runtime.memGetInfo()[0]
        profile = preflight.live_device_local_memory_profile()
        context = int(getattr(profile, "cuda_context_bytes", 0) or 0)
        alone = SimpleNamespace(domains=(SimpleNamespace(run=cfg, grid_id=1),), vertical=SimpleNamespace(p_top=5000.0))
        try:
            self.most = preflight.non_pool_device_bytes(alone, profile=profile) - context
        except Exception:  # noqa: BLE001 - a suite without a price: what is read stands
            self.most = None
        self.free = self.read()
        self.bytes = min(int(limit or self.free + context) - context, self.free)
        self.left(0)

    def left(self, stack):
        room = self.bytes - stack
        if room <= self.pool.total_bytes():
            raise TooFew
        self.pool.set_limit(size=room)

    def stepped(self):
        """After a step: the arrays get what the stack leaves."""
        stack = max(0, self.free - self.read() - self.pool.total_bytes())
        self.left(stack if self.most is None else min(stack, self.most))


def switched_off() -> bool:
    return os.environ.get(OFF_ENV, "").strip() == "0"


def _flat(key, head=""):
    if not isinstance(key, dict):
        return {head: key}
    return {name: value for part, inner in key.items() for name, value in _flat(inner, f"{head}.{part}" if head else part).items()}


def _nearest(asked):
    """What sets the record that comes nearest apart from the suite asked for, or an empty text."""
    asked, best = _flat(asked), None
    for folder in _folders():
        for path in sorted(folder.glob("*.json")):
            try:
                held = _flat(json.loads(path.read_text())["suite"])
            except (OSError, ValueError, KeyError):
                continue
            apart = [f"{name} is {asked.get(name)} here and {held.get(name)} there"
                     for name in sorted(asked.keys() | held.keys()) if asked.get(name) != held.get(name)]
            if best is None or len(apart) < len(best):
                best = apart
    return "" if not best or len(best) > 6 else "; the nearest one differs in: " + ", ".join(best)


def find(cfg):
    """``(record, why not)`` for a run of ``cfg``: exactly one of the two is None."""
    from gpuwm.core.sea_windows import without_updates
    cfg = without_updates(cfg)      # a sea temperature update adds fields that always travel, it is not another suite
    if switched_off():
        return None, f"{OFF_ENV}=0"
    from tilestream.whole_values import without_lists
    if without_lists(cfg):
        return None, without_lists(cfg)
    if not (cfg.specified or cfg.nested) or cfg.open_x or cfg.open_y:
        return None, "the lists are made for domains with given edges, not for open or periodic ones"
    suite = suite_key(cfg)
    why = None
    for folder in _folders():
        row, reason = _in_folder(folder, cfg, _digest(suite))
        if row is not None:
            return at_levels(row, cfg.nz), None
        why = reason or why
    return None, why or "no record of this physics suite and these switches" + _nearest(suite)


def _in_folder(folder, cfg, key, anywhere=False):
    """``(record, why not)`` of one folder; both None where it holds no file for ``key``.  ``anywhere``: for any card."""
    path = folder / f"{key[:20]}.json"
    if not path.is_file():
        return None, None
    row = json.loads(path.read_text())
    if row.get("schema") != SCHEMA or row.get("key") != key:
        return None, "the record found is for other switches"
    if row.get("program") != program():
        return None, "the record of this suite was made with another version of the program"
    if not anywhere and not serves(row, cfg):
        return None, f"the record of this suite was made for {' and '.join(row.get('forms') or ['another card'])}, and this is {form(cfg)}"
    lacks = wanted_kinds(cfg) - set(row["kinds"])
    return (None, "the record lacks a kind of step of this run: " + ", ".join(sorted(lacks))) if lacks else (row, None)


def packed(cfg):
    """The valid record for ``cfg`` that came with the program, or None."""
    return _in_folder(PACKED, cfg, _digest(suite_key(cfg)))[0]


def configs(path):
    """The run configurations of every domain in an experiment file.  This process settles on the steps of its run."""
    from gpuwm.core import arwen_plus
    from gpuwm.core.sea_windows import without_updates
    from gpuwm.experiment import load_experiment

    experiment = load_experiment(path)
    if arwen_plus._word(arwen_plus.ENV) is not False and not arwen_plus.asked():
        hold((None, ()))        # what an experiment before this one settled on
    arwen_plus.validate_experiment(experiment)
    return [without_updates(d.run if hasattr(d, "run") else d) for d in experiment.domains]


def main(argv=None):
    import warnings

    warnings.simplefilter("ignore")
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__[__doc__.index("    python -m"):].rstrip(), file=sys.stdout if args else sys.stderr)
        return 0 if args else 2
    if args[:1] == ["--run"]:
        import pickle

        import cupy as cp
        from gpuwm.core import arwen_plus
        cfg, limit, child, settled = pickle.loads(pathlib.Path(args[1]).read_bytes())
        hold(settled)
        try:
            with arwen_plus.offline_child_scope() if child else contextlib.nullcontext():
                if child:
                    arwen_plus.settle_child(cfg)
                save(record(cfg, room=Room(cfg, limit)))
        except (TooFew, cp.cuda.memory.OutOfMemoryError):
            may = "of free card memory" if limit is None else "of the card that this run may take"
            raise SystemExit(f"it needs more than the {(limit or cp.cuda.runtime.memGetInfo()[0]) / 2**30:.1f} GiB {may}") from None
        return 0
    # THE BREAKAGE THIS PREVENTS (30 Dec 2026): a record made here was for the arithmetic outside a forecast's door, without
    # the fast numerics and without the fused steps, so no run found the record that its user had waited for.
    from gpuwm.core import regional_speed
    regional_speed.door()
    door = contextlib.nullcontext
    if args[:1] == ["--suite"]:
        from tilestream import suite_gate
        jobs, door = ((n, suite_gate.suite_config(n)) for n in args[1:]), suite_gate.through_the_door
    else:       # one file after the other: each settles for itself which fused steps its run takes
        jobs = ((p, c) for p in args for c in configs(p))
    done, lost = set(), 0
    for name, cfg in jobs:
        with door(cfg):
            key = _digest(suite_key(cfg))
            if key in done:
                continue
            done.add(key)
            print("RECORD", name, flush=True)
            print("RECORDED", name, save(record(cfg)), flush=True)
            why = find(cfg)[1]
            if why:
                lost += 1
                print("NO RUN TAKES IT:", why, flush=True)
    return 1 if lost else 0


if __name__ == "__main__":
    raise SystemExit(main())
