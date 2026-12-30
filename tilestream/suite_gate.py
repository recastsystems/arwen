"""Every physics suite in tiles on the overlapped path, against one card's words.

Two small domains per suite.  ``wrap`` is periodic and drives the sweep itself:
host store, two buffers whose copies overlap the computing, one shared set of
work arrays that is filled with NaN between two windows, so a scheme that keeps
something there fails here and not in a forecast.  ``forced`` has tabulated
boundaries and takes the road of a forecast (``standalone_domain_builder``),
with whatever copies it leaves out.  Run suites by name::

    python -m tilestream.suite_gate --list
    python -m tilestream.suite_gate mp8 pbl1 cu3
    python -m tilestream.suite_gate --edges forced mp8
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone

import numpy as np

NX, NY, NZ = 96, 80, int(os.environ.get("GATE_LEVELS", "49"))    # GATE_LEVELS=150: every scheme in a deep column

BASE = dict(moist=True, ztop=20000.0, km_opt=4, mp_physics=8, sf_sfclay_physics=5,
            bl_pbl_physics=5, bldt=0.0, sf_surface_physics=3, num_soil_layers=9,
            ra_sw_physics=4, ra_lw_physics=4, radt_minutes=0.15)


LEGACY = dict(ra_rrtmg_variant="rrtmg_legacy", wrf_rrtmg_compatibility="wrf-rrtmg-4-4-legacy-v1")


_AEROSOL_FILE = dict(aer_aod550_opt=2, aer_angexp_opt=2, aer_ssa_opt=2, aer_asy_opt=2, aer_auxinput15="suite gate")


def _noah(**kw):
    return dict(BASE, sf_sfclay_physics=1, bl_pbl_physics=1, sf_surface_physics=2,
                num_soil_layers=4, **kw)


def _farm(scheme, **kw):
    """Turbines over the seams of the windows; :func:`settings` writes their table when the suite runs."""
    if scheme == "fitch_legacy":
        # Two farms of the ideal layout: rows of turbines through the middle of the domain.
        return dict(windturbines_spec="ideal", td_turbgridid=1, td_ewfx=30, td_ewfy=20, td_pwfx=33, td_pwfy=30, **kw)
    return dict(wind_farm_scheme=scheme, wind_farm_table="suite gate", **kw)


#: The south-west corner of the gate's map, for the suites that need one.
CORNER = dict(lat=40.0, lon=-97.0)


def _points(count=300):
    """Points through every seam, some leaving; none by the last half cell in x or y, which native WRF leaves undefined."""
    spread = np.random.default_rng(4).uniform([-0.004, -0.004, 400.0], [0.34, 0.53, 9000.0], (count, 3))
    spread[:6, :2] = [[.18, .28], [.18, .29], [.179, .281], [.001, .1], [.1, .001], [.335, .525]]
    names = "dyn_name = 'p','T','z','u','v','w', traj_def%hyd_name = 'QVAPOR','QCLOUD', traj_def%msc_name = 'P','U','W','PH'"
    rows = "".join(f" traj_type({n})%lat = {CORNER['lat'] + a:.6f}, traj_type({n})%lon = {CORNER['lon'] + b:.6f}, "
                   f"traj_type({n})%lev = {z:.1f}, traj_type({n})%is_stationary = {'.true.' if n % 11 == 0 else '.false.'},\n"
                   for n, (a, b, z) in enumerate(spread, 1))
    return f"&traj_default traj_def%{names} /\n&traj_spec\n{rows}/\n"


def _sea(solvers=("waves",), feedback=True, steps=3, backend="curvilinear"):
    """A coupled ocean under the domain, which moves every ``steps`` steps; :func:`_with_sea` prepares it."""
    return dict(ocean_config=json.dumps(dict(solvers=solvers, feedback=feedback, steps=steps, backend=backend)))


def write_sea(folder, *, latitude, longitude, water, dx, cosalpha=None, sinalpha=None, coarsening=1, solvers=("waves",),
              feedback=True, interval=60.0, spectral=(16, 12), backend="curvilinear", depth=None):
    """The sea under a made-up domain as ``rw_ocean`` prepares one, and its settings: the path of ``ocean.toml``."""
    import hashlib
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ny, nx = water.shape
    turn = [np.ones((ny, nx)) if cosalpha is None else cosalpha, np.zeros((ny, nx)) if sinalpha is None else sinalpha]
    cells = lambda plane: np.add.reduceat(np.add.reduceat(
        np.asarray(plane, np.float64), np.arange(0, ny, coarsening), 0), np.arange(0, nx, coarsening), 1)
    mean = lambda plane: cells(plane) / cells(np.ones((ny, nx)))
    turn = [mean(plane) for plane in turn]
    wet = mean(water) > 0.5
    wy, wx = wet.shape
    y, x = np.mgrid[:wy, :wx]
    depth = np.where(wet, 25.0 + 15.0 * np.sin(x / 7.0) * np.cos(y / 5.0) if depth is None else mean(depth), 0.0)
    shore = np.zeros_like(wet)
    shore[1:] |= ~wet[:-1]
    shore[:-1] |= ~wet[1:]
    shore[:, 1:] |= ~wet[:, :-1]
    shore[:, :-1] |= ~wet[:, 1:]
    planes = dict(latitude=mean(latitude), longitude=mean(longitude), cosalpha=turn[0] / np.hypot(*turn),
                  sinalpha=turn[1] / np.hypot(*turn), elevation=np.where(wet, -depth, 2.0), depth=depth, wet=wet,
                  coastal=wet & shore)
    rows = {}
    for name, plane in planes.items():
        words = np.ascontiguousarray(plane, np.float32).tobytes()
        (folder / f"{name}.f32").write_bytes(words)
        rows[name] = dict(path=f"{name}.f32", shape=[wy, wx], sha256=hashlib.sha256(words).hexdigest())
    (folder / "manifest.json").write_text(json.dumps(dict(
        schema="gpuwm.ocean.prepared/v1", nx=wx, ny=wy, dx=dx * coarsening, dy=dx * coarsening, datum="mean sea level",
        arrays=rows)))
    waves = "" if "waves" not in solvers else (
        f'[ocean.options.waves]\nbackend = "{backend}"\n'
        f"[ocean.options.waves.spectral]\nfrequencies = {spectral[0]}\ndirections = {spectral[1]}\nratio = 1.2\n")
    path = folder / "ocean.toml"
    path.write_text(f'[ocean]\nprepared = "."\nsolvers = {json.dumps(list(solvers))}\ninterval_seconds = {interval}\n'
                    f"coarsening = {coarsening}\nroughness_feedback = {'true' if feedback else 'false'}\n{waves}")
    return str(path)


def aerosol_file():
    """WRF's auxinput15 on the gate's domain: four planes that differ in every column."""
    import tempfile
    from pathlib import Path

    from scipy.io import netcdf_file
    path = Path(tempfile.mkdtemp(prefix="suite-aerosol-")) / "auxinput15_d01.nc"
    y, x = np.mgrid[:NY, :NX]
    wave = np.sin(x / 7.0) * np.cos(y / 5.0)
    with netcdf_file(path, "w") as file:
        file.createDimension("south_north", NY)
        file.createDimension("west_east", NX)
        for name, value in dict(AOD5502D=0.3 + 0.2 * wave, ANGEXP2D=1.2 + 0.4 * wave, AERSSA2D=0.9 + 0.05 * wave,
                                AERASY2D=0.7 + 0.1 * wave).items():
            file.createVariable(name, "f4", ("south_north", "west_east"))[:] = value.astype(np.float32)
    return path


def _with_sea(kw):
    """The configuration of a suite with the sea it asks for written now."""
    if kw.get("aer_auxinput15") == "suite gate":
        kw = dict(kw, aer_auxinput15=str(aerosol_file()))
    import tempfile

    from tilestream import harness, step_record

    if not kw.get("ocean_config"):
        return kw
    kw = dict(kw)
    asked = json.loads(kw.pop("ocean_config"))
    cfg = harness.make_config(NX, NY, NZ, **kw)
    ground = step_record.mixed_surface(cfg)
    return dict(kw, ocean_config=write_sea(
        tempfile.mkdtemp(prefix="suite-sea-"), latitude=ground["radiation_latitude"], longitude=ground["radiation_longitude"],
        water=ground["xland"] > 1.5, dx=float(cfg.dx), solvers=asked["solvers"], feedback=asked["feedback"],
        interval=asked["steps"] * float(cfg.dt), backend=asked["backend"]))


def follow_points(state, cfg, folder):
    """The points of a run from a wrfinput file, on the gate's made-up map."""
    from datetime import datetime, timedelta
    from types import SimpleNamespace

    from gpuwm.core.trajectory import Trajectories

    file = SimpleNamespace(raw=dict(XLAT=np.array([[CORNER["lat"]]]), XLONG=np.array([[CORNER["lon"]]])), global_attributes=dict(
        MAP_PROJ=1, TRUELAT1=40.0, TRUELAT2=40.0, STAND_LON=-97.0))
    began = datetime(2026, 6, 1, 18)
    held = Trajectories(state, cfg, file, start_time=began, end_time=began + timedelta(hours=6), domain_id=1,
                        output_directory=folder)
    state._trajectory = held
    held.cold_start()
    return held


def settings(name):
    """The configuration of a suite; a wind farm's table is written now."""
    kw = dict(SUITES.get(name) or FORCED[name])
    if os.environ.get("GATE_DT"):           # thin layers of a deep column take a shorter step
        kw.setdefault("dt", float(os.environ["GATE_DT"]))
    if kw.get("wind_farm_table") != "suite gate":
        return kw
    return dict(kw, wind_farm_table=str(farm_table(kw["wind_farm_scheme"], wrf=kw.get("windfarm_ij") == 1)))


def farm_table(scheme, *, wrf):
    """A file of turbines on the gate's domain: WRF's own files (``windfarm_ij`` 1) or gpuwm's."""
    import tempfile
    from pathlib import Path

    folder = Path(tempfile.mkdtemp(prefix="suite-farm-"))
    # Several on one cell, a crowd over every seam of 4 and 6 windows, and some alone.
    cells = [(x + dx, y + dy) for x in (32, 48, 64) for y in (40,) for dx in (-9, -2, -1, 0, 1, 7) for dy in (-3, -1, 0, 2)]
    cells += [(48, 40), (48, 40), (12, 11), (83, 66), (70, 12), (20, 61), (47, 39)]
    if wrf:          # native WRF files: MAV in metres from the first, Fitch by index
        curve = "".join(f"{v:.1f} {0.8 if v < 12 else 0.4:.3f} {min(3000.0, 8.0 * v ** 2.4):.1f}\n" for v in range(3, 26))
        (folder / "wind-turbine-1.tbl").write_text("23\n150. 120. 0.05 3.0\n" + curve)
        mav = scheme == "mav"
        table = folder / ("windturbines-xy.txt" if mav else "windturbines-ij.txt")
        table.write_text("".join(f"{(x - 48) * 500.0} {(y - 40) * 500.0} 1 1\n" if mav else f"{x + 1} {y + 1} 1\n"
                                 for x, y in cells))
    else:
        table = folder / "turbines.json"
        blade = [[r, 3.5 - 2.5 * r, 12.0 * (1 - r), 0] for r in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)]
        polar = [[-180.0, 0.0, 0.1], [-10.0, -0.8, 0.02], [0.0, 0.3, 0.01], [12.0, 1.4, 0.02], [180.0, 0.0, 0.1]]
        kind = dict(curve=[[0, .05, .0, 0, 0], [3, .8, .3, 8, 0], [12, .8, .4, 14, 0], [25, .2, .1, 14, 20], [30, .05, .0, 0, 90]],
                    blades=3, blade=blade, polars=[polar])
        table.write_text(json.dumps(dict(schema="gpuwm-wind-farm.v1", types={"gate": kind}, turbines=[
            dict(id=f"t{n}", farm_id=f"farm{n % 3}", type="gate", grid_x=x + 0.25 * (n % 3), grid_y=y - 0.2 * (n % 2),
                 hub_height_m=150.0 + n % 4, rotor_diameter_m=120.0) for n, (x, y) in enumerate(cells)])))
    return table


#: ``{name: configuration}``.  One selector at a time on two common suites.
SUITES = {
    **{f"mp{n}": dict(BASE, mp_physics=n) for n in (
        1, 3, 4, 5, 6, 8, 9, 10, 11, 14, 15, 16, 18, 24, 26, 28, 29,
        38, 40, 50, 51, 52, 55, 97, 106, 900)},
    "mp11": dict(BASE, mp_physics=11, p_surf=85000.0),      # step_record.HIGH_GROUND
    # These hand RTE+RRTMGP no radii, or none for the made-up clouds of the gate.
    **{f"mp{n}": dict(BASE, mp_physics=n, **LEGACY) for n in (2, 7, 13, 27, 53, 56, 95, 96)},
    # The fast bin scheme heats the made-up clouds by more than 3 K in a step of 3 s, or of 1 s, and stops there.
    "mp30": dict(BASE, mp_physics=30, dt=0.5, **LEGACY),
    **{f"pbl{n}": dict(_noah(), bl_pbl_physics=n) for n in (0, 1, 7, 8, 9, 11, 12, 16, 17, 99, 901)},
    "pbl2": dict(_noah(), bl_pbl_physics=2, sf_sfclay_physics=2),
    "pbl3": dict(_noah(), bl_pbl_physics=3, sf_sfclay_physics=3),
    "pbl4": dict(_noah(), bl_pbl_physics=4, sf_sfclay_physics=4),
    "pbl10": dict(_noah(), bl_pbl_physics=10, sf_sfclay_physics=10),
    "mynn-gsd41": dict(BASE, bl_mynn_version="gsd_41"),
    "mynn-wrf471": dict(BASE, bl_mynn_version="wrf_471"),
    "sfclay91": dict(_noah(), sf_sfclay_physics=91),
    "sfclay7": dict(_noah(), bl_pbl_physics=7, sf_sfclay_physics=7),
    "les2": dict(_noah(), bl_pbl_physics=0, km_opt=2, diff_opt=2),
    "les2-budget": dict(_noah(), bl_pbl_physics=0, km_opt=2, diff_opt=2, tke_budget=1),
    "les3": dict(_noah(), bl_pbl_physics=0, km_opt=3, diff_opt=2),
    "les5": dict(_noah(), bl_pbl_physics=0, km_opt=5, diff_opt=2),
    "land0": dict(_noah(), sf_surface_physics=0),
    "land1": dict(_noah(), sf_surface_physics=1, num_soil_layers=5),
    "land2": _noah(),
    "land4": dict(_noah(), sf_surface_physics=4),
    **{f"cu{n}": dict(_noah(), cu_physics=n, cudt_minutes=0.1) for n in (
        1, 2, 3, 5, 6, 10, 11, 14, 16, 94, 95, 96)},
    # CAM's deep scheme takes its temperature excess from the UW boundary layer.
    "cu7": dict(_noah(), cu_physics=7, bl_pbl_physics=9, cudt_minutes=0.1),
    "cu1-trigger2": dict(_noah(), cu_physics=1, kfeta_trigger=2, cudt_minutes=0.1),
    **{f"shcu{n}": dict(_noah(), shcu_physics=n) for n in (1, 2, 3, 4, 6)},
    # Deng's scheme reads MYJ's turbulence.
    "shcu5": dict(_noah(), shcu_physics=5, bl_pbl_physics=2, sf_sfclay_physics=2),
    "rad-legacy": dict(BASE, **LEGACY),
    "rad0": dict(_noah(), ra_lw_physics=0, ra_sw_physics=0),
    "rad1": dict(_noah(), ra_lw_physics=1, ra_sw_physics=1),
    "rad3": dict(_noah(), ra_lw_physics=3, ra_sw_physics=3),
    "rad99": dict(_noah(), ra_lw_physics=99, ra_sw_physics=99),
    "swint1": dict(BASE, swint_opt=1),
    "swint2": dict(BASE, swint_opt=2),
    "theta-inflow-only": dict(BASE, relax_theta_inflow_only=True, lbc_outflow="forcing"),
    "nwp": dict(BASE, mp_physics=18, nwp_diagnostics=1, uh_layers=1, enable_severe_diagnostics=True),
    "ocean1": dict(_noah(), sf_ocean_physics=1),
    "pbl3d": dict(BASE, pbl3d_opt=1),
    "cu99": dict(_noah(), cu_physics=99, cudt_minutes=0.1),
    "rad5": dict(_noah(), ra_lw_physics=5, ra_sw_physics=5),
    "rad7": dict(_noah(), ra_lw_physics=7, ra_sw_physics=7),
    # WRF's shortwave aerosol: the six-type climatology, values of the user, the user's file, Thompson's numbers.
    "aer1": dict(BASE, aer_opt=1),
    "aer2": dict(BASE, aer_opt=2, aer_type=3, aer_angexp_opt=3, aer_ssa_opt=3, aer_asy_opt=3),
    "aer2-file": dict(BASE, aer_opt=2, **_AEROSOL_FILE),
    "aer2-file-legacy": dict(BASE, aer_opt=2, **_AEROSOL_FILE, **LEGACY),
    "aer3": dict(BASE, mp_physics=28, aer_opt=3),
    "aer3-wrf": dict(BASE, mp_physics=28, aer_opt=3, rrtmg_aer3_source="wrf_461"),
    # Values over the whole domain (tilestream.whole_values).
    "pbl900": dict(_noah(), bl_pbl_physics=900, km_opt=0),
    "pbl900-held": dict(_noah(), bl_pbl_physics=900, km_opt=0, bldt=0.15, sase_flux_diag=True),
    "flash1": dict(BASE, lightning_option=1, do_radar_ref=1),
    "flash2": dict(BASE, lightning_option=2, do_radar_ref=1, iccg_method=3),
    "flash2-dt": dict(BASE, lightning_option=2, do_radar_ref=1, iccg_method=1, iccg_prescribed_num=3.0, lightning_dt=30.0),
    "shadow": dict(BASE, cloud_shadow_3d=1),
    # The ninth step begins at 00 UTC: the daily means of the deep soil temperature move on.
    # (RRTM and Dudhia: the made-up start takes Noah's skin to 366 K in strict numerics, and RRTMGP ends at 355.)
    "midnight2": dict(_noah(), tmn_update=1, ra_lw_physics=1, ra_sw_physics=1),
    "midnight3": dict(BASE, tmn_update=1),
    "farm-fitch": dict(BASE, **_farm("fitch")),
    "farm-mav": dict(BASE, **_farm("mav", windfarm_ij=1)),
    "farm-mav-jensen": dict(BASE, **_farm("mav", windfarm_ij=1, windfarm_wake_model=1)),
    "farm-fitch480": dict(BASE, **_farm("fitch", windfarm_ij=1, windfarm_fitch_version="wrf_480")),
    "farm-fitch471": dict(BASE, **_farm("fitch", windfarm_ij=1, windfarm_fitch_version="wrf_471", windfarm_induction=1)),
    "farm-legacy": dict(BASE, **_farm("fitch_legacy")),
    "points": dict(BASE, traj_opt=1, dm_has_traj=True, num_traj=400, trajectory_input=_points()),
    # All of them in one step: each owner has its own first pass or its own end.
    "together": dict(BASE, lightning_option=2, do_radar_ref=1, iccg_method=3, cloud_shadow_3d=1, traj_opt=1, dm_has_traj=True,
                     num_traj=400, trajectory_input=_points(), **_farm("mav", windfarm_ij=1)),
    "rad7-dudhia": dict(_noah(), ra_lw_physics=7, ra_sw_physics=1),
    # Sun on slopes: over hills, so with edges a neighbour gives (--edges forced).
    **{name: dict(suite, slope_rad=1, terrain_opt=1, **more) for name, suite, more in (
        ("slope", _noah(), {}), ("slope-ruc", BASE, {}),
        ("slope-shade", _noah(), dict(topo_shading=1, shadlen=5000.0)))},
}


#: Suites for ``forced`` alone.  Smoke burns by the hours of :class:`tilestream.step_record.Fires`; with a step of 3 s the
#: twelfth step opens a new hour of them, and the plumes rise anew in the second and in the twentieth.
FORCED = {
    # One coupled ocean under all windows (gpuwm.ocean.windows): waves whose roughness the surface layer takes, and surge.
    # Its map is that of a run with given sides.
    "sea": dict(BASE, **_sea()),
    "sea-surge": dict(_noah(), **_sea(("waves", "surge"), steps=2, backend="latlon")),
    "sea-surge-only": dict(_noah(), **_sea(("surge",), feedback=False)),
    "sea-myj": dict(_noah(fractional_seaice=1), **{**_sea(steps=1), "bl_pbl_physics": 2, "sf_sfclay_physics": 2}),
    # The HRRR's tables, as every start from HRRR-Smoke takes them.
    "smoke": dict(BASE, mp_physics=28, thompson_version="wrf_39_noaa", aer_opt=3, chem_sets="smoke", chem_sources="rave-3km,hrrr-native-smoke", chem_adv_opt=2,
                  chem_mix6_off=True, plumerisefire_frq=1, simple_dir_fdb=1, biomass_burn_opt=4, enh_vermix=True,
                  flam_part=0.75, aer_drydep_opt=111),
}
# The storms of a cumulus scheme lift the smoke, by the rain of the scheme.
FORCED["smoke-cumulus"] = dict(FORCED["smoke"], cu_physics=1, cudt_minutes=0.1)
# GOCART's dust, sea salt, black and organic carbon with a yearly inventory, and the gases of the CAMS set.
FORCED["gocart"] = dict(BASE, mp_physics=28, chem_sets="gocart_primary", chem_sources="edgar-v81", dust_opt=1,
                        seas_opt=1, chem_adv_opt=2, chem_mix6_off=True, vertmix_onoff=1, wetscav_onoff=-1)
FORCED["dust"] = dict(FORCED["gocart"], chem_sets="dust", chem_sources="", seas_opt=0)
FORCED["cams-aq"] = dict(BASE, mp_physics=28, chem_sets="cams_aq", chem_sources="cams-global,edgar-v81", chem_adv_opt=2,
                         vertmix_onoff=1)


def _numpy(a):
    import cupy as cp

    return cp.asnumpy(a) if isinstance(a, cp.ndarray) else np.array(a)


def run(name, *, nsteps=8, warmup=1, tile=(48, 40), shared=True, poison=True):
    """One suite both ways: ``{"equal": bool, "differing": [...], ...}``."""
    import cupy as cp

    from gpuwm.core.streaming import prime_lazy_carriers, streamed_store_inventory
    from tilestream import driver, gather, harness, physics_inventory as inv, shared_workspace
    from tilestream import spec as tspec
    from tilestream.test_gate import hold_the_run_doors_workspace

    began = time.perf_counter()
    cfg = harness.make_config(NX, NY, NZ, **_with_sea(settings(name)))
    take = streamed_store_inventory()
    state, _ = inv.default_builder(cfg)
    prime_lazy_carriers(state, cfg)
    hold_the_run_doors_workspace(state, cfg)
    harness.run_steps(state, cfg, warmup)
    store = {k: gather.pinned_copy(_numpy(v)) for k, v in take(state).items()}
    scalars = inv.carrier_scalars(state)
    harness.run_steps(state, cfg, nsteps)
    want = {k: _numpy(v) for k, v in take(state).items()}
    want_scalars = inv.carrier_scalars(state)
    whole = time.perf_counter() - began
    del state
    cp.get_default_memory_pool().free_all_blocks()

    halo = harness.halo_radius(cfg)
    window = tspec.plan_tiles(NX, NY, *tile, halo, True)[0]
    work = None
    if shared:
        work = shared_workspace.build(
            harness.tile_config(cfg, window.cnx, window.cny), scratch=True, dycore=True,
            rrtmgp=False, tile_buffer=True, lazy_scratch=True)

    def build(tile_cfg):
        made, _ = (inv.default_builder(tile_cfg, 4242, shared=work) if work is not None
                   else inv.default_builder(tile_cfg, 4242))
        prime_lazy_carriers(made, tile_cfg)
        harness.run_steps(made, tile_cfg, 1)
        return made

    visits = []

    def waste(tile_state, tspec_, itile, stream):
        visits.append(itile)
        if poison and work is not None:
            work.poison()

    tiled = driver.TiledRun(
        store, cfg, *tile, halo, 2, tile_state_factory=build, inventory_fn=take, nz=NZ,
        scalars=scalars, host_duplex=True, shared=work, post_step_hook=waste)
    try:
        duplex, checks = tiled._duplex_on, None
        for _ in range(nsteps):
            tiled.sweep(1)
        got = {k: _numpy(v) for k, v in tiled.store.items()}
        checks = tiled._sweep_checks is not None
    finally:
        tiled.close()
    bad = sorted(k for k in want.keys() | got.keys()
                 if k not in want or k not in got or want[k].tobytes() != got[k].tobytes())
    return {"suite": name, "edges": "wrap", "equal": not bad,
            "duplex": bool(duplex),
            "deferred_checks": checks, "windows": len(visits), "carriers": len(want),
            "differing": bad, "clock_equal": scalars == want_scalars,
            "seconds": round(time.perf_counter() - began, 1), "whole_seconds": round(whole, 1)}


def forecast_settings():
    """What the wizard writes into every forecast about its grid, its dynamics and its damping, on a map over hills."""
    from gpuwm import domain_wizard as wizard

    shared = {k: v for k, v in wizard._SHARED_GRID_AND_DYNAMICS.items() if k not in ("nz", "ztop", "p_top", "eta_levels")}
    per_domain = ("moist_cq", "top_lid", "epssm", "terrain_opt", "diff_6th_opt", "diff_6th_slopeopt", "diff_6th_factor")
    return dict(shared, map_proj=1, **{k: wizard.DEFAULT_SUITE_PHYSICS[k] for k in per_domain})


#: ``{part of ArWen+: ((module, function, what its answer says), ...)}``: the calls by which a step takes the part.
#: ``True``: it answers whether it launched.  ``None``: a call is a launch.  ``"on"``: the scheme's own kernel, which the
#: part compiles in another form, so a call is the part's wherever the part is on.
FUSED = {
    "ARWEN_PLUS_ADVECTION": (("arwen_plus_advection", "launch", True), ("arwen_plus_advection", "launch_moist", True),
                             ("rk_stage_fused", "prepare", True), ("rk_stage_fused_dry", "prepare", True)),
    "ARWEN_PLUS_MIXING": (("arwen_plus_mixing", "compute_smag_deform_km_v4", None), ("arwen_plus_mixing", "compute_smag_hd_fast", None),
                          ("arwen_plus_mixing", "apply_diff6_rows_batched", None),
                          ("coordinate_filter", "launch", None), ("coordinate_filter", "launch_dry", None)),  # diff_opt = 1
    "ARWEN_PLUS_RK3_SLOW": (("arwen_plus_rk3_slow", "launch_slow_forcing_fused", None), ("arwen_plus_rk3_slow", "seed_stage_tendencies", None),
                            ("arwen_plus_rk3_slow", "prepare_small_step_finish_fused", None)),
    "ARWEN_PLUS_ACOUSTIC": (("arwen_plus_acoustic", "prepare_fused_sumflux_stage", None),),
    "ARWEN_PLUS_SCALARS": (("scalar_pack", "advance", None),),
    "ARWEN_PLUS_TEMPO": (("arwen_plus_tempo", "fused_prep", None),),
    "ARWEN_PLUS_MYNN": (("arwen_plus_mynn", "columns", None),),
    "ARWEN_PLUS_RADIATION": (("rrtmg_lw", "_binary32", True),),
    "ARWEN_PLUS_LAND": (("ruc_tier", "ruc_fused_kernel", "on"),),
}


@contextmanager
def fused_launches():
    """The set of the parts of ArWen+ that steps take in here."""
    import functools
    import importlib

    from gpuwm.core import arwen_plus

    seen, held = set(), []

    def watched(part, function, says):
        @functools.wraps(function)
        def call(*args, **kwargs):
            answer = function(*args, **kwargs)
            if (arwen_plus.on(part) if says == "on" else bool(answer) if says else True):
                seen.add(part)
            return answer
        return call

    for part, calls in FUSED.items():
        for module, name, says in calls:
            home = importlib.import_module(f"gpuwm.core.{module}")
            held.append((home, name, getattr(home, name)))
            setattr(home, name, watched(part, getattr(home, name), says))
    try:
        yield seen
    finally:
        for home, name, function in held:
            setattr(home, name, function)


@contextmanager
def through_the_door(cfg):
    """The process as ``gpuwm go``, ``run`` or ``sim`` set it for ``cfg``: ``{"parts": [...], "why_not": "..."}``.

    THE BREAKAGE THIS PREVENTS (30 Dec 2026): the gate stepped its domains without a door, so ArWen+, which every forecast
    takes by default, was off in it.  Every suite was compared with the ordinary kernels, and nothing said so."""
    from gpuwm import kernel_prewarm
    from gpuwm.core import arwen_plus, regional_speed

    fast = os.environ.get(regional_speed.FAST_DEFAULTS_ENV)
    with arwen_plus.environment_scope():
        try:
            regional_speed.door()
            arwen_plus.validate_experiment(kernel_prewarm.single_domain_experiment(cfg))
            parts = [part for part in arwen_plus.PARTS if arwen_plus.on(part, cfg)]
            why = [] if parts else arwen_plus._SETTLED if regional_speed.fast_defaults_active() else [
                "the fast defaults are off in this process (strict numerics or GPUWM_FAST_DEFAULTS=0)"]
            yield {"parts": parts, "why_not": "; ".join(why)}
        finally:
            if fast is None:
                os.environ.pop(regional_speed.FAST_DEFAULTS_ENV, None)


def judged_by_the_door(row, door):
    """``row`` with what the door gave; a run that took none of the parts it was given is not a forecast's step."""
    row.update(door=door)
    ran = row.get("fused", {})
    without = [road for road in ("whole", "tiles") if door["parts"] and not ran.get(road)]
    if without:
        row.update(equal=False, error=f"the door gives {', '.join(door['parts'])}, and {' and '.join(without)} ran without any "
                                      "of them: ordinary kernels, which no forecast with these settings takes")
    return row


def suite_config(name, **more):
    """The configuration of a suite by name, or of the first domain of a case file.

    A suite is a forecast's configuration (:func:`forecast_settings`) with the suite's own words in it."""
    from tilestream import harness

    if name.endswith(".toml"):
        from tilestream import step_record
        return step_record.recording_config(step_record.configs(name)[0])

    return harness.make_config(NX, NY, NZ, periodic=False,
                               **{**_with_sea({**forecast_settings(), **settings(name)}), "specified": True, **more})


#: ``{name: {"day": start of the run}}`` for the suites that start at a time of their own.
STARTS = {name: {"day": datetime(2023, 7, 14, 23, 59, 36, tzinfo=timezone.utc)} for name in ("midnight2", "midnight3")}
STARTS["smoke"] = STARTS["smoke-cumulus"] = STARTS["gocart"] = STARTS["cams-aq"] = STARTS["dust"] = {"day": datetime(2023, 7, 14, 20, 59, 27, tzinfo=timezone.utc)}


def run_forced(name, *, nsteps=16, tile=None, publish_every=5, ledger=None, cards=()):
    """One suite down the road of a forecast, door included.  Outputs go back every fifth step.

    ``ledger``: under a domain's health ledger, as a main domain runs, or
    without one, as an offline nest does.  ``GATE_LEDGER=0`` chooses the second.
    ``cards``: the cards that share the windows (:mod:`tilestream.cards`), one named twice included; ``GATE_CARDS=0,1``.
    """
    from gpuwm.core import health_ledger

    if tile is None:    # GATE_TILE=32x40: six windows in place of four
        tile = tuple(int(v) for v in os.environ.get("GATE_TILE", "48x40").split("x"))
    if ledger is None:
        ledger = os.environ.get("GATE_LEDGER", "1") != "0"
    cards = tuple(cards) or tuple(int(v) for v in os.environ.get("GATE_CARDS", "").split(",") if v)
    domain = health_ledger.HealthLedger(label="suite gate") if ledger else None
    cfg = suite_config(name)
    with through_the_door(cfg) as door, health_ledger.deferring(domain), _made_up_inventory():
        row = judged_by_the_door(_run_forced(name, nsteps=nsteps, tile=tile, publish_every=publish_every, domain=domain, cfg=cfg, cards=cards), door)
        if domain is not None:
            domain.drain()
            row["ledgers"] = 1 + len(domain._children)
    return row


@contextmanager
def _made_up_inventory():
    """A yearly inventory without its files: each field has its own value in every cell of the published grid."""
    from gpuwm import chem_inventory_frames as frames

    def read(row, field, _path):
        ny, nx = row.grid["nlat"], row.grid["nlon"]
        rng = np.random.default_rng(sum(map(ord, field)))
        return (1e-10 * rng.random((ny, nx))).astype(np.float32)

    kept = frames.fetch, frames.read
    frames.fetch, frames.read = (lambda row, fields=None, **_: dict.fromkeys(fields or sorted(row.variables))), read
    try:
        yield
    finally:
        frames.fetch, frames.read = kept


def _polluted(state):
    """Some of every species in every column, where the set has more than smoke or dust, whose own sources give them."""
    chem = getattr(state, "chem", None)
    if chem is None or not any(chem.table.rows_for(process) for process in ("aging.gocart", "drydep.wesely", "emission.dust")):
        return state
    import cupy as cp

    for number, row in enumerate((*chem.transported, *chem.prescribed)):
        field = getattr(state, row.state_attr)
        rng = np.random.default_rng(100 + number)
        most = 1e-12 if not row.transported else 0.05 if row.units == "ppmv" else 5.0
        field[...] = cp.asarray(most * rng.random(field.shape), dtype=field.dtype)
        if row.transported:
            getattr(state, row.time_attr)[...] = field
    if chem.table.rows_for("drydep.wesely"):        # a forecast's lakes are of the water class
        kind = state.physics.fields["ivgtyp"]
        kind[kind == 21] = 17
    if chem.table.rows_for("emission.dust"):
        from gpuwm.core.chem_statics import attach_dust_static_fields
        rng, shape = np.random.default_rng(7), field.shape[-2:]
        attach_dust_static_fields(state, {"EROD": 0.5 * rng.random((3, *shape)), "CLAYFRAC": 0.1 + 0.2 * rng.random(shape),
                                          "SANDFRAC": 0.4 + 0.3 * rng.random(shape)})
    return state


@contextmanager
def _made_up_fires():
    """The windows burn by the hours that the whole run burns by, and no file is read."""
    from gpuwm import chem_emission_frames
    from tilestream.step_record import Fires

    read = chem_emission_frames.domain_frames
    chem_emission_frames.domain_frames = lambda table, cfg, chem, **where: Fires(table, cfg, chem.start_time)
    try:
        yield
    finally:
        chem_emission_frames.domain_frames = read


def _same(name, one, other):
    """Word for word; the chemistry's mass sums, which windows add in another order, to 1e-7 of each sum.

    What settled or was deposited is a small difference of two masses of the whole air: 3.6e-9 of it was the most
    another order moved (gocart, two cards).  An absolute bound let a small sum be wrong as a whole."""
    if name.startswith("state/chemdiag_ledger_"):
        return np.allclose(one, other, rtol=1e-7, atol=0.0)
    return one.tobytes() == other.tobytes()


def added_in_another_order(want, got):
    """``{sum of the chemistry's mass: largest relative difference}`` of those whose words differ: windows add their
    own cells first, so the last digits are others.  The row names them; no step reads them."""
    found = {}
    for name in sorted(want):
        if name.startswith("state/chemdiag_ledger_") and want[name].tobytes() != got[name].tobytes():
            one, other = (np.asarray(a[name], np.float64) for a in (want, got))
            size = np.maximum(np.abs(one), np.abs(other))
            found[name] = float((np.abs(one - other)[size > 0] / size[size > 0]).max(initial=0.0))
    return found


@contextmanager
def _home_on_card(share):
    """``GATE_HOME=1``: every carrier that may live on the card does; ``2``: every other one."""
    from tilestream import card_home, driver

    made = driver.TiledRun
    if share:
        def TiledRun(store, *args, **kwargs):
            names = [n for n, a in store.items() if getattr(a, "ndim", 0) >= 2
                     and n not in card_home.STAYS_IN_THE_STORE and n not in (kwargs.get("global_keys") or ())]
            return made(store, *args, card_home=(*names[::int(share)], card_home.GEOGRAPHY), **kwargs)
        driver.TiledRun = TiledRun
    try:
        yield
    finally:
        driver.TiledRun = made


def _files_of_now(state, cfg, step, stepper=None):
    """Every array of the history file and of the checkpoint a run writes after ``step``, by file and name.

    The arrays a forecast carries can all be equal while one that only a file needs is lost: with the NSSL scheme of
    three moments in tiles, CLOUDNC was missing from every history file after the first.
    """
    import tempfile
    from pathlib import Path
    from gpuwm.io import restart, wrfout

    if stepper is None:
        frame = wrfout._device_state_frame(state)
    else:
        frame = stepper.history_frame(state=state)
        frame = frame.materialize() if hasattr(frame, "materialize") else frame
    held = {f"history file after step {step}/{name}": np.array(_numpy(value)) for name, value in frame.items()}
    with tempfile.TemporaryDirectory(prefix="suite-files-") as folder:
        path = Path(folder) / "checkpoint.npz"
        restart.write_restart(path, state, cfg) if stepper is None else stepper.write_restart(path, cfg)
        with np.load(path, allow_pickle=False) as saved:
            held.update((f"checkpoint after step {step}/{name}", saved[name]) for name in saved.files
                        if name != "__gpuwm_restart_header__")
    return held


def _differing(want, got, where=""):
    """The names whose words differ and those that only one of the two ways has."""
    return sorted(where + name for name in want.keys() | got.keys() if name not in want or name not in got
                  or not _same(name.split("/", 1)[1] if " after step " in name else name, want[name], got[name]))


def _cam_as_planes(files, tiles_files):
    """CAM's absorption tables in the whole run's checkpoints, laid in place as a run in tiles writes them.

    Each way goes on from the other's file (gpuwm.core.cam3.laid_as_planes), and the layout alone was judged a difference.
    """
    from gpuwm.core.cam3 import laid_as_planes

    for step in {name.split("/", 1)[0] for name in files if "/radiation/owned/" in name}:
        cam = f"{step}/radiation/owned/"
        saved, planes = ({name[len(step) + 1:]: value for name, value in side.items() if name.startswith(cam)}
                         for side in (files, tiles_files))
        laid_as_planes(saved, planes)
        files.update((f"{step}/{name}", value) for name, value in saved.items())


def _ocean_words(state):
    """The coupled ocean of a whole domain after its last step: ``(checkpoint, history rows)``, or None."""
    from gpuwm.ocean.checkpoint import snapshot
    ocean = getattr(getattr(state, "physics", None), "ocean", None)
    if ocean is None:
        return None
    saved = snapshot(ocean)
    return (saved["metadata"], {k: _numpy(v) for k, v in saved["arrays"].items()},
            {k: _numpy(v) for k, v in ocean.history_fields().items()})


def _ocean_differs(want, ocean, store):
    """What of the ocean under the windows is not the whole run's."""
    if want is None:
        return []
    metadata, arrays = ocean.checkpoint()
    rows = {k.removeprefix("sea/"): v for k, v in ocean.frame_rows(store["fields/xland"]).items()}
    bad = [] if metadata == want[0] else ["ocean: record"]
    for kind, one, other in (("ocean", want[1], arrays), ("history", want[2], rows)):
        if set(one) != set(other):
            bad.append(f"{kind}: names")
        bad += [f"{kind}/{k}" for k in sorted(set(one) & set(other)) if one[k].tobytes() != other[k].tobytes()]
    # A sea nothing happened on proves nothing.
    for key in {"OCEAN_HS", "OCEAN_ETA"} & set(want[2]):
        if not np.any(want[2][key]):
            raise RuntimeError(f"the whole run's ocean never moved: {key} is zero everywhere")
    return bad


def _run_forced(name, *, nsteps, tile, publish_every, domain, cfg, cards=()):
    import cupy as cp

    from gpuwm.core import streaming
    from tilestream import harness, spec as tspec

    began = time.perf_counter()
    take = streaming.streamed_store_inventory()
    from tilestream import step_record
    from gpuwm.core.dycore import step
    from gpuwm.core.refl import consume_refl_10cm, refl_10cm_is_stashed

    def due(n):
        return {"refl_10cm_due": True} if step_record._takes_refl(cfg) and n % publish_every == 0 else {}

    import tempfile
    folders = [tempfile.mkdtemp(prefix="suite-points-") for _ in range(2)] if getattr(cfg, "traj_opt", 0) else None
    day = STARTS.get(name, {}).get("day")
    whole = _polluted(step_record.mixed_state(cfg, day))
    points = [follow_points(whole, cfg, folders[0])] if folders else []
    if points:
        points[0].attach_output()
    files, tiles_files = {}, {}
    try:
        with fused_launches() as whole_took:
            for n in range(1, nsteps + 1):
                step(whole, cfg, **due(n))
                if refl_10cm_is_stashed(whole):
                    consume_refl_10cm(whole)
                if n in (publish_every, nsteps):
                    files.update(_files_of_now(whole, cfg, n))
        if domain is not None:
            domain.drain()
    except Exception as error:   # the made-up state, not the tiles
        raise RuntimeError(f"already the WHOLE run stops: {type(error).__name__}: {error}") from error
    # The windows' store carries nothing of the ocean, which is compared as the one of the domain.
    want = {k: _numpy(v) for k, v in take(whole).items() if not k.startswith("ocean/")}
    water = _ocean_words(whole)
    del whole
    cp.get_default_memory_pool().free_all_blocks()

    check = _polluted(step_record.mixed_state(cfg, day)) if os.environ.get("GATE_EVERY_STEP") else None
    state = _polluted(step_record.mixed_state(cfg, day))
    points += [follow_points(state, cfg, folders[1])] if folders else []
    from gpuwm.core.topo_radiation import shadow_reach
    halo = max(harness.halo_radius(cfg), shadow_reach(cfg))
    specs = tspec.plan_tiles(NX, NY, *tile, halo, False, balance_edges=True)
    decision = streaming.StreamingDecision(
        stream=True, reason="suite gate", tile_nx=tile[0], tile_ny=tile[1], nbuffers=2,
        halo=halo, store="host", write_mode="shadow" if cards else "ring", ntiles=len(specs), cards=cards,
        detail={"balanced_window": (specs[0].cnx, specs[0].cny)})
    watch = fused_launches()
    tiles_took = watch.__enter__()
    with _home_on_card(os.environ.get("GATE_HOME", "")), _made_up_fires():
        stepper = streaming.standalone_domain_builder(grid_id=1)(state, cfg, decision)
    if points:
        points[1].attach_output()
    moved, first_bad, late = {}, None, 0
    for n in range(1, nsteps + 1):
        stepper(state, cfg, **due(n), _defer_ephemeral_outputs=bool(n % publish_every and n < nsteps))
        if refl_10cm_is_stashed(state):
            consume_refl_10cm(state)
        if domain is not None:  # as a main domain does after each step
            late += streaming.defer_step_health(
                stepper, state, cfg, boundary_width=stepper.stability.boundary_width,
                grid_id=1, step_count=n)
            domain.poll()
        if n in (publish_every, nsteps):
            tiles_files.update(_files_of_now(state, cfg, n, stepper))
        report = [stepper.report.get(k, 0) for k in ("gathered_bytes", "scattered_bytes")]
        moved[n] = tuple(round(b / 1e6, 2) for b in report)
        if first_bad is None and os.environ.get("GATE_EVERY_STEP"):
            stepper._run.drain()
            step(check, cfg, **due(n))
            if refl_10cm_is_stashed(check):
                consume_refl_10cm(check)
            waits, seen = getattr(stepper.inventory_fn, "behind", ()), stepper.store
            off = {k: int((_numpy(v).view(np.uint8) != np.asarray(seen[k]).view(np.uint8)).sum())
                   for k, v in take(check).items() if k not in waits}
            off = {k: c for k, c in off.items() if c}
            if off:
                first_bad = (n, off)
                print("FIRST", n, sorted(off, key=off.get)[-12:], len(off), "waiting", len(waits), flush=True)
    watch.__exit__(None, None, None)
    got = {k: _numpy(v) for k, v in stepper.store.items()}
    # A ratio of maxima over the whole domain: history files and checkpoints make it from the assembled planes.
    from gpuwm.core.gsd_diagnostics import finalize_host_lightning_carriers
    finalize_host_lightning_carriers(got)
    _cam_as_planes(files, tiles_files)
    bad = _differing(want, got) + _differing(files, tiles_files)
    bad += _ocean_differs(water, getattr(stepper._run, "ocean", None), got)
    if getattr(cfg, "chem_sets", ""):       # what no list of tilestream.chem_windows names may reach the next window
        from tilestream import chem_windows as places
        placed = {*places.OF_THE_WINDOW, *places.OF_THE_STEP, *places.EVERYWHERE_THE_SAME}
        bad += [f"ChemState.{name}" for name in sorted(set(vars(stepper._run.tiles[0].chem)) - placed)]
    written = []
    for held in points:
        held.close()
        written.append(held.path.read_bytes())
    if points and (written[0] != written[1] or points[0].records != nsteps):
        bad.append(f"{points[0].path.name}: {points[0].records} and {points[1].records} records")
    return {"suite": name, "edges": "forced", "equal": not bad, "files": len(files),
            "duplex": bool(getattr(stepper._run, "_duplex_on", False)), "cards": list(cards),
            "deferred_checks": getattr(stepper._run, "_sweep_checks", None) is not None, "late_health": late,
            "windows": len(specs), "steps": nsteps,
            "bands_mb": round(stepper.report.get("window_bands_bytes", 0) / 1e6, 1),
            "inventory": type(stepper.inventory_fn).__name__, "megabytes": moved,
            "home_mb": round(stepper.report.get("card_home_bytes", 0) / 1e6, 1),
            "carriers": len(want), "differing": bad, "added_in_another_order": added_in_another_order(want, got), "fused": {"whole": sorted(whole_took), "tiles": sorted(tiles_took)},
            "seconds": round(time.perf_counter() - began, 1)}


def main(argv=None):
    import warnings

    os.environ.setdefault("GPUWM_TILES_KEPT", "stop")

    warnings.simplefilter("ignore")
    names = list(sys.argv[1:] if argv is None else argv)
    if names == ["--list"]:
        print(" ".join((*SUITES, *FORCED)))
        return 0
    roads = [run, run_forced]
    if names[:1] == ["--edges"]:
        roads = {"wrap": [run], "forced": [run_forced], "both": roads}[names[1]]
        names = names[2:]
    failed = 0
    for name, road in ((n, r) for n in names or (*SUITES, *FORCED) for r in roads if not (n in FORCED and r is run)):
        try:
            row = road(name)
        except Exception as error:
            if os.environ.get("GATE_EVERY_STEP"):
                import traceback
                traceback.print_exc()
            row = {"suite": name, "edges": road.__name__, "equal": False, "error": f"{type(error).__name__}: {error}"[:500]}
        failed += not row["equal"]
        print("SUITE " + json.dumps(row), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
