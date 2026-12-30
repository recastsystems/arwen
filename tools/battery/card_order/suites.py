"""One short run of a physics suite in tiles with two buffers, recorded (hook.py): ``python suites.py SUITE``.

SUITE is a row of ``SUITES`` or the name of any template of the physics registry, which then runs at 3 km.

Stepped as a forecast steps it, inside the step's health ledger: without it the schemes stop the host for their own
checks, and those stops order streams that nothing orders in a forecast.  ``--save FILE`` writes a checkpoint after
four steps and ends; ``--load FILE`` builds the same suite, loads the checkpoint and goes on from step 5, since a
restart fills the stores in another order than a cold start.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import os
import sys
import warnings

_SEVERE = dict(nwp_diagnostics=1, enable_severe_diagnostics=True, uh_layers=1, nssl_ccn_on=0, isfflx=1, bldt=0.0,
               km_opt=4, diff_opt=1, cu_physics=0, ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1,
               ra_rrtmg_variant="rte-rrtmgp", ra_call_offset=-1, mp_physics=18, dx=300.0, dy=300.0, dt=1.5)
_THREE_KM = dict(dx=3000.0, dy=3000.0, dt=12.0)
#: name: (template of the physics registry or None, settings)
SUITES = {
    "regional-12km": ("thompson-mp28-mynn-gsd41-mynn-ruc-grell-freitas-rrtmg-legacy-v1",
                      dict(dx=12000.0, dy=12000.0, dt=30.0, num_soil_layers=9, cudt_minutes=0.0)),
    "hrrr": ("thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1", dict(_THREE_KM, num_soil_layers=9)),
    "hrrrv5": ("tempo-mynn-mynn-ruc-rte-rrtmgp-v1", dict(_THREE_KM, num_soil_layers=9)),
    "noahmp": ("thompson-mp8-mynn-mynn-noahmp-rte-rrtmgp-v1", dict(_THREE_KM)),
    "ntu": ("wsm6-mynn-mynn-noahmp-rte-rrtmgp-v1", dict(_THREE_KM, mp_physics=56, ra_rrtmg_variant="rrtmg_legacy")),
    "severe-mynn": (None, dict(_SEVERE, sf_surface_physics=3, num_soil_layers=9, bl_pbl_physics=5,
                               bl_mynn_version="wrf_461", bl_mynn_closure=2.6, bl_mynn_mixlength=1, bl_mynn_cloudpdf=2,
                               bl_mynn_tkeadvect=False, sf_sfclay_physics=5, mynn_sfclay_variant="wrf_461")),
    "severe-shin-hong": (None, dict(_SEVERE, sf_surface_physics=2, num_soil_layers=4, bl_pbl_physics=11,
                                    sf_sfclay_physics=1)),
}
#: Suites that are also started from a checkpoint.
RESTARTED = ("regional-12km", "hrrrv5", "noahmp", "ntu")
SAVED_AT = 4


def settings(name):
    from gpuwm.config import RunConfig
    from gpuwm.physics_registry import physics_registry

    template, own = SUITES.get(name) or (name, dict(_THREE_KM, **({"num_soil_layers": 9} if "-ruc-" in name else {})))
    chosen = {}
    if template:
        registry = physics_registry()
        if template not in registry["templates"]:
            raise SystemExit(f"{name} is neither a suite ({', '.join(SUITES)}) nor a template of the physics registry")
        row = registry["templates"][template]
        for part, choice in row["components"].items():
            option = registry["components"][part]["options"][choice]
            chosen.update(option.get("selectors") or option.get("settings") or {})
        chosen.update(row["parameters"])
    chosen.update(own)
    known = {field.name for field in dataclasses.fields(RunConfig)}
    return {key: value for key, value in chosen.items() if key in known}


def _replace(row):
    """``MODULE=FILE``: the run takes that module from FILE (check.py's own test uses it)."""
    name, _, path = row.partition("=")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    parent, _, last = name.rpartition(".")
    __import__(parent)
    setattr(sys.modules[parent], last, module)


def run(name, *, steps, shape, levels, save=None, load=None):
    import hook                                    # before gpuwm: the record begins with its first call to the card

    import cupy as cp
    import numpy as np

    from gpuwm.core import dycore, health_ledger, streaming
    from gpuwm.ingest.lateral_bc import bind_lateral_boundary_clock, build_state_lateral_boundaries
    from tilestream import test_join as join

    hook.follow_steps(dycore)
    options = settings(name)
    span = 4 * options["dt"]                       # a new boundary interval every four steps, radiation every second
    options["radt"] = 2 * options["dt"] / 60.0
    nx, ny, tile = shape
    cfg = join.join_cfg(nx, ny, nz=levels, rung="mp10", **{"moist": True, "ztop": 20000.0, **options})
    times = steps // 4 + 2
    states = [join.build_domain(cfg, seed=join.SEED + k, warmup=0)[0] for k in range(times)]
    boundaries = build_state_lateral_boundaries(
        states, [k * span for k in range(times)], spec_bdy_width=int(cfg.spec_bdy_width),
        spec_zone=int(cfg.spec_zone), relax_zone=int(cfg.relax_zone))
    del states
    state, _ = join.build_domain(cfg, seed=join.SEED, boundaries=boundaries, warmup=0)
    clock = join.bound_lbc_clock(cfg, nsteps=steps, lbc_interval_seconds=span)
    bind_lateral_boundary_clock(state, clock)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stepper = streaming.make_stepper(
            state, cfg, streaming.StreamingOptions(mode="on", tile_nx=tile, tile_ny=tile, nbuffers=2, halo=None,
                                                   store="host"),
            build=streaming.standalone_domain_builder(grid_id=int(cfg.grid_id)))
    if not streaming.is_streaming(stepper):
        raise SystemExit(f"{name}: the run does not go in tiles, so its record would say nothing")
    ledger, begin = health_ledger.HealthLedger(label="card order"), 0
    if load:
        for begin in range(1, SAVED_AT + 1):       # the clock alone goes to where the checkpoint was written
            if clock.lbc_reset_due():
                clock.mark_force()
            clock.prepare_step()
            clock.advance()
        stepper.restore_restart(load, cfg)
        hook.RECORD.step = SAVED_AT
    for _ in range(begin, SAVED_AT if save else steps):
        if clock.lbc_reset_due():
            clock.mark_force()
        clock.prepare_step()
        hook.next_step()
        with health_ledger.deferring(ledger):
            stepper(state, cfg, refl_10cm_due=False)
        clock.advance()
        ledger.poll()
    ledger.drain()
    if save:
        stepper.write_restart(save, cfg)
    cp.cuda.runtime.deviceSynchronize()
    odd = sum(int(np.count_nonzero(~np.isfinite(np.asarray(value)))) for value in dict(stepper.store).values()
              if getattr(value, "dtype", np.dtype(int)).kind == "f")
    print(f"{name}: {hook.RECORD.step} steps, {hook.RECORD.call} windows a step, {odd} cells not finite", flush=True)
    hook.finish()
    return 1 if odd else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("suite")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--shape", default="120,96,36", help="columns west-east, south-north, and of a tile")
    parser.add_argument("--levels", type=int, default=49)
    parser.add_argument("--save")
    parser.add_argument("--load")
    parser.add_argument("--replace", action="append", default=[], metavar="MODULE=FILE")
    args = parser.parse_args(argv)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if args.replace:
        import hook  # noqa: F401 - the record begins before any module of the forecast
        for row in args.replace:
            _replace(row)
    answer = run(args.suite, steps=args.steps, shape=tuple(int(v) for v in args.shape.split(",")), levels=args.levels,
                 save=args.save, load=args.load)
    sys.stdout.flush()
    os._exit(answer)                               # the record is closed: what the interpreter gives back is no part


if __name__ == "__main__":
    main()
