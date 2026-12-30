# SPDX-License-Identifier: Apache-2.0
"""A species with boundary tables keeps the advection of all three Runge-Kutta stages in the gradient.

Breakage this prevents: on stages one and two the lateral seam cleared the gradient of the array its caller had just
filled with the advection of the species, on every domain whose edge tables hold cloud, rain, ice, snow or graupel (a
nest, a run from HRRR).  The backward step then saw one Euler step of advection.

One stage carries a change three cells at most, so what one step brings four cells and more away has come through stages
one and two.  Without them the gradient foretells less than a hundredth of it.  30 m/s are added to the wind so that
enough arrives, and the 6th-order filter is off: its limiter shuts a face at a switch, and beside that switch a
difference of two runs is no derivative (docs/adjoint.md).

The differences are of the plain engine in a process with nothing attached; the gradient is of the recorded one.  The
response is weighted with the change one pair of runs made, and compared with another pair's: a pair's own rounding
would count itself.
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest

from conftest import requires_gpu

COMMON = textwrap.dedent('''
    import json, sys, numpy as np
    mode, path = sys.argv[1:3]
    if mode == "adjoint":
        from gpuwm.ad import regional
        regional.attach()
    import cupy as cp
    from gpuwm.core import dycore
    from gpuwm.ad.regional.cases import build_case, snapshot, _boundary_clock
    from gpuwm.ingest.lateral_bc import attach_lateral_boundaries, build_state_lateral_boundaries
    start, cfg = build_case("storm32-msf", spinup=0, cfg_overrides={"diff_6th_opt": 0})            # on a map projection
    start.u += 30.0
    # the built-in case has edge tables for vapour only; a nest has them for every species
    start._external_scalar_boundary_fields = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
    tables = build_state_lateral_boundaries([start, start], [0.0, 3600.0], spec_bdy_width=cfg.spec_bdy_width)
    attach_lateral_boundaries(start, tables, every_interval=True)
    _boundary_clock(start, cfg)
    GIVEN = ("qr", "qs", "qg")
    assert set(GIVEN) <= set(tables.intervals[0].fields)
    changed = cp.zeros(cfg.nx, bool); changed[10:13] = True     # three columns of cells from south to north
    far = cp.zeros(cfg.nx, bool); far[5:7] = far[16:27] = True  # four cells and more from them
''')
PLAIN = COMMON + textwrap.dedent('''
    out = {}
    for f in GIVEN:
        x0 = getattr(start, f).astype(cp.float64)
        for name, size in (("weight", 0.1), ("made", 0.4)):
            ends = []
            for sign in (1, -1):
                st = snapshot(start); x = getattr(st, f)
                x[...] = (x0 * (1 + sign*size*changed)).astype(x.dtype)
                moved = x.astype(cp.float64) - x0
                dycore.step(st, cfg)
                ends.append((moved, getattr(st, f).astype(cp.float64)))
            out[f"given/{name}/{f}"] = (ends[0][0] - ends[1][0]).get()
            out[f"{name}/{f}"] = ((ends[0][1] - ends[1][1])*far).get()
    np.savez(path, **out)
''')
ADJOINT = COMMON + textwrap.dedent('''
    z = np.load(path); res = {}
    from gpuwm.ad.regional.session import Adjoint
    for f in GIVEN:
        w = z["weight/" + f]; w = w / np.sqrt((w*w).sum())
        g = Adjoint(snapshot(start), cfg).gradient(1, {f: cp.asarray(w)})[f].astype(cp.float64).get()
        res[f] = (float((w*z["made/" + f]).sum()), float((g*z["given/made/" + f]).sum()))
    print("RESULT " + json.dumps(res))
''')


def _run(script, *args):
    # A plain run's numerics: strict ones, the suite's own default, give the edge tables to vapour alone.
    env = {**os.environ, "GPUWM_NUMERICS": "fast"}
    proc = subprocess.run([sys.executable, "-c", script, *args], capture_output=True, text=True, timeout=1800, env=env)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return proc.stdout


@requires_gpu
def test_rain_snow_and_graupel_keep_the_advection_of_every_stage(tmp_path):
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    path = str(tmp_path / "species.npz")
    _run(PLAIN, "plain", path)
    rows = json.loads(_run(ADJOINT, "adjoint", path).split("RESULT ", 1)[1])
    print("four cells away, (made, foretold):", {f: (f"{made:.4e}", f"{told:.4e}") for f, (made, told) in rows.items()})
    for f, (made, told) in rows.items():
        assert made > 0 and told == pytest.approx(made, rel=0.02), (f, told / made, rows)
