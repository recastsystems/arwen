"""A stepping specified domain asks for the held relaxation slots exactly where
the registry declares them (tests/test_lbc_relax_held_slots.py has the why).

Each numerics mode is fixed per process, so each runs in its own: a
fast-numerics forecast steps a specified domain and asks for no
``lbc_relax_*`` slot, and the registry it prices declares none; a strict one
asks for the four and the registry declares the four.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import requires_gpu

SCRIPT = r'''
import json
from dataclasses import replace
from gpuwm.core import preflight as pf
from gpuwm.core.state import DomainState
from gpuwm.core.dycore import step
from gpuwm.ingest.lateral_bc import build_state_lateral_boundaries, attach_lateral_boundaries
from tilestream import harness, ranks_gate

cfg = replace(ranks_gate.config(nx=40, ny=32, nz=16), use_adaptive_time_step=False,
              dt=1.0, run_seconds=4.0)
assert cfg.specified and not cfg.nested
asked = set()
scratch = DomainState.scratch
def spy(self, shape, slot, dtype=None):
    asked.add(slot)
    return scratch(self, shape, slot, dtype)
DomainState.scratch = spy
geo = harness.make_geography(cfg, terrain=True, periodic_faces=False)
state, _ = harness.make_physics_state(cfg, 4242, geography=geo)
other, _ = harness.make_physics_state(cfg, 4243, geography=geo)
bnd = build_state_lateral_boundaries([state, other], [0., 3600.], spec_bdy_width=cfg.spec_bdy_width,
                                     spec_zone=cfg.spec_zone, relax_zone=cfg.relax_zone)
attach_lateral_boundaries(state, bnd)
for _ in range(3):
    step(state, cfg)
from gpuwm import numerics
print(json.dumps(dict(mode=numerics.mode(),
                      asked=sorted(s for s in asked if s.startswith("lbc_relax_")),
                      registered=sorted(s for s in pf.scratch_slot_registry(cfg) if s.startswith("lbc_relax_")))))
'''


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("mode", ["fast", "strict"])
def test_the_slots_asked_for_are_the_slots_priced(mode):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, GPUWM_NUMERICS=mode)
    env.pop("GPUWM_WRF_EXACT", None)
    done = subprocess.run([sys.executable, "-c", SCRIPT], cwd=root, env=env,
                          capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-4000:]
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    assert seen["mode"] == mode
    assert seen["asked"] == seen["registered"]
    if mode == "fast":
        assert seen["asked"] == []
    else:
        assert seen["asked"] == ["lbc_relax_phi", "lbc_relax_theta", "lbc_relax_u", "lbc_relax_v"]
