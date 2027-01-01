"""gpuwm.library: a program that runs the engine itself asks for what the command switches on."""
import os
import subprocess
import sys

import pytest


def _python(code, **environment):
    env = {**{k: v for k, v in os.environ.items() if not k.startswith(("GPUWM_FAST", "GPUWM_FWD", "GPUWM_NUMERICS", "ARWEN_PLUS"))}, **environment}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return done.stdout


NEST = """
from types import SimpleNamespace as N
from dataclasses import replace
from gpuwm.config import RunConfig
from gpuwm.physics_compat import single_domain_runtime_switches
opts = single_domain_runtime_switches("thompson-mp8-shinhong-mm5-noah-rrtmg-legacy-v1")
opts.update(nx=64, ny=64, nz=40, dx=600., dy=600., ztop=15000., dt=4., run_seconds=3600., moist=True, specified=True, spec_bdy_width=10,
            relax_zone=9, km_opt=4, diff_opt=1, damp_opt=3, grid_id=1, open_x=False, open_y=False)
root = RunConfig(**opts)
nest = replace(root, dx=200., dy=200., specified=False, nested=True, spec_bdy_width=5, relax_zone=4, grid_id=2)
exp = N(domains=(N(run=root, grid_id=1), N(run=nest, grid_id=2)))
"""


def test_importing_the_module_changes_nothing():
    assert _python("import os, gpuwm.library\nfrom gpuwm.core import regional_speed\n"
                   "print(regional_speed.fast_defaults_active(), 'ARWEN_PLUS' in os.environ)").split() == ["False", "False"]


def test_enter_takes_the_commands_defaults_and_decides_for_the_configuration():
    said = _python(NEST + "import gpuwm.library as library\nfirst = library.enter()\n"
                   "print(len(first['fast_defaults']) > 10, first['arwen_plus']['on'])\n"
                   "second = library.enter(exp)\nprint(second['arwen_plus']['on'], len(second['arwen_plus']['domains']))")
    assert said.split() == ["True", "False", "True", "2"]


@pytest.mark.parametrize("environment, call", [({}, "enter(exp, fast=False)"), ({"GPUWM_FAST_DEFAULTS": "0"}, "enter(exp)")])
def test_the_ordinary_kernels_stay_when_asked_for(environment, call):
    said = _python(NEST + f"import gpuwm.library as library\nout = library.{call}\n"
                   "print(out['fast_defaults'], out['arwen_plus']['on'])", **environment)
    assert said.split() == ["[]", "False"]


def test_strict_numerics_refuses_a_fast_switch_by_name():
    env = {**os.environ, "GPUWM_NUMERICS": "strict", "GPUWM_RRTMG_FAST": "1"}
    done = subprocess.run([sys.executable, "-c", "import gpuwm.library as library; library.enter()"], env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode != 0 and "GPUWM_RRTMG_FAST" in done.stderr


def test_warm_waits_for_every_job(monkeypatch):
    from gpuwm import kernel_plan, kernel_prewarm, library
    counts = iter([(0, 3), (1, 3), (3, 3)])
    monkeypatch.setattr(library, "enter", lambda experiment: {})
    monkeypatch.setattr(kernel_prewarm, "start_plan", lambda experiment: {"entries": 3})
    monkeypatch.setattr(kernel_plan, "jobs_done", lambda: next(counts))
    monkeypatch.setattr(library.time, "sleep", lambda seconds: None)
    seen = []
    out = library.warm(object(), wait=True, progress=lambda done, total: seen.append((done, total)))
    assert out["finished"] and out["jobs"] == 3 and seen == [(0, 3), (1, 3), (3, 3)]
    monkeypatch.setattr(kernel_prewarm, "start_plan", lambda experiment: None)
    assert library.warm(object()) is None
