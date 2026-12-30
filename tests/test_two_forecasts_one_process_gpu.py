"""Two forecasts with different physics in one Python process: each writes the words it writes alone.

THE BREAKAGE THIS PREVENTS (30 Dec 2026): a script that ran one suite and then another in the same process launched the
boundary layer's kernel of the first with the work rows of the second, and the fields were not finite.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import requires_gpu

pytest.importorskip("cupy")
pytestmark = [pytest.mark.gpu, requires_gpu]

ROOT = Path(__file__).resolve().parents[1]

#: One process runs the suites of its command line one after another and prints the words each leaves after four steps.
CHILD = """
import gc, json, sys
import cupy as cp
from tests import test_settled_step_gpu as one
hrrr, words = one.CASES["hrrr"]
one.CASES["older"] = (hrrr, {**words, "bl_mynn_version": "wrf_480"})
one.CASES["thompson"] = (hrrr, {**words, "mp_physics": 8, "thompson_version": "wrf_461", "thompson_fork_snow_fall": "blend"})
said = []
for case in sys.argv[1:]:
    state, advance = one._forecast(case)
    for _ in range(4):
        advance()
    cp.cuda.get_current_stream().synchronize()
    assert bool(cp.isfinite(state.thp).all()) and bool(cp.isfinite(state.u).all()), case
    said.append([case, sorted([*name, word] for name, word in one._words(state).items())])
    del state, advance
    gc.collect()
print("WORDS " + json.dumps(said))
"""


def _run(arwen_plus, *cases):
    env = {name: value for name, value in os.environ.items() if name != "ARWEN_PLUS"}
    env.update(GPUWM_NUMERICS="fast", GPUWM_FAST_DEFAULTS="1", GPUWM_KERNEL_IMAGES_FETCH="0", PYTHONPATH=str(ROOT))
    if arwen_plus is not None:
        env["ARWEN_PLUS"] = arwen_plus
    done = subprocess.run([sys.executable, "-c", CHILD, *cases], env=env, cwd=ROOT, capture_output=True, text=True,
                          timeout=1800)
    lines = [line for line in done.stdout.splitlines() if line.startswith("WORDS ")]
    assert done.returncode == 0 and lines, done.stderr[-3000:]
    return json.loads(lines[-1][len("WORDS "):])


@pytest.mark.parametrize("arwen_plus", [None, "1"])
def test_a_second_forecast_in_a_process_writes_what_it_writes_alone(arwen_plus):
    order = ("older", "hrrr", "nssl", "thompson", "older")
    together = _run(arwen_plus, *order)
    assert [case for case, _ in together] == list(order)
    alone = {case: _run(arwen_plus, case)[0][1] for case in dict.fromkeys(order)}
    for place, (case, words) in enumerate(together):
        assert len(words) > 100
        other = [name for name, kept in zip(words, alone[case]) if name != kept]
        assert len(words) == len(alone[case]) and not other, (place, case, other[:5])
