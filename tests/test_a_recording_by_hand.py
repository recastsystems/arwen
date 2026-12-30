"""``python -m tilestream.step_record experiment.toml`` makes the record that a run of the file finds.

THE BREAKAGE THIS PREVENTS (30 Dec 2026): the command recorded outside a forecast's door, without the fast numerics and
without the fused steps.  A user waited for the recording, and every run answered that it had no record of its suite: "fast
is True here and False there"."""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: The recorder in a process of its own; only the steps on the card are left out.
RECORD = """
import dataclasses, sys
from tilestream import step_record as sr
def record(cfg, **_):
    key = sr.suite_key(cfg)
    return {"schema": sr.SCHEMA, "suite": key, "key": sr._digest(key), "program": sr.program(), "nz": cfg.nz, "forms": [sr.form(cfg)],
            "carriers": {"state/thp": 196.0}, "kinds": dict.fromkeys(sr.wanted_kinds(cfg), {}), "handed": [], "held": sr.held()}
sr.record = record
raise SystemExit(sr.main(sys.argv[1:]))
"""
#: A run in a process of its own, up to where its door has settled what it takes: then it looks for the record of each domain.
RUN = """
import json, sys
from types import SimpleNamespace
from gpuwm import prepared_domain_tree_forecast as tree, prepared_single_domain_forecast as single
from gpuwm.experiment import load_experiment
from tilestream import step_record as sr
class Settled(Exception): pass
def here(*_):
    raise Settled
exp = load_experiment(sys.argv[1])
try:
    if len(exp.domains) == 1:
        single.say_forms_moved_since = here
        single.run_prepared_forecast(SimpleNamespace(experiment=exp, prepared_header=object()), output_directory="none")
    else:
        sr.finish = here
        tree.run_prepared_tree(SimpleNamespace(experiment=exp, prepared_headers={}), output_directory="none", io_mode="none")
except Settled:
    print("FOUND", json.dumps([sr.find(d.run)[1] for d in exp.domains]))
"""


#: A run that has its list recorded, and what it is told where that fails.
BESIDE = """
import os
from gpuwm.config import RunConfig
from tilestream import step_record as sr
os.chdir("run")
sr.begin(RunConfig(nx=96, ny=80, nz=10, dx=3000.0, dy=3000.0, ztop=16000.0, dt=20.0, run_seconds=0.0, moist=True, mp_physics=8, specified=True))
print("SAID", sr.finish())
"""


def _python(code, *words, folder, **variables):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ARWEN_PLUS", "GPUWM_FAST_DEFAULTS", "GPUWM_NUMERICS", "GPUWM_FWD_SPEED"))}
    env.update(GPUWM_STEP_RECORDS=str(folder), GPUWM_OFFLINE="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT), **variables)
    code = code if isinstance(code, list) else ["-P", "-c", code]
    return subprocess.run([sys.executable, *code, *map(str, words)], env=env, cwd=folder, capture_output=True, text=True, timeout=300)


def _missed(path, folder, **variables):
    done = _python(RUN, path, folder=folder, **variables)
    line = next((line for line in done.stdout.splitlines() if line.startswith("FOUND ")), None)
    assert line, done.stdout[-2000:] + done.stderr[-2000:]
    return json.loads(line[6:])


@pytest.fixture
def files(tmp_path):
    """One domain, the same with moist theta (its run takes fewer of the fused steps), and two nested domains."""
    one = (ROOT / "configs" / "conus3km.toml").read_text(encoding="utf-8")
    moist, changed = re.subn(r"(?m)^\[shared\]$", "[shared]\nuse_theta_m = 1", re.sub(r"(?m)^use_theta_m.*\n", "", one))
    assert changed == 1
    for name, text in ("one", one), ("moist", moist), ("nest", (ROOT / "configs" / "real74_2dom_gf.toml").read_text(encoding="utf-8")):
        (tmp_path / f"{name}.toml").write_text(text, encoding="utf-8")
    return lambda name: tmp_path / f"{name}.toml"


def test_a_run_finds_the_records_of_the_files_named_to_the_recorder(files, tmp_path):
    """Several files in one call: each run has settled for itself which fused steps it takes."""
    names = "one", "moist", "nest"
    for name in names:
        assert all("no record of this physics suite" in why for why in _missed(files(name), tmp_path))
    done = _python(RECORD, *map(files, names), folder=tmp_path)
    assert done.returncode == 0 and done.stdout.count("RECORDED ") == 4 and "NO RUN" not in done.stdout, done.stdout + done.stderr
    held = {json.dumps(json.loads(path.read_text())["suite"]["switches"]["fused"]) for path in tmp_path.glob("*.json")}
    assert len(held) > 1        # the files do ask for different steps
    assert {name: _missed(files(name), tmp_path) for name in names} == {"one": [None], "moist": [None], "nest": [None, None]}


def test_a_run_with_a_variable_of_its_own_finds_what_was_recorded_with_it(files, tmp_path):
    for variables in (dict(GPUWM_NUMERICS="strict"), dict(GPUWM_FAST_DEFAULTS="0"), dict(ARWEN_PLUS="0")):
        assert _python(RECORD, files("one"), folder=tmp_path, **variables).returncode == 0
        assert _missed(files("one"), tmp_path, **variables) == [None]
        assert _missed(files("one"), tmp_path) != [None]


def test_a_record_that_no_run_takes_is_said(files, tmp_path):
    done = _python(RECORD, files("one"), folder=tmp_path, GPUWM_RECORDED_TRANSFERS="0")
    assert done.returncode == 1 and "NO RUN TAKES IT: GPUWM_RECORDED_TRANSFERS=0" in done.stdout


def test_without_a_file_the_recorder_says_what_it_takes(tmp_path):
    done = _python(["-m", "tilestream.step_record"], folder=tmp_path)
    assert done.returncode == 2 and "tilestream.step_record experiment.toml" in done.stderr and not done.stdout


def test_a_file_of_the_users_in_the_run_folder_does_not_end_the_recording(tmp_path):
    """Breakage: a run started beside a file named random.py had its recording read that file for Python's own."""
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "random.py").write_text("raise SystemExit('the random.py of the run folder')", encoding="utf-8")
    done = _python(BESIDE, folder=tmp_path)
    assert "SAID " in done.stdout, done.stdout + done.stderr
    assert "random.py" not in done.stdout       # without a card it ends for that reason
