"""A forecast begun with an older gpuwm goes on after an upgrade, with the settings it began with.

This file stands apart from the tests of the parts on purpose.  Those tests came with the code they test, so a join of
branches that lost the code lost them too and stayed green.  Each case here is red on a tree without that code.
"""
import ast
import copy
import dataclasses
import importlib.util
import json
import tomllib
from pathlib import Path

import pytest

#: Every module that takes a checkpoint over, and the call by which it takes the settings from it.
DOORS = {
    "gpuwm.metem_forecast": "keep_checkpoint_settings",
    "gpuwm.wrfinput_forecast": "keep_checkpoint_settings",
    "gpuwm.prepared_single_domain_forecast": "keep_settings",
    "gpuwm.prepared_domain_tree_forecast": "keep_settings",
    "gpuwm.runtime": "keep_settings",
    "gpuwm.offline_child_run": "nest_settings",
    "gpuwm.moving_downscale": "nest_settings",
}
#: Two defaults that moved after 3.1.2 and act in most runs: the new form and the one 3.1.2 ran.
MOVED = {"mu_relax_version": ("wrf_481", "wrf_480"), "diff_opt1_version": ("wrf_481", "wrf_480")}


@pytest.fixture
def old_run(monkeypatch):
    """Today's configuration without a word on the moved settings, and a checkpoint of the same run by 3.1.2."""
    import gpuwm.numerics
    from gpuwm.experiment import build_experiment
    from gpuwm.experiment_document import render_experiment_document
    from gpuwm.io import restart
    from test_wrf_scalar_pblmix import _tree
    monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda: False)
    raw = _tree((5,))
    raw["shared"].update(mp_physics=6, scalar_pblmix=1, km_opt=4, diff_opt=1)
    now = build_experiment(tomllib.loads(render_experiment_document(raw)), source="case.toml")
    run = now.root.run
    assert {key: getattr(run, key) for key in MOVED} == {key: new for key, (new, _) in MOVED.items()}
    before = dataclasses.replace(run, **{key: old for key, (_, old) in MOVED.items()})
    header = {"producer": {"version": "3.1.2"}, "config": dict(restart.configuration_echo(before)), "domain_ids": [1]}
    monkeypatch.setattr(restart, "read_restart_header", lambda path: copy.deepcopy(header))
    monkeypatch.setattr(restart, "tree_restart_members", lambda path: {1: "d01.npz"})
    return now


def test_a_run_of_3_1_2_keeps_what_nobody_named(old_run):
    from gpuwm.io import restart_continuation
    assert hasattr(restart_continuation, "keep_settings"), "this tree lacks the rule that a run keeps its settings"
    kept = restart_continuation.keep_settings(old_run, "d01.npz", {1: frozenset()}).root.run
    assert {key: getattr(kept, key) for key in MOVED} == {key: old for key, (_, old) in MOVED.items()}


@pytest.mark.parametrize("door", sorted(DOORS))
def test_every_door_takes_the_settings_from_the_checkpoint(door):
    tree = ast.parse(Path(importlib.util.find_spec(door).origin).read_text("utf-8"))
    called = {getattr(node.func, "id", getattr(node.func, "attr", None)) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    assert DOORS[door] in called, f"{door} goes on from a checkpoint with today's defaults: it never calls {DOORS[door]}"


def test_a_chain_of_3_1_2_is_not_refused_for_its_record(tmp_path):
    """Until 3.1.3 the record of a following nest did not note the call that made it."""
    from gpuwm import moving_downscale as moving
    record = {"schema": moving.MOVING_CHILD_SCHEMA, "child": {}, "segments": [{"index": 0, "result": "PASS"}]}
    (tmp_path / moving.MOVING_CHILD_RECORD).write_text(json.dumps(record), encoding="utf-8")
    assert moving._earlier_record(tmp_path) == record
