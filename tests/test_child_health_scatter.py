"""A health-only tick can publish a failure survey from the detached store."""
import ast
import inspect
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("step_index", [49, 50, 750])
def test_health_survey_reads_the_failing_tile(monkeypatch, step_index):
    from gpuwm import offline_child_run as child
    from gpuwm.core import dycore
    from tilestream import physics_inventory as inventory

    # Exercise the actual child call site's decision without duplicating
    # the integration loop or running an atmospheric solve.
    tree = ast.parse(inspect.getsource(child._run))
    decision, = [arg.value for arg in ast.walk(tree)
                 if isinstance(arg, ast.keyword) and arg.arg == "_defer_ephemeral_outputs"]
    args = dict(step_index=step_index, health_due=step_index % 50 == 0, live=None, output_due=step_index == 750,
                checkpoint_due={1000}, strips=None, child_files=None, steps=1000)
    defer = eval(compile(ast.Expression(decision), "<child step>", "eval"),
                 {"__builtins__": {}}, args)
    # Files that follow the child read its store after every step.
    assert not eval(compile(ast.Expression(decision), "<child step>", "eval"),
                    {"__builtins__": {}}, dict(args, child_files=object()))

    # W triggers the health failure. The follow-up survey also needs
    # pressure and both inverse-density fields from this same step.
    monkeypatch.setattr(dycore, "cp", SimpleNamespace(get_array_module=lambda a: np))
    monkeypatch.setattr(inventory, "_standalone_mynn", lambda cfg: True)
    import gpuwm.core.physics_inventory as physics
    monkeypatch.setattr(physics, "physics_reuses_pbl_composition", lambda cfg: False)
    run = SimpleNamespace(pre_step_hook=None, store={}, tiles=[
        SimpleNamespace(physics=SimpleNamespace(eclipse=None))])
    store = {"state/" + k: np.ones((3, 4, 5), np.float32) for k in ("w", "p", "al", "alt")}
    tile = {k: np.full_like(v, np.nan) for k, v in store.items()}
    plan = inventory.StepInventory(dict)
    with plan.sweep(run, SimpleNamespace(mp_physics=18), None, {}, refl_due=args["output_due"],
                    publish_ephemeral=not defer):
        plan.select_transfers("scatter", run.tiles[0], tile, store.copy(), None)
    for k, row in tile.items():
        store[k][...] = row
    survey = child._survey_nonfinite_store(SimpleNamespace(read_store=lambda: store))
    found = {row["field"] for row in survey["fields"]}
    assert found == ({"W"} if step_index == 49 else {"W", "P", "AL", "ALT"})
