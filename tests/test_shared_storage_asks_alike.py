"""A run builds the shared storage its price holds: every place that builds it asks one question, and every place that
prices a forecast is known by what it builds.

THE BREAKAGE (3.1.4 before its release): the price of a lone main domain became that of its phase storage, which has no
shared radiation workspace.  Two doors knew it; the third, ``gpuwm run --met-em``, had its own copy of the question, built
the workspace all the same and stopped before the first step.  Ensembles priced their members at the same lower price
and would have put more of them on a card than the ordinary storage of a member lets stand there.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from gpuwm.core import model, preflight as pf, resident_main as main
from test_child_workspace import DEVICE
from test_resident_main import door, quote, root  # noqa: F401  (door is the settings fixture)

ROOT = Path(__file__).resolve().parents[1]
#: Where a shared radiation workspace is built without a run's price: what the place builds it for.
OTHER_BUILDERS = {
    "gpuwm/ensemble/batch_rrtmgp.py": "one workspace of a batch, in the batch's own ledger",
    "gpuwm/verify/cases/real74_n5s.py": "a tree of five domains, which has no phase storage",
}
#: Who asks for the price of a forecast, and what stands for it on the card.
PRICES = {
    "gpuwm/core/model.py": "asks builds_shared_radiation_workspace with this price",
    "gpuwm/core/preflight.py": "the price itself, and the doors' own admission",
    "gpuwm/core/resident_main.py": "the two prices of a lone main domain",
    "gpuwm/core/streaming.py": "whole or in windows, for the doors that take the phase storage",
    "gpuwm/core/devices.py": "whether one card holds the domain whole, as a run on one card would",
    "gpuwm/core/devices_memory.py": "a domain split over cards, which phase storage refuses",
    "gpuwm/downscale_pricing.py": "an offline nest, not a main domain",
    "gpuwm/ensemble/les_batch.py": "asks for the ordinary storage",
    "gpuwm/prepared_domain_tree_forecast.py": "the door's own price",
    "gpuwm/smoke_execution.py": "a run with smoke, whose species phase storage refuses",
    "gpuwm/storm_nests.py": "a parent with its nests",
}


def _calls(name):
    """{file: the functions that call ``name``}, over the engine's own sources."""
    found = {}
    for path in sorted((ROOT / "gpuwm").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if name not in text:
            continue

        def walk(node, inside):
            for child in ast.iter_child_nodes(node):
                here = child if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else inside
                if isinstance(child, ast.Call) and getattr(child.func, "id", getattr(child.func, "attr", None)) == name:
                    found.setdefault(path.relative_to(ROOT).as_posix(), []).append(here)
                walk(child, here)
        walk(ast.parse(text), None)
    return found


def test_every_builder_of_the_shared_workspace_asks_the_one_question():
    builders = _calls("SharedRRTMGPChunkWorkspace")
    assert {"gpuwm/core/model.py", "gpuwm/prepared_domain_tree_forecast.py"} <= set(builders)
    asks = _calls("builds_shared_radiation_workspace")
    for path, functions in builders.items():
        if path in OTHER_BUILDERS:
            continue
        names = {function.name for function in asks.get(path, ())}
        assert {function.name for function in functions} <= names, (
            f"{path} builds a SharedRRTMGPChunkWorkspace without asking gpuwm.core.model.builds_shared_radiation_workspace")


def test_no_door_restates_the_question():
    """The two halves of the question stand together in the helper only."""
    builders = set(_calls("SharedRRTMGPChunkWorkspace")) - {"gpuwm/core/model.py", *OTHER_BUILDERS}
    assert not builders & set(_calls("uses_modern_rrtmgp_workspace"))


def test_every_price_of_a_forecast_is_known_by_what_the_run_builds():
    asked = set(_calls("estimate_experiment"))
    assert asked == set(PRICES), (
        "a new caller of estimate_experiment: name here what its run builds, or ask "
        "gpuwm.core.resident_main.ordinary_storage_estimate where the run builds the ordinary storage")
    assert {"gpuwm/ensemble/production.py", "gpuwm/ensemble/packing_policy.py"} <= set(_calls("ordinary_storage_estimate"))


@pytest.mark.parametrize("mp", [8, 18])
def test_the_price_and_the_storage_are_one_plan(mp):
    exp = root(mp, dx=3000., dy=3000., dt=15., nx=449, ny=369)
    plan = quote(exp)
    assert isinstance(plan, main.MainEstimate) and plan.workspace_bytes == 0
    assert model.uses_modern_rrtmgp_workspace(exp) and not model.builds_shared_radiation_workspace(exp, plan)
    own = main.ordinary_storage_estimate(exp, profile=DEVICE)
    assert not isinstance(own, main.MainEstimate) and model.builds_shared_radiation_workspace(exp, own)
    built = model.SharedRRTMGPChunkWorkspace(nz=exp.root.run.nz, column_chunk=exp.column_chunk,
                                             p_top=exp.vertical.p_top, _array_module=np)
    assert own.workspace_bytes == built.nbytes and own.peak_envelope_bytes > plan.peak_envelope_bytes
    assert not model.builds_shared_radiation_workspace(None, plan)
