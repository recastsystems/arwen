"""No microphysics, boundary-layer or cumulus scheme refuses a column of 150 levels, and none is deeper than its page says.

THE BREAKAGE THIS PREVENTS: eleven schemes held a whole column in an array of 80 or 128 levels and refused a deeper domain at the
start, each with a limit of its own that WRF does not have.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from gpuwm.physics_compat import PhysicsVerticalPreflightError, validate_resolved_physics_vertical_levels

REGISTRY = json.loads((Path(__file__).resolve().parents[1] / "gpuwm/physics_registry_v2.json").read_text(encoding="utf-8"))
SELECTORS = {"microphysics": "mp_physics", "pbl": "bl_pbl_physics", "cumulus": "cu_physics"}


def _numbers(component):
    """Every number of the component that a run can choose, from the registry's own table."""
    options, key = REGISTRY["components"][component]["options"], SELECTORS[component]
    return {row["selectors"][key]: name for name, row in options.items() if row["implemented"] and row["selectors"].get(key)}


ROWS = [(component, number, name) for component in SELECTORS for number, name in sorted(_numbers(component).items())]


def test_the_table_is_the_registrys():
    assert {component: len(_numbers(component)) for component in SELECTORS}["microphysics"] >= 20
    assert len(_numbers("pbl")) >= 12 and len(_numbers("cumulus")) >= 12


@pytest.mark.parametrize("component,number,name", ROWS, ids=[f"{c}-{n}" for c, n, _ in ROWS])
def test_a_column_of_150_levels_is_taken(component, number, name):
    chosen = dict(nz=150, cu_physics=0, sf_surface_physics=0, mp_physics=0, bl_pbl_physics=0, ra_lw_physics=0, ra_sw_physics=0,
                  sf_sfclay_physics=0, ra_rrtmg_variant="rte-rrtmgp")
    chosen[SELECTORS[component]] = number
    try:
        validate_resolved_physics_vertical_levels(chosen)
    except PhysicsVerticalPreflightError as refusal:
        pytest.fail(f"{name}: {refusal}")
