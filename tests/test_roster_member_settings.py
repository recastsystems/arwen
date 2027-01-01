"""Every storm-scale member should load the same way from a saved arm as from its roster."""
from datetime import datetime
import tomllib

import pytest

from gpuwm import domain_wizard as wizard
from gpuwm.ensemble import roster_door as door
from gpuwm.ensemble.member_variants import variant_configuration
from gpuwm.ensemble.wofs_recipe import PHYSICS_ARMS, THOMPSON_BASE_PHYSICS_ARMS, member_physics
from gpuwm.hrrr_route_inputs import ROUTE_DEFAULT_PHYSICS_PROFILE
from gpuwm.toml_document import emit_experiment_toml


START = datetime(2026, 11, 18, 6)
ARMS = dict((*PHYSICS_ARMS, *THOMPSON_BASE_PHYSICS_ARMS))


def _hrrr():
    return tomllib.loads(wizard.render_config(
        name="members", start_time=START, hours=12, projection=wizard._projection_entries(41.5, -94., "auto"),
        dims=[(400, 320)], ratios=[], root_dx_m=3000., fetch_hints=wizard._candidate_fetch_hints("hrrr"),
        case_data=None, profile=ROUTE_DEFAULT_PHYSICS_PROFILE))


def test_saved_and_planned_physics_match_for_every_storm_scale_member():
    # Every size is a prefix. Include both shipped lists, the extra donor pairs,
    # and a full repeat of the seven choices on both alternating starts after row 28.
    raw = _hrrr()
    assert raw["shared"]["aer_opt"] == 3
    cases = {}
    for size in (8, 16, 42):
        roster = door.packaged_roster(f"storm-scale-{size}", START)
        assert len(roster.rows) == size
        for row in roster.rows:
            arm = ARMS[row.get("physics", "base")]
            planned = door._physics(roster, row, raw)
            for settings in (planned, arm):
                selected = variant_configuration(raw, {"name": row["id"], "physics": settings})
                text = emit_experiment_toml(selected)
                if text not in cases:
                    cases[text] = wizard.experiment_from_text(text, source="member.toml").root.run
                run = cases[text]
                assert (run.mp_physics, run.bl_pbl_physics, run.aer_opt) == (
                    arm.get("mp_physics", 28), arm.get("bl_pbl_physics", 5), 0 if arm else 3), row["id"]
    assert raw["shared"]["aer_opt"] == 3


@pytest.mark.parametrize("mode", [1, 2])
def test_member_keeps_independent_aerosol_inputs(mode):
    raw = _hrrr()
    raw["shared"]["aer_opt"] = mode
    arm = ARMS["thompson-myj"]
    for settings in (member_physics(raw, arm), arm):
        assert variant_configuration(raw, {"physics": settings})["shared"]["aer_opt"] == mode


def test_a_member_only_resets_inherited_thompson_optics_on_the_grids_that_lost_the_numbers():
    raw = {"shared": {"mp_physics": 28, "aer_opt": 3}, "domain": [{"aer_opt": 3}, {"aer_opt": 2}]}
    arm = ARMS["thompson-myj"]
    for settings in (member_physics(raw, arm), arm):
        selected = variant_configuration(raw, {"physics": settings})
        assert selected["shared"]["aer_opt"] == selected["domain"][0]["aer_opt"] == 0
        assert selected["domain"][1]["aer_opt"] == 2
    assert variant_configuration(raw, {"physics": {"mp_physics": "tempo"}})["shared"]["aer_opt"] == 3


def test_a_member_explicitly_asking_for_incompatible_optics_is_still_refused():
    raw = _hrrr()
    selected = variant_configuration(raw, {"physics": {**ARMS["thompson-myj"], "aer_opt": 3}})
    with pytest.raises(ValueError, match="aer_opt=3") as error:
        wizard.experiment_from_text(emit_experiment_toml(selected), source="member.toml")
    lines = str(error.value).splitlines()
    assert len(lines) == 2 and "mp_physics=8" in lines[0] and "aer_opt=0" in lines[1]
