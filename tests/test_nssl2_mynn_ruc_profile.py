"""A ready-made storm profile and readable answers from the physics check."""
from argparse import ArgumentParser
import json

import pytest

from gpuwm import domain_wizard, physics_catalog
from gpuwm.core.nssl2_contract import resolve_nssl2_mode_for_config
from gpuwm.experiment import load_experiment
from gpuwm.physics_menu import default_profile_for, profile_route_blocker


PROFILE = "nssl2-mp18-mynn-mynn-ruc-rte-rrtmgp-v1"


def test_domain_writes_the_nssl_two_moment_profile(tmp_path):
    assert PROFILE in domain_wizard.WIZARD_PHYSICS_PROFILES
    parser = ArgumentParser()
    domain_wizard.register_cli(parser.add_subparsers())
    path = tmp_path / "storms.toml"
    args = parser.parse_args([
        "domain", "--source", "hrrr", "--cycle", "2024-05-21T12", "--hours", "1",
        "--point", "41,-95", "--point-extent-km", "1200", "--root-dx", "3",
        "--card", "32gb", "--out", str(path), "--physics-profile", PROFILE])
    args.explain = False
    assert domain_wizard.domain_main(args) == 0
    run = load_experiment(path).root.run
    assert run.dx == run.dy == 3000 and (run.nx, run.ny) == (400, 320)
    assert run.mp_physics == 18 and resolve_nssl2_mode_for_config(run).two_moment
    assert (run.bl_pbl_physics, run.sf_sfclay_physics) == (5, 5)
    assert (run.sf_surface_physics, run.num_soil_layers) == (3, 9)
    assert (run.ra_lw_physics, run.ra_sw_physics, run.cu_physics) == (4, 4, 0)


def test_nssl_preset_names_the_same_suite_on_single_and_nested_grids():
    preset = physics_catalog.preset("nssl-mynn-ruc")
    assert preset["suite"] == PROFILE and preset["dx_km"] == 3
    for source in ("hrrr", "era5", "gfs", "rrfs"):
        for domains in (1, 2):
            assert profile_route_blocker(PROFILE, source, domains=domains) is None
            assert default_profile_for(source, finest_dx_m=3000, domains=domains) != PROFILE
    verdict = physics_catalog.check({"preset": preset["id"], "source": "hrrr"})
    assert verdict["valid"] and verdict["named_suite"] == PROFILE


@pytest.mark.parametrize("body, typo", [
    ({"microphysic": "nssl2-mp18"}, "microphysic"),
    ({"choices": {"radiation": {"longwave": 4, "shortwave": 4, "extra": 1}}}, "extra"),
    ({"radiation": {"longwave": 4, "shortwav": 4}}, "shortwav"),
])
@pytest.mark.parametrize("as_json", (False, True))
def test_catalog_names_unknown_keys_briefly(body, typo, as_json, capsys):
    parser = ArgumentParser()
    physics_catalog.register_cli(parser.add_subparsers())
    args = parser.parse_args(["physics-catalog", "--check", json.dumps(body)])
    args.json = as_json
    code = args.func(args)
    out, err = capsys.readouterr()
    assert code == 2, out[:150]
    words = json.loads(out)["error"] if as_json else err
    assert repr(typo) in words
    assert len(words.splitlines()) <= 2 and len(words) <= 150
