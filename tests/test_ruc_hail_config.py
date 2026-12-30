"""The RUC melt option is a forecast choice. Restart binds it, preparation does not."""
from dataclasses import replace
from datetime import datetime

import pytest

from gpuwm.config import ConfigurationRefused, RunConfig, validate_run_config
from gpuwm.core.model import restart_identity_payload
from gpuwm.experiment import build_experiment, domain_config_document
from gpuwm.hrrr_route_inputs import render_namelist_input
from gpuwm.ingest.prepared_cache import effective_prepared_domain_config
from gpuwm.io import restart
from gpuwm.physics_source_defaults import read_physics_selector_comment, with_physics_selector_comment


def _config(**options):
    return RunConfig(nx=24, ny=24, nz=8, dx=3000., dy=3000., ztop=10000.,
                     dt=6., run_seconds=60., moist=True, mp_physics=6, sf_surface_physics=3,
                     num_soil_layers=9, sf_sfclay_physics=1, bl_pbl_physics=1, **options)


@pytest.mark.parametrize("bad", (0, 1, "true", None))
def test_hail_melt_is_a_strict_boolean(bad):
    with pytest.raises(ConfigurationRefused, match="ruc_hail_melt"):
        validate_run_config(_config(ruc_hail_melt=bad))
    with pytest.raises(ValueError, match="ruc_hail_melt"):
        with_physics_selector_comment("&physics\n/\n", {"ruc_hail_melt": bad})


@pytest.mark.parametrize("on", (False, True))
def test_hail_melt_echo_and_resume(on):
    exp = build_experiment({
        "experiment": dict(name="hail", start_time=datetime(2026, 1, 1), run_seconds=60., restart_interval_s=0.),
        "shared": dict(ruc_hail_melt=on, nz=8, ztop=10000., moist=True, mp_physics=6,
                       sf_surface_physics=3, sf_sfclay_physics=1, num_soil_layers=9, bl_pbl_physics=1),
        "domain": [dict(grid_id=1, parent_id=0, i_parent_start=1, j_parent_start=1, parent_grid_ratio=1,
                        parent_time_step_ratio=1, nx=24, ny=24, time_step=6, dx=3000., history_interval_s=60.)],
    }, source="hail test")
    cfg = exp.root.run
    assert cfg.ruc_hail_melt is on
    other = replace(cfg, ruc_hail_melt=not on)
    selectors = read_physics_selector_comment(render_namelist_input(exp))
    assert selectors.get("ruc_hail_melt", RunConfig.ruc_hail_melt) is on
    echo = restart.configuration_echo(cfg)
    assert ("ruc_hail_melt" in echo) is on
    assert restart._run_config_from_header(echo).ruc_hail_melt is on
    restart._require_config_match(echo, cfg, "checkpoint")
    with pytest.raises(restart.RestartMismatchError, match="ruc_hail_melt"):
        restart._require_config_match(echo, other, "checkpoint")
    assert restart._configuration_fingerprint(cfg) != restart._configuration_fingerprint(other)
    public = domain_config_document(exp.root)
    assert public["run"].get("ruc_hail_melt", False) is on
    assert ("ruc_hail_melt" in restart_identity_payload(exp)["domains"][0]["run"]) is on
    changed = domain_config_document(replace(exp.root, run=other))
    assert effective_prepared_domain_config(public) == effective_prepared_domain_config(changed)


def test_inactive_and_legacy_runs_keep_their_identity():
    cfg = _config(ruc_hail_melt=False)
    assert not cfg.ruc_snow_closure
    assert "ruc_hail_melt" not in restart.configuration_echo(cfg)
    noah = replace(cfg, sf_surface_physics=2, num_soil_layers=4)
    assert restart.configuration_echo(noah) == restart.configuration_echo(replace(noah, ruc_hail_melt=True))


def test_only_corrected_ruc_carries_hail_within_snow():
    from gpuwm.core.preflight import physics_array_shapes
    from gpuwm.ingest.relocation_init import surface_continuation_fields
    from gpuwm.ingest.wrfrst import fields_restore_plan
    from tilestream.physics_inventory import is_absent_tolerant, is_checkpointed

    cfg = _config(ruc_hail_melt=True)
    name = "ruc_hail_pack"
    key = "fields/" + name
    for run in (cfg, replace(cfg, mp_physics=18), replace(cfg, mp_physics=7)):
        assert physics_array_shapes(run)[key] == (run.ny, run.nx)
        assert name in surface_continuation_fields(run, interpolate=True)
    assert is_checkpointed(key) and not is_absent_tolerant(key)
    assert fields_restore_plan(name, {"SNOW", "SNOWH"}, cfg)[:2] == ("cold", 0.0)
    for run in (replace(cfg, ruc_hail_melt=False),
                replace(cfg, sf_surface_physics=2, num_soil_layers=4)):
        assert key not in physics_array_shapes(run)
        assert name not in surface_continuation_fields(run)


def test_moved_hail_follows_its_own_ground():
    from types import SimpleNamespace

    import numpy as np

    from gpuwm import offline_child_carry as carry
    from gpuwm.ingest.moved_ground import ParentGround
    from gpuwm.ingest.relocation_continuation import stage_relocation_continuation

    name = "ruc_hail_pack"
    cfg = SimpleNamespace(nx=8, ny=6, grid_id=2, spec_zone=0)
    plan = carry._plan(cfg, (1, 0))
    old = np.arange(48, dtype=np.float32).reshape(cfg.ny, cfg.nx)
    key = "fields/" + name
    moved, _ = carry.merge_payload({key: old}, {key: np.zeros_like(old)}, plan, cfg)
    np.testing.assert_array_equal(moved[key][:, :-1], old[:, 1:])
    assert not moved[key][:, -1].any()

    static = dict(LANDMASK=np.ones_like(old), LU_INDEX=np.ones_like(old), HGT_M=np.zeros_like(old))
    child = SimpleNamespace(grid_id=2, run=cfg, parent_grid_ratio=3, i_parent_start=2, j_parent_start=1)
    captured = dict(grid_id=2, fields={name: old}, static_fields=static)
    for fields, expected in (({}, 0.), ({name: np.full_like(old, 0.75)}, 0.75)):
        parent = SimpleNamespace(state=SimpleNamespace(physics=SimpleNamespace(fields=fields)))
        result = stage_relocation_continuation(
            captured, child, static, plan=plan,
            parent_ground=lambda new: ParentGround(child, parent, static, static, {}, new=new))
        np.testing.assert_array_equal(result.land[name][:, :-1], old[:, 1:])
        np.testing.assert_array_equal(result.land[name][:, -1], expected)
