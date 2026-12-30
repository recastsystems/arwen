"""scalar_pblmix as WRF runs it (share/module_check_a_mundo.F:2491-2526 in 4.7.1), at every way to a forecast.

THE BREAKAGE: a run of mp_physics 28 or 29 that took its aerosol from the input and left scalar_pblmix at 0 mixed no
aerosol number in the boundary layer, where wrf.exe on the same settings does: 14 % from WRF's lowest level after 90
minutes. Only the namelist importer knew the rule, and only for 28; the HRRR route refused the file that said 0.
"""
import copy
import dataclasses
from dataclasses import asdict

import pytest

from gpuwm.config import RunConfig, load_config, validate_run_config
from gpuwm.experiment import build_experiment, load_experiment
from gpuwm.experiment_document import render_experiment_document
from gpuwm.io import restart, restart_continuation
from gpuwm.scheme_settings import wrf_scalar_pblmix
from test_domain_wizard import _run_wizard
from test_hrrr_configured_physics import _case, _native_tables
from test_restart import _cfg, _fill_setup, _shim_state
from test_restart_continuation import _header, _lines, _model, _written
from test_restart_preserved_forcing import _specified

CLIMATOLOGY = {"aer_init_opt": 1, "wif_input_opt": 1}
ANALYSED = {"use_rap_aero_icbc": True, "mp28_aerosol_source": "analysis"}
SYNTHETIC = {"wif_input_opt": 1, "mp28_aerosol_source": "synthetic"}


@pytest.fixture
def fast(monkeypatch):
    import gpuwm.numerics
    monkeypatch.setattr(gpuwm.numerics, "is_strict", lambda: False)


@pytest.mark.parametrize("settings, stated, runs", [
    # mp_physics 28 and 29, any boundary layer, both kinds of input aerosol
    *(({"mp_physics": mp, "bl_pbl_physics": pbl, **source}, 0, 1)
      for mp in (28, 29) for pbl in (1, 2, 5, 7, 11) for source in (CLIMATOLOGY, ANALYSED)),
    # no boundary layer mixes nothing at either value: a large-eddy nest keeps what its file has
    *(({"mp_physics": 28, "bl_pbl_physics": 0, **CLIMATOLOGY}, stated, stated) for stated in (0, 1)),
    ({"mp_physics": 28, "bl_pbl_physics": 1, "mp28_aerosol_source": "climatology"}, 0, 1),
    # not named, on a domain with lateral boundaries: the climatology, or a refusal
    ({"mp_physics": 28, "bl_pbl_physics": 2, "specified": True}, 0, 1),
    ({"mp_physics": 28, "bl_pbl_physics": 2, "nested": True}, 0, 1),
    # no input aerosol, or a scheme WRF's rule does not name
    ({"mp_physics": 28, "bl_pbl_physics": 2}, 0, 0),
    ({"mp_physics": 28, "bl_pbl_physics": 1, "specified": True, **SYNTHETIC}, 0, 0),
    ({"mp_physics": 38, "bl_pbl_physics": 1, **CLIMATOLOGY}, 0, 0),
    ({"mp_physics": 8, "bl_pbl_physics": 1, "specified": True}, 0, 0),
    # what the file asks for stays
    ({"mp_physics": 8, "bl_pbl_physics": 1}, 1, 1),
    ({"mp_physics": 28, "bl_pbl_physics": 5, "bl_mynn_version": "gsd_41", **CLIMATOLOGY}, 1, 1),
    # a MYNN that mixes the numbers itself
    *(({"mp_physics": 28, "bl_pbl_physics": 5, key: 1, **CLIMATOLOGY}, stated, 0)
      for key in ("bl_mynn_mixscalars", "bl_mynn_mixnumcon", "bl_mynn_mixaerosols") for stated in (0, 1)),
    ({"mp_physics": 28, "bl_pbl_physics": 1, "bl_mynn_mixscalars": 1, **CLIMATOLOGY}, 0, 1),
    # a boundary layer that is not called every step mixes no numbers here
    ({"mp_physics": 28, "bl_pbl_physics": 1, "bldt": 10.0, **CLIMATOLOGY}, 0, 0),
])
def test_the_rule(settings, stated, runs):
    assert wrf_scalar_pblmix({**settings, "scalar_pblmix": stated})[0] == runs
    if not stated:
        assert wrf_scalar_pblmix(settings)[0] == runs


def _tree(pbl, **shared):
    raw, target = _native_tables()
    raw["shared"].update(mp_physics=29, sf_sfclay_physics=1, bldt=0.0, cu_physics=0, **CLIMATOLOGY, **shared)
    raw["domain"][0]["bl_pbl_physics"] = pbl[0]
    if len(pbl) > 1:
        raw["domain"].append({
            "grid_id": 2, "parent_id": 1, "i_parent_start": 18, "j_parent_start": 18,
            "parent_grid_ratio": 3, "parent_time_step_ratio": 3, "nx": 30, "ny": 30,
            "history_interval_s": 300.0, "specified": False, "nested": True, "bl_pbl_physics": pbl[1]})
    return raw


@pytest.fixture(autouse=True)
def _nothing_said_yet(monkeypatch):
    from gpuwm import explain
    monkeypatch.setattr(explain, "_PRINTED_ONCE", set())


def _said(capsys):
    captured = capsys.readouterr()
    return [line for line in (captured.out + captured.err).splitlines() if "scalar_pblmix" in line]


@pytest.mark.parametrize("shared, words", [({"scalar_pblmix": 0}, "the file has 0"), ({}, "the file leaves it at 0")])
def test_a_forecast_file_runs_what_wrf_runs_and_says_so_once(tmp_path, capsys, shared, words):
    raw = _tree((1,), **shared)
    if not shared:
        raw["shared"].pop("scalar_pblmix", None)
    path = tmp_path / "ysu29.toml"
    path.write_text(render_experiment_document(raw), encoding="utf-8")
    capsys.readouterr()
    assert load_experiment(path).root.run.scalar_pblmix == 1
    line, = _said(capsys)
    assert f"warning: scalar_pblmix is 1 on d01 ({words}): WRF mixes the aerosol, cloud and ice numbers" in line
    raw["shared"]["scalar_pblmix"] = 1
    build_experiment(raw, source="stated")
    assert not _said(capsys)


def test_each_domain_is_settled_by_itself(capsys):
    """A YSU root that needs the mixing over a MYNN nest that mixes its own, and the two the other way round."""
    raw = _tree((1, 5), bl_mynn_mixscalars=1, scalar_pblmix=0)
    raw["domain"][1]["sf_sfclay_physics"] = 1
    tree = build_experiment(copy.deepcopy(raw), source="ysu over mynn")
    assert [(d.run.bl_mynn_mixscalars, d.run.scalar_pblmix) for d in tree.domains] == [(0, 1), (1, 0)]
    line, = _said(capsys)
    assert "is 1 on d01 (" in line and "d02" not in line
    raw["domain"][0]["bl_pbl_physics"] = 5
    raw["shared"].update(scalar_pblmix=1)
    tree = build_experiment(raw, source="MYNN on both")
    assert [(d.run.bl_mynn_mixscalars, d.run.scalar_pblmix) for d in tree.domains] == [(1, 0), (1, 0)]
    line, = _said(capsys)
    assert "is 0 on d01, d02 (the file has 1): MYNN mixes the numbers itself there" in line


def test_a_held_boundary_layer_starts_as_it_did_and_is_said(capsys):
    exp = build_experiment(_tree((1,), scalar_pblmix=0), source="every step")
    assert exp.root.run.scalar_pblmix == 1
    capsys.readouterr()
    raw = _tree((1,), scalar_pblmix=0)
    raw["shared"]["bldt"] = 5.0
    assert build_experiment(raw, source="held").root.run.scalar_pblmix == 0
    line, = _said(capsys)
    assert "scalar_pblmix stays 0 on d01" in line and "needs bldt = 0 here (it is 5)" in line


def test_a_run_file_without_a_tree(tmp_path, capsys):
    path = tmp_path / "one.toml"
    path.write_text("[grid]\nnx = 40\nny = 40\nnz = 20\ndx = 3000.0\ndy = 3000.0\nztop = 16000.0\n"
                    "dt = 12.0\n[run]\nrun_seconds = 3600.0\nmoist = true\nmp_physics = 28\naer_init_opt = 1\nwif_input_opt = 1\n"
                    "sf_sfclay_physics = 1\nbl_pbl_physics = 1\n", encoding="utf-8")
    assert load_config(path).scalar_pblmix == 1
    line, = _said(capsys)
    assert "warning: scalar_pblmix is 1 (the file leaves it at 0)" in line


@pytest.mark.parametrize("ladder, extra", [
    ("12", ()), ("12", ("--source", "gfs", "--cycle", "2026-07-29T18")),
    ("12-3", ("--source", "gfs", "--cycle", "2026-07-29T18")), ("auto", ("--source", "hrrr", "--cycle", "2026-07-29T18"))])
def test_the_default_setups_keep_their_numbers(tmp_path, capsys, ladder, extra):
    """gsd_41 MYNN with scalar_pblmix = 1 is written by ``gpuwm domain`` itself: what it wrote is what runs."""
    capsys.readouterr()
    rc, out = _run_wizard(tmp_path, "--explain", *extra, ladder=ladder)
    assert rc == 0
    import tomllib
    raw = tomllib.loads(out.read_text(encoding="utf-8"))
    assert not [line for line in _said(capsys) if "the file" in line]
    for table, domain in zip(raw["domain"], load_experiment(out).domains):
        written = {**raw["shared"], **table}
        assert domain.run.scalar_pblmix == written.get("scalar_pblmix", 0)
        assert domain.run.bl_mynn_mixscalars == written.get("bl_mynn_mixscalars", 0)
    assert not _said(capsys)


def test_no_shipped_profile_with_its_aerosol_named_is_moved():
    from gpuwm.physics_compat import SINGLE_DOMAIN_PHYSICS_PROFILES, single_domain_runtime_switches
    seen = 0
    for profile in SINGLE_DOMAIN_PHYSICS_PROFILES:
        switches = single_domain_runtime_switches(profile)
        if switches.get("aer_init_opt") or switches.get("mp_physics") not in (28, 29):
            seen += switches.get("mp_physics") in (28, 29)
            assert wrf_scalar_pblmix({**switches, "specified": True})[0] == switches.get("scalar_pblmix", 0), profile
    assert seen >= 2


@pytest.mark.parametrize("source", [CLIMATOLOGY, {**CLIMATOLOGY, "use_rap_aero_icbc": True}])
@pytest.mark.parametrize("mp", [28, 29])
def test_the_hrrr_route_takes_the_file_that_says_0(tmp_path, mp, source):
    from gpuwm.hrrr_configuration import resolve_root_experiment
    exp, target, config, namelist, wps = _case(tmp_path, {
        "mp_physics": mp, "sf_sfclay_physics": 1, "bl_pbl_physics": 1, "bldt": 0.0, "scalar_pblmix": 0, **source})
    assert exp.root.run.scalar_pblmix == 1
    actual, _ = resolve_root_experiment(target=target, vertical=exp.vertical, namelist_input=namelist,
        start_time=exp.start_time, run_seconds=exp.run_seconds, experiment_config=config, wps_namelist=wps)
    assert asdict(actual.root.run) == asdict(exp.root.run)


def test_a_child_forecast_is_settled_too_and_says_what_its_parent_ran(capsys):
    """A run of 3.1.2 left the numbers unmixed; its child mixes them, and its line says that the 0 is the parent's."""
    from dataclasses import asdict

    from gpuwm import downscale
    from gpuwm.config import RunConfig

    def child(mixing):
        parent = asdict(RunConfig(nx=100, ny=100, nz=40, dx=3000.0, dy=3000.0, ztop=20000.0, dt=15.0,
                                  run_seconds=3600.0, moist=True, mp_physics=28, bl_pbl_physics=1,
                                  sf_sfclay_physics=1, scalar_pblmix=mixing, specified=True, **CLIMATOLOGY))
        return downscale._derive_child_run_config(parent, parent={"dx": 3000.0, "dy": 3000.0}, ratio=3, child_nx=60,
                                                  child_ny=60, run_seconds=900.0, output_interval_s=900.0)
    assert child(1)["scalar_pblmix"] == 1 and "scalar_pblmix" not in capsys.readouterr().err
    assert child(0)["scalar_pblmix"] == 1
    assert "scalar_pblmix is 1 (the parent has 0): WRF mixes" in " ".join(capsys.readouterr().err.split())


@pytest.mark.parametrize("source", [{}, CLIMATOLOGY, ANALYSED])
@pytest.mark.parametrize("mp", [28, 29])
def test_a_start_prepared_with_0_runs_on(mp, source):
    """Both doors of a prepared start: the physics it was made with, and the domain."""
    from datetime import datetime

    from gpuwm.experiment import experiment_from_run_config
    from gpuwm.ingest.prepared_cache import (
        compare_prepared_domain_config, prepared_domain_config_identity, undelayed_identity_defaults)
    from gpuwm.physics_compat import physics_selection_differences, single_domain_physics_selection
    now = RunConfig(nx=60, ny=60, nz=40, dx=3000.0, dy=3000.0, ztop=20000.0, dt=12.0, run_seconds=3600.0, moist=True,
                    specified=True, terrain_opt=1, map_proj=1, mp_physics=mp, bl_pbl_physics=1, sf_sfclay_physics=1,
                    sf_surface_physics=2, ra_lw_physics=4, ra_sw_physics=4, scalar_pblmix=1, **source)
    before = dataclasses.replace(now, scalar_pblmix=0)
    assert physics_selection_differences(
        single_domain_physics_selection(before), single_domain_physics_selection(now), settings=now) == []
    was, exp = (experiment_from_run_config(run, datetime(2026, 1, 1)) for run in (before, now))
    cached, live = (prepared_domain_config_identity(each.root) for each in (was, exp))
    for made_by in (cached, {**cached, "run": {k: v for k, v in cached["run"].items() if k != "scalar_pblmix"}}):
        assert compare_prepared_domain_config(made_by, live, not_in_use=undelayed_identity_defaults(exp))[1] == []
    # The comparison the forecast itself makes on a single domain, after the launch's.
    from gpuwm.prepared_single_domain_forecast import _resolve_cache_identity_compatibility
    for made_by in (cached, {**cached, "run": {k: v for k, v in cached["run"].items() if k != "scalar_pblmix"}}):
        _, answer = _resolve_cache_identity_compatibility(source="gfs", observed={"domain_config": made_by}, expected={"domain_config": live})
        assert [row["field"] for row in answer["compatibility_overrides"]] == ["domain_config.run.scalar_pblmix"]
    # Another scheme's scalar mixing is the user's own, and still told apart.
    other = [prepared_domain_config_identity(experiment_from_run_config(
        dataclasses.replace(run, mp_physics=8, aer_init_opt=0, wif_input_opt=0, use_rap_aero_icbc=False,
                            mp28_aerosol_source="auto"), datetime(2026, 1, 1)).root) for run in (before, now)]
    assert compare_prepared_domain_config(*other, not_in_use=undelayed_identity_defaults(exp))[1] == ["run.scalar_pblmix"]
    with pytest.raises(ValueError, match="scalar_pblmix"):
        _resolve_cache_identity_compatibility(source="gfs", observed={"domain_config": other[0]}, expected={"domain_config": other[1]})


@pytest.mark.parametrize("version, goes_on", [("3.1.2", True), ("3.1.3", True), (None, False)])
def test_a_checkpoint_that_ran_0_goes_on_and_names_the_setting(tmp_path, monkeypatch, fast, version, goes_on):
    before = _cfg(moist=True, mp_physics=28, bl_pbl_physics=1, scalar_pblmix=0, **CLIMATOLOGY)
    now = dataclasses.replace(before, scalar_pblmix=1)
    original, path = _written(tmp_path, monkeypatch, before, version or restart_continuation._this_version())
    live = _shim_state(now, monkeypatch)
    _fill_setup(live)
    if not goes_on:             # the same release settles it before it writes: somebody changed it
        with pytest.raises(restart.RestartMismatchError, match="scalar_pblmix"):
            restart.restore_restart(path, live, now)
        return
    text = "\n".join(_lines(restart.restore_restart(path, live, now), now))
    assert "takes its aerosol from the input: scalar_pblmix runs as 1 (the checkpoint ran 0)." in text
    assert "Defaults that changed" not in text  # it is WRF's own rule and no default
    assert "scalar_pblmix = 0" not in text      # no way back to offer: the file cannot ask for 0


def test_a_scalar_pblmix_the_user_moved_is_still_refused(tmp_path, monkeypatch, fast):
    before = _cfg(moist=True, mp_physics=8, bl_pbl_physics=1, scalar_pblmix=0)
    now = dataclasses.replace(before, scalar_pblmix=1)
    _, path = _written(tmp_path, monkeypatch, before)
    live = _shim_state(now, monkeypatch)
    _fill_setup(live)
    with pytest.raises(restart.RestartMismatchError, match="scalar_pblmix"):
        restart.restore_restart(path, live, now)


def test_the_whole_runs_identity_leaves_it_to_the_domains(fast):
    cfg = _specified()

    def experiment(run):
        return {"experiment_identity": {"domains": [{"grid_id": 1, "run": run}]}}
    run = {"mp_physics": 28, "bl_pbl_physics": 1, **CLIMATOLOGY}
    now = _model(cfg, **experiment({**run, "scalar_pblmix": 1}))
    assert restart_continuation.accepts(_header(cfg, "3.1.3", **experiment(run)), now)
    now = _model(cfg, **experiment({**run, "mp_physics": 8, "scalar_pblmix": 1}))
    assert not restart_continuation.accepts(_header(cfg, "3.1.3", **experiment({**run, "mp_physics": 8})), now)


def test_the_python_door_still_names_a_pair_that_cannot_run():
    both = RunConfig(nx=8, ny=8, nz=8, dx=3000.0, dy=3000.0, ztop=9000.0, dt=12.0, run_seconds=60.0, moist=True, mp_physics=28, bl_pbl_physics=5, sf_sfclay_physics=5,
                     scalar_pblmix=1, bl_mynn_mixscalars=1)
    with pytest.raises(ValueError, match="cannot be combined"):
        validate_run_config(both)
