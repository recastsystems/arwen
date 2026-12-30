"""Capacity, refusal and launch contracts for resident transported smoke."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import copy
import tomllib

import pytest

from gpuwm.core.devices import DeviceOptions, DevicesRefused, validate_ranked_physics
from gpuwm.core.streaming import StreamingOptions
from gpuwm.experiment import load_experiment
from gpuwm.smoke_execution import (
    HRRR_SMOKE_SETTINGS, apply_smoke_settings, at_launch, capacity_reason, receipt)
from gpuwm.toml_document import emit_experiment_toml
from conftest import requires_cupy

RECIPE = Path(__file__).resolve().parents[1] / 'gpuwm/data/recipes/hrrr_v4_gsd41.toml'


def _smoke_run():
    """The recipe's run with --smoke's settings (2.9.4 ships smoke off)."""
    return replace(load_experiment(RECIPE).root.run, **HRRR_SMOKE_SETTINGS)


@pytest.mark.parametrize('sets, missing', [
    ('sfire_smoke_mixed', 'emission.sfire'),
    ('smoke,sfire_smoke_mixed', 'emission.sfire')])
def test_unproved_chemistry_keeps_a_refusal_naming_its_processes(sets, missing):
    cfg = replace(_smoke_run(), chem_sets=sets)
    with pytest.raises(DevicesRefused, match=f'chem_sets.*runs {missing}: no rank gate'):
        validate_ranked_physics(cfg)


@pytest.mark.parametrize('sets', ['dust', 'smoke,dust', 'tracer_mixing', 'tracer_test', 'gocart_primary', 'cams_aq',
                                  'smoke,cams_aq'])
def test_a_split_grid_runs_every_set_its_processes_were_proved_for(sets):
    """dust (tilestream.ranks_chem_gate) and the transport-only tracer sets
    were refused on [devices] ranks with the smoke-only rule."""
    validate_ranked_physics(replace(_smoke_run(), chem_sets=sets))
    # A cumulus scheme lifts the species by its own rain, column by column: smoke with one was refused.
    validate_ranked_physics(replace(_smoke_run(), chem_sets=sets, cu_physics=1))


def test_ranked_smoke_passes_physics_admission():
    validate_ranked_physics(_smoke_run())


@pytest.mark.parametrize('mode,physics_bytes', [('off', 0), ('auto', 0), ('off', 2)])
def test_capacity_fallback_is_per_run_and_keeps_recipe(tmp_path, monkeypatch, capsys, mode, physics_bytes):
    from gpuwm import go_cli
    from gpuwm.core import preflight
    original = RECIPE.read_bytes()
    # A config with smoke on (as --smoke writes it): the capacity fallback
    # still applies on top of the opt-in.
    raw = apply_smoke_settings(tomllib.loads(original.decode()))
    raw['tiles'] = {'mode':mode}
    # A crop keeps config emission quick; force its one-card price over free.
    raw['domain'][0].update(nx=96, ny=80)
    config = tmp_path / 'original.toml'
    config.write_bytes(emit_experiment_toml(raw).encode())
    monkeypatch.setattr(preflight, 'device_memory_probe_subprocess', lambda: {'free_bytes':1})
    monkeypatch.setattr(preflight, 'profile_from_device_probe', lambda p: None)
    monkeypatch.setattr(preflight, 'estimate_experiment', lambda exp, **kw:
        SimpleNamespace(peak_envelope_bytes=2 if exp.root.run.chem_sets else physics_bytes))
    monkeypatch.setattr(go_cli, 'memory_gate', lambda plan, *, experiment: {'refuse': True})
    args = SimpleNamespace(config=config, outdir=tmp_path/'run', devices=None, wps_namelist=None)
    path, off = at_launch(args, config, copy.deepcopy(raw))
    assert path != config
    effective = load_experiment(path)
    assert effective.root.run.chem_sets == ''
    assert effective.root.run.simple_dir_fdb == 0
    assert effective.tiles.mode == ('auto' if mode == 'off' and physics_bytes == 2 else mode)
    if mode == 'off' and physics_bytes == 2:
        assert 'automatic tiling is selected' in receipt(effective.root.run)['smoke_off']
    assert 'smoke off for this run:' in capsys.readouterr().out
    way = '--tiles on or --devices 2'   # only of tiles that were not asked: the line sent the user in a circle
    if mode != 'off':
        way = '--devices 2'
        assert 'in tiles it does not fit either' in receipt(effective.root.run)['smoke_off']
    assert f'; run with {way} to carry it' in receipt(effective.root.run)['smoke_off']
    assert RECIPE.read_bytes() == original
    assert tomllib.loads(config.read_text())['shared']['chem_sets'] == 'smoke'
    # The route's emitted namelist is also chemistry off, so preparation
    # cannot restore smoke by importing an old companion.
    assert path.with_suffix('.namelist.wps').is_file()
    native = path.with_suffix('.namelist.input')
    if native.is_file():
        assert 'chem_opt = 18' not in native.read_text()
    # Smoke off is chemistry off: the recipe's chem transport switches are
    # back at their defaults, so the HRRR route's emitted pair reproduces the
    # config (2026-10-21: "d01 chem_adv_opt: config 2 vs namelist 1;
    # chem_mix6_off: config True vs namelist False; smoke_off_reason ...").
    assert (effective.root.run.chem_adv_opt, effective.root.run.chem_mix6_off) == (1, False)
    from gpuwm.hrrr_route_inputs import route_input_paths, verify_round_trip
    paths = route_input_paths(path)
    if paths['wps_namelist'].is_file() and paths['namelist_input'].is_file():
        verify_round_trip(effective, paths['wps_namelist'], paths['namelist_input'])
    # Preparation wire settings preserve the reason and the run manifest
    # carries the same sentence a user saw before downloading anything.
    from gpuwm.hrrr_configuration import resolved_run_settings
    assert resolved_run_settings(effective.root.run)['smoke_off_reason']
    from gpuwm.runplan import build_plan, write_manifest, PLAN_SCHEMA
    import json
    plan = build_plan({'schema':PLAN_SCHEMA, 'name':'capacity fallback', 'route':'prepared',
        'config':{'path':str(path)}, 'output_root':str(tmp_path/'manifest')},
        source='test', base_dir=tmp_path, sha256='0'*64)
    root = tmp_path/'manifest'
    root.mkdir()
    manifest = write_manifest(plan, run_dir=root, events_path=root/'events.jsonl',
        run_id='smoke-capacity', started_at_utc='2026-10-21T16:00:00Z')
    assert json.loads(manifest.read_text())['smoke_off'] == receipt(effective.root.run)['smoke_off']


@pytest.mark.parametrize('tiles,kept', [(None, True), ({'mode': 'auto'}, True), ({'mode': 'off'}, False)])
def test_smoke_too_large_for_the_card_goes_into_tiles(tmp_path, monkeypatch, capsys, tiles, kept):
    """It was taken out of the run, on `auto` too, though the same card carried it with `--tiles on`."""
    from gpuwm import go_cli
    from gpuwm.core import preflight
    raw = apply_smoke_settings(tomllib.loads(RECIPE.read_text()))
    raw.pop('tiles', None)
    if tiles is not None:
        raw['tiles'] = tiles
    raw['domain'][0].update(nx=96, ny=80)
    config = tmp_path / 'original.toml'
    config.write_text(emit_experiment_toml(raw))
    asked = []
    monkeypatch.setattr(preflight, 'device_memory_probe_subprocess', lambda: {'free_bytes':1})
    monkeypatch.setattr(preflight, 'profile_from_device_probe', lambda p: None)
    monkeypatch.setattr(preflight, 'estimate_experiment', lambda exp, **kw:
        SimpleNamespace(peak_envelope_bytes=2 if exp.root.run.chem_sets else 0))
    monkeypatch.setattr(go_cli, 'memory_gate', lambda plan, *, experiment:
        asked.append(experiment.tiles.mode) or {'refuse': False})
    args = SimpleNamespace(config=config, outdir=tmp_path/'run', devices=None, wps_namelist=None)
    path, payload = at_launch(args, config, copy.deepcopy(raw))
    effective, said = load_experiment(path), capsys.readouterr().out
    assert (effective.root.run.chem_sets == 'smoke') is kept
    assert asked == (['auto'] if kept else [])
    if kept:
        assert effective.tiles.mode == payload['tiles']['mode'] == 'auto'
        assert 'the run keeps its smoke, in tiles unless its forecast fits whole' in said and 'smoke off' not in said
        assert (path == config) is (tiles is not None)


def test_ranked_or_unknown_card_never_disables_smoke():
    exp = load_experiment(RECIPE)
    exp = replace(exp, domains=tuple(replace(d, run=replace(d.run, **HRRR_SMOKE_SETTINGS))
                                     for d in exp.domains))
    assert capacity_reason(exp) is None
    assert capacity_reason(replace(exp, tiles=StreamingOptions(mode='on')), probe={'free_bytes':1}) is None
    exp = replace(exp, devices=DeviceOptions(count=2))
    assert capacity_reason(exp, probe={'free_bytes':1}) is None


# `gpuwm go` refuses an install without cupy before it plans ("this command needs cupy"),
# so this door case needs cupy importable; it opens no card. Red in the emulated Windows CPU
# job, which installs no cupy (15 Dec 2026).
@requires_cupy
def test_go_tiles_reaches_launch_with_its_smoke(tmp_path, monkeypatch, capsys):
    from gpuwm import go_cli
    from gpuwm.cli import main
    captured = {}

    def launch(args, *, config, payload, **kw):
        captured.update(path=config, config=load_experiment(config), payload=payload)
        return 0

    monkeypatch.setattr(go_cli, '_registered_launch', launch)
    assert main(['go', str(RECIPE), '--smoke', '--tiles', 'on', '--outdir', str(tmp_path/'run'),
                 '--wps-namelist', str(tmp_path/'input.namelist.wps')]) == 0
    assert captured['config'].root.run.chem_sets == 'smoke'
    assert captured['config'].tiles.mode == 'on'
    assert captured['path'] != RECIPE
    assert 'smoke off for this run' not in capsys.readouterr().out
