"""A preparation's resource observation cannot change its science identity."""
from datetime import timedelta
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest


def _identity(tmp_path, exp, *, free_bytes, source_digest='input', cache_digest='cache',
              tamper_after_binding=False):
    from gpuwm import metem_forecast, prepared_domain_tree_forecast as tree
    directory = tmp_path/f'preparation-{free_bytes}-{source_digest}-{cache_digest}'
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory/'metgrid-import.json'
    metem_forecast._json(receipt, {'schema': 'gpuwm-metgrid-import-v1',
        'source_files': {'original': source_digest}, 'domains': {'d01': {'soil_contract': 'same'}},
        'vertical_coordinate': 'same', 'memory_admission': {'available_device_bytes': free_bytes}})
    config = tmp_path/'case.toml'
    config.write_text('[experiment]\n')
    inputs = SimpleNamespace(experiment=exp, boundaries=None, experiment_config=config,
        artifact_paths={'preparation_receipt': receipt},
        authority_sha256={'preparation_receipt': hashlib.sha256(receipt.read_bytes()).hexdigest(),
                          'experiment_config': hashlib.sha256(config.read_bytes()).hexdigest()},
        domains=tuple(SimpleNamespace(grid_id=d.grid_id,
            cache_reader=SimpleNamespace(content_sha256=cache_digest),
            authority_sha256={'cache_content': cache_digest}) for d in exp.domains),
        execution_plan=tree.resolve_execution_plan(exp))
    if tamper_after_binding:
        receipt.write_bytes(receipt.read_bytes() + b' ')
    initializer = metem_forecast.MetemInitialization(inputs)
    parts = tree.tree_restart_identity_components(inputs, {'runtime': 'fixed'}, initializer)
    return hashlib.sha256(tree._canonical(parts).encode()).hexdigest(), parts


@pytest.mark.parametrize('mutation', ['memory', 'source', 'cache'])
def test_actual_tree_checkpoint_distinguishes_science_from_free_memory(tmp_path, monkeypatch, mutation):
    from test_checkpoint_route_contract import _wizard_config, _raw
    from test_restart import _sealed_tree_fixture
    from gpuwm.experiment import build_experiment
    from gpuwm.io import restart
    exp = build_experiment(_raw(_wizard_config(tmp_path/'config', ladder='12-3')),
                           source='checkpoint fixture')
    initial_id, initial_parts = _identity(tmp_path/'first', exp, free_bytes=16*2**30)
    changed = dict(free_bytes=16*2**30)
    if mutation == 'memory': changed['free_bytes'] += 2**20
    if mutation == 'source': changed['source_digest'] = 'changed input'
    if mutation == 'cache': changed['cache_digest'] = 'changed cache'
    next_id, next_parts = _identity(tmp_path/'next', exp, **changed)
    source, start = _sealed_tree_fixture(monkeypatch, forcing_count=2,
        run_seconds=7200., payload_seed=31)
    source.experiment_fingerprint = initial_id
    source._experiment_fingerprint_components = initial_parts
    checkpoint = restart.write_tree_restart(tmp_path/'checkpoint', source,
        start+timedelta(seconds=3600))
    resumed, _ = _sealed_tree_fixture(monkeypatch, forcing_count=2,
        run_seconds=7200., payload_seed=91)
    resumed.experiment_fingerprint = next_id
    resumed._experiment_fingerprint_components = next_parts
    if mutation == 'memory':
        assert not np.array_equal(resumed.root.state.u, source.root.state.u)
        info = restart.restore_tree_restart(checkpoint, resumed)
        assert info.elapsed_ticks == 3600
        assert initial_id == next_id
        np.testing.assert_array_equal(resumed.root.state.u, source.root.state.u)
    else:
        component = ('preparation_receipt_sha256' if mutation == 'source'
                     else 'domain_cache_content_sha256')
        with pytest.raises(restart.RestartMismatchError, match=component):
            restart.restore_tree_restart(checkpoint, resumed)


NAMELIST = """ &time_control
 history_interval = {history},
 restart_interval = {restart},
 interval_seconds = 3600,
 /
 &physics
 mp_physics = {mp},
 /
"""


def _bound(folder, *, history=2, restart=5, mp=8, array='a', table='t'):
    """What a checkpoint of the met_em door binds of a preparation: (receipt, prepared cache)."""
    from gpuwm import metem_forecast
    folder.mkdir()
    namelist, receipt = folder/'namelist.input', folder/'metgrid-import.json'
    namelist.write_text(NAMELIST.format(history=history, restart=restart, mp=mp))
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    key = lambda name, value: {'key': name, 'value': value}
    metem_forecast._json(receipt, {'schema': 'gpuwm-metgrid-import-v1',
        'source_files': {'namelist_input': sha(namelist), 'met_em_d01': 'same',
                         'experiment_config': f'{history} {restart} {mp}'},
        'namelist_translation': {'translated': [key('history_interval', history), key('mp_physics', mp)]},
        'namelist_translation_text': f'history {history}', 'domains': {}})
    config = folder/'case.toml'
    config.write_text('[experiment]\n')
    inputs = SimpleNamespace(experiment_config=config, artifact_paths={'preparation_receipt': receipt, 'namelist_input': namelist},
                             authority_sha256={'preparation_receipt': sha(receipt), 'experiment_config': sha(config)},
                             domains=(), boundaries=None)
    bundle = SimpleNamespace(cache_reader=SimpleNamespace(content_sha256='raw', header={
        'schema': 'v', 'metadata': {}, 'payload_bytes': 4, 'arrays': {'t': {'sha256': array}},
        'identity': {'namelist_sha256': f'{history} {restart} {mp}', 'source_manifest_sha256': sha(namelist),
                     'domain_config': {'history_interval_s': history * 60, 'chem_table_identity': table},
                     'static_cache_sha256': 'same'}}))
    door = metem_forecast.MetemInitialization(inputs)
    return door.preparation_receipt_sha256(), door.domain_content_sha256(bundle)


@pytest.mark.parametrize('change', [{'history': 3}, {'restart': 10}, {'history': 1, 'restart': 1}])
def test_the_output_cadence_of_the_namelist_does_not_bind_a_checkpoint(tmp_path, change):
    assert _bound(tmp_path/'first') == _bound(tmp_path/'next', **change)


def test_physics_and_arrays_still_bind_it(tmp_path):
    first = _bound(tmp_path/'first')
    assert _bound(tmp_path/'physics', mp=18)[0] != first[0]
    assert _bound(tmp_path/'arrays', array='b')[1] != first[1]
    assert _bound(tmp_path/'table', table='u')[1] != first[1]


def test_raw_receipt_integrity_is_checked_before_excluding_observations(tmp_path):
    from test_checkpoint_route_contract import _wizard_config, _raw
    from gpuwm.experiment import build_experiment
    exp = build_experiment(_raw(_wizard_config(tmp_path/'config', ladder='12-3')),
                           source='receipt fixture')
    with pytest.raises(RuntimeError, match='receipt changed'):
        _identity(tmp_path/'receipt', exp, free_bytes=16*2**30, tamper_after_binding=True)
