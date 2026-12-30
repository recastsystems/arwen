"""Configuration and namelist semantics without importing a CUDA runtime."""
import pytest
from gpuwm.spectral_nudging.config import NudgingConfig, from_mapping
from gpuwm.spectral_nudging.namelist import translate
from gpuwm.namelist_import import _Section


def test_selection_is_root_only_unless_explicit():
    options = from_mapping({'mode':'spectral'}, (1,2,3))
    assert options.for_domain(1).mode == 'spectral'
    assert options.for_domain(2) is None
    assert from_mapping({'enabled':False}) is None
    with pytest.raises(ValueError,match='does not exist'):
        from_mapping({'domain':{'4':{'mode':'grid'}}}, (1,2))


def test_namelist_keeps_unspecified_nests_off_and_field_controls():
    section = _Section('fdda', {
        'grid_fdda':[2], 'guv':[.0003], 'gt':[.0001], 'gph':[.0002], 'gq':[0.],
        'xwavenum':[3], 'ywavenum':[2], 'gfdda_interval_m':[360], 'gfdda_end_h':[120],
        'if_no_pbl_nudging_uv':[1], 'if_zfac_t':[1], 'k_zfac_t':[8],
        'fgdt':[5.], 'fgdtzero':[1], 'if_ramping':[1], 'dtramp_min':[-60.],
    }, 'test')
    row = translate(section,(1,2),lambda *args:None)
    assert set(row['domain']) == {'1'}
    config = from_mapping(row,(1,2)).for_domain(1)
    assert config.convention == 'wrf'
    assert config.coefficient('geopotential') == .0002
    assert config.k_zfac_t == 8 and config.if_no_pbl_nudging_t == 0
    assert config.cadence_steps(45.) == 7
    assert config.dtramp_min == -60.


def test_grid_nudging_and_independent_domain_selection():
    row = translate(_Section('fdda',{'grid_fdda':[0,1], 'guv':[0.,.0003],
        'gfdda_interval_m':[360,60], 'gfdda_end_h':[24,24]}, 'test'),(1,2),lambda *args:None)
    options = from_mapping(row,(1,2))
    assert options.for_domain(1) is None
    assert options.for_domain(2).mode == 'grid'
    assert options.for_domain(2).coefficient('geopotential') == 0.


@pytest.mark.parametrize('row', [{'guv':-1.}, {'gq':float('nan')}, {'fgdt':-1.},
    {'fgdtzero':2}, {'gfdda_interval_m':0.}, {'dk_zfac_t':0}])
def test_invalid_science_controls_refuse(row):
    with pytest.raises(ValueError):
        NudgingConfig(**row)


@pytest.mark.parametrize('row', [
    dict(mode='grid', convention='wrf', guv=.05, gt=.05, gq=.05),            # 2.25 per step (NaN at step 13)
    dict(mode='grid', convention='wrf', guv=.03, gt=.03, gq=.03),            # 1.35 per step (NaN at step 572)
    dict(mode='grid', convention='wrf', guv=6e-4, gt=6e-4, gq=6e-4, fgdt=60.),  # 80 steps held: 2.16 (NaN at step 956)
    dict(mode='spectral', convention='wrf', gt=3e-4, gph=6e-4, fgdt=60.),
    dict(mode='grid', convention='wrf', guv=5e-4, gt=5e-4, gq=5e-4, fgdt=60.),  # 1.8 held: shredded 10 m wind
    dict(mode='grid', convention='wrf', guv=3e-4, gt=3e-4, fgdt=60.),        # 1.08 held: overshoots
    dict(mode='spectral', relaxation_seconds=30.),                           # 1.5 per step
    dict(mode='grid', convention='wrf', guv=0., gt=0., gq=0., grid_sfdda=1, sgfdda_interval_m=180.,
         rinblw=250., gt_sfc=.05),
])
def test_step_strength_refuses_settings_that_cannot_be_stable(row):
    config = NudgingConfig(enabled=True, **row)
    with pytest.raises(ValueError, match='NUDGING_STEP_STRENGTH.*safe range.*<= 1'):
        config.check_step(45., where='d01')


@pytest.mark.parametrize('row', [dict(mode='spectral'), dict(mode='grid', convention='wrf', guv=3e-4, gt=3e-4, gq=3e-4),
                                 dict(mode='grid', convention='wrf', guv=.02, gt=.02),
                                 dict(mode='spectral', relaxation_seconds=45.),
                                 dict(mode='grid', convention='wrf', guv=3e-4, gt=3e-4, fgdt=30.)])  # 0.54 held
def test_step_strength_admits_settings_that_do_not_overshoot(row):
    NudgingConfig(enabled=True, **row).check_step(45., where='d01')


def test_step_strength_counts_fgdtzero_hold_as_kernel_applies_it():
    # fgdtzero=1 clears the held tendency after each regular refresh; only the
    # step-1 call is held, until step N, so N - 1 steps (kernels.cu relax).
    row = dict(mode='grid', convention='wrf', guv=3e-4, gt=3e-4, fgdt=60.)
    assert NudgingConfig(enabled=True, **row).held_steps(45.) == 80
    zeroed = NudgingConfig(enabled=True, fgdtzero=1, **row)
    assert zeroed.held_steps(45.) == 79
    assert zeroed.step_strength(45.)[0] == pytest.approx(3e-4 * 45. * 79)
    assert NudgingConfig(enabled=True, fgdtzero=1, mode='spectral').held_steps(45.) == 1


def test_every_door_refuses_overshooting_coefficients_at_load(tmp_path):
    from tests.test_namelist_import import _import_with
    with pytest.raises(Exception, match='NUDGING_STEP_STRENGTH'):
        _import_with(tmp_path, extra_input='''&fdda
 grid_fdda = 1, 0,
 gfdda_interval_m = 360,
 gfdda_end_h = 24,
 guv = 0.05,
 gt = 0.05,
/
''')


@pytest.mark.parametrize('width', [5, 10])
def test_a_table_without_boundary_cells_protects_the_lateral_zone(width):
    """``mode = "spectral"`` alone stopped at the forecast's start, after its download and preparation."""
    from pathlib import Path
    from gpuwm.domain_wizard import experiment_from_text
    text = (Path(__file__).parents[1]/'examples/nudging/regional.toml').read_text()
    text = text.replace('spec_bdy_width = 5', f'spec_bdy_width = {width}').replace('relax_zone = 4\n', '')
    bare = text.replace('boundary_cells = 5\n', '')
    exp = experiment_from_text(bare, source='bare')
    controls, run = exp.nudging.for_domain(1), exp.root.run
    assert controls.boundary_cells == run.spec_zone + run.relax_zone == width
    # A width that cannot run, and one that leaves nothing to nudge, are named before any download.
    with pytest.raises(ValueError, match=f'boundary_cells = 3 must protect .* = {width} cells'):
        experiment_from_text(text.replace('boundary_cells = 5', 'boundary_cells = 3'), source='narrow')
    with pytest.raises(ValueError, match='consumes the entire grid'):
        experiment_from_text(text.replace('boundary_cells = 5', 'boundary_cells = 70'), source='wide')
    # WRF's own convention keeps WRF's one cell.
    grid = experiment_from_text(bare.replace('[nudging]', '[nudging]\nmode = "grid"'), source='grid')
    assert grid.nudging.for_domain(1).boundary_cells == 1


def test_off_does_not_read_fields_or_import_cuda():
    from gpuwm.spectral_nudging import build_nudger
    assert build_nudger(NudgingConfig(), None) is None


@pytest.mark.parametrize('mode',[1,2])
def test_complete_namelist_import_retains_controls(tmp_path,mode):
    import tomllib
    from tests.test_namelist_import import _import_with
    from gpuwm.experiment import build_experiment
    text,report = _import_with(tmp_path,extra_input=f'''&fdda
 grid_fdda = {mode}, 0,
 gfdda_interval_m = 360,
 gfdda_end_h = 24,
 guv = 0.0003,
 gt = 0.0003,
 gph = 0.0003,
 xwavenum = 1,
 ywavenum = 1,
/
''')
    exp = build_experiment(tomllib.loads(text),'nudging test')
    assert exp.nudging.for_domain(1).mode == ('grid' if mode == 1 else 'spectral')
    assert exp.nudging.for_domain(2) is None
    assert ('fdda','guv') in {(r.section,r.key) for r in report.translated}


def test_default_source_preparation_is_inert():
    from gpuwm.spectral_nudging.cli import source_preparation
    from types import SimpleNamespace
    assert source_preparation(SimpleNamespace(),None,{}) is None


def test_source_preparation_keeps_suite_opt_in():
    from gpuwm.source_cli import _parser, _era5_command
    base = _parser().parse_args(['--source','era5'])
    assert '--experiment-config-suite' not in _era5_command(base)
    selected = _parser().parse_args(['--source','era5','--experiment-config-suite'])
    assert '--experiment-config-suite' in _era5_command(selected)


def test_changed_request_gets_an_owned_download_directory(tmp_path):
    from types import SimpleNamespace
    from gpuwm.spectral_nudging.cli import preparation_data_directory
    args=SimpleNamespace(data_dir=None)
    raw={'fetch':{'source':'era5','cycle':'2023-07-01T00','hours':24,
        'area':'30,-105,40,-95','out':'data','era5_provider':'arco','cadence':6}}
    first=preparation_data_directory(args,raw,tmp_path)
    first.mkdir(parents=True);(first/'prior-data').write_bytes(b'preserve me')
    raw['fetch']['hours']=48
    second=preparation_data_directory(args,raw,tmp_path)
    assert first!=second and first.parent==second.parent
    assert (first/'prior-data').read_bytes()==b'preserve me'
    args.data_dir=tmp_path/'explicit'
    assert preparation_data_directory(args,raw,tmp_path)==args.data_dir


def test_local_forcing_preparation_keeps_inputs_and_cadence(monkeypatch,tmp_path):
    from copy import deepcopy
    from types import SimpleNamespace
    from gpuwm import case_data,era5_preparation
    source=tmp_path/'source'/'experiment.toml'
    forcing=tmp_path/'analysis.nc'
    monkeypatch.setattr(case_data,'load_case_data',lambda path: (
        SimpleNamespace(forcing=(forcing,)) if path==source else None))
    raw={'case_data':{'forcing':['../analysis.nc'],'vtable':'Vtable',
        'forcing_interval_s':3600.,'sfcp_to_sfcp':False}}
    before=deepcopy(raw)
    target=tmp_path/'prepared'/'source.toml'
    era5_preparation.configure_member(raw,target=target,original=source)
    assert raw['case_data']['forcing']==[str(forcing)]
    assert raw['case_data']['forcing_interval_s']==before['case_data']['forcing_interval_s']
    assert raw['case_data']['sfcp_to_sfcp'] is False
    assert raw['case_data']['vtable']==str(source.parent/'Vtable')
    assert raw['case_data']['wps_namelist']==str(target.with_suffix('.namelist.wps'))
    assert 'fetch' not in raw


def test_local_analysis_preparation_needs_no_download_request(tmp_path):
    from types import SimpleNamespace
    from gpuwm.spectral_nudging.cli import preparation_data_directory
    args=SimpleNamespace(data_dir=None)
    raw={'case_data':{'forcing':['analysis.nc']},'nudging':{'mode':'grid'}}
    assert preparation_data_directory(args,raw,tmp_path)==tmp_path/'source-inputs'


def test_prepared_root_selection_preserves_explicit_nest_override(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from gpuwm import experiment,go_cli
    from gpuwm.spectral_nudging.cli import at_flag
    options=from_mapping({'mode':'spectral','domain':{'2':{'mode':'grid'}}},(1,2))
    monkeypatch.setattr(experiment,'load_experiment',lambda _:SimpleNamespace(nudging=options,root=SimpleNamespace(grid_id=1)))
    monkeypatch.setattr(go_cli,'_prepared_launch',lambda _:True)
    config=tmp_path/'experiment.toml';payload={}
    assert at_flag(SimpleNamespace(nudging='spectral'),config,payload)==(config,payload)


def test_native_root_authority_keeps_only_its_domain_nudging(tmp_path):
    import copy
    from tests.test_hrrr_configured_physics import _native_tables
    from gpuwm.experiment import build_experiment
    from gpuwm.experiment_document import render_experiment_document
    from gpuwm.hrrr_configuration import resolve_root_experiment
    from gpuwm.hrrr_route_inputs import render_namelist_input
    from gpuwm.hrrr_prepared_bundle import render_wps_namelist
    from tools.prepare_hrrr_wrf import _chains
    from types import SimpleNamespace
    raw,target=_native_tables();child=copy.deepcopy(raw['domain'][0])
    child.update(grid_id=2,parent_id=1,i_parent_start=12,j_parent_start=12,
        parent_grid_ratio=3,parent_time_step_ratio=3,nx=30,ny=30,
        dx=target.dx_m/3,dy=target.dx_m/3,specified=False,nested=True)
    child.pop('time_step',None)
    child.pop('time_step_fract_num',None)
    child.pop('time_step_fract_den',None)
    child.pop('clock_dt',None)
    child.pop('dt',None)
    raw['domain'].append(child)
    raw['nudging']={'mode':'spectral','domain':{'2':{'mode':'grid','convention':'wrf'}}}
    full=build_experiment(raw,'native nudging authority')
    config=tmp_path/'experiment.toml';config.write_text(render_experiment_document(raw))
    namelist=tmp_path/'namelist.input';namelist.write_text(render_namelist_input(full))
    wps=tmp_path/'namelist.wps';wps.write_text(render_wps_namelist(full))
    root,table=resolve_root_experiment(target=target,vertical=full.vertical,
        namelist_input=namelist,start_time=full.start_time,run_seconds=full.run_seconds,
        experiment_config=config,wps_namelist=wps)
    assert len(root.domains)==1
    assert root.nudging.for_domain(1).mode=='spectral'
    assert root.nudging.for_domain(2) is None
    assert not _chains(SimpleNamespace(experiment_config=config))


def _ranked_era5_config(tmp_path):
    """A two-domain ERA5 tree split across two cards, as gpuwm domain writes it."""
    from tests.test_streaming import _raw_nested_experiment
    from gpuwm.toml_document import emit_experiment_toml
    raw = _raw_nested_experiment()
    # The fixture's four levels hold no column physics, and a real-data file that names none runs the default
    # suite (998c6f4587), which needs 12.  0 is a choice: the plan, not the physics, is what these tests read.
    raw['shared'].update(mp_physics=0, ra_lw_physics=0, ra_sw_physics=0, sf_sfclay_physics=0,
                         sf_surface_physics=0, bl_pbl_physics=0, cu_physics=0)
    raw['fetch'] = {'source': 'era5', 'cycle': '2025-07-15T12', 'hours': 3,
                    'area': '30,-95,45,-75', 'out': 'data',
                    'era5_provider': 'arco', 'cadence': 1}
    raw['devices'] = {'count': 2, 'ids': [0, 1], 'domains': [2]}
    config = tmp_path / 'ranked.toml'
    config.write_text(emit_experiment_toml(raw))
    return config, raw


def test_dry_run_of_a_source_prepared_launch_fetches_and_writes_nothing(
        monkeypatch, tmp_path, capsys):
    """``gpuwm go CONFIG --dry-run`` on a ranked or nudged config.

    Such a config takes the source owner's preparation before go's own
    dry-run branch, so the dry run fetched and prepared: 2,777.1 MB of
    ERA5 on a two-card Kentucky tree.  Now it prints the plan and stops.
    """
    import socket
    from types import SimpleNamespace
    from gpuwm import era5_preparation, go_cli
    from gpuwm.spectral_nudging.cli import source_preparation

    def no_network(*_args, **_kwargs):
        raise AssertionError('a dry run opened a network connection')

    def no_preparation(*_args, **_kwargs):
        raise AssertionError('a dry run prepared the source')

    gates = []
    monkeypatch.setattr(socket.socket, 'connect', no_network)
    monkeypatch.setattr(era5_preparation, 'prepare', no_preparation)
    monkeypatch.setattr(go_cli, 'geography_refusal', lambda *_a, **_k: None)
    monkeypatch.setattr(go_cli, 'memory_gate', lambda plan, **_k: gates.append(plan) or {
        'verdict': 'go: memory -- ADMITTED (test)', 'refuse': False})
    config, payload = _ranked_era5_config(tmp_path)
    outdir = tmp_path / 'out'
    args = SimpleNamespace(dry_run=True, outdir=outdir, geog_root=tmp_path,
                           data_dir=None, nudging=None, prepare_only=False,
                           prepared_root=None, restart=None,
                           render_products=None, no_memory_gate=False)
    assert source_preparation(args, config, payload) == 0
    printed = capsys.readouterr().out
    assert 'era5, 2 domain(s); fetch -> prepare source analyses -> forecast' in printed
    assert 'nothing was fetched, prepared or written' in printed
    assert 'ADMITTED (test)' in printed and len(gates) == 1
    assert not outdir.exists()
    assert args.prepared_root is None


@pytest.mark.parametrize('stamp, where', [('on', 'out/preparation'), ('off', 'out-inputs/preparation')])
def test_an_unstamped_forecast_finds_its_folder_empty(stamp, where, monkeypatch, tmp_path):
    # Breakage: with --run-stamp off the preparation stood in the forecast's own folder, which then refused it.
    from types import SimpleNamespace
    from gpuwm import era5_preparation, go_cli
    from gpuwm.runplan import _validate_prepared_output
    from gpuwm.spectral_nudging.cli import source_preparation
    monkeypatch.setattr(go_cli, 'geography_refusal', lambda *_a, **_k: None)
    folders = []

    def prepare(plan, *, run_dir, **_more):
        folders.extend((run_dir, plan.run_options['data_dir']))
        return dict(prepared_root=run_dir / 'prepared', experiment_config=tmp_path / 'case.toml')

    def launch(args, *, config, payload):
        return args.prepared_root

    config, payload = _ranked_era5_config(tmp_path)
    monkeypatch.setattr(era5_preparation, 'prepare', prepare)
    monkeypatch.setattr(go_cli, '_registered_launch', launch)
    args = SimpleNamespace(dry_run=False, outdir=tmp_path / 'out', geog_root=tmp_path, data_dir=None, nudging=None,
                           prepare_only=False, prepared_root=None, restart=None, run_stamp=stamp, devices=None)
    (tmp_path / 'case.toml').write_bytes(config.read_bytes())
    prepared = source_preparation(args, config, payload)
    assert str(prepared).startswith(str(tmp_path / where)) and str(folders[1]).startswith(str(tmp_path / where.split('/')[0]))
    if stamp == 'off':
        assert not (tmp_path / 'out').exists()
        _validate_prepared_output(SimpleNamespace(run_options={'prepared_root': prepared}, run_dir=tmp_path / 'out',
                                                  config_path=args.config), require_empty=True)


def test_dry_run_of_a_source_prepared_launch_keeps_the_memory_refusal(
        monkeypatch, tmp_path):
    """A split the card cannot hold is refused by the dry run, as go's own is."""
    import socket
    from types import SimpleNamespace
    from gpuwm import era5_preparation, go_cli
    from gpuwm.spectral_nudging.cli import source_preparation

    def no_network(*_args, **_kwargs):
        raise AssertionError('a dry run opened a network connection')

    def no_preparation(*_args, **_kwargs):
        raise AssertionError('a dry run prepared the source')

    monkeypatch.setattr(socket.socket, 'connect', no_network)
    monkeypatch.setattr(era5_preparation, 'prepare', no_preparation)
    monkeypatch.setattr(go_cli, 'geography_refusal', lambda *_a, **_k: None)
    monkeypatch.setattr(go_cli, 'memory_gate', lambda plan, **_k: {
        'verdict': 'go: memory -- REFUSED (test)', 'refuse': True})
    monkeypatch.setattr(go_cli, 'memory_refusal_text', lambda gate: 'refused (test)')
    config, payload = _ranked_era5_config(tmp_path)
    args = SimpleNamespace(dry_run=True, outdir=tmp_path / 'out', geog_root=tmp_path,
                           data_dir=None, nudging=None, prepare_only=False,
                           prepared_root=None, restart=None,
                           render_products='none', no_memory_gate=False)
    with pytest.raises(go_cli.GoRefusal, match='refused \\(test\\)'):
        source_preparation(args, config, payload)
    assert not (tmp_path / 'out').exists()


def test_wrf_spellings_in_a_nudging_table_are_read_not_a_traceback():
    # Breakage: `[nudging] grid_fdda = 1` (WRF's own name) stopped `gpuwm check`
    # with "TypeError: NudgingConfig.__init__() got an unexpected keyword argument".
    grid = from_mapping({'grid_fdda': 1, 'guv': 3e-4, 'gt': 3e-4, 'gq': 0.}).for_domain(1)
    assert (grid.mode, grid.convention, grid.enabled) == ('grid', 'wrf', True)
    spectral = from_mapping({'grid_fdda': 2, 'xwavenum': 4, 'ywavenum': 3}).for_domain(1)
    assert (spectral.mode, spectral.convention, spectral.cutoff_x, spectral.cutoff_y) == ('spectral', 'wrf', 4, 3)
    assert from_mapping({'grid_fdda': 0, 'guv': 3e-4}) is None
    nest = from_mapping({'enabled': False, 'domain': {'2': {'grid_fdda': 1}}}, (1, 2))
    assert nest.for_domain(1) is None and nest.for_domain(2).mode == 'grid'


@pytest.mark.parametrize('row,named', [
    ({'gird_fdda': 1}, "'gird_fdda' (did you mean 'grid_fdda'?)"),
    ({'mode': 'grid', 'relaxation_second': 50.}, "'relaxation_second' (did you mean 'relaxation_seconds'?)"),
    ({'domain': {'1': {'guvv': 1e-4}}}, "[nudging.domain.1] does not have a key 'guvv'"),
])
def test_an_unknown_nudging_key_is_a_sentence_naming_it(row, named):
    with pytest.raises(ValueError) as caught:
        from_mapping(row, (1,))
    assert 'does not have a key' in str(caught.value) and named in str(caught.value)


@pytest.mark.parametrize('row', [{'grid_fdda': 1, 'mode': 'spectral'}, {'grid_fdda': 3},
                                 {'grid_fdda': 0, 'enabled': True}, {'xwavenum': 3, 'cutoff_x': 4}])
def test_contradictory_wrf_spellings_refuse(row):
    with pytest.raises(ValueError):
        from_mapping(row)


def test_go_fetches_the_whole_window_before_it_nudges(capsys):
    """An as-posted preparation refuses nudging: said for a run, set for an ensemble's members."""
    from types import SimpleNamespace
    from gpuwm.spectral_nudging.cli import whole_window

    def after(payload, **flags):
        args=SimpleNamespace(**{'whole_cycle':False,'prepared_root':None,'restart':None,**flags})
        whole_window(args,payload,members=True)
        return args.whole_cycle
    domains=[{'grid_id':1},{'grid_id':2}]
    for source in ('gfs','hrrr','rap'):
        assert after({'fetch':{'source':source},'nudging':{'mode':'spectral'},'domain':domains}), source
    assert '--whole-cycle' in capsys.readouterr().out
    assert after({'fetch':{'source':'gfs'},'domain':domains,
        'nudging':{'enabled':False,'domain':{'2':{'enabled':True,'mode':'grid'}}}})
    # Nothing to nudge, nothing posted lead by lead, or already said.
    assert not after({'fetch':{'source':'gfs'},'domain':domains})
    assert not after({'fetch':{'source':'gfs'},'nudging':{'enabled':False},'domain':domains})
    assert not after({'fetch':{'source':'era5'},'nudging':{'mode':'spectral'},'domain':domains})
    assert not after({'fetch':{'source':'gfs','as_posted':False},'nudging':{'mode':'spectral'},'domain':domains})


@pytest.mark.parametrize('source',['gfs','rap'])
def test_go_plans_a_nudged_run_with_the_whole_window(monkeypatch,tmp_path,capsys,source):
    """The chain holds the preparation back; the fetch keeps taking leads as they post.

    With --whole-cycle set here a nudged run on a cycle still posting was
    refused, and --late-after-minutes and --when-late were dropped."""
    from gpuwm import go_cli
    config=tmp_path/'nudged.toml'
    config.write_text('[fetch]\nsource="%s"\ncycle="2026-12-01T00"\nhours=6\n'
                      '[nudging]\nmode="spectral"\n[[domain]]\ngrid_id=1\n'%source)
    seen=[]
    def launched(args,**_kwargs):
        seen.append(args.whole_cycle)
        return 0
    monkeypatch.setattr(go_cli,'_go_prepared_main',launched)
    monkeypatch.setattr(go_cli,'_registered_launch',launched)
    monkeypatch.setattr(go_cli,'_continue_late_source',lambda *_:None)
    monkeypatch.setattr(go_cli,'_resume_prepare_only',lambda *_:None)
    from gpuwm.cli import build_parser
    args=build_parser().parse_args(['go',str(config)])
    assert go_cli.go_main(args)==0
    assert seen==[False]
    assert capsys.readouterr().out.count('the whole window is fetched before the preparation')==1


@pytest.mark.parametrize('dry_run', [True, False])
def test_a_nudged_grid_split_over_machines_is_refused_before_the_download(
        monkeypatch, tmp_path, dry_run):
    """The dry run admitted it, and the forecast stopped before its first step, after the whole download."""
    from types import SimpleNamespace
    from gpuwm import era5_preparation, go_cli
    from gpuwm.spectral_nudging.cli import source_preparation
    from gpuwm.toml_document import emit_experiment_toml

    def no_preparation(*_args, **_kwargs):
        raise AssertionError('the source was fetched and prepared')

    monkeypatch.setattr(era5_preparation, 'prepare', no_preparation)
    monkeypatch.setattr(go_cli, 'geography_refusal', lambda *_a, **_k: None)
    monkeypatch.setattr(go_cli, 'memory_gate', lambda plan, **_k: {'verdict': '', 'refuse': False})
    config, payload = _ranked_era5_config(tmp_path)
    payload['nudging'] = {'mode': 'spectral'}
    payload['devices'] = {'count': 2, 'hosts': 'a:0,b:0'}
    config.write_text(emit_experiment_toml(payload))
    args = SimpleNamespace(dry_run=dry_run, outdir=tmp_path / 'out', geog_root=tmp_path,
                           data_dir=None, nudging=None, prepare_only=False,
                           prepared_root=None, restart=None, render_products='none',
                           no_memory_gate=False, devices=None)
    with pytest.raises(go_cli.GoRefusal, match='over several machines, and nudging keeps the analyses'):
        source_preparation(args, config, payload)
