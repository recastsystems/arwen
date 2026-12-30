"""Analysis cadence must remain independent of lateral-boundary cadence."""
from datetime import datetime, timedelta
from types import SimpleNamespace
import json
import numpy as np
import pytest
from gpuwm.spectral_nudging.config import NudgingConfig, NudgingOptions
from gpuwm.spectral_nudging.prepared import AnalysisWriter, PreparedNudging, FIELDS


def experiment(**controls):
    run = SimpleNamespace(nz=2, ny=3, nx=4, dt=60., use_adaptive_time_step=False, use_theta_m=0)
    root = SimpleNamespace(grid_id=1, run=run)
    return SimpleNamespace(root=root, start_time=datetime(2023, 7, 1), run_seconds=21600.,
        nudging=NudgingOptions(((1, NudgingConfig(enabled=True, **controls)),)))


def test_analysis_writer_selects_requested_cadence_and_writes_native_arrays(tmp_path):
    exp = experiment(gfdda_interval_m=180.)
    times = [exp.start_time+timedelta(hours=h) for h in range(7)]
    writer = AnalysisWriter(tmp_path/'prepared', exp, times, 'source-digest')
    assert writer.header['offsets'] == [0.,10800.,21600.]
    assert writer.source_indices == {0:0,3:1,6:2}
    state = SimpleNamespace(**{k:np.full((2,3,4),i,dtype='f') for i,k in enumerate(FIELDS) if k!='pressure'})
    initial = SimpleNamespace(state=state,total_pressure=np.full((2,3,4),80000.,dtype='f'))
    writer.write(1,initial)
    assert not (writer.root/'00001.json').exists()
    writer.write(3,initial)
    record = json.loads((writer.root/'00001.json').read_text())
    assert record['offset_seconds'] == 10800.
    for name,row in record['files'].items():
        value = np.load(writer.root/row['file'])
        expected = initial.total_pressure if name=='pressure' else getattr(state,name)
        np.testing.assert_array_equal(value,expected)


@pytest.mark.parametrize('settings,hours,message', [
    ({},[0,1,2],'COVERAGE'),
    ({'gfdda_interval_m':90.},[0,1,2,3,4,5,6],'CADENCE'),
    ({'gfdda_end_h':2.5},[0,1,2,3,4,5,6],'END_ANALYSIS'),
])
def test_incomplete_or_ambiguous_analysis_clock_refuses(tmp_path,settings,hours,message):
    exp=experiment(**settings)
    with pytest.raises(ValueError,match=message):
        AnalysisWriter(tmp_path/'p',exp,[exp.start_time+timedelta(hours=h) for h in hours],'source')


def test_refresh_uses_analysis_slots_not_lateral_slots():
    nudger=object.__new__(PreparedNudging)
    nudger.controls=NudgingConfig(gfdda_end_h=6.)
    nudger.offsets=[0.,10800.,21600.,32400.]
    for elapsed,wanted in [(0,(0,10800)),(3600,(0,10800)),(10800,(10800,21600)),(21600,(10800,21600)),(30000,(10800,21600))]:
        slot=nudger.analysis_interval(elapsed)
        assert (slot.start_seconds,slot.end_seconds)==wanted


def test_nests_are_selected_explicitly_and_moving_analysis_grids_refuse():
    from gpuwm.spectral_nudging.config import from_mapping
    from gpuwm.spectral_nudging.prepared import validate_fixed_domains
    start=datetime(2023,7,1)
    root=SimpleNamespace(grid_id=1,parent_id=0,start_time=start)
    child=SimpleNamespace(grid_id=2,parent_id=1,start_time=start)
    beside=SimpleNamespace(grid_id=3,parent_id=1,start_time=start)
    inside=SimpleNamespace(grid_id=4,parent_id=2,start_time=start)
    relocation=SimpleNamespace(enabled=True,grid_id=2,moves=({'at_seconds':600.},),follow=None,containment=None)
    exp=SimpleNamespace(start_time=start,domains=(root,child,beside,inside),relocation=relocation,nudging=from_mapping({'mode':'spectral'},(1,2,3,4)))
    # Unselected moving nests do not prevent anchoring the fixed parent.
    validate_fixed_domains(exp)
    # Nor does a moving nest keep its neighbour from being nudged, which was refused with it.
    exp.nudging=from_mapping({'domain':{'3':{'mode':'grid'}}},(1,2,3,4))
    validate_fixed_domains(exp)
    for moved in ('4','2'):
        exp.nudging=from_mapping({'domain':{moved:{'mode':'grid'}}},(1,2,3,4))
        with pytest.raises(ValueError,match=f'FIXED_ANALYSIS_GRID.*d0{moved}, whose ground moves'):
            validate_fixed_domains(exp)
    exp.relocation.enabled=False
    validate_fixed_domains(exp)
    child.start_time=start+timedelta(hours=1)
    with pytest.raises(ValueError,match='FIXED_ANALYSIS_GRID'):
        validate_fixed_domains(exp)


def test_native_request_binds_source_manifest_in_sealed_and_chained_modes(tmp_path):
    from gpuwm.spectral_nudging.prepared import analysis_writer_from_request
    exp=experiment()
    times=[exp.start_time,exp.start_time+timedelta(hours=6)]
    args=SimpleNamespace(prepare_only=True,as_posted=None,
        publish_experiment_config=tmp_path/'sealed/experiment.toml',
        source_manifest_sha256='a'*64,manifest_sha256='b'*64)
    sealed=analysis_writer_from_request(args,exp,None,times)
    assert sealed.root==tmp_path/'sealed-nudging/d01'
    assert sealed.header['source_sha256']=='a'*64
    chained=analysis_writer_from_request(args,exp,{'output_root':str(tmp_path/'chain')},times)
    assert chained.root==tmp_path/'chain-nudging/d01'
    assert chained.header['source_sha256']=='a'*64
    args.as_posted=tmp_path/'unsealed-plan.json'
    with pytest.raises(ValueError,match='UNSEALED_ANALYSIS_IDENTITY'):
        analysis_writer_from_request(args,exp,None,times)


def test_a_chained_forecast_waits_for_the_analysis_of_a_coarser_cadence(tmp_path):
    """Hourly edges, three-hourly analyses: hour 3 is written while the run starts."""
    nudger=object.__new__(PreparedNudging)
    nudger.controls=NudgingConfig(gfdda_interval_m=180.)
    nudger.offsets=[0.,10800.,21600.]
    written={0}

    class Intervals:
        bounds=tuple((3600.*k,3600.*(k+1)) for k in range(6))
        def require(self,index):
            # The producer writes a time's analysis, then publishes the
            # interval that ends on it.
            written.update(k for k,offset in enumerate(nudger.offsets) if offset<=self.bounds[index][1])
    nudger.state=SimpleNamespace(lateral_boundaries=SimpleNamespace(intervals=Intervals()))

    def frame(index):
        if index not in written:
            raise FileNotFoundError(f'{index:05d}.json')
        return {name:index for name in ('u','v','temperature')}
    nudger.frame=frame
    assert nudger.endpoints(nudger.analysis_interval(0.))['u']==(0,1)
    assert written=={0,1}
    assert nudger.endpoints(nudger.analysis_interval(10800.))['u']==(1,2)
    # A sealed tree's intervals are a plain tuple: nothing to wait for.
    nudger.state.lateral_boundaries.intervals=()
    nudger.endpoints(nudger.analysis_interval(0.))


def test_a_nudged_forecast_reads_its_analyses_beside_resident_boundaries():
    """``gpuwm standby`` hands the run its whole boundary series in memory: bounds, and nothing to wait for."""
    from gpuwm.boundary_prestage import ResidentIntervals
    nudger=object.__new__(PreparedNudging)
    nudger.controls=NudgingConfig()
    nudger.offsets=[0.,3600.,7200.]
    nudger.state=SimpleNamespace(lateral_boundaries=SimpleNamespace(intervals=ResidentIntervals(
        [SimpleNamespace(start_seconds=3600.*k,end_seconds=3600.*(k+1),fields={}) for k in range(2)])))
    nudger.frame=lambda index:{name:index for name in ('u','v','temperature')}
    assert nudger.endpoints(nudger.analysis_interval(3600.))['u']==(1,2)


def test_the_wait_for_an_analysis_is_written_once():
    """Two mends of one stop left two ``wait_prepared`` in the class: the second hid the first, and each analysis asked twice."""
    import ast
    import inspect
    body=ast.parse(inspect.getsource(PreparedNudging)).body[0].body
    names=[item.name for item in body if isinstance(item,ast.FunctionDef)]
    assert sorted(names)==sorted(set(names))
    asked=[]
    nudger=object.__new__(PreparedNudging)
    nudger.controls=NudgingConfig(gfdda_interval_m=180.)
    nudger.offsets=[0.,10800.,21600.]
    nudger.state=SimpleNamespace(lateral_boundaries=SimpleNamespace(intervals=SimpleNamespace(
        bounds=tuple((3600.*k,3600.*(k+1)) for k in range(6)),require=asked.append)))
    nudger.frame=lambda index:{name:index for name in ('u','v','temperature')}
    nudger.endpoints(nudger.analysis_interval(0.))
    assert asked==[2]


def test_a_forecast_beside_its_preparation_waits_for_a_coarser_analysis(tmp_path,monkeypatch):
    """Six-hourly analyses under hourly edges: the start read the 6 h frame while hour 1 was being built."""
    import sys
    from gpuwm.ingest import lateral_bc
    from gpuwm.spectral_nudging import forecast
    exp = experiment(gfdda_interval_m=360.,mode='grid',convention='wrf')
    exp.run_seconds = 43200.
    writer = AnalysisWriter(tmp_path/'prepared',exp,[exp.start_time+timedelta(hours=h) for h in range(13)],'source-digest')
    fields = SimpleNamespace(**{k:np.ones((2,3,4),dtype='f') for k in FIELDS if k!='pressure'})
    initial = SimpleNamespace(state=fields,total_pressure=np.full((2,3,4),80000.,dtype='f'))
    writer.write(0,initial)

    class Series:
        """The producer builds one forcing time after another, each before the interval that ends on it."""
        bounds = tuple((3600.*k,3600.*(k+1)) for k in range(12))
        built = 0
        def require(self,index):
            while self.built <= index:
                self.built += 1
                writer.write(self.built,initial)
    series = Series()
    state = SimpleNamespace(elapsed_seconds=0.,lateral_boundaries=SimpleNamespace(intervals=series))
    monkeypatch.setitem(sys.modules,'cupy',np)
    monkeypatch.setattr(lateral_bc,'attach_streaming_lateral_boundaries',lambda *a,**k:series.require(0))
    seen = []
    plan = SimpleNamespace(replace_interval=lambda values,**clock:seen.append((clock['interval_start'],clock['interval_end'])))
    monkeypatch.setattr(forecast,'attach',lambda *a,**clock:(seen.append((clock['interval_start'],clock['interval_end'])),plan)[1])
    cfg = SimpleNamespace(**vars(exp.root.run),specified=True)
    nudging = PreparedNudging(state,cfg,exp,tmp_path/'prepared','source-digest')
    assert series.built == 6
    for hour in range(1,12):
        series.require(hour)
        nudging.replace(SimpleNamespace(start_seconds=3600.*hour,end_seconds=3600.*(hour+1)))
    assert seen == [(0.,21600.),(21600.,43200.)]
