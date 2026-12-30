"""Default selector and consumer-table admission for the real spectral state."""
from dataclasses import replace
import numpy as np
import pytest
from gpuwm.config import RunConfig
from gpuwm.core import state as S,preflight as P
from gpuwm.io.restart import classify_state_attr,STATE_REBUILT_ATTRS
from gpuwm.core.fast_sbm_contract import BIN_SPECIES,EXTRA_SPECIES


def cfg():
    return RunConfig(nx=8,ny=6,nz=8,dx=1000.,dy=1000.,ztop=10000.,dt=1.,run_seconds=10.,moist=True,mp_physics=30)


def test_spectral_restart_inventory_and_real_workspace(monkeypatch):
    monkeypatch.setattr(S,"cp",np)
    from types import SimpleNamespace
    c=cfg(); ws=S.build_shared_dycore_state_workspace((SimpleNamespace(run=c),))
    state=S.DomainState(c,dycore_state_workspace=ws)
    declared=P.state_array_shapes(c)
    allocated={k:v for k,v in vars(state).items() if isinstance(v,np.ndarray)}
    infra=set()
    for name in allocated:
        if classify_state_attr(name)=="infra": infra.add(name)
    assert set(declared)==set(allocated)-infra
    for name in BIN_SPECIES:
        assert classify_state_attr(name)=="serialize"
        assert name+"0" in STATE_REBUILT_ATTRS
        assert np.shares_memory(getattr(state,name+"0"),ws.backing(name+"0"))
    slots=P.scratch_slot_registry(c)
    assert all(P.scratch_slot_lifetime(name) is not None for name in slots)


def test_native_input_and_export_keep_every_spectral_field(monkeypatch):
    from gpuwm.ingest.wrfinput import active_moisture_map,_restore_active_moisture
    from gpuwm.wrf_direct import _physics_contract_bundle,_load_contract
    from gpuwm.wrf_physics_inventory import stock_wrf_physics_inventory
    monkeypatch.setattr(S,"cp",np)
    c=cfg(); state=S.DomainState(c)
    names=active_moisture_map(c)
    assert set(BIN_SPECIES)<=set(names)
    raw={name:np.full(state.p.shape, np.float32((i+1)*1.e-8)) for i,name in enumerate(names)}
    _restore_active_moisture(state,raw,c,np)
    for name in BIN_SPECIES:
        assert np.array_equal(getattr(state,name),raw[name])
        assert np.array_equal(getattr(state,name+"0"),raw[name])
    declared={field.netcdf_name for field in stock_wrf_physics_inventory(30).wrfinput_fields}
    contract=_physics_contract_bundle(_load_contract(),30)
    exported={field["name"] for field in contract["wrfinput"]["variables"]}
    assert declared<=exported


def test_ice_mass_consumers_use_the_spectral_package():
    from gpuwm.core.rrtmg_legacy import legacy_cloud_fraction_flags
    from gpuwm.core.physics_inventory import PBL_RQI_MICROPHYSICS,pbl_raw_rate_names
    assert legacy_cloud_fraction_flags(30)==(True,True)
    from gpuwm.core.mynn_pbl_runtime import mynn_flag_qs
    assert mynn_flag_qs(30)
    assert 30 in PBL_RQI_MICROPHYSICS
    assert "dqi" in pbl_raw_rate_names(replace(cfg(),bl_pbl_physics=1,bldt=1.))


def test_native_number_units_follow_the_common_wrf_registry():
    from gpuwm.wrf_physics_inventory import stock_wrf_physics_inventory
    rows={field.netcdf_name:field for field in stock_wrf_physics_inventory(30).wrfinput_fields}
    for name in ("QNCCN","QNCLOUD","QNRAIN","QNSNOW","QNGRAUPEL"):
        assert rows[name].units=="# kg(-1)"
    assert rows["QNICE"].units=="# kg-1"


@pytest.mark.parametrize("parts,last",[(False,"fsbm_columns_f32"),(True,"fsbm_ground_f32")])
def test_a_step_the_schemes_own_check_refuses_sends_the_forecast_back_to_shorter_steps(monkeypatch,parts,last):
    """The stop used to be a bare RuntimeError ("stopped at WRF source line 7070 in column 7"), which ended the run."""
    import sys
    from types import SimpleNamespace as NS
    from gpuwm.core import fast_sbm_cuda as F
    from gpuwm.core.health import StepStabilityError
    from gpuwm.stability_retry import lost_stability

    def kernel(name):
        def run(grid,block,args):      # status stands behind the 12 arguments every kernel of the scheme takes
            if name==last: args[12][[7,30]]=7070
        return run
    monkeypatch.setattr(F,"by_cells",lambda: parts)
    monkeypatch.setattr(F,"fixed_numbers",lambda device: (None,None))
    from gpuwm.core import fast_sbm_condense
    monkeypatch.setattr(fast_sbm_condense,"bin_numbers",lambda device: (None,None))
    monkeypatch.setitem(sys.modules,"cupy",NS(asarray=np.asarray,asnumpy=np.asarray,empty=np.empty,
                                             cuda=NS(runtime=NS(getDevice=lambda: 0))))
    monkeypatch.setattr(F,"module",lambda device: NS(get_function=kernel))
    monkeypatch.setattr(F,"tables",lambda device: (None,None,0,None))
    fields={name:NS(dtype=np.dtype(np.float32),flags=NS(f_contiguous=True),data=NS(ptr=0)) for name in F.STATE_FIELDS}
    # ids, ide, jds, jde, kds, kde, the memory bounds, the tile's bounds: 8 x 6 columns of 8 levels
    dims=(1,9,1,7,1,9,0,9,0,7,1,9,1,8,1,6,1,8)
    with pytest.raises(RuntimeError) as stop:
        F.launch(12,1.,1000.,1000.,dims,fields,lambda shape,name,dtype: np.zeros(shape,dtype))
    said=str(stop.value)
    assert isinstance(stop.value,StepStabilityError) and lost_stability(stop.value),said
    assert "changed a cell's temperature by more than 3 K in one step (2 of 48 columns; WRF source line 7070)" in said
    assert "shorter time_step" in said
    assert F.stopped(np.array([0,6941]),step=1,grid_id=2).phase=="step.d02"
