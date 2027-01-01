from dataclasses import replace
from pathlib import Path
import hashlib
import numpy as np
import pytest
from gpuwm.config import RunConfig, validate_irrigation_config
from gpuwm.core.kernels import module_source
from gpuwm.table_assets import irrigation_static_manifest


def config(**kw):
    base = RunConfig(nx=8, ny=8, nz=5, dx=2000., dy=2000., ztop=8000., dt=10., run_seconds=60., moist=True, mp_physics=6, sf_surface_physics=2)
    return replace(base, **kw)


def test_irrigation_kernel_exists():
    source = module_source('irrigation')
    assert 'irrigation_column' in source


@pytest.mark.parametrize('option',[1,2,3])
def test_each_wrf_package_is_admitted(option):
    validate_irrigation_config(config(sf_surf_irr_scheme=option,irr_num_hours=4))


@pytest.mark.parametrize('kw,reason',[
    ({'sf_surf_irr_scheme':1,'sf_surface_physics':4,'irr_num_hours':4},'requires Noah'),
    ({'sf_surf_irr_scheme':2},'irr_num_hours'),
    ({'sf_surf_irr_scheme':3,'irr_num_hours':4,'irr_freq':0},'modulo divisor'),
    ({'sf_surf_irr_scheme':2,'irr_num_hours':4,'irr_ph':3},'undefined'),
])
def test_refusals_name_the_broken_calculation(kw,reason):
    base=RunConfig(nx=8,ny=8,nz=5,dx=2000.,dy=2000.,ztop=8000.,dt=10.,run_seconds=60.,moist=True,mp_physics=6,sf_surface_physics=2)
    with pytest.raises(ValueError,match=reason):
        validate_irrigation_config(replace(base,**kw))


@pytest.mark.parametrize('missing',['IRRIGATION','IRR_PH_FIELD'])
def test_missing_static_refuses_with_its_field_name(missing):
    cfg=config(sf_surf_irr_scheme=1,irr_num_hours=4,irr_freq=2,irr_ph=2)
    fields={'IRRIGATION':np.ones((8,8),np.float32),'IRR_PH_FIELD':np.zeros((8,8),np.int32)}
    fields.pop(missing)
    with pytest.raises(ValueError,match=missing):
        irrigation_static_manifest(cfg,fields)


@pytest.mark.parametrize('phase',[0,1])
def test_a_wrf_start_file_irrigates_without_the_random_phase_field(phase):
    """No wrfinput or met_em holds IRR_PH_FIELD (WRF draws it in LSMINIT), so
    every sf_surf_irr_scheme start stopped for a field irr_ph = 0 and 1 never read."""
    cfg=config(sf_surf_irr_scheme=1,irr_num_hours=4,irr_freq=2,irr_ph=phase)
    fields,manifest=irrigation_static_manifest(cfg,{'IRRIGATION':np.ones((8,8),np.float32),'IRR_PH_FIELD':None})
    assert fields['IRR_PH_FIELD'].dtype==np.int32 and not fields['IRR_PH_FIELD'].any()
    assert set(manifest)=={'IRRIGATION','IRR_PH_FIELD'}


def test_static_manifest_covers_runtime_words_and_changes_with_one_bit():
    cfg=config(sf_surf_irr_scheme=1,irr_num_hours=4)
    raw={'IRRIGATION':np.ones((8,8),np.float32),'IRR_PH_FIELD':np.zeros((8,8),np.int32)}
    fields,first=irrigation_static_manifest(cfg,raw)
    assert first['IRRIGATION']['sha256']==hashlib.sha256(fields['IRRIGATION'].tobytes()).hexdigest()
    raw['IRRIGATION'][0,0]=np.nextafter(np.float32(1),np.float32(0))
    _,second=irrigation_static_manifest(cfg,raw)
    assert first['IRRIGATION']['sha256']!=second['IRRIGATION']['sha256']


def test_zero_selector_needs_no_fields():
    assert irrigation_static_manifest(config(),{})==({}, {})


def test_metadata_owns_namelist_parameters():
    from gpuwm.physics_registry import physics_registry
    from gpuwm.wrf_namelist_registry import wrf_namelist_keys
    reg=physics_registry()
    for key in ('sf_surf_irr_scheme','irr_daily_amount','irr_start_hour','irr_num_hours',
                'irr_start_julianday','irr_end_julianday','irr_freq','irr_ph'):
        assert key in reg['parameters']
        assert reg['parameters'][key]['default']==getattr(config(),key)
        assert ('physics',key) in wrf_namelist_keys()


def test_native_irrigation_field_inventory_includes_dimensions():
    from gpuwm.ingest.wrfinput import OPTIONAL_WRFINPUT, WRFINPUT_DIMENSIONS
    for key in ('IRRIGATION','IRR_PH_FIELD'):
        assert key in OPTIONAL_WRFINPUT
        assert WRFINPUT_DIMENSIONS[key]==('south_north','west_east')


@pytest.mark.parametrize('hours',[0,4])
def test_plan_review_uses_the_runtime_irrigation_denominator_rule(hours):
    from test_authority_agreement import (_permissive_registry,_single_domain_plan,
                                          _base_template_id,_PERMISSIVE_RUNNER)
    from gpuwm.physics_registry import validate_physics_plan
    registry=_permissive_registry()
    registry['runner_routes'][_PERMISSIVE_RUNNER]['allowed_parameter_keys']=['sf_surf_irr_scheme','irr_num_hours']
    plan=_single_domain_plan(registry,_PERMISSIVE_RUNNER,'any-source',
        _base_template_id(registry),parameters={'sf_surf_irr_scheme':1,'irr_num_hours':hours})
    report=validate_physics_plan(plan,registry=registry)
    issues=[e for e in report['errors'] if e['code']=='irrigation-pairing']
    assert bool(issues)==(hours==0)


def test_phase_static_has_a_gpu_health_integer_policy():
    from gpuwm.core.health import gpu_integer_policy,rule_for_field
    assert gpu_integer_policy('surface.irr_ph_field',np.int32)>0
    rule=rule_for_field('surface.irr_ph_field')
    assert rule.lower==0
    assert rule.upper==np.iinfo(np.int32).max


def test_calendar_casts_day_one_before_subtracting_it():
    from datetime import datetime
    from gpuwm.table_assets import irrigation_calendar_scalars
    from gpuwm.core.swint import calendar_scalars
    jul,_,_=irrigation_calendar_scalars(datetime(2024,1,1,2,24),0)
    assert jul==np.float32(0.10000002384185791)
    # WRF 4.6.1's solar order rounds differently; since 2ca9175051 the wrf_480 default reads
    # WRF's frame calendar, the same cast, so the two calendars agree there.
    old,_,_=calendar_scalars(datetime(2024,1,1,2,24),0,generation="wrf_461")
    assert jul.view(np.uint32)!=old.view(np.uint32)
    frame,_,_=calendar_scalars(datetime(2024,1,1,2,24),0)
    assert jul.view(np.uint32)==frame.view(np.uint32)


def test_calendar_matches_the_public_wrf_date_leaf_fixture():
    from datetime import datetime
    from gpuwm.table_assets import irrigation_calendar_scalars
    root=Path(__file__).parents[1]/'tools'/'irrigation_wrf461_oracle'/'fixtures'
    ref=np.loadtxt(root/'clock-oracle.txt')[:,1:].astype(np.float32)
    got=[]
    for line in (root/'clock-cases.txt').read_text().splitlines():
        _,start,_,elapsed=line.split()
        got.append(irrigation_calendar_scalars(datetime.strptime(start,'%Y-%m-%d_%H:%M:%S.%f'),float(elapsed)))
    assert np.array_equal(np.asarray(got,np.float32).view(np.uint32),ref.view(np.uint32))


@pytest.mark.parametrize("land, scheme, method", [
    (2, 1, "_run_noah"), (2, 2, "_run_noah"), (2, 2, "_run_noah_mosaic"),
    (3, 2, "_run_ruc"), (4, 2, "_run_noahmp"),
])
@pytest.mark.parametrize("mode, bldt, held, interval, expected", [
    ("fast", 0., 1, 10., 10.),
    ("fast", 1., 1, 60., 60.),
    ("fast", 0., 3, 27., 27.),  # Unequal steps of 8, 9 and 10 seconds.
    ("strict", 1., 1, 60., 10.),
])
def test_surface_irrigation_interval(monkeypatch, land, scheme, method, mode,
                                     bldt, held, interval, expected):
    """Capture the seconds multiplying the irrigation rate at each land surface."""
    from datetime import datetime
    from types import SimpleNamespace
    from gpuwm import numerics, wrf_exact
    from gpuwm.core import kernels
    from gpuwm.core.physics import PhysicsDriver

    if mode == "fast" and wrf_exact.ENABLED:
        pytest.skip("Exact mode keeps the native time step")
    monkeypatch.setattr(numerics, "_mode", mode)
    monkeypatch.setenv("GPUWM_MULTIRATE_PHYSICS", str(int(held > 1)))
    monkeypatch.setenv("GPUWM_MULTIRATE_PBL_STEPS", str(held))
    cfg = config(sf_surface_physics=land, sf_surf_irr_scheme=scheme,
                 irr_num_hours=24, irr_daily_amount=25., bldt=bldt)
    driver = object.__new__(PhysicsDriver)
    driver.state = SimpleNamespace(elapsed_seconds=60.)
    driver.irrigation_start_time = datetime(2024, 6, 1)
    driver.bldt_seconds = interval
    driver.mp_physics = cfg.mp_physics
    plane = np.zeros((cfg.ny, cfg.nx), np.float32)
    driver._pending_rainbl = plane.copy()
    driver.microphysics = SimpleNamespace(sr=plane)
    names = ("tsk br sfcprs sfctmp qv1 dz8w1 rib sr rainbl irrigation "
             "irr_ph_field irrigation_channel")
    driver.fields = {name: plane.copy() for name in names.split()}
    atmosphere = {name: np.stack((plane, plane)) for name in
                  ("temperature", "qv", "dz", "p_interface")}

    class Launched(Exception):
        pass

    def capture(grid, block, args):
        assert args[-6] == expected  # dt precedes nx, ny, x0, y0 and ring.
        raise Launched

    monkeypatch.setattr(kernels, "get_kernel", lambda unit, name: capture)
    with pytest.raises(Launched):
        getattr(driver, method)(atmosphere, cfg, 6)
