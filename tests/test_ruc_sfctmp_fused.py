"""The full-width fused sfctmp against the retained device oracle.

``ruc_sfctmp_full_width_fused`` (three kernels, one thread per column) is
graded word for word against ``ruc_sfctmp_full_width_reference`` (the
resident array orchestration gathered to the run columns and scattered back)
on inputs captured from the driver on the fixture grid, over successive
calls with state carried forward, both soil geometries and widths from one
column to 100,000; refusals must name the reference's first failure.
"""
import importlib.util
from functools import partial
from pathlib import Path

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from gpuwm.core import ruc  # noqa: E402
from gpuwm.core.ruc_gpu import (  # noqa: E402
    RUC_SFCTMP_FLAGS_SIZE, ruc_sfctmp_full_width_fused,
    ruc_sfctmp_full_width_reference, ruc_sfctmp_raise_from_flags,
)


def _bench():
    path = Path(__file__).with_name('ruc_fused_fixture.py')
    spec = importlib.util.spec_from_file_location('sfctmp_bench', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _capture(monkeypatch, scenario, nzs, snow='wrf_45'):
    from gpuwm.core.ruc_runtime import _ruc_lsm_step_reference
    bench = _bench()
    recorded = []
    original = ruc.ruc_surface_temperature_step

    def capture(values, **kw):
        keywords = {name: kw[name] for name in (
            'delt', 'conflx', 'ivgtyp', 'iland', 'nroot', 'ilnb', 'isice',
            'c1sn', 'c2sn', 'isncovr_opt', 'mminlu', 'parameters',
            'soilprop', 'snow')}
        recorded.append(({name: value.copy() for name, value in values.items()}, keywords))
        return original(values, **kw)

    with monkeypatch.context() as scoped:
        scoped.setattr(ruc, 'ruc_surface_temperature_step', capture)
        _, cfg, driver, atmosphere, cold = bench.build(97, 61, 20, nzs, scenario, 11)
        bench.forcing(driver, 1, 11, (61, 97), cold)
        bench.call(driver, atmosphere, 1,
                   partial(_ruc_lsm_step_reference, ruc_snow=snow))
    return recorded[0]


def _resize(values, keywords, width):
    count = values['snhei'].size
    index = cp.arange(width, dtype=cp.int64) % count
    result = {name: cp.ascontiguousarray(value[..., index]) for name, value in values.items()}
    kw = dict(keywords)
    for name in ('conflx', 'ivgtyp', 'iland', 'nroot', 'ilnb'):
        kw[name] = cp.ascontiguousarray(cp.broadcast_to(cp.asarray(kw[name]), (count,))[index])
    return result, kw


def _assert_words(left, right, run):
    assert set(left) == set(right)
    for name in left:
        a = cp.asnumpy(left[name][..., run]).view(np.uint32)
        b = cp.asnumpy(right[name][..., run]).view(np.uint32)
        assert np.array_equal(a, b), name


@pytest.mark.parametrize('nzs', [9, 6])
@pytest.mark.parametrize('scenario', ['mixed', 'warm'])
@pytest.mark.parametrize('width', [1, 37, 5917, 99991, 100000])
@pytest.mark.parametrize('snow', ['wrf_45', 'wrf_461'])
def test_successive_full_width_words(monkeypatch, nzs, scenario, width, snow):
    values, keywords = _resize(*_capture(monkeypatch, scenario, nzs, snow), width)
    run = cp.arange(width) % 5 != 1
    flags = cp.empty(RUC_SFCTMP_FLAGS_SIZE, dtype=cp.uint64)
    for step in range(6):
        # The generator traces at 12 s; a different step also checks that
        # the fork's snowfall melt deduction uses the live step.
        keywords['delt'] = 12.0 if step % 2 == 0 else 20.0
        reference = ruc_sfctmp_full_width_reference(values, run=run, **keywords)
        result = ruc_sfctmp_full_width_fused(values, run=run, flags=flags, **keywords)
        ruc_sfctmp_raise_from_flags(flags)
        _assert_words(reference, result, run)
        for name in values:
            if name in result:
                values[name][..., run] = result[name][..., run]
        keywords['iland'][run] = result['iland'][run]
        keywords['ilnb'][run] = result['ilnb'][run]


@pytest.mark.parametrize('snow', ['wrf_45', 'wrf_461'])
def test_patchy_snow_starts_from_the_same_parts_in_both_forms(monkeypatch, snow):
    """GPUWM_RUC_SNOW_PARTS in a fast run: the array form gives each part of a cell the vapour the fused form gives it."""
    from gpuwm.core import regional_speed, ruc_tier
    values, keywords = _resize(*_capture(monkeypatch, 'mixed', 9, snow), 5917)
    monkeypatch.setattr(regional_speed, '_mode_now', lambda: 'fast')
    monkeypatch.setattr(regional_speed, 'wrf_exact_requested', lambda: False)
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, '1')
    values['soilt'][...] = 280.0                                     # patches of snow in a thaw
    values['ts1d'][...] = 280.0
    values['snwe'][...] = cp.where(values['snwe'] > 0, np.float32(0.006), values['snwe'])
    values['snhei'][...] = cp.where(values['snwe'] > 0, np.float32(0.03), values['snhei'])
    keywords['delt'] = 5.0 / 3.0
    run = cp.ones(5917, dtype=cp.bool_)
    flags = cp.empty(RUC_SFCTMP_FLAGS_SIZE, dtype=cp.uint64)
    skin = {}
    for parts in ('0', '1'):
        monkeypatch.setenv(ruc_tier.SNOW_PARTS_ENV, parts)
        skin['array', parts] = cp.asnumpy(ruc_sfctmp_full_width_reference(dict(values), run=run, **keywords)['soilt'])
        skin['fused', parts] = cp.asnumpy(ruc_sfctmp_full_width_fused(dict(values), run=run, flags=flags, **keywords)['soilt'])
        ruc_sfctmp_raise_from_flags(flags)
    for form in ('array', 'fused'):
        moved = np.abs(skin[form, '1'] - skin[form, '0'])
        assert (moved.max() > 0.3) == (snow == 'wrf_45'), (form, moved.max())
    apart = [np.abs(skin['array', parts] - skin['fused', parts]).max() for parts in ('0', '1')]
    assert apart[1] < 2e-3 + 2.0 * apart[0], apart


@pytest.mark.parametrize('snow', ['wrf_45', 'wrf_461'])
def test_patchy_snow_melts_its_share_in_both_forms(monkeypatch, snow):
    """GPUWM_RUC_SNOW_MELT_SHARE in a fast run: the array form takes off the pack what the fused form does, and reports that melt."""
    from gpuwm.core import regional_speed, ruc_tier
    values, keywords = _resize(*_capture(monkeypatch, 'mixed', 9, snow), 5917)
    monkeypatch.setattr(regional_speed, '_mode_now', lambda: 'fast')
    monkeypatch.setattr(regional_speed, 'wrf_exact_requested', lambda: False)
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, '1')
    values['soilt'][...] = 280.0
    values['ts1d'][...] = 280.0
    values['snwe'][...] = cp.where(values['snwe'] > 0, np.float32(0.006), values['snwe'])
    values['snhei'][...] = cp.where(values['snwe'] > 0, np.float32(0.03), values['snhei'])
    keywords['delt'] = 15.0
    run = cp.ones(5917, dtype=cp.bool_)
    flags = cp.empty(RUC_SFCTMP_FLAGS_SIZE, dtype=cp.uint64)
    out = {}
    for share in ('0', '1'):
        monkeypatch.setenv(ruc_tier.SNOW_MELT_SHARE_ENV, share)
        for form, result in (('array', ruc_sfctmp_full_width_reference(dict(values), run=run, **keywords)),
                             ('fused', ruc_sfctmp_full_width_fused(dict(values), run=run, flags=flags, **keywords))):
            out[form, share] = {name: cp.asnumpy(result[name]).astype(float) for name in ('snwe', 'smelt', 'snoh', 'soilt')}
        ruc_sfctmp_raise_from_flags(flags)
    for form in ('array', 'fused'):
        assert (out[form, '1']['snwe'] - out[form, '0']['snwe']).max() > 1e-7, form          # m of water a step that stays
    for name, room in (('snwe', 1e-8), ('smelt', 1e-9), ('snoh', 0.5), ('soilt', 2e-3)):
        apart = [np.abs(out['array', share][name] - out['fused', share][name]).max() for share in ('0', '1')]
        assert apart[1] < room + 2.0 * apart[0], (name, apart)


def test_negative_control_and_refusal(monkeypatch):
    values, keywords = _resize(*_capture(monkeypatch, 'warm', 9), 37)
    run = cp.ones(37, dtype=cp.bool_)
    baseline = ruc_sfctmp_full_width_reference(values, run=run, **keywords)
    changed = {name: value.copy() for name, value in values.items()}
    changed['tabs'].view(cp.uint32)[0] ^= cp.uint32(1)
    result = ruc_sfctmp_full_width_fused(changed, run=run, **keywords)
    with pytest.raises(AssertionError):
        _assert_words(baseline, result, run)
    changed['dqm'][0] = cp.nan
    with pytest.raises(ValueError) as reference_error:
        ruc_sfctmp_full_width_reference(changed, run=run, **keywords)
    flags = cp.empty(RUC_SFCTMP_FLAGS_SIZE, dtype=cp.uint64)
    ruc_sfctmp_full_width_fused(changed, run=run, flags=flags, **keywords)
    with pytest.raises(type(reference_error.value)) as fused_error:
        ruc_sfctmp_raise_from_flags(flags)
    assert str(fused_error.value) == str(reference_error.value)


@pytest.mark.parametrize('nzs', [9, 6])
@pytest.mark.parametrize('snow', ['wrf_45', 'wrf_461'])
def test_driver_carries_fused_state(monkeypatch, nzs, snow):
    from gpuwm.core.ruc_runtime import _ruc_lsm_step_reference
    bench = _bench()
    original = ruc.ruc_surface_temperature_step

    def fused(values, **kw):
        reference = original(values, **kw)
        keys = {name: kw[name] for name in (
            'delt', 'conflx', 'ivgtyp', 'iland', 'nroot', 'ilnb', 'isice',
            'c1sn', 'c2sn', 'isncovr_opt', 'mminlu', 'parameters')}
        # The fused stages compile the SOILPROP lineage the driver was
        # handed (the runtime default, wrf_45), as the reference runs it.
        keys['soilprop'] = kw['soilprop']
        # ... and the snow lineage likewise (ruc_snow, the selected snow lineage).
        keys['snow'] = kw['snow']
        run = cp.ones(values['snhei'].size, dtype=cp.bool_)
        result = ruc_sfctmp_full_width_fused(values, run=run, **keys)
        _assert_words({name: getattr(reference, name) for name in result}, result, run)
        return ruc.RucSurfaceTemperatureStep(**result)

    monkeypatch.setattr(ruc, 'ruc_surface_temperature_step', fused)
    _, cfg, driver, atmosphere, cold = bench.build(97, 61, 20, nzs, 'mixed', 11)
    for step in range(1, 13):
        bench.forcing(driver, step, 11, (61, 97), cold)
        bench.call(driver, atmosphere, step,
                   partial(_ruc_lsm_step_reference, ruc_snow=snow))


@pytest.mark.parametrize('failure', [
    'dqm_zero', 'psis_zero', 'bclh_zero', 'sat_zero', 'rho_zero',
    'mavail_negative', 'ksat_negative', 'ref_equal_wilt', 'nroot_zero',
    'nroot_high', 'ivgtyp_low', 'iland_high', 'isice_high', 'density_nan',
    'nroot_float', 'ivgtyp_float', 'iland_float', 'ilnb_float',
    'early_nan_late_type', 'early_flux_late_delt', 'early_profile_late_shape',
    'leaf_nan_rnet',
])
def test_ordered_refusals_leave_inputs_unchanged(monkeypatch, failure):
    values, keywords = _resize(*_capture(monkeypatch, 'warm', 9), 37)
    run = cp.ones(37, dtype=cp.bool_)
    if failure.endswith('_zero') and failure[:-5] in values:
        values[failure[:-5]][0] = 0
    elif failure == 'mavail_negative':
        values['mavail'][0] = -1
    elif failure == 'ksat_negative':
        values['ksat'][0] = -1
    elif failure == 'ref_equal_wilt':
        values['ref'][0] = values['wilt'][0]
    elif failure == 'nroot_zero':
        keywords['nroot'][0] = 0
    elif failure == 'nroot_high':
        keywords['nroot'][0] = 9
    elif failure == 'ivgtyp_low':
        keywords['ivgtyp'][0] = 0
    elif failure == 'iland_high':
        keywords['iland'][0] = 999
    elif failure == 'isice_high':
        keywords['isice'] = 999
    elif failure == 'density_nan':
        keywords['c1sn'] = float('nan')
    elif failure.endswith('_float'):
        name = failure[:-6]
        keywords[name] = keywords[name].astype(cp.float32)
    elif failure == 'early_nan_late_type':
        values['qvatm'][0] = cp.nan
        keywords['nroot'] = keywords['nroot'].astype(cp.float32)
    elif failure == 'early_flux_late_delt':
        keywords['conflx'][0] = cp.nan
        keywords['delt'] = -1
    elif failure == 'early_profile_late_shape':
        values['soilm1d'][0, 0] = cp.nan
        values['ts1d'] = cp.empty((9, 36), dtype=cp.float32)
    elif failure == 'leaf_nan_rnet':
        values['soilt'][0] = cp.float32(1.0e38)
        values['emiss'][0] = cp.float32(0)
    else:
        raise AssertionError(failure)
    before = {name: cp.asnumpy(array).view(np.uint32).copy() for name, array in values.items()}
    with pytest.raises((ValueError, TypeError)) as reference_error:
        ruc_sfctmp_full_width_reference(values, run=run, **keywords)
    if failure == 'leaf_nan_rnet':
        assert str(reference_error.value) == 'rnet must be finite'
    flags = cp.empty(RUC_SFCTMP_FLAGS_SIZE, dtype=cp.uint64)
    with monkeypatch.context() as scoped:
        scoped.setattr(cp, 'asnumpy', lambda *a, **k: (_ for _ in ()).throw(AssertionError('host read inside deferred function')))
        ruc_sfctmp_full_width_fused(values, run=run, flags=flags, **keywords)
    with pytest.raises(type(reference_error.value)) as fused_error:
        ruc_sfctmp_raise_from_flags(flags)
    assert str(fused_error.value) == str(reference_error.value)
    for name, array in values.items():
        assert np.array_equal(cp.asnumpy(array).view(np.uint32), before[name]), name


def test_completed_uploads_are_retired_and_in_flight_ones_kept(monkeypatch):
    """The pinned pointer uploads of earlier calls do not accumulate.

    The pending list once kept ``not eventQuery(...)`` entries; eventQuery is
    0 for a COMPLETED event, so every finished upload stayed for the life of
    the run (a 6 h Boston run scanned a list growing by one or two entries per
    call, 1.5 to 10.1 ms per step) and the in-flight ones were dropped.  After
    a synchronise every earlier upload is complete, so one more call must
    leave only its own entries.
    """
    from gpuwm.core import ruc_gpu

    values, keywords = _capture(monkeypatch, 'mixed', 9)
    run = cp.arange(values['snhei'].size, dtype=cp.int64)
    for _ in range(12):
        ruc_sfctmp_full_width_fused(
            {name: value.copy() for name, value in values.items()},
            run=run, **keywords)
    cp.cuda.get_current_stream().synchronize()
    ruc_sfctmp_full_width_fused(
        {name: value.copy() for name, value in values.items()},
        run=run, **keywords)
    key = (int(cp.cuda.runtime.getDevice()), cp.cuda.get_current_stream().ptr)
    pending = ruc_gpu._SFCTMP_UPLOADS[key]
    # A call whose arrays lie where the last call's lay uploads no pointers.
    assert len(pending) <= 2, len(pending)
    # Nothing older than this call survives the retirement.
    cp.cuda.get_current_stream().synchronize()
    assert all(entry[0].done for entry in pending)
