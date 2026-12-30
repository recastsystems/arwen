"""Check one-pass column operators against their existing numerical routes."""

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.core.grid import make_vertical_coord
from gpuwm.ingest import real
from gpuwm.ingest.preparation_setup import PreparationSetup
from gpuwm.ingest.preprocess_backend import (
    CudaPreprocessBackend, ParallelCpuPreprocessBackend, admit_preparation,
)


def _coord(nz):
    return make_vertical_coord(nz, hybrid_opt=2, etac=.2, eta_levels=np.linspace(1., 0., nz+1))


def test_two_paired_bases_reused_but_never_shared_with_results(monkeypatch):
    calls = []
    original = real._make_real_base_uncached

    def count(*args, **kw):
        calls.append(args[1].shape)
        return original(*args, **kw)

    monkeypatch.setattr(real, "_make_real_base_uncached", count)
    owner = PreparationSetup()
    owner.activate()
    try:
        def base(shape):
            return real._make_real_base(_coord(9), np.ones(shape), 5000., 290.)
        a, b = base((57, 12)), base((12, 61))
        expected = a.pb.tobytes()
        a.pb.fill(-1.)
        assert base((57, 12)).pb.tobytes() == expected
        assert not np.shares_memory(b.mub, base((12, 61)).mub)
        assert calls == [(57, 12), (12, 61)]
    finally:
        owner.close()


@pytest.mark.parametrize("ascending", [False, True])
@pytest.mark.parametrize("logp,extrap", [(True, "constant"), (False, "temperature")])
def test_one_pass_interpolation_matches_plan(ascending, logp, extrap):
    rng = np.random.default_rng(482)
    shape = (13, 17)
    a = np.linspace(100000., 4000., 27)[:, None, None] + rng.normal(0, 15, (27, *shape))
    t = np.linspace(100400., 5200., 49)[:, None, None] + rng.normal(0, 3, (49, *shape))
    sfc = rng.uniform(91500., 101000., shape)
    if ascending:
        a = a[::-1]
    backend = ParallelCpuPreprocessBackend(workers=1)
    plan = backend.prepare_wrf_vertical(a, sfc, t)
    field, surface = rng.uniform(240., 302., a.shape), rng.uniform(251., 304., shape)
    options = dict(interp_in_logp=logp, extrap=extrap)
    for case in (plan, real._AssembledVerticalPlan(plan, {"zap_close_levels": 0., "ground_floor": True})):
        expected = case.apply(field, surface, **options)
        actual = real._interpolate_once(case, field, surface, **options)
        assert expected.dtype == actual.dtype and expected.shape == actual.shape
        assert expected.tobytes() == actual.tobytes()


@pytest.mark.parametrize("setting", ["0", "off", "false"])
def test_pressure_level_cuda_opt_out_keeps_original_price(monkeypatch, setting):
    from gpuwm.ingest.preparation_price import PreparationDevicePrice
    from gpuwm.ingest.preprocess_backend import device_rh_enabled

    device = PreparationDevicePrice("gfs", 250, {}, "start")
    split = PreparationDevicePrice("gfs", 150, {}, "start", device_columns_price=device)
    monkeypatch.setenv("GPUWM_PREP_DEVICE_RH", setting)
    assert not device_rh_enabled()
    backend = CudaPreprocessBackend(host_workers=1)
    result = admit_preparation(backend, split, probe={"free_bytes": 1000, "total_bytes": 1000})
    assert result.selection["device_fit"]["need_bytes"] == 150
    assert not result.selection["device_fit"].get("pressure_level_real", False)


@pytest.mark.parametrize("opt_in", [False, True])
def test_tight_cuda_keeps_existing_host_setup(monkeypatch, opt_in):
    from gpuwm import numerics
    if opt_in:
        monkeypatch.setenv("GPUWM_PREP_DEVICE_RH", "1")
    else:
        monkeypatch.setenv("GPUWM_NUMERICS", "fast")
        monkeypatch.setattr(numerics, "_mode", "fast")
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
        monkeypatch.delenv("GPUWM_PREP_DEVICE_RH", raising=False)
    from gpuwm.ingest.preparation_price import PreparationDevicePrice

    device = PreparationDevicePrice("era5", 250, {}, "start")
    split = PreparationDevicePrice("era5", 150, {}, "start", device_columns_price=device)
    for free, need, selected in ((200, 150, False), (250, 250, True)):
        backend = CudaPreprocessBackend(host_workers=1)
        result = admit_preparation(backend, split, probe={"free_bytes": free, "total_bytes": 1000})
        fit = result.selection["device_fit"]
        assert fit["need_bytes"] == need
        assert fit.get("pressure_level_real", False) == selected


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("cloud", [False, True])
def test_fused_device_balance_matches_three_sweeps(cloud):
    import cupy as cp
    from gpuwm.ingest import real_device as ops

    nz = 49
    coord = _coord(nz)
    rng = np.random.default_rng(517)
    shape = (nz, 13, 17)
    base = ops.upload_base(real._make_real_base(coord, rng.uniform(1., 1200., shape[1:]), 5000., 290.))
    mu = base.mub + cp.asarray(rng.uniform(-920., 950., shape[1:]))
    theta = cp.asarray(rng.uniform(276., 340., shape))
    rh = cp.asarray(rng.uniform(-2., 105., shape))
    initial = cp.asarray(rng.uniform(1.e-6, .013, shape))
    water = cp.asarray(rng.uniform(0., .0004, shape)) if cloud else None
    q = initial
    for step in range(3):
        total = q + water if cloud else q
        p = ops._rebalance_moist_pressure(None, total, mu, base, coord)
        if step < 2:
            t = ops._temperature_from_potential_temperature(theta, p)
            q = ops._saturation_mixing_ratio(t, p, rh)
        q = ops._cap_stratospheric_qv(q, p)
    p1, q1 = ops.balance_relative_humidity(theta, rh, initial, water, mu, base, coord)
    assert p1.get().tobytes() == p.get().tobytes()
    assert q1.get().tobytes() == q.get().tobytes()


def test_rh_balance_composes_separately_from_the_shipped_real_unit():
    from gpuwm.core import kernels
    from gpuwm.native_wrf_distribution import CUDA_KERNEL_SOURCES

    shipped = kernels.module_source("real_init_math")
    balance = kernels.module_source("real_rh_balance")
    signature = "void real_rh_balance("
    assert signature not in shipped
    assert balance.startswith(shipped)
    assert balance.count(signature) == 1
    assert kernels.module_options("real_rh_balance") == kernels.module_options("real_init_math")
    assert "real_rh_balance.cuh" in CUDA_KERNEL_SOURCES


def test_device_rh_uses_the_qualified_combined_source():
    from hashlib import sha256
    from gpuwm.core import kernels

    # This is the complete pressure-level unit of the original GFS GPU
    # comparison. No path, comment or header is removed before comparison.
    source = kernels.module_source("real_rh_balance").encode()
    assert len(source) == 33519
    assert sha256(source).hexdigest() == (
        "6d6e9934305a7af2e7dd3553616632ea23f8a7e9f6ade275f57b3031314d5e63")
    assert kernels.module_options("real_rh_balance") == ("-std=c++17",)


@pytest.mark.parametrize("control,value", [
    ("GPUWM_NUMERICS", "strict"), ("GPUWM_WRF_EXACT", "1"),
    ("GPUWM_FAST_DEFAULTS", "0"),
])
def test_protected_modes_keep_the_original_split_and_price(monkeypatch, control, value):
    from gpuwm import numerics
    from gpuwm.ingest.preparation_price import PreparationDevicePrice
    from gpuwm.ingest.preprocess_backend import device_rh_enabled

    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "0")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv(control, value)
    device = PreparationDevicePrice("gfs", 250, {}, "start")
    split = PreparationDevicePrice("gfs", 150, {}, "start", device_columns_price=device)
    for opt, enabled in ((None, False), ("1", True), ("0", False)):
        if opt is None:
            monkeypatch.delenv("GPUWM_PREP_DEVICE_RH", raising=False)
        else:
            monkeypatch.setenv("GPUWM_PREP_DEVICE_RH", opt)
        assert device_rh_enabled() is enabled
        assert numerics._mode is None
        result = admit_preparation(CudaPreprocessBackend(host_workers=1), split,
                                   probe={"free_bytes": 1000, "total_bytes": 1000})
        fit = result.selection["device_fit"]
        assert fit["need_bytes"] == (250 if enabled else 150)
        assert fit.get("pressure_level_real", False) is enabled
