"""Thin cloudy longwave paths and an irregular but coefficient-identical minor gas table."""
from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]


def test_irregular_minor_table_keeps_fluxes(monkeypatch):
    import cupy as cp
    from gpuwm.core import rrtmgp
    import test_rrtmgp_fast_columns_gpu as columns

    # Retain the same cloud mask and sizes in both solvers but make the
    # condensate paths optically thin even in the cloudy subcolumns.
    prepare = rrtmgp._prepare_above_model_chunk

    def thin(**kwargs):
        chunk = prepare(**kwargs)
        paths = chunk.paths
        scale = np.float32(1.e-5)
        return replace(chunk, paths=replace(paths, clwp=paths.clwp * scale, ciwp=paths.ciwp * scale))

    monkeypatch.setattr(rrtmgp, "_prepare_above_model_chunk", thin)
    get = rrtmgp._get_fused_tables
    permuted = set()

    def reversed_coefficients(tables, is_lw, *, compact=False):
        assert not compact, "a table that has no regular layout is read through its packed indices"
        # Reverse only the coefficient axis and replace every packed
        # coefficient index k by nk-1-k. Neither gas order nor the
        # order of summation changes. The stride is no longer +16.
        arrays = dict(get(tables, is_lw))
        for side in ("lo", "up"):
            minor, packed = arrays["kmin_" + side], arrays["mp_" + side]
            nk = minor.shape[-1]
            if not packed.size:
                continue
            assert 0 < nk <= 65536
            high, low = packed & np.uint32(0xffff0000), packed & np.uint32(0xffff)
            assert bool(cp.all(low < nk))
            arrays["mp_" + side] = high | (np.uint32(nk - 1) - low)
            arrays["kmin_" + side] = cp.ascontiguousarray(minor[..., ::-1])
            permuted.add(is_lw)
        return arrays

    # Reuse the existing ordinary-vs-fast flux and layer-heating bounds
    # for this cloud distribution. It leaves the fast solver selected.
    args = (50, 5000., 18)
    columns.test_the_fused_kernels_give_the_ordinary_fluxes(monkeypatch, *args)
    standard = columns.fluxes(*args)
    monkeypatch.setattr(rrtmgp, "_fast_minor_plan", lambda tables: None)
    monkeypatch.setattr(rrtmgp, "_get_fused_tables", reversed_coefficients)
    irregular = columns.fluxes(*args)
    assert permuted == {True, False}
    assert standard.keys() == irregular.keys()
    for name, expected in standard.items():
        assert np.isfinite(expected).all(), name
        np.testing.assert_array_equal(expected.view(np.uint64), irregular[name].view(np.uint64), err_msg=name)
    print("thin cloud, reversed coefficients", len(standard), "arrays", sum(a.size for a in standard.values()), "equal values")


def test_fast_pair_with_ordinary_optics(monkeypatch):
    """Keep the ordinary gas solver so its inputs also reach the fast paired RTE entry points."""
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import rrtmgp
    import test_rrtmgp_fast_columns_gpu as columns

    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    for key in ("GPUWM_WRF_EXACT", "GPUWM_FWD_SPEED", "GPUWM_FWD_SPEED_ALL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "0")
    pair = {"rrtmgp_lw_noscat_pair", "rrtmgp_sw_2stream_pair"}
    get = rrtmgp._rte_kernel
    launched = set()

    def select_pair(func, nlay):
        if func not in pair:
            return get(func, nlay)
        # Leave gas optics, McICA, interpolation, chunking and all band
        # coefficients identical. Change only which pair handle is bound.
        with monkeypatch.context() as selection:
            selection.setenv("GPUWM_RRTMG_FAST", "1")
            kernel = get(func, nlay)

        def launch(*args, **kwargs):
            launched.add(func)
            return kernel(*args, **kwargs)
        return launch

    args = (50, 5000., 18)
    atmosphere, _, cloud = columns.columns(*args[:2])
    assert cloud.any() and not cloud.any(0).all()
    p = cp.asnumpy(atmosphere["p_interface"]).astype(np.float64)
    absorbs = (p[:-1] - p[1:]) * cp.asnumpy(atmosphere["exner"]) * 1004.0 / 9.81
    ordinary = columns.fluxes(*args)
    monkeypatch.setattr(rrtmgp, "_rte_kernel", select_pair)
    fast = columns.fluxes(*args)
    assert launched == pair and fast.keys() == ordinary.keys()
    assert {"rthratenlw", "rthratensw", "glw", "olr", "lwuptc", "swuptc"} <= set(ordinary)
    assert any((fast[name] != ordinary[name]).any() for name in ordinary)
    # The same limits and layer energy units as test_rrtmgp_fast_columns_gpu.
    for name, value in ordinary.items():
        d = fast[name] - value
        assert np.isfinite(d).all(), name
        if name.startswith("rthraten"):
            d *= absorbs
            shift = np.abs(d.mean((1, 2))).max()
            rms = np.sqrt((d ** 2).mean((1, 2))).max()
            assert shift <= 1.0e-3 and rms <= 5.0e-3, (name, shift, rms)
        else:
            assert abs(d.mean()) <= 1.0e-3 and np.abs(d).max() <= 1.0e-2, (name, d.mean(), np.abs(d).max())
        print(name, "mean", d.mean(), "max abs", np.abs(d).max())
