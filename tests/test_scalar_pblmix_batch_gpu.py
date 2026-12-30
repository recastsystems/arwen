"""Compare local diffusion rates as FP32 words, including NaNs and signed zeros."""
from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest


@pytest.fixture(scope="module")
def gpu():
    if os.getenv("GPUWM_NO_LOCAL_GPU") == "1":
        pytest.skip("GPU disabled")
    cp = pytest.importorskip("cupy")
    try:
        count = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA unavailable")
    if not count:
        pytest.skip("no CUDA device")
    from gpuwm.core import kernels
    with pytest.MonkeyPatch.context() as patch:
        if kernels.__file__ is None:
            # The reduced tree has the original unit but no loader.
            path = Path(__file__).parents[1] / "gpuwm/core/kernels/mynn_scalar_mix.cu"
            reference = cp.RawModule(
                code="typedef float real;\n" + path.read_text(encoding="utf-8"),
                options=("-std=c++17", "-fmad=true"))

            def get_kernel(unit, name):
                assert unit == "mynn_scalar_mix"
                return reference.get_function(name)

            patch.setattr(kernels, "get_kernel", get_kernel, raising=False)
        from gpuwm.core import mynn_scalar_mix_gpu as mix
        yield cp, mix


def _same_words(cp, actual, expected):
    np.testing.assert_array_equal(cp.asnumpy(actual).view(np.uint32),
                                  cp.asnumpy(expected).view(np.uint32))


def _reference(cp, mix, sources, dz, rho, kh, dt, lo, hi):
    n, nz = dz.shape
    work = cp.empty((n, 5 * nz + 1), dtype=cp.float32, order="F")
    exchange = cp.asfortranarray(kh[:, lo:hi].T)
    rates = []
    for q in sources:
        _, rate = mix.scalar_pblmix_columns_cuda(
            q[:, lo:hi].T, dz, rho, exchange, dt, scratch=work)
        rates.append(rate.T)
    return rates


@pytest.mark.parametrize("species", range(1, 6))
@pytest.mark.parametrize("nz", [4, 5, 49, 50, 64, 80])
@pytest.mark.parametrize("n", [1, 127, 128, 129, 5000])
@pytest.mark.parametrize("pitched", [False, True])
def test_batch_words(gpu, species, nz, n, pitched):
    cp, mix = gpu
    lo = 3 * species + nz % 7
    hi, total = lo + n, lo + n + 11
    rng = np.random.default_rng(nz * 10000 + n + species)

    def field(low, high, extra=0):
        return rng.uniform(low, high, (nz, total + extra)).astype(np.float32)

    z, density = field(1, 300), field(0.1, 1.5, 7)
    kh = field(0, 500)
    q = [field(-1e6, 1e8) for _ in range(species)]
    if n >= 19:
        tiny = np.float32(2.0**-149)
        kh[:, lo:lo + 6] = [0, 1e-30, 1e36, tiny, -tiny, -12]
        kh[:, lo + 6] = np.finfo(np.float32).max
        kh[0, lo:hi] = np.nan
        z[:, lo + 7:lo + 11] = [tiny, -1, 0, np.inf]
        density[:, lo + 11:lo + 15] = [-tiny, -0.0, -1, np.nan]
        # A zero neighbour exposes a change in the face negation.
        z[:, lo + 3:lo + 5] = density[:, lo + 3:lo + 5] = 1
        z[:, lo + 15:lo + 19] = density[:, lo + 15:lo + 19] = 1
        kh[1:, lo + 15:lo + 19] = 0.25
        for a in q:
            a[0, lo + 3:lo + 5] = 0
            a[1, lo + 3:lo + 5] = 1e8
            a[:, lo + 15:lo + 19] = [2.0**-128, -(2.0**-128), 0.0, -0.0]
            a[1, lo + 15:lo + 19] *= -2

    dz, rho = (cp.asarray(a)[:, lo:hi].T for a in (z, density))
    if not pitched:
        dz, rho = cp.asfortranarray(dz), cp.asfortranarray(rho)
    sources = [cp.asarray(a) for a in q]
    kh = cp.asarray(kh)
    dt = np.float32(12.125)
    expected = _reference(cp, mix, sources, dz, rho, kh, dt, lo, hi)
    guard = np.float32(-123.75)
    rates = [cp.full_like(a, guard) for a in sources]
    work = cp.full(n * (5 * nz + 1), guard, dtype=cp.float32)
    mix.scalar_pblmix_batch_cuda(sources, dz, rho, kh, dt, rates,
                                 columns=(lo, hi), scratch=work)
    for actual, ref in zip(rates, expected):
        _same_words(cp, actual[:, lo:hi], ref)
        assert bool(cp.all(actual[:, :lo] == guard))
        assert bool(cp.all(actual[:, hi:] == guard))
    assert bool(cp.all(work[2 * nz * n:] == guard))


@pytest.mark.parametrize("species", range(1, 6))
@pytest.mark.parametrize("level", [0, 2, 4])
def test_nonfinite_stays_in_one_species(gpu, species, level):
    cp, mix = gpu
    nz, n = 5, 7
    dz = cp.full((n, nz), 2, dtype=cp.float32, order="F")
    rho = cp.ones_like(dz)
    kh = cp.full((nz, n), 3, dtype=cp.float32)
    dt = cp.asarray([1, 3, 5, 7, 9, 11, 13], dtype=cp.float32)
    q = [cp.arange(nz * n, dtype=cp.float32).reshape(nz, n) + np.float32(s)
         for s in range(species)]
    rates = [cp.empty_like(a) for a in q]
    work = cp.empty((n, 5 * nz + 1), dtype=cp.float32, order="F")
    bad = species // 2
    clean = _reference(cp, mix, q, dz, rho, kh, dt, 0, n)
    q[bad][level, :4].view(cp.uint32)[:] = cp.asarray(
        [0x7f800000, 0xff800000, 0x7fc12345, 0x7f800001], dtype=cp.uint32)
    expected = _reference(cp, mix, q, dz, rho, kh, dt, 0, n)
    mix.scalar_pblmix_batch_cuda(q, dz, rho, kh, dt, rates, columns=(0, n), scratch=work)
    for s, rate in enumerate(rates):
        _same_words(cp, rate, expected[s])
        if s != bad:
            _same_words(cp, rate, clean[s])
    assert bool(cp.isnan(rates[bad][-1, :4]).all())


def test_exceptional_timesteps(gpu):
    cp, mix = gpu
    nz, n = 4, 8
    dt = cp.asarray([0, -0.0, 2.0**-149, -12, np.inf, -np.inf, np.nan, 1e38],
                    dtype=cp.float32)
    kh = cp.full((nz, n), 0.25, dtype=cp.float32)
    dz = cp.ones((n, nz), order="F", dtype=cp.float32)
    rho = cp.ones((nz, n + 3), dtype=cp.float32)[:, :n].T
    q = cp.arange(nz * n, dtype=cp.float32).reshape(nz, n)
    rate = cp.empty_like(q)
    work = cp.empty(2 * nz * n, dtype=cp.float32)
    expected, = _reference(cp, mix, [q], dz, rho, kh, dt, 0, n)
    mix.scalar_pblmix_batch_cuda([q], dz, rho, kh, dt, [rate], columns=(0, n), scratch=work)
    _same_words(cp, rate, expected)


@pytest.mark.parametrize("bad", ["source", "rate", "exch_h", "dz", "rho", "scratch"])
def test_reject_bad_layout(gpu, bad):
    cp, mix = gpu
    nz, n = 5, 8
    a = cp.ones((nz, n), dtype=cp.float32)
    strided = cp.ones((nz, n * 2), dtype=cp.float32)[:, ::2]
    wrong = a.astype(cp.float64)
    work = cp.empty(2 * nz * n - int(bad == "scratch"), dtype=cp.float32)
    with pytest.raises(ValueError):
        mix.scalar_pblmix_batch_cuda(
            [strided if bad == "source" else a], strided.T if bad == "dz" else a.T,
            wrong.T if bad == "rho" else a.T, wrong if bad == "exch_h" else a, 12,
            [strided if bad == "rate" else cp.empty_like(a)], columns=(0, n), scratch=work)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_chunk_fallback(gpu, monkeypatch, dtype):
    cp, mix = gpu
    nz, total = 5, 13
    kh = cp.ones((nz, total), dtype=cp.float32)
    stride = 2 if dtype == np.float32 else 1
    q = cp.arange(nz * total * stride, dtype=dtype).reshape(nz, -1)[:, ::stride]
    target = cp.empty_like(kh)
    work = cp.empty(7 * (5 * nz + 1), dtype=cp.float32)
    monkeypatch.setattr(mix, "_BATCH", True)
    solve = mix.scalar_pblmix_chunks([q], kh, np.float32(12), [target], work)
    for lo, hi in ((0, 7), (7, total)):
        layer = kh[:, lo:hi].T
        solve(lo, hi, layer, layer)
        expected, = _reference(cp, mix, [q], layer, layer, kh, 12, lo, hi)
        _same_words(cp, target[:, lo:hi], expected)


def test_one_launch_per_chunk(gpu, monkeypatch):
    cp, mix = gpu
    nz, total = 5, 131
    kh = cp.ones((nz, total), dtype=cp.float32)
    q = [cp.full_like(kh, i) for i in range(4)]
    rates = [cp.empty_like(kh) for _ in q]
    work = cp.empty(128 * (5 * nz + 1), dtype=cp.float32)
    kernel = mix._kernel
    launches = []

    def tracked(count):
        run = kernel(count)

        def launch(*args):
            launches.append(count)
            run(*args)
        return launch

    monkeypatch.setattr(mix, "_kernel", tracked)
    monkeypatch.setattr(mix, "_BATCH", True)
    solve = mix.scalar_pblmix_chunks(q, kh, np.float32(12), rates, work)
    monkeypatch.setattr(mix, "_BATCH", False)
    for lo, hi in ((0, 128), (128, total)):
        layer = kh[:, lo:hi].T
        solve(lo, hi, layer, layer)
    assert launches == [4, 4]


def test_batch_timing(gpu, monkeypatch):
    cp, mix = gpu
    nz, total, chunks = 49, 166_050, 11
    piece = (total + chunks - 1) // chunks
    rng = np.random.default_rng(501)

    def field(low, high):
        return cp.asarray(rng.uniform(low, high, (nz, total)).astype(np.float32))

    sources = [field(0, 1e8) for _ in range(4)]
    kh, dz, rho = field(0, 500), field(1, 300), field(0.1, 1.5)
    work = cp.empty(piece * (5 * nz + 1), dtype=cp.float32)
    pieces = []
    for lo in range(0, total, piece):
        hi = min(lo + piece, total)
        pieces.append((lo, hi, cp.asfortranarray(dz[:, lo:hi].T),
                       cp.asfortranarray(rho[:, lo:hi].T)))
    assert len(pieces) == chunks

    def measure(batch, repeats=50):
        monkeypatch.setattr(mix, "_BATCH", batch)
        rates = [cp.empty_like(a) for a in sources]

        def step():
            solve = mix.scalar_pblmix_chunks(sources, kh, np.float32(12), rates, work)
            for args in pieces:
                solve(*args)

        for _ in range(3):
            step()
        cp.cuda.runtime.deviceSynchronize()
        start = perf_counter()
        for _ in range(repeats):
            step()
        cp.cuda.runtime.deviceSynchronize()
        return 1000 * (perf_counter() - start) / repeats, rates

    old_ms, old = measure(False)
    new_ms, new = measure(True)
    for actual, expected in zip(new, old):
        _same_words(cp, actual, expected)
    print(f"scalar_pblmix 166050 x 49, 11 chunks, 4 species, old {old_ms:.3f} ms, new {new_ms:.3f} ms")
