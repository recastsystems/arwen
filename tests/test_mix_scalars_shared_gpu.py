"""Word comparisons and a synchronized benchmark for scalar mixing."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest


BLOCK = (32, 8, 1)
COUNTS = (1, 2, 7, 12, 16, 17, 32)
DOMAINS = ((24, 25), (33, 40), (64, 65), (40, 97))
LEVELS = (3, 7, 40, 49, 50)
PACKAGE = Path(__file__).resolve().parents[1] / "gpuwm"


@pytest.fixture(scope="module")
def cp():
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    return cp


@pytest.fixture(scope="module")
def core():
    from gpuwm.core import arwen_plus_mixing, kernels
    return arwen_plus_mixing, kernels


@pytest.fixture(scope="module")
def mixing(core):
    return core[0]


def _compile(cp, core, fmad):
    from cupy.cuda.compiler import compile_using_nvrtc

    mixing, kernels = core
    folder = PACKAGE / "core" / "kernels"
    source = "\n".join((kernels._preamble(folder),
                        (folder / "glibc_flt32.cuh").read_text(encoding="utf8"),
                        "#define GPUWM_SMAG_INDEX32 1",
                        (folder / "smag2d.cu").read_text(encoding="utf8"),
                        "#define ARWEN_PLUS_SMAG_SECTION 1", mixing._CUDA))
    opts = tuple(f"--fmad={fmad}" if opt.startswith("--fmad=") else opt
                 for opt in kernels.DIFFUSION_OPTIONS)
    image, _ = compile_using_nvrtc(source, opts, filename="mix.cu", cache_in_memory=True)
    module = cp.cuda.function.Module()
    module.load(image.encode() if isinstance(image, str) else image)
    return module


@pytest.fixture(scope="module")
def module(cp, core):
    return core[0]._smag_module(True)


def _case(cp, mixing, shape, count, variant, filtered=False):
    nz, ny, nx = shape
    rng = cp.random.RandomState(193 + variant)
    f32, i32 = np.float32, np.int32

    def field(size, lo=-1, hi=1):
        return rng.uniform(lo, hi, size=size, dtype=cp.float32)

    def terrain(size):
        a = field(size, -0.02, 0.02)
        a[..., ::7] = 0.0
        a[..., 1::13] = -0.0
        return a

    bx, by, clamp, bounded = (
        (0, 0, 0, False), (1, 1, 1, False), (0, 1, 0, True),
        (1, 0, 0, True), (1, 1, 0, True), (0, 0, 1, False),
    )[variant % 6]
    slope = (variant // 2) % 2
    mono = 1 + (variant + variant // 12) % 2
    thb3d = (variant // 4) % 2
    bounds = (3, nx - 4, 4, ny - 5) if bounded else (0, nx - 1, 0, ny - 1)
    u, v = (nz, ny, nx + 1), (nz, ny + 1, nx)
    msft, msfu, msfv = (field(size, 0.8, 1.3) for size in ((ny, nx), u[1:], v[1:]))
    fnm = field(nz, 0.1, 0.9)
    fnp = f32(1) - fnm
    thb = field(shape if thb3d else nz, 260, 320)
    inputs = (msft, msfu, msfv, fnm, fnp, field(nz, -1, -0.1), field(nz, -1, -0.1),
              thb, field(u, -9, -1), terrain(u), field(v, -9, -1), terrain(v),
              terrain(shape), terrain(shape), field(shape, -15, -1),
              field((ny, nx), 70000, 100000), field(nz, 0, 1), field(nz, 0, 100),
              field(shape, 0, 800), field(4, 1e-9, 1e-7))
    args = (*inputs, i32(mono), i32(slope), f32(327.15), f32(516.35),
            *map(i32, bounds), i32(clamp), f32(1 / 900), f32(1 / 1300),
            f32(1.61), f32(-0.79), f32(0.18), i32(thb3d), *map(i32, shape), i32(bx), i32(by))

    fields = field((count, *shape))
    fields[:, 1] = f32(2.5)
    fields[:, ::3, ::3, ::5] = 0.0
    fields[:, ::3, ::3, 1::5] = -0.0
    fields[:, ::2, 1::4, 2::7] *= f32(1e5)
    fields[:, -1, -2:, :4] = f32(-0.0)
    if not filtered and count > 6:
        fields[4] = f32(-0.0)
        fields[5] *= f32(1e-38)
    out = cp.empty_like(fields)
    desc = np.zeros(1, dtype=mixing._SCALAR_DESC_V4)
    desc["count"] = count
    rows = [(fields[s], out[s]) for s in range(count)]
    for s, (src, dst) in enumerate(rows):
        mode = (s + variant) % 5
        desc["f_ptr"][0, s] = src.data.ptr
        desc["t_ptr"][0, s] = dst.data.ptr
        desc["full_th"][0, s] = not filtered and mode == 0
        desc["d6_dt_idx"][0, s] = -1 if filtered else (-2, -2, -1, 0, 3)[mode]
        desc["d6_coef"][0, s] = f32((s + 1) * 1e-6)
    return rows, out, desc, args


def _run(launch, desc, args, repeats=1):
    kernel, grid = launch
    params = (desc.view(np.dtype(("V", desc.nbytes))), *args)
    for _ in range(repeats):
        kernel(grid, BLOCK, params)


def _compare(cp, mixing, module, shape, count, variant, *, skip_filter=False):
    rows, out, desc, args = _case(cp, mixing, shape, count, variant)
    if skip_filter:
        desc["d6_dt_idx"] = -2
    shared = mixing._can_share_metrics(rows, args[:20], shape)
    assert shared == (count > 1)
    old = mixing._scalar_launch(module, count, shape, False)
    new = mixing._scalar_launch(module, count, shape, shared)
    if count == 1:
        # Probe the kernel too, even though the dispatch keeps the original.
        new = (module.get_function("arwen_plus_smag_s_shared_v4"),
               ((shape[0] + 1) // 2, (shape[2] + 30) // 31, (shape[1] + 6) // 7))
    out.fill(123)
    _run(old, desc, args)
    expected = out.view(cp.uint32).copy()
    for reverse in (False, True):
        if reverse:
            for key in desc.dtype.names[:-1]:
                desc[key][0, :count] = desc[key][0, :count][::-1].copy()
        out.fill(-456)
        _run(new, desc, args)
        actual = out.view(cp.uint32)
        if not cp.array_equal(actual, expected):
            idx = tuple(cp.argwhere(actual != expected)[0].get())
            pytest.fail(f"{idx} reverse={reverse} got {int(actual[idx]):08x}, expected {int(expected[idx]):08x}")


@pytest.mark.parametrize("count", COUNTS)
@pytest.mark.parametrize("ny,nx", DOMAINS)
@pytest.mark.parametrize("nz", LEVELS)
def test_shared_words(cp, mixing, module, count, ny, nx, nz):
    variant = (LEVELS.index(nz) * len(DOMAINS) + DOMAINS.index((ny, nx))) * len(COUNTS) + COUNTS.index(count)
    _compare(cp, mixing, module, (nz, ny, nx), count, variant)


def test_without_filter(cp, mixing, module):
    for variant in (0, 5):
        _compare(cp, mixing, module, (7, 24, 25), 17, variant, skip_filter=True)


def test_other_contraction_mode(cp, core, mixing):
    module = _compile(cp, core, "true")
    for variant in range(8):
        _compare(cp, mixing, module, (7, 33, 40), 17, variant)


def test_shared_fallbacks(cp, mixing, monkeypatch):
    shape = (3, 24, 25)
    a = cp.empty((4, *shape), dtype=cp.float32)
    rows = [(a[0], a[2]), (a[1], a[3])]
    assert mixing._can_share_metrics(rows, (), shape)
    assert not mixing._can_share_metrics(rows, (a[3],), shape)
    assert not mixing._can_share_metrics(rows, (), (2, 24, 25))
    assert not mixing._can_share_metrics([rows[0], (a[1], a[2])], (), shape)
    overlap = a.ravel()[a[0].size + 1:2 * a[0].size + 1].reshape(shape)
    assert not mixing._can_share_metrics([rows[0], (overlap, a[3])], (), shape)
    monkeypatch.setattr(mixing, "_SHARED_METRICS", False)
    assert not mixing._can_share_metrics(rows, (), shape)


def test_shared_timing(cp, mixing, module):
    shape, count = (49, 369, 450), 12
    rows, out, desc, args = _case(cp, mixing, shape, count, 7, filtered=True)
    assert mixing._can_share_metrics(rows, args[:20], shape)
    old = mixing._scalar_launch(module, count, shape, False)
    new = mixing._scalar_launch(module, count, shape, True)
    _run(old, desc, args)
    expected = out.view(cp.uint32).copy()
    _run(new, desc, args)
    assert cp.array_equal(out.view(cp.uint32), expected)

    def elapsed(launch):
        cp.cuda.runtime.deviceSynchronize()
        start = perf_counter()
        _run(launch, desc, args, 50)
        cp.cuda.runtime.deviceSynchronize()
        return (perf_counter() - start) * 1000 / 50

    print(f"450 x 369 x 49, 12 filtered, 50 repeats   fused {elapsed(old):.3f} ms   shared {elapsed(new):.3f} ms")
