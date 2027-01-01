"""NTU (mp_physics=56): hail and cloud held at a size limit are divided as WRF divides them (3.1).

THE BREAKAGE THIS PREVENTS.  Hail that would be smaller than 1 mm gets the number that makes it 1 mm, and later in the step
hail smaller than 1 mm becomes graupel.  Which side of its own limit it lies on is a matter of the last bit.  With CUDA's
logf, which errs to one side there, a plain run turned nearly all of that hail to graupel where WRF keeps a third of it: on
2048 built columns hail was smaller in 6420 cells and larger in 200, and rain larger in 1233 and smaller in 743.  Hail known
by its mass and number alone, without a spread of sizes, shows it whole: WRF keeps all of it, a plain run kept none.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]
KERNEL = """
extern "C" __global__ void sides(const float* t, const float* q, const float* spread, int* hail, int* cloud, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float number = 1.0e8f * q[i] / 1.0e-3f, second = 0.0f, slope = 0.0f, shape = 0.0f, size = 0.0f, av = 0.0f, bv = 0.0f;
    // Every second hail is known by its mass and number alone; the others have a spread of sizes.
    if (i % 2) second = NTU_POWF(0.1f * spread[i] * number * ntu_sq((q[i] * NTU_V2M3) / NTU_RHOH), NTU_THRD);
    ntu_solve_afah(t[i], 1.0f, q[i], number, second, slope, shape, size, av, bv);
    hail[i] = NTU_POWF(((q[i] * NTU_IAMH) / number), NTU_THRD) < NTU_DHMIN;
    number = 1.0e8f * q[i] * spread[i];
    ntu_solve_afac(nullptr, t[i], q[i], number, slope, size, shape);
    cloud[i] = size > NTU_DCR;
}
"""


def _sides(monkeypatch, mode):
    """Of 65536 hails and clouds held at the limit, the share the next limit takes with ``mode``'s functions: hail with mass
    and number alone, hail with a spread of sizes, cloud."""
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import ntu
    with monkeypatch.context() as patch:
        patch.setattr(numerics, "mode", lambda: mode)
        source = ntu.module_source(64) + KERNEL
    n, r = 65536, np.random.default_rng(1)
    given = [cp.asarray(a.astype(np.float32)) for a in (r.uniform(230, 290, n), 10 ** r.uniform(-4.5, -2.3, n), r.uniform(1, 9, n))]
    out = [cp.zeros(n, cp.int32) for _ in range(2)]
    kernel = cp.RawModule(code=source, options=ntu.MODULE_OPTIONS).get_function("sides")
    kernel((n // 64,), (64,), (*given, *out, np.int32(n)))
    return float(out[0][::2].mean()), float(out[0][1::2].mean()), float(out[1].mean())


def test_what_is_held_at_a_limit_is_divided_as_wrf_divides_it(monkeypatch):
    strict, plain = _sides(monkeypatch, "strict"), _sides(monkeypatch, "fast")
    print("share over the limit (hail by mass and number, hail with a spread, cloud): strict", strict, "plain", plain)
    assert strict[0] < 0.02 and 0.1 < strict[1] < 0.9, strict      # the last bit decides, and WRF keeps the first kind as hail
    assert all(abs(a - b) < 0.05 for a, b in zip(plain, strict)), (plain, strict)


SEARCHES = """
extern "C" __global__ void searches(const double* activated, const float* a, const float* x, double* xa, double* rc, float* out, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float mode[3] = {-1.5f + 0.1f * (i % 7), -0.5f, 0.6f}, wide[3] = {0.6f, 0.7f, 0.9f}, share[3] = {0.5f, 0.3f, 0.2f};
    for (int m = 0; m < 3; ++m) mode[m] = expf(mode[m]);
    float radius = 0.0f, low = 0.0f, high = 0.0f, gln = 0.0f;
    ntu_find_rc0(activated[i], mode, wide, share, radius, xa, rc);
    if (x[i] < a[i] + 1.0f) ntu_gser(low, a[i], x[i], gln); else ntu_cfg(high, a[i], x[i], gln);
    out[4 * i] = radius; out[4 * i + 1] = low; out[4 * i + 2] = high; out[4 * i + 3] = (float)ntu_guess_rc(activated[i], xa, rc);
}
"""


@pytest.mark.parametrize("mode", ["strict", "fast"])
def test_the_searches_give_the_same_words_however_their_loops_end(monkeypatch, mode):
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import ntu, ntu_corrections
    monkeypatch.setattr(numerics, "mode", lambda: mode)
    new = ntu.module_source(64)
    monkeypatch.setattr(ntu_corrections, "loops_end_by_their_condition", lambda source: source)
    old = ntu.module_source(64)
    assert old != new
    # The table of first guesses: the share activated at 25 radii (logarithms) of the size distribution in SEARCHES.
    radii = np.linspace(-2.5, 5.5, 25)
    part = lambda x, middle, wide: 0.5 * (1 + math.erf((x - middle) / wide / math.sqrt(2)))
    share = np.array([0.5 * part(x, -1.2 + 3 * 0.6 ** 2, 0.6) + 0.3 * part(x, -0.5 + 3 * 0.7 ** 2, 0.7)
                      + 0.2 * part(x, 0.6 + 3 * 0.9 ** 2, 0.9) for x in radii])
    n, r = 65536, np.random.default_rng(2)
    given = [cp.asarray(r.uniform(1e-9, 1 - 1e-9, n)), cp.asarray(r.uniform(1, 9, n).astype(np.float32)),
             cp.asarray(r.uniform(0.01, 20, n).astype(np.float32)),
             cp.asarray(share), cp.asarray(radii)]
    out = []
    for source in (old, new):
        out.append(cp.full(4 * n, -1, cp.float32))
        kernel = cp.RawModule(code=source + SEARCHES, options=ntu.MODULE_OPTIONS).get_function("searches")
        kernel((n // 64,), (64,), (*given, out[-1], np.int32(n)))
    was, now = (cp.asnumpy(a).view(np.uint32) for a in out)
    assert np.array_equal(was, now), int((was != now).sum())
    assert all(len(np.unique(now[k::4])) > n // 8 for k in range(3))

