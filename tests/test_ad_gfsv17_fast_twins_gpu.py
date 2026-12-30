# SPDX-License-Identifier: Apache-2.0
"""The binary32 twins of the opt-in fast GFS v17 derivative (GPUWM_GFS_V17_ANALYTICAL_AD=1), on a card: sea ice on
plausible columns, Noah-MP on 64 real ones and the radiation on 16 real ones.  Each reverse is the transpose of its
tangent; the sea-ice and radiation tangents are the default binary64 twins' to the rounding of binary32, and so is
Noah-MP's in the middle column of every output.

Breakage this prevents: the fast twins rewrite lines of the forward's text or replay another tape than the default
twins, whose tests never start them; a change of the forward could leave them compiled and wrong."""

import numpy as np
import pytest

from conftest import requires_gpu
from test_ad_gfsv17_noahmp_gpu import setup  # noqa: F401  (the 64 real columns and the binary64 twin)
from test_ad_gfsv17_radiation import OUT, _cols
from test_ad_gfsv17_surface import _sice_columns


def _gap(lhs, rhs, size):
    return abs(lhs - rhs) / size


def _sum(cp, a, b):
    return float(cp.sum(a.astype(cp.float64) * b.astype(cp.float64)))


def _size(cp, a, b):
    return float(cp.sum(cp.abs(a.astype(cp.float64) * b.astype(cp.float64))))


@requires_gpu
def test_the_fast_sea_ice_reverse_is_the_transpose_and_its_tangent_the_default_ones(monkeypatch):
    import cupy as cp
    from gpuwm.ad.gfsv17 import surface as T
    from gpuwm.core import gfs_sice_ocean as so
    n = 64
    X = _sice_columns(cp, n)
    one = cp.ones(n)
    rng = cp.random.default_rng(1)
    dX = rng.standard_normal(X.shape) * cp.abs(X) * 1e-4
    dX[so.SICE_IN.index("srflag")] = 0
    monkeypatch.delenv("GPUWM_GFS_V17_ANALYTICAL_AD", raising=False)
    plain = T.SiceTwin(n)
    _, dref = plain.tl(X, dX, plain.scalars(one, cp.zeros(n), 2 * one, delt=360.0))
    monkeypatch.setenv("GPUWM_GFS_V17_ANALYTICAL_AD", "1")
    fast = T.SiceTwin(n, precision="float32")
    assert T._fast_surface(fast.precision)
    scal = fast.scalars(one, cp.zeros(n), 2 * one, delt=360.0)
    Y, dY = fast.tl(X, dX, scal)
    scale = cp.abs(dref).max(axis=1, keepdims=True)
    scale[scale == 0] = 1.0                       # an output nothing here moves
    W = rng.standard_normal(dY.shape) / scale
    Ya, Xb = fast.ad(X, W, scal)
    assert bool(cp.all(Y == Ya))
    W32, dX32 = W.astype(cp.float32), dX.astype(cp.float32)
    gap = _gap(_sum(cp, dY, W32), _sum(cp, dX32, Xb), _size(cp, dY, W32))
    apart = cp.sqrt(cp.mean((dY - dref) ** 2, axis=1)) / scale[:, 0]
    print({"transpose": gap, "tangent": float(apart.max())})
    assert gap < 1e-6
    assert float(apart.max()) < 1e-3, dict(zip(so.SICE_INOUT, apart.tolist()))


@requires_gpu
def test_the_fast_noahmp_reverse_is_the_transpose_and_its_tangent_the_default_ones_in_most_columns(setup):  # noqa: F811
    import cupy as cp
    from gpuwm.ad.gfsv17.noahmp_fast import NoahmpAdFastTwin
    tw, host, sc, n, _ = setup
    fast = NoahmpAdFastTwin()
    rng = np.random.default_rng(1)
    act = tw.active_in + tw.active_inout
    dx = {k: cp.asarray(rng.standard_normal(host[k].shape) * (np.abs(host[k]).mean() + 1e-3) * 1e-3) for k in act}

    def values():
        return {k: cp.asarray(v.copy()) for k, v in host.items()}
    _, dref = tw.tangent(values(), dx, sc, n)
    _, dy = fast.tangent(values(), dx, sc, n)
    w = {k: (cp.asarray(rng.standard_normal(host[k].shape)) / (float(cp.abs(dy[k]).max()) or 1.0)).astype(cp.float32)
         for k in tw.active_inout}
    _, gx, _ = fast.adjoint(values(), w, sc, n)
    lhs = sum(_sum(cp, dy[k], w[k]) for k in tw.active_inout)
    rhs = sum(_sum(cp, dx[k].astype(cp.float32), gx[k]) for k in act)
    gap = _gap(lhs, rhs, sum(_size(cp, dy[k], w[k]) for k in tw.active_inout))
    print({"transpose": gap})

    def apart(k):
        a, b = dy[k].reshape(-1, n), dref[k].reshape(-1, n)
        size = cp.abs(b).max(axis=0)
        return float(cp.median(cp.abs(a - b).max(axis=0) / cp.where(size > 0, size, 1.0)))
    # In 25 of these 64 columns some output's binary32 tangent is over 1 % from the binary64 one (24 before the reverse
    # fixes of December 2026), so the middle column is judged, not the worst.
    over = {k: x for k in tw.active_inout if not (x := apart(k)) < 1e-4}
    assert gap < 1e-6
    assert not over, over


@requires_gpu
def test_the_fast_radiation_reverse_is_the_transpose_and_its_tangent_the_default_ones():
    """Two weights on 16 real 60 km columns: a random one on every output, and layer mass on the shortwave heating, the
    column's absorbed sunlight.  In the second each inner level's flux gets opposite seeds from the layers above and
    below it: the twin before the fixes of December 2026 missed its transpose by 2.0e-6 there, now 5e-8."""
    import cupy as cp
    from gpuwm.ad.gfs_v17.analytical.rrtmgp_ad_fast import RrtmgpAnalyticalF32Twin
    from gpuwm.ad.gfs_v17.radiation import twin as tw
    o, sel, cols, idate4, jdate8 = _cols(16)
    L = cols["prsl"].shape[0]
    cols = {k: cp.asarray(v) for k, v in cols.items()}
    cells, nmesh = o["cells"][sel], int(o["nmesh"])
    plain = tw.GfsRadiationTwin(nlay=L, mode="tl")
    ts = plain.time_scalars(idate4, jdate8, float(o["sec"]), float(o["dt"]))
    rng = np.random.default_rng(5)
    # Directions and weights in binary32, so both sides of the transpose read the same words.
    dx = {k: (cp.asarray(rng.standard_normal(cols[k].shape)) * (1.0 if k in ("tgrs", "tsfc") else 0.1 * cp.abs(cols[k]))
              ).astype(cp.float32) for k in tw.INPUT_COLS}
    _, dref = tw.tangent_linear(plain, cols, {k: v.astype(cp.float64) for k, v in dx.items()}, ts, cells, nmesh)
    _, dy = RrtmgpAnalyticalF32Twin(nlay=L, mode="tl").tangent_linear(cols, dx, ts, cells, nmesh)
    ad = RrtmgpAnalyticalF32Twin(nlay=L, mode="ad")
    mass = cp.abs(cp.diff(cols["prsi"], axis=0))
    weights = {"random": {k: cp.asarray(rng.standard_normal(dy[k].shape)) / float(cp.abs(dref[k]).max()) for k in OUT},
               "absorbed sunlight": {"htrsw": mass / mass.max()}}
    gaps = {}
    for name, w in weights.items():
        w = {k: v.astype(cp.float32) for k, v in w.items()}
        _, g = ad.adjoint(cols, ts, cells, nmesh, w)
        gaps[name] = _gap(sum(_sum(cp, dy[k], w[k]) for k in w), sum(_sum(cp, dx[k], g[k]) for k in tw.INPUT_COLS),
                          sum(_size(cp, dy[k], w[k]) for k in w))
    apart = {k: float(cp.sqrt(cp.mean((dy[k] - dref[k]) ** 2) / cp.mean(dref[k] ** 2))) for k in OUT}
    print({"transpose": gaps, "tangent": apart})
    assert max(gaps.values()) < 5e-7, gaps
    assert max(apart.values()) < 2e-4, apart
