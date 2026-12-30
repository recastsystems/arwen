"""Compare every 4.8 column output, including the optional diagnostics."""
import numpy as np
import pytest
from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


def _fields(nx, ny):
    import cupy as cp
    r = np.random.default_rng(nx)
    shape = (49, ny, nx)
    surf = shape[1:]
    k = np.arange(49, dtype=np.float32)[:, None, None]
    h = np.arange(50, dtype=np.float32)[:, None, None]
    ps = r.uniform(85000., 100500., surf)
    heights = h * (50. + 3.2 * h) * r.uniform(.83, 1.1, surf)
    ip = ps * np.exp(-heights / 8000.)
    p = (ip[:-1] + ip[1:]) * .5
    qv = r.uniform(.001, .018, surf) * np.exp(-k * .14)
    qv[:, ::7, ::5] = -0.
    qc = r.uniform(-.005, .001, shape).clip(min=0.)
    qi = r.uniform(-.01, .0008, shape).clip(min=0.)
    qc[:, ::3, ::4] = np.float32(1.e-44)
    args = dict(u=r.normal(4., 3., shape), v=r.normal(-3., 5., shape),
                theta=289. + k * r.uniform(-.1, 1.4, surf) + r.normal(0., .31, shape),
                qv=qv, qc=qc, qi=qi, p=p, p_interface=ip, exner=(p / 1.e5)**.2854,
                dz=np.diff(heights, axis=0), tke=r.uniform(.005, 1.75, shape),
                psfc=ps, znt=r.uniform(.01, .8, surf), ust=r.uniform(.05, 1.5, surf),
                hfx=r.uniform(-120., 490., surf), qfx=r.uniform(-.00003, .0004, surf),
                wspd=r.uniform(.2, 11., surf), br=r.uniform(-.25, .55, surf),
                psim=r.uniform(2., 7., surf), psih=r.uniform(1., 5., surf),
                xland=r.integers(1, 3, surf), u10=r.uniform(1., 8., surf),
                v10=r.uniform(-4., 3., surf), corf=r.uniform(.00004, .0001, surf))
    return {key: cp.asarray(val, dtype=cp.float32, order="C") for key, val in args.items()}


@pytest.mark.parametrize("generation", ("wrf_481", "wrf_480"))
@pytest.mark.parametrize("nx,ny", [(57, 43), (221, 197)])
def test_storm_column_words(nx, ny, generation, monkeypatch):
    import cupy as cp
    from gpuwm.core import shinhong, shinhong_storm as fast

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_STORM_SHINHONG", raising=False)
    if not fast.eligible(49, 1, None, object()):
        pytest.skip("requires the qualified SM120 compiler and fast mode")
    orig = fast.kernel
    hits = []

    def watch(version):
        hits.append(version)
        return orig(version)

    monkeypatch.setattr(fast, "kernel", watch)
    args = _fields(nx, ny)
    slab = cp.empty((16, 49, ny, nx), dtype=cp.float32)
    for enabled in (0, 1):
        slab.fill(cp.float32(np.nan))
        monkeypatch.setenv("GPUWM_STORM_SHINHONG", str(enabled))
        out = shinhong.launch_shinhong_480(**args, dt=1.2, dx=300., _resident_slab=slab, generation=generation)
        assert hits == [generation] * enabled and len(out) == 16
        if not enabled:
            ref = {key: cp.asnumpy(value).view("u4") for key, value in out.items()}
        else:
            for key, value in out.items():
                np.testing.assert_array_equal(cp.asnumpy(value).view("u4"), ref[key], err_msg=key)
        del out
    print("Shin-Hong matched", sum(a.size for a in ref.values()), "words")
