"""Compare the marching head with the six ordinary diffusion launches."""
from types import SimpleNamespace

import numpy as np
import pytest

from les_tiny import fill_tiny
from test_les_scalar_stress_gpu import _GRIDS, fixture


_GRIDS_HEAD = [*_GRIDS, ((4, 7, 7), True, False), ((128, 19, 33), True, False)]
_KINDS = ("regular", "tiny", "tiny_k", "hostile", "saturated", "unsaturated")


def _inputs(shape, steep, kind, phb3d, thb3d, flux, flags, use_theta_m=1):
    import cupy as cp

    nz, ny, nx = shape
    args, qc, qi, fields = fixture(shape, steep, kind == "hostile", count=5)
    u, v, w, php, phb, alt, qv, msft, msfu, msfv, fnm, fnp, dn, dnw = args[:14]
    theta, tke, pres, base, surface = fields
    p = cp.ascontiguousarray(pres * 1000 + 90000)
    if not phb3d:
        phb = cp.ascontiguousarray(phb[:, 0, 0])
    thb = cp.asarray(np.linspace(270., 328., nz, dtype=np.float32))
    if thb3d:
        thb = cp.ascontiguousarray(thb[:, None, None] + base)
    tke[:, :, 1::4] = 0.
    tke[:, :, 2::4] = -0.125
    tke[:, :, 3::4] = 0.25
    qc *= np.float32(1.e-5)
    qi *= np.float32(1.e-4)
    if kind == "tiny":
        for n, a in enumerate((u, v, w, theta, qv, qc, qi, tke, surface)):
            fill_tiny(a, n)
        thb.fill(300.)
    elif kind == "tiny_k":
        fill_tiny(tke)
    elif kind == "hostile":
        for n, a in enumerate((u, v, w, theta, tke, p, qv, qc, qi)):
            a.view(cp.uint32)[1, 2, 3] = np.uint32(0x7fc00100 + n)
    elif kind in ("saturated", "unsaturated"):
        qv.fill(.04 if kind == "saturated" else 0.)
        qc.fill(.0001 if kind == "saturated" else 0.)
        qi.fill(0.)
        thb.fill(300.)
        p.fill(90000.)
        theta.fill(0.)
        theta[:, :, 1::2] = cp.arange(nz, dtype=cp.float32)[:, None, None] * .25
    if not flags & 1:
        qc = None
    if not flags & 2:
        qi = None
    physics = {}
    if flags & 4:
        physics["ustm"] = surface[0]
    if flags & 8:
        physics["hfx"] = surface[1]
    state = SimpleNamespace(
        u0=u, v0=v, w0=w, php0=php, phb=phb, alt=alt, qv=qv, qv0=qv, qc0=qc, qi=qi, qi0=qi,
        msft=msft, msfu=msfu, msfv=msfv, fnm=fnm, fnp=fnp, dn=dn, dnw=dnw,
        cf1=1.6, cf2=-.8, cf3=.2, thp0=theta, thb=thb, p=p, tke0=tke,
        mub2d=cp.ascontiguousarray(msft * 90000), mup0=surface[2],
        c1h=cp.ascontiguousarray(fnm[:nz]), c2h=cp.ascontiguousarray(fnp[:nz]),
        physics=SimpleNamespace(fields=physics))
    prescribed = flux == 0 and not (flags & 1)
    cfg = SimpleNamespace(
        dx=100., dy=103., nx=nx, ny=ny, nz=nz, dt=.55, km_opt=2, diff_opt=2, use_theta_m=use_theta_m,
        specified=True, nested=False, open_x=False, open_y=False, bl_pbl_physics=0,
        damp_opt=0, c_k=.13, mix_upper_bound=.1, mix_isotropic=1, tke_budget=0,
        sf_surface_physics=0, isfflx=flux, tke_drag_coefficient=.003 if prescribed else 0.,
        tke_heat_flux=.02 if flux == 2 or prescribed else 0.)
    if kind == "tiny_k":
        cfg.c_k = np.float32(1.e-25)
    return state, cfg


def _compare(shape, steep, kind, phb3d, thb3d, flux, flags, use_theta_m):
    import cupy as cp
    from gpuwm.core import dycore, les_head

    state, cfg = _inputs(shape, steep, kind, phb3d, thb3d, flux, flags, use_theta_m)
    size = int(np.prod(shape))
    pad = 32
    nz, ny, nx = shape
    stride = size + max(nx*ny, nz*ny, nz*nx) + 2*pad
    guard = np.uint32(0x5a12abcd)
    storage = cp.empty((8, stride), cp.float32)
    rows = [row[pad:pad+size].reshape(shape) for row in storage]
    slots = dict(zip(("smag_rw", "smag_ru", "smag_rv", "smag_km", "smag_kh",
                      "smag_kmv", "smag_khv", "smag_rtke"), storage))
    scratch = {}

    def get(dims, name):
        if name in slots:
            return slots[name][pad:pad+int(np.prod(dims))].reshape(dims)
        if name not in scratch:
            scratch[name] = cp.empty(dims, cp.float32)
        return scratch[name]

    state.scratch = get
    storage.view(cp.uint32).fill(guard)
    rows[7].fill(0.)
    dycore.launch_wrf_tke_km(state, cfg, rows[3], rows[4], time_t=True)
    expected = storage.view(cp.uint32).get()
    assert np.all(expected[:, :pad] == guard) and np.all(expected[:, pad+size:] == guard)
    if kind == "unsaturated" and not steep:
        bn = scratch["diff6_x"].ravel()[:size].reshape(shape).get()[:, 1:-1, 1:-1]
        assert (bn <= 1.e-6).any() and (bn > 1.e-6).any()
    for tile in les_head._TILES:
        storage.view(cp.uint32).fill(guard)
        les_head._launch(state, cfg, rows, *tile)
        words = storage.view(cp.uint32).get()
        counts = np.count_nonzero(expected != words, axis=1)
        assert counts.sum() == 0, (shape, steep, kind, phb3d, thb3d, flux, flags,
                                   use_theta_m, tile, counts)


@pytest.mark.gpu
def test_les_head_words():
    import os
    from pathlib import Path
    import subprocess
    import sys

    from gpuwm.core.preflight import read_compile_platform
    if read_compile_platform() != ("120", "13.4.92"):
        pytest.skip("the closure head is disabled on this compiler")
    env = dict(os.environ, GPUWM_NUMERICS="fast", GPUWM_WRF_EXACT="0", GPUWM_FAST_DEFAULTS="1")
    subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env, check=True)


if __name__ == "__main__":
    for index, (dims, terrain, _) in enumerate(_GRIDS_HEAD):
        for mode in _KINDS:
            for ph in (False, True):
                for th in (False, True):
                    for surface_flux in (0, 1, 2):
                        mask = (index * 5 + 2 * ph + th + 7 * surface_flux) % 16
                        for use_theta_m in (0, 1):
                            _compare(dims, terrain, mode, ph, th, surface_flux, mask, use_theta_m)
