"""Word tests for the packed LES stress against the three shipping passes."""

from types import SimpleNamespace

import numpy as np
import pytest


def fixture(shape, steep, hostile, count=3):
    import cupy as cp
    from gpuwm.core.dycore import _wrf_smag_grid_args
    rng = np.random.default_rng(8738)
    nz, ny, nx = shape

    def field(dims, center=0.0):
        a = rng.standard_normal(dims, dtype=np.float32) * np.float32(0.125) + np.float32(center)
        return cp.asarray(a)

    height = (np.arange(nz+1, dtype='f') * 310.0)[:, None, None]
    slope = (np.arange(nx, dtype='f') * 850.0)[None, None, :]
    geopotential = cp.asarray(np.broadcast_to(height + (slope if steep else 0), (nz+1,ny,nx)).copy())
    state = SimpleNamespace(
        phb=geopotential, php=field(geopotential.shape) if steep else cp.zeros_like(geopotential),
        u=field((nz,ny,nx+1)), v=field((nz,ny+1,nx)), w=field(geopotential.shape),
        msft=field((ny,nx),1), msfu=field((ny,nx+1),1), msfv=field((ny+1,nx),1),
        alt=field(shape,1), qv=field(shape,0.1), dn=field(nz+1,-0.8), dnw=field(nz,-0.65),
        fnm=field(nz+1,0.55), fnp=field(nz+1,0.45), cf1=1.6, cf2=-0.8, cf3=0.2)
    cfg = SimpleNamespace(dx=100.,dy=103.,nx=nx,ny=ny,open_x=False,open_y=False,specified=True)
    kh, khv = field(shape,1), field(shape,0.5)
    fields = [field(shape) for _ in range(count)]
    if hostile:
        words = cp.asarray([0,0x80000000,1,0x80000001,0x7fffff,0x807fffff,
                            0x7f800000,0xff800000,0x7fc00000,0x7f7fffff],dtype=cp.uint32)
        for n, a in enumerate([*fields, state.php, state.alt, state.qv, kh, khv]):
            a.view(cp.uint32).ravel()[nx+2+n:nx+2+n+len(words)] = words
            a.view(cp.uint32).ravel()[-nx-13:-nx-13+len(words)] = words[::-1]
        fields[0][:, 1:4, 1:4] = cp.float32(-0.0)
    common = _wrf_smag_grid_args(state, cfg, time_t=False)
    return common, kh, khv, fields


def reference(common, kh, khv, pairs, fx, fy):
    from gpuwm.core import dycore as d
    nz,ny,nx = kh.shape
    block = (d._TPB,1,1)
    grid = ((nx+d._TPB-1)//d._TPB,ny,nz)
    faces = ((nx+d._TPB)//d._TPB,ny+1,nz)
    tail = tuple(map(np.int32,(nz,ny,nx,1,1,1)))
    flux = d._wrf_smag_scalar_kernel('wrf_smag_flux_s',nz,ny,nx)
    hd = d._wrf_smag_scalar_kernel('wrf_smag_hd_s',nz,ny,nx)
    vd = d.get_kernel('smag2d','wrf_smag_vd_s')
    for v,out in pairs:
        out.fill(0)
        flux(faces,block,(*common,v,kh,kh,np.int32(0),np.int32(1),fx,fy,*tail))
        hd(grid,block,(*common,fx,fy,out,*tail))
        vd(grid,block,(*common,v,kh,np.int32(0),np.int32(1),khv,out,*tail))


_GRIDS = [
    ((3, 9, 17), False, False), ((12, 14, 32), True, False),
    ((13, 17, 39), True, True), ((17, 21, 37), False, True),
    ((49, 19, 65), True, False), ((80, 12, 22), True, False),
]


def _compare(shape, steep, hostile):
    import cupy as cp
    from gpuwm.core import les_mixing
    args, kh, khv, fields = fixture(shape, steep, hostile)
    nz,ny,nx = shape
    fx = cp.empty((nz,ny,nx+1),cp.float32)
    fy = cp.empty((nz,ny+1,nx),cp.float32)
    expected = [(v, cp.empty_like(v)) for v in fields]
    actual = [(v, cp.full_like(v, 123)) for v in fields]
    reference(args, kh, khv, expected, fx, fy)
    les_mixing._launch(args, shape, True, kh, khv, actual)
    for (_, ref), (_, out) in zip(expected, actual):
        # As in dycore, both tendencies discard the specified outer ring.
        ref[:,(0,-1),:] = 0
        ref[:,:,(0,-1)] = 0
        np.testing.assert_array_equal(ref.view(cp.uint32).get(),out.view(cp.uint32).get())

@pytest.mark.gpu
def test_les_scalar_stress():
    # Reference contraction is a fast-only contract. Exercise that mode
    # in a fresh process even when pytest itself is in strict mode.
    import os
    from pathlib import Path
    import subprocess
    import sys

    from gpuwm.core.preflight import read_compile_platform
    if read_compile_platform() != ("120", "13.4.92"):
        pytest.skip("the new operator is disabled on this compiler")
    env = dict(os.environ, GPUWM_NUMERICS="fast", GPUWM_WRF_EXACT="0",
               GPUWM_FAST_DEFAULTS="1", GPUWM_LES_SCALAR_STRESS="1")
    subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env, check=True)


if __name__ == "__main__":
    for case in _GRIDS:
        _compare(*case)
