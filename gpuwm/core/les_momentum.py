"""Shared LES momentum stresses for the specified-boundary, fast NSSL child."""
from functools import lru_cache

import numpy as np

from gpuwm.core import les_fast, les_mixing


_BLOCK = (16, 4, 8)


@lru_cache(maxsize=1)
def _source():
    return les_mixing._grid_source() + _CUDA


def _module():
    from gpuwm.core import kernels
    return kernels.compile_diffusion_source(
        _source(), "gpuwm.core.les_momentum",
        kernels.DIFFUSION_OPTIONS + ("-DGPUWM_ROUNDS_EACH_PRODUCT=1",)
    )


def _apart(blocks):
    """No two of these device arrays share a byte."""
    spans = sorted((int(a.data.ptr), int(a.data.ptr) + a.nbytes) for a in blocks)
    return all(end <= start for (_, end), (start, _) in zip(spans, spans[1:]))


def borrow_deformation(state, cfg, specs, km):
    """Loan three scalar rows before any scalar tendency is produced.

    TKE RHS (km_opt 2) and 3-D Smagorinsky K (km_opt 3) read deformation
    before the wind divergence. Keep all three tensors live through this
    barrier. The source and destination sets are disjoint, so the new
    launch writes straight to the wind slots without a staging copy.
    """
    if not les_fast.selected("MOMENTUM", cfg) or not les_mixing._eligible(cfg):
        return None
    if [r[5] for r in specs[:6]] != [
            "smag_ru", "smag_rv", "smag_rw", "smag_rth", "smag_rqv", "smag_rqc"]:
        return None
    if (specs[0][2] is not km or specs[1][2] is not km
            or specs[2][2] is not state.scratch(km.shape, "smag_kmv")):
        return None
    loan = tuple(state.scratch(km.shape, row[5]) for row in specs[3:6])
    if getattr(state, "_scratch_arena", None) is not None:
        # The domains of one run share their work arrays, and some names there stand for one block. The
        # stresses read the loan and K while they write the wind rows: all of them have to be blocks of their own.
        if not _apart([*loan, km, specs[2][2], *(state.scratch(row[0].shape, row[5]) for row in specs[:3])]):
            return None
    return loan


def mix_wind(state, cfg, specs, deformation):
    from gpuwm.core import dycore
    common = dycore._wrf_smag_grid_args(state, cfg, time_t=True)
    out = [state.scratch(row[0].shape, row[5]) for row in specs[:3]]
    _launch(common, state.phb.ndim == 3, specs[0][2], specs[2][2], deformation, out)


def _launch(common, phb3d, km, kmv, deformation, out):
    nz, ny, nx = km.shape
    bx, by, bz = _BLOCK
    grid = ((nx - 2) // (bx - 1) + 1, (ny - 2) // (by - 1) + 1,
            (nz - 1) // (bz - 2) + 1)
    for tmp in out:
        tmp.fill(0)
    _module().get_function("les_momentum")(
        grid, _BLOCK, (*common, km, kmv, *deformation, *out,
                       np.int32(nz), np.int32(ny), np.int32(nx), np.int32(phb3d)))


_CUDA = r"""
#ifndef GPUWM_WRF_EXACT_C_DIFFUSION
#error LES momentum requires WRF diffusion arithmetic
#endif

// The reference fast module contracts only some products. Use fmad=false
// here and spell out the matching FFMA sites from its sm_120 image.
#define LES_INLINE __device__ __forceinline__
struct WindTile {
    real a[512], b[512], d11[512], d22[512], d12[512];
    real tx[512], ty[512], zx[512], zy[512], dz[512], rz[512];
};

LES_INLINE real shear(const WrfSmagGrid& q, const real *kmv, int k, int j, int i,
                      int jp, int ip, real map, real rd, real slope, real du,
                      real rho, real rho_lo, real rz, int at, int stride) {
    int p = at - stride;
    int plane = q.nx * q.ny;
    real n = q.fnm[k], l = q.fnp[k];
    // Density contracts the upper pair. K contracts the lower pair.
    real neg_rho = -0.5f * __fmaf_rn(n, rho + wrf_rho(q,k,jp,ip),
                                   l * (rho_lo + wrf_rho(q,k-1,jp,ip)));
    real ka = 0.5f * __fmaf_rn(l, kmv[at-plane] + kmv[p-plane],
                              n * (kmv[at] + kmv[p]));
    real r = 0.5f * (rz + wrf_rdz(q,k,jp,ip));
    real wc = wrf_what(q,k,j,i), wp = wrf_what(q,k,jp,ip);
    real hi = wc + wrf_what(q,k+1,j,i) + wp + wrf_what(q,k+1,jp,ip);
    real lo = wrf_what(q,k-1,j,i) + wc + wrf_what(q,k-1,jp,ip) + wp;
    real dw = __fmaf_rn(0.25f, hi, -0.25f * lo);
    real dh = map * map * __fmaf_rn(rd, wc-wp, -(dw * slope * r));
    return neg_rho * ka * __fmaf_rn(r, du, dh);
}

struct Stress { real normal, cross, horizontal; };

LES_INLINE Stress layer(const WindTile& s, const real *d, int c, int p, int q,
                        real map, real normal_rd, real cross_rd) {
    // A normal face participates in a difference and a sum with opposite
    // contraction order. Store its factors, never a pre-rounded product.
    real nd = __fmaf_rn(-s.a[p], d[p], s.a[c]*d[c]);
    real ns = __fmaf_rn( s.a[c], d[c], s.a[p]*d[p]);
    real outside = -s.b[q]*s.d12[q];
    real xd = __fmaf_rn( s.b[c], s.d12[c], outside);
    real xs = __fmaf_rn(-s.b[c], s.d12[c], outside);
    return {ns, xs, __fmaf_rn(xd, map * cross_rd, nd * (map * normal_rd))};
}

LES_INLINE real mean(const WrfSmagGrid& q, int kw, real upper, real lower) {
    if (kw == 0 || kw == q.nz) return 0.0f;
    return 0.5f * __fmaf_rn(q.fnp[kw], lower, q.fnm[kw]*upper);
}

LES_INLINE real corner(const real *s, int a, int b, int c, int d, int h) {
    return 0.125f * (s[a]+s[b]+s[c]+s[d]+s[a+h]+s[b+h]+s[c+h]+s[d+h]);
}

template<bool U>
LES_INLINE real horizontal(const WrfSmagGrid& q, const WindTile& s,
                           int t, int sx, int h, int k, real map) {
    const int sw = t - sx - 1, south = t - sx, west = t - 1;
    int c = U ? south : west;
    const real *d = U ? s.d11 : s.d22;
    real rn = U ? q.rdx : q.rdy, rt = U ? q.rdy : q.rdx;
    Stress mid = layer(s, d, c, sw, t, map, rn, rt);
    Stress hi  = k == q.nz-1 ? mid : layer(s, d, c+h, sw+h, t+h, map, rn, rt);
    Stress lo  = k == 0 ? mid : layer(s, d, c-h, sw-h, t-h, map, rn, rt);
    real n = mean(q,k+1,hi.normal,mid.normal) - mean(q,k,mid.normal,lo.normal);
    real x = mean(q,k+1,hi.cross,mid.cross) - mean(q,k,mid.cross,lo.cross);
    real dz = 0.5f * (s.dz[c] + s.dz[sw]);
    real zx = U ? 0.5f*(s.zx[c]+s.zx[c+h]) : corner(s.zx,west,t,sw,south,h);
    real zy = U ? corner(s.zy,sw,south,west,t,h) : 0.5f*(s.zy[c]+s.zy[c+h]);
    real first = __fdiv_rn(map*zx*(U ? n : x), dz);
    real second = __fdiv_rn(map*zy*(U ? x : n), dz);
    real hd = __fmaf_rn((mid.horizontal-first)-second, __fdiv_rn(G*dz,q.dnw[k]), 0.f);
    const real *tau = U ? s.tx : s.ty;
    return hd - __fdiv_rn(-G,q.dnw[k])*(tau[c+h]-tau[c]);
}

LES_INLINE real shear_delta(const real *a, int c, int p, int h) {
    real hi = a[p+h]+a[c+h]+a[p]+a[c];
    real lo = a[p]+a[c]+a[p-h]+a[c-h];
    return __fmaf_rn(0.25f, hi, -0.25f * lo);
}

extern "C" __global__ __launch_bounds__(512)
void les_momentum(WRF_SMAG_GRID_ARGS, const real *km, const real *kmv,
                  const real *d11, const real *d22, const real *d12,
                  real *ru, real *rv, real *rw, int nz, int ny, int nx, int phb3d)
{
    constexpr int boundary_x = 1, boundary_y = 1;
    WRF_SMAG_MAKE_GRID;
    __shared__ WindTile s;
    const int x = threadIdx.x, y = threadIdx.y, z = threadIdx.z;
    const int sx = blockDim.x, sy = blockDim.y, sz = blockDim.z;
    const int i = blockIdx.x*(sx-1) + x, j = blockIdx.y*(sy-1) + y;
    const int k = blockIdx.z*(sz-2) + z - 1;
    const int h = sx*sy, t = z*h + y*sx + x;
    const int plane = nx*ny, here = j*nx+i, at = k*plane + here;
    const int iu = (k*ny+j)*(nx+1)+i, iv = (k*(ny+1)+j)*nx+i;
    if (i < nx && j < ny && k >= 0 && k <= nz) {
        real zx = wrf_zx(q,k,j,i), zy = wrf_zy(q,k,j,i);
        s.zx[t] = zx;
        s.zy[t] = zy;
        real tx = 0.f, ty = 0.f;
        if (k < nz) {
            real rho = wrf_rho(q,k,j,i), rz = wrf_rdz(q,k,j,i);
            s.a[t] = -rho * km[at];
            s.d11[t] = d11[at];
            s.d22[t] = d22[at];
            s.dz[t] = __fdiv_rn(1.f,wrf_rdzw(q,k,j,i));
            s.rz[t] = rz;
            if (i && j) {
                real ra = 0.25f*(rho + wrf_rho(q,k,j,i-1)
                               + wrf_rho(q,k,j-1,i-1) + wrf_rho(q,k,j-1,i));
                real ka = 0.25f*(km[at]+km[at-1]+km[at-nx-1]+km[at-nx]);
                s.b[t] = ra * ka;
                s.d12[t] = d12[at];
                if (k) {
                    real rlo = wrf_rho(q,k-1,j,i);
                    tx = shear(q,kmv,k,j,i,j,i-1,msfu[j*(nx+1)+i],rdx,zx,
                               u[iu]-u[iu-ny*(nx+1)],rho,rlo,rz,at,1);
                    ty = shear(q,kmv,k,j,i,j-1,i,msfv[here],rdy,zy,
                               v[iv]-v[iv-(ny+1)*nx],rho,rlo,rz,at,nx);
                }
            }
        }
        s.tx[t] = tx;
        s.ty[t] = ty;
    }
    __syncthreads();

    // A block owns U to its south, V to its west and W to its southwest.
    // Their exterior ring was cleared by the caller. W at 0 and nz stays zero.
    if (!x || !y || !z || z == sz-1 || i >= nx || j >= ny || k >= nz) return;
    if (j > 1)
        ru[iu-(nx+1)] = horizontal<true>(q,s,t,sx,h,k,msfu[(j-1)*(nx+1)+i]);
    if (i > 1)
        rv[iv-1] = horizontal<false>(q,s,t,sx,h,k,msfv[here-1]);
    if (i > 1 && j > 1 && k > 0) {
        int c = t-sx-1, east = c+1, north = c+sx;
        real map = msft[here-nx-1], rz = s.rz[c];
        real hx = s.tx[east]-s.tx[c], hy = s.ty[north]-s.ty[c];
        real divh = __fmaf_rn(map*rdx, hx, (map*rdy)*hy);
        real zx = 0.5f*(s.zx[c]+s.zx[east]);
        real zy = 0.5f*(s.zy[c]+s.zy[north]);
        real ax = shear_delta(s.tx,c,east,h), ay = shear_delta(s.ty,c,north,h);
        real divz = map * rz * __fmaf_rn(ay,zy,ax*zx);
        rw[at-nx-1] = __fmaf_rn(divh-divz, __fdiv_rn(G,dn[k]*rz), 0.f);
    }
}
"""
