"""March the specified-boundary LES momentum stresses and vertical W flux."""

import numpy as np

from gpuwm.core import les_fast, les_mixing
from gpuwm.core.device_cache import cuda_cache


_TILES = ((32, 8), (16, 16), (16, 8), (32, 16))


def mix_wind(state, cfg, specs, deformation):
    """Called only after les_momentum has admitted the deformation loan."""
    from gpuwm.core import dycore

    if (not les_fast.storm_operator(cfg, "WIND")
            or not dycore._horizontal_closure_mixes_vertically(cfg)):
        return False
    km, kmv = specs[0][2], specs[2][2]
    if kmv is not state.scratch(km.shape, "smag_kmv"):
        return False
    common = dycore._wrf_smag_grid_args(state, cfg, time_t=True)
    out = [state.scratch(row[0].shape, row[5]) for row in specs[:3]]
    _launch(common, state.phb.ndim == 3, km, kmv, deformation, out)
    return True


def _source(tile_x, tile_y):
    if (tile_x, tile_y) not in _TILES:
        raise ValueError("unsupported LES wind tile")
    return (les_mixing._grid_source()
            + f"\nconstexpr int sx = {tile_x}, sy = {tile_y};\n" + _CUDA)


@cuda_cache(maxsize=None)
def _module(tile_x, tile_y):
    from gpuwm.core import kernels
    return kernels.compile_diffusion_source(
        _source(tile_x, tile_y), f"gpuwm.core.les_wind_{tile_x}_{tile_y}",
        kernels.DIFFUSION_OPTIONS)


def _grid(shape, tile_x, tile_y):
    _, ny, nx = shape
    return ((nx - 1) // (tile_x - 2) + 1, (ny - 1) // (tile_y - 2) + 1, 1)


def _launch(common, phb3d, km, kmv, deformation, out, tile_x=32, tile_y=8):
    tail = tuple(map(np.int32, (*km.shape, phb3d)))
    _module(tile_x, tile_y).get_function("les_wind")(
        _grid(km.shape, tile_x, tile_y), (tile_x, tile_y, 1),
        (*common, km, kmv, *deformation, *out, *tail))


_CUDA = r"""
#ifndef GPUWM_WRF_EXACT_C_DIFFUSION
#error LES wind requires WRF diffusion metrics
#endif

// Match les_momentum's separately rounded products under fast compilation.
#define WIND_INLINE __device__ __forceinline__
#define ADD __fadd_rn
#define SUB __fsub_rn
#define MUL __fmul_rn
#define DIV __fdiv_rn
#define FMA __fmaf_rn

constexpr int tile = sx*sy;
struct Inputs {
    real rho[tile], km[tile], kv[tile], rz[tile], what[tile], base[tile], pert[tile];
};

struct Flux {
    real a[tile], b[tile], d11[tile], d22[tile], d12[tile];
    real dz[tile], zx[tile], zy[tile], tx[tile], ty[tile];
};

WIND_INLINE real sum4(real a, real b, real c, real d) {
    return ADD(ADD(ADD(a,b),c),d);
}

WIND_INLINE real slope(const Inputs& s, int t, int p, real rd) {
    return ADD(DIV(MUL(rd,SUB(s.base[t],s.base[p])),G),
               DIV(MUL(rd,SUB(s.pert[t],s.pert[p])),G));
}

// The preceding upper sums are the lower sums at this face.
struct Shear {
    real rho, kv, wind, what, sum;
};

WIND_INLINE real shear(const Inputs& s, int t, int p, Shear& prev, real wc,
                       real map, real rd, real z, real wind, real n, real l) {
    real rho = ADD(s.rho[t],s.rho[p]), kv = ADD(s.kv[t],s.kv[p]);
    real neg = MUL(-0.5f,FMA(n,rho,MUL(l,prev.rho)));
    real ka = MUL(0.5f,FMA(l,prev.kv,MUL(n,kv)));
    real r = MUL(0.5f,ADD(s.rz[t],s.rz[p]));
    real hi = sum4(wc,s.what[t],prev.what,s.what[p]);
    real dw = FMA(0.25f,hi,MUL(-0.25f,prev.sum));
    real dh = MUL(MUL(map,map),FMA(rd,SUB(wc,prev.what),-MUL(MUL(dw,z),r)));
    real tau = MUL(MUL(neg,ka),FMA(r,SUB(wind,prev.wind),dh));
    prev = {rho,kv,wind,s.what[p],hi};
    return tau;
}

// A face holds level k-1 and the interpolated sums at its lower edge.
struct Face {
    real normal, cross, div, nlo, xlo, dz, slope, corner, tau;
};

template<bool U>
WIND_INLINE real horizontal(const Flux& f, int t, Face& old, real map,
                            real rdx, real rdy, real n, real l, real dnw, bool end) {
    const int e = t+1, j = t+sx, ne = j+1, c = U ? e : j;
    const real *d = U ? f.d11 : f.d22;
    const real *z = U ? f.zy : f.zx;
    real norm = U ? f.zx[c] : f.zy[c];
    real tau = U ? f.tx[c] : f.ty[c];
    // The normal sum and difference contract opposite products.
    real nd = FMA(-f.a[t],d[t],MUL(f.a[c],d[c]));
    real ns = FMA(f.a[c],d[c],MUL(f.a[t],d[t]));
    real outside = MUL(-f.b[ne],f.d12[ne]);
    real xd = FMA(f.b[c],f.d12[c],outside);
    real xs = FMA(-f.b[c],f.d12[c],outside);
    real div = FMA(xd,MUL(map,U ? rdy : rdx),MUL(nd,MUL(map,U ? rdx : rdy)));
    real nhi = end ? 0.f : MUL(0.5f,FMA(l,old.normal,MUL(n,ns)));
    real xhi = end ? 0.f : MUL(0.5f,FMA(l,old.cross,MUL(n,xs)));
    real dn = SUB(nhi,old.nlo), dx = SUB(xhi,old.xlo);
    real sn = MUL(0.5f,ADD(old.slope,norm));
    // Corner addition is serial across the two planes.
    int a = U ? t : j, b = U ? e : ne, p = U ? j : t, q = U ? ne : e;
    real sc = MUL(0.125f,ADD(sum4(old.corner,z[a],z[b],z[p]),z[q]));
    real first = DIV(MUL(MUL(map,U ? sn : sc),U ? dn : dx),old.dz);
    real second = DIV(MUL(MUL(map,U ? sc : sn),U ? dx : dn),old.dz);
    real hd = FMA(SUB(SUB(old.div,first),second),DIV(MUL(G,old.dz),dnw),0.f);
    real result = SUB(hd,MUL(DIV(-G,dnw),SUB(tau,old.tau)));
    old = {ns,xs,div,nhi,xhi,MUL(0.5f,ADD(f.dz[c],f.dz[t])),norm,
           sum4(z[a],z[b],z[p],z[q]),tau};
    return result;
}

struct Mass {
    real tx, ty, xsum, ysum, zx, zy, rz, vertical;
};

WIND_INLINE real vertical(const Flux& f, int t, Mass& old, real east, real north,
                          real map, real rdx, real rdy, real dn, real rz, real vd) {
    real tx = f.tx[t], ty = f.ty[t];
    real hx = SUB(east,old.tx), hy = SUB(north,old.ty);
    real divh = FMA(MUL(map,rdx),hx,MUL(MUL(map,rdy),hy));
    real xsum = sum4(f.tx[t+1],tx,east,old.tx);
    real ysum = sum4(f.ty[t+sx],ty,north,old.ty);
    real ax = FMA(0.25f,xsum,MUL(-0.25f,old.xsum));
    real ay = FMA(0.25f,ysum,MUL(-0.25f,old.ysum));
    real divz = MUL(MUL(map,old.rz),FMA(ay,old.zy,MUL(ax,old.zx)));
    real hd = FMA(SUB(divh,divz),DIV(G,MUL(dn,old.rz)),0.f);
    real result = ADD(hd,old.vertical);
    old = {tx,ty,xsum,ysum,MUL(0.5f,ADD(f.zx[t],f.zx[t+1])),
           MUL(0.5f,ADD(f.zy[t],f.zy[t+sx])),rz,vd};
    return result;
}

extern "C" __global__ __launch_bounds__(tile, 512/tile)
void les_wind(WRF_SMAG_GRID_ARGS, const real *km, const real *kmv,
              const real *d11, const real *d22, const real *d12,
              real *ru, real *rv, real *rw, int nz, int ny, int nx, int phb3d)
{
    constexpr int boundary_x = 1, boundary_y = 1;
    WRF_SMAG_MAKE_GRID;
    __shared__ Inputs s;
    __shared__ Flux f;
    const int x = threadIdx.x, y = threadIdx.y, t = y*sx+x;
    const int i0 = blockIdx.x*(sx-2)+x-1, j0 = blockIdx.y*(sy-2)+y-1;
    const int i = min(max(i0,0),nx-1), j = min(max(j0,0),ny-1);
    const int h = j*nx+i, plane = nx*ny, up = ny*(nx+1), vp = (ny+1)*nx;
    const int iu = j*(nx+1)+i, iv = h;
    const bool own = x && y && x < sx-1 && y < sy-1 && i0 < nx && j0 < ny;
    const bool inside = i && j && i < nx-1 && j < ny-1;
    const real map = msft[h], mu = msfu[iu], mv = msfv[iv];
    const real um = msfu[iu+1], vm = msfv[iv+nx];
    real z = wrf_exact_z_at_w(q,0,j,i), below = z;
    real zx = wrf_zx(q,0,j,i), zy = wrf_zy(q,0,j,i);
    real raw = w[h], wc = DIV(raw,map);
    Shear xs{}, ys{};
    xs.what = wrf_what(q,0,j,i-1);
    ys.what = wrf_what(q,0,j-1,i);
    Face uf{}, vf{};
    Mass mass{};
    real tau33 = 0.f, prev_dn = 1.f, prev_dnw = 1.f;
    uf.dz = vf.dz = mass.rz = 1.f;

    #pragma unroll 1
    for (int k=0; k<=nz; ++k) {
        const bool lid = k == nz;
        const int at = k*plane+h;
        real rz = 0.f, vd = 0.f, n = 0.f, l = 0.f;
        real tx = 0.f, ty = 0.f, dk = 1.f, dwk = 1.f;
        if (!lid) {
            // Issue the whole plane's loads before the first division.
            const int above = at+plane;
            real base = phb[phb3d ? above : k+1], pert = php[above];
            real next = w[above], uk = u[k*up+iu], vk = v[k*vp+iv];
            real inv = alt[at], vapor = qv[at], kh = km[at], kv = kmv[at];
            real xx = d11[at], yy = d22[at], xy = d12[at];
            n = fnm[k]; l = fnp[k];
            dk = dn[k]; dwk = dnw[k];
            real rho = MUL(DIV(1.f,inv),moist ? ADD(1.f,vapor) : 1.f);
            s.rho[t] = rho;
            real top = DIV(ADD(base,pert),G);
            real rdzw = DIV(1.f,SUB(top,z));
            rz = DIV(2.f,SUB(top,below));
            real what = DIV(next,map);
            s.km[t] = kh; s.kv[t] = kv; s.rz[t] = rz;
            s.what[t] = what; s.base[t] = base; s.pert[t] = pert;
            __syncthreads();

            f.a[t] = MUL(-rho,kh);
            f.d11[t] = xx; f.d22[t] = yy; f.d12[t] = xy;
            f.dz[t] = DIV(1.f,rdzw);
            f.zx[t] = zx; f.zy[t] = zy;
            const int west = t-(x != 0), south = t-(y != 0)*sx, sw = west+south-t;
            real ra = MUL(0.25f,sum4(rho,s.rho[west],s.rho[sw],s.rho[south]));
            real ka = MUL(0.25f,sum4(kh,s.km[west],s.km[sw],s.km[south]));
            f.b[t] = MUL(ra,ka);
            real a = shear(s,t,west,xs,wc,mu,rdx,zx,uk,n,l);
            real b = shear(s,t,south,ys,wc,mv,rdy,zy,vk,n,l);
            tx = k ? a : 0.f;
            ty = k ? b : 0.f;
            real zz = MUL(MUL(2.f,SUB(next,raw)),rdzw);
            real tau = MUL(MUL(-rho,kv),zz);
            vd = DIV(MUL(G,SUB(tau,tau33)),dk);
            tau33 = tau;
            zx = i ? slope(s,t,west,rdx) : 0.f;
            zy = j ? slope(s,t,south,rdy) : 0.f;
            below = z; z = top; raw = next; wc = what;
        } else {
            // Preserve the last mass plane until every reader has finished.
            __syncthreads();
            f.zx[t] = zx; f.zy[t] = zy;
        }
        f.tx[t] = tx; f.ty[t] = ty;
        __syncthreads();
        if (own) {
            int level = max(k-1,0);
            real east = uf.tau, north = vf.tau, vertical_w = mass.vertical;
            real uu = horizontal<true>(f,t,uf,um,rdx,rdy,n,l,prev_dnw,!k || lid);
            real vv = horizontal<false>(f,t,vf,vm,rdx,rdy,n,l,prev_dnw,!k || lid);
            real ww = vertical(f,t,mass,east,north,map,rdx,rdy,prev_dn,rz,vd);
            if (k) {
                // The mass owner also writes its east U and north V faces.
                ru[level*up+iu+1] = j && j < ny-1 && i < nx-1 ? uu : 0.f;
                rv[level*vp+iv+nx] = i && i < nx-1 && j < ny-1 ? vv : 0.f;
                if (!i) ru[level*up+iu] = 0.f;
                if (!j) rv[level*vp+iv] = 0.f;
                // tau33 is added on the ring too, but never at the two ends.
                rw[at-plane] = !level ? 0.f : inside ? ww : ADD(0.f,vertical_w);
                if (lid) rw[at] = 0.f;
            }
        }
        prev_dn = dk;
        prev_dnw = dwk;
    }
}
"""
