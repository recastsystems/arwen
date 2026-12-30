"""March the specified-boundary, isotropic TKE closure by column."""

import numpy as np

from gpuwm.core import les_fast, les_mixing
from gpuwm.core.device_cache import cuda_cache


_TILES = ((32, 8), (16, 8), (32, 16), (16, 16))


def closure(state, cfg, xkmh, xkhh, *, deformation=None):
    """Return the completed deformation triple, or decline before any store."""
    from gpuwm.core import dycore, moist_n2_mutation

    if (cfg.km_opt != 2 or cfg.diff_opt != 2 or cfg.mix_isotropic != 1
            or cfg.use_theta_m not in (0, 1) or cfg.tke_budget or cfg.damp_opt == 1
            or cfg.bl_pbl_physics or getattr(state, "_moving_frame_velocity", None)
            or moist_n2_mutation.active() or not les_mixing.supported(cfg)
            or not les_fast.storm_operator(cfg, "HEAD")
            or dycore.chem_mix2_exempt_slots(state, cfg)):
        return None
    shape = xkmh.shape
    if (state.qv is None or state.thb.shape not in (shape, (shape[0],))
            or state.phb.ndim not in (1, 3)):
        return None
    tensors = dycore._tke_deformation(state, shape, deformation)
    outputs = (*tensors, xkmh, xkhh, state.scratch(shape, "smag_kmv"),
               state.scratch(shape, "smag_khv"), state.scratch(shape, "smag_rtke"))
    if any(a.shape != shape or a.dtype != np.float32 or not a.flags.c_contiguous
           for a in outputs):
        return None
    _launch(state, cfg, outputs)
    return tensors


def _source(tile_x, tile_y, use_theta_m=1):
    if (tile_x, tile_y) not in _TILES:
        raise ValueError("unsupported LES head tile")
    body = _CUDA
    if not use_theta_m:
        # N2 and surface buoyancy share this sample. Keep all water terms.
        moist = "DIV(ADD(base,perturbation),FMA(RVOVRD,vapor,1.f))"
        if body.count(moist) != 1:
            raise RuntimeError("LES head theta expression moved")
        body = body.replace(moist, "ADD(base,perturbation)")
    return (les_mixing._grid_source()
            + f"\nconstexpr int sx = {tile_x}, sy = {tile_y};\n" + body)


@cuda_cache(maxsize=None)
def _module(tile_x, tile_y, use_theta_m=1):
    from gpuwm.core import kernels
    key = f"gpuwm.core.les_head_{tile_x}_{tile_y}"
    return kernels.compile_diffusion_source(
        _source(tile_x, tile_y, use_theta_m), key if use_theta_m else key + "_dry",
        kernels.DIFFUSION_OPTIONS)


def _grid(shape, tile_x, tile_y):
    _, ny, nx = shape
    return ((nx - 1) // (tile_x - 2) + 1, (ny - 1) // (tile_y - 2) + 1, 1)


def _launch(state, cfg, outputs, tile_x=32, tile_y=8):
    from gpuwm.core import dycore

    common = dycore._wrf_smag_grid_args(state, cfg, time_t=True)
    qc = getattr(state, "qc0", None)
    qi = state.qi0 if getattr(state, "qi", None) is not None else None
    column = (state.thp0, state.thb, np.int32(state.thb.ndim == 3), state.p,
              state.alt if qc is None else qc, state.alt if qi is None else qi,
              np.int32(qc is not None), np.int32(qi is not None), state.tke0,
              state.mub2d, state.mup0, state.c1h, state.c2h)
    surface = dycore._tke_surface(state, cfg, True)
    params = tuple(map(np.float32, (cfg.c_k, cfg.dt, cfg.mix_upper_bound,
                                    dycore._tke_seed(cfg), cfg.tke_drag_coefficient,
                                    cfg.tke_heat_flux)))
    shape = outputs[0].shape
    tail = tuple(map(np.int32, (*shape, state.phb.ndim == 3)))
    _module(tile_x, tile_y, cfg.use_theta_m).get_function("les_head")(
        _grid(shape, tile_x, tile_y), (tile_x, tile_y, 1),
        (*common, *column, *surface, *params, np.int32(cfg.isfflx), *outputs, *tail))


_CUDA = r"""
#ifndef GPUWM_WRF_EXACT_C_DIFFUSION
#error LES head requires WRF diffusion metrics
#endif
#define HEAD_INLINE __device__ __forceinline__
#define ADD __fadd_rn
#define SUB __fsub_rn
#define MUL __fmul_rn
#define DIV __fdiv_rn
#define FMA __fmaf_rn

// The mass addition in the original launch is a CuPy float32 update.
HEAD_INLINE real head_mass(real base, real perturbation) {
    real mass;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(mass) : "f"(base), "f"(perturbation));
    return mass;
}

struct Water {
    const real *thp, *thb, *p, *qv, *qc, *qi;
    int plane;
    bool spatial, cloud, ice;
};

struct Sample {
    real theta, vapor, total, temperature, qvs, cloud;
};

HEAD_INLINE Sample sample_values(const Water& a, real vapor, real cloud, real ice,
                                 real p, real base, real perturbation) {
    real total = ADD(0.f,vapor);
    if (a.cloud) total = ADD(total,cloud);
    if (a.ice) total = ADD(total,ice);
    real th = DIV(ADD(base,perturbation),FMA(RVOVRD,vapor,1.f));
    real t = MUL(th, gfk_pow(DIV(p, P0), RCP));
    real es = MUL(MUL(1000.f, SVP1), gfk_exp(DIV(MUL(SVP2, SUB(t, SVPT0)), SUB(t, SVP3))));
    return {th, vapor, total, t, DIV(MUL(EP2, es), SUB(p, es)), cloud};
}

HEAD_INLINE Sample sample(const Water& a, int k, int h) {
    return sample_values(a,a.qv[h],a.qc[h],a.qi[h],a.p[h],a.thb[a.spatial ? h : k],a.thp[h]);
}

HEAD_INLINE real surface_total(const WrfSmagGrid& q, const real *a, int plane, real t) {
    t = FMA(q.cf1, a[0], t);
    t = FMA(q.cf2, a[plane], t);
    return FMA(q.cf3, a[2*plane], t);
}

HEAD_INLINE real moist_factor(real qvs, real t) {
    return ADD(1.f, DIV(DIV(MUL(XLV, qvs), CP), t));
}

template<bool Ground>
HEAD_INLINE real stability(const WrfSmagGrid& q, const Water& a, int h,
                           Sample lo, Sample mid, Sample hi, real rz, real dzlo, real dzhi) {
    bool wet = mid.vapor >= mid.qvs || (a.cloud && mid.cloud >= 1.e-5f);
    real dz;
    real lower_total = lo.total;
    real lower_theta = lo.theta, lower_vapor = lo.vapor;
    real lower_qvs = lo.qvs, lower_temp = lo.temperature;
    if (Ground) {
        lower_total = surface_total(q, a.qv+h, a.plane, 0.f);
        if (a.cloud) lower_total = surface_total(q, a.qc+h, a.plane, lower_total);
        if (a.ice) lower_total = surface_total(q, a.qi+h, a.plane, lower_total);
        if (wet) {
            dz = ADD(dzhi, DIV(0.5f, rz));
            real z0 = DIV(ADD(q.phb[q.phb3d ? h : 0], q.php[h]), G);
            real z1 = DIV(ADD(q.phb[q.phb3d ? h+a.plane : 1], q.php[h+a.plane]), G);
            real z2 = DIV(ADD(q.phb[q.phb3d ? h+2*a.plane : 2], q.php[h+2*a.plane]), G);
            real above = MUL(0.5f, ADD(z1, z2));
            real w1 = DIV(SUB(z0, above), FMA(0.5f, ADD(z0, z1), -above));
            real w2 = SUB(1.f, w1);
            real p = FMA(w1, a.p[h], MUL(w2, a.p[h+a.plane]));
            lower_temp = FMA(w1, mid.temperature, MUL(w2, hi.temperature));
            lower_theta = DIV(lower_temp, gfk_pow(DIV(p, P0), RCP));
            real qvs2 = sample(a, 2, h+2*a.plane).qvs;
            lower_qvs = FMA(q.cf3, qvs2, FMA(q.cf1, mid.qvs, MUL(q.cf2, hi.qvs)));
        } else {
            dz = DIV(1.f, rz);
            lower_theta = mid.theta;
            lower_vapor = FMA(q.cf3, a.qv[h+2*a.plane],
                              FMA(q.cf2, hi.vapor, MUL(q.cf1, mid.vapor)));
        }
    } else {
        dz = ADD(dzlo, dzhi);
    }
    real buoy;
    if (wet) {
        real x = MUL(XLV, mid.vapor), t = mid.temperature;
        real num = ADD(1.f, DIV(DIV(x, RD), t));
        real den = ADD(1.f, DIV(DIV(DIV(DIV(MUL(XLV, x), CP), RV), t), t));
        real factor = DIV(DIV(num, den), mid.theta);
        real top = MUL(hi.theta, moist_factor(hi.qvs, hi.temperature));
        real diff = FMA(-lower_theta, moist_factor(lower_qvs, lower_temp), top);
        buoy = DIV(MUL(factor, diff), dz);
    } else {
        buoy = ADD(DIV(DIV(SUB(hi.theta, lower_theta), mid.theta), dz),
                   DIV(MUL(1.61f, SUB(hi.vapor, lower_vapor)), dz));
    }
    return MUL(G, SUB(buoy, DIV(SUB(hi.total, lower_total), dz)));
}

// First two pairs are mass-centred. The other two share a clamped corner.
struct Pair { real a, b; };
struct Wind { Pair x, y, u, v; };
struct Faces { real x, y, u, v; };

HEAD_INLINE Wind wind(const WrfSmagGrid& q, int k, int j, int i, int jc, int ic) {
    return {{wrf_uhat(q,k,j,i), wrf_uhat(q,k,j,i+1)},
            {wrf_vhat(q,k,j,i), wrf_vhat(q,k,j+1,i)},
            {wrf_uhat(q,k,jc-1,ic), wrf_uhat(q,k,jc,ic)},
            {wrf_vhat(q,k,jc,ic-1), wrf_vhat(q,k,jc,ic)}};
}

HEAD_INLINE real ground(const WrfSmagGrid& q, Pair p, Pair a, Pair b) {
    real t = FMA(q.cf1, p.a, MUL(q.cf2, a.a));
    t = FMA(q.cf3, b.a, t);
    t = FMA(q.cf1, p.b, t);
    t = FMA(q.cf2, a.b, t);
    return FMA(q.cf3, b.b, t);
}

HEAD_INLINE Faces sums(Wind w) {
    return {ADD(w.x.a,w.x.b), ADD(w.y.a,w.y.b), ADD(w.u.a,w.u.b), ADD(w.v.a,w.v.b)};
}

HEAD_INLINE Faces interpolate(real a, Faces p, real b, Faces r) {
    return {FMA(a,p.x,MUL(b,r.x)), FMA(a,p.y,MUL(b,r.y)),
            FMA(a,p.u,MUL(b,r.u)), FMA(a,p.v,MUL(b,r.v))};
}

HEAD_INLINE real gradient(Pair p, real rd, real upper, real lower, real slope,
                          real depth, bool corner) {
    real dw = FMA(0.5f, upper, MUL(-0.5f, lower));
    if (corner) dw = MUL(dw, 0.25f);
    return FMA(rd, SUB(p.b,p.a), -MUL(MUL(dw,slope),depth));
}

struct Slopes { real x, east, y, north, south, west; };

HEAD_INLINE Slopes slopes(const WrfSmagGrid& q, int k, int j, int i, int jc, int ic) {
    return {wrf_zx(q,k,j,i), wrf_zx(q,k,j,i+1), wrf_zy(q,k,j,i), wrf_zy(q,k,j+1,i),
            wrf_zx(q,k,jc-1,ic), wrf_zy(q,k,jc,ic-1)};
}

HEAD_INLINE real mean4(real a, real b, real c, real d) {
    return MUL(0.25f, ADD(ADD(ADD(a,b),c),d));
}

// A face needs two adjacent W columns at three consecutive heights.
struct Vertical { real w, west, south; };

HEAD_INLINE Vertical vertical(const WrfSmagGrid& q, int k, int j, int i) {
    return {wrf_what(q,k,j,i), wrf_what(q,k,j,i-1), wrf_what(q,k,j-1,i)};
}

HEAD_INLINE real shear(real w0, real w1, real w2, real p0, real p1, real p2,
                       real map, real rd, real slope, real dz, real du) {
    real top = ADD(ADD(ADD(w1,w2),p1),p2);
    real bottom = ADD(ADD(ADD(w0,w1),p0),p1);
    real dw = FMA(0.25f, top, MUL(-0.25f, bottom));
    real cross = FMA(rd, SUB(w1,p1), -MUL(MUL(dw,slope),dz));
    return FMA(dz, du, MUL(MUL(map,map),cross));
}

HEAD_INLINE real rise(const WrfSmagGrid& q, int at, int stride) {
    if (!q.phb3d) return 0.f;
    return fmaxf(fabsf(SUB(q.phb[at], q.phb[at-stride])),
                 fabsf(SUB(q.phb[at+stride], q.phb[at])));
}

HEAD_INLINE real sq(real a) { return MUL(a,a); }

HEAD_INLINE real shear_term(real t, real coeff, real a, real b, real c, real d) {
    return FMA(coeff, mean4(sq(a),sq(b),sq(c),sq(d)), t);
}

HEAD_INLINE real drag(real t, real mass, real stress, real a, real b) {
    return FMA(mass, MUL(MUL(stress,ADD(a,b)),0.5f), t);
}

struct Plane {
    real u[sx*sy], v[sx*sy], w[sx*sy], base[sx*sy], pert[sx*sy], rz[sx*sy], zu[sx*sy];
};

HEAD_INLINE real slope(const Plane& s, int t, int p, real rd) {
    return ADD(DIV(MUL(rd,SUB(s.base[t],s.base[p])),G),
               DIV(MUL(rd,SUB(s.pert[t],s.pert[p])),G));
}

extern "C" __global__ __launch_bounds__(sx*sy, 512/(sx*sy))
void les_head(WRF_SMAG_GRID_ARGS, const real *thp, const real *thb, int thb3d,
              const real *p, const real *qc, const real *qi, int has_qc, int has_qi,
              const real *tke, const real *mub, const real *mup, const real *c1, const real *c2,
              const real *ustm, const real *hfx, int use_ustm, int use_hfx,
              real ck, real dt, real limit, real seed, real cd0, real heat, int isfflx,
              real *d11, real *d22, real *d12, real *kmh, real *khh, real *kmv, real *khv,
              real *rhs, int nz, int ny, int nx, int phb3d)
{
    constexpr int boundary_x = 1, boundary_y = 1;
    WRF_SMAG_MAKE_GRID;
    const int x = threadIdx.x, y = threadIdx.y, t = y*sx+x;
    const int i0 = int(blockIdx.x)*(sx-2)+x-1, j0 = int(blockIdx.y)*(sy-2)+y-1;
    const int i = min(max(i0,0),nx-1), j = min(max(j0,0),ny-1);
    const bool owner = x && y && x < sx-1 && y < sy-1 && i0 < nx && j0 < ny;
    const bool inside = owner && i && j && i < nx-1 && j < ny-1;
    const int h = j*nx+i, plane = ny*nx;
    const int iu = j*(nx+1)+min(max(i0,0),nx), iv = min(max(j0,0),ny)*nx+i;
    const int up = ny*(nx+1), vp = (ny+1)*nx;
    const int left = t-(x!=0), down = t-sx*(y!=0), sw = left+down-t;
    const int east = t+(x<sx-1), north = t+sx*(y<sy-1);
    const real map = msft[h], mass = head_mass(mub[h],mup[h]);
    const real mu = msfu[iu], mv = msfv[iv];
    const real mm = MUL(MUL(0.25f,ADD(msfu[iu-(j!=0)*(nx+1)],mu)),
                        ADD(msfv[iv-(i!=0)],mv));
    const real area = DIV(MUL(DIV(dx,map),dy),map);
    const real cap = DIV(DIV(MUL(DIV(MUL(limit,dx),map),dy),map),dt);
    Water a{thp,thb,p,qv,qc,qi,plane,thb3d!=0,has_qc!=0,has_qi!=0};
    Sample below = sample(a,0,h), mid = sample(a,1,h+plane);
    real bn = 0.f, dzlo = 0.f;
    const real ratio = DIV(ck,0.10f);
    const real ce2 = fmaxf(0.f,FMA(-ratio,0.19f,0.93f));
    real drag_x = 0.f, drag_y = 0.f, buoy0 = 0.f;
    if (inside) {
        dzlo = DIV(1.f,wrf_rdz(q,1,j,i));
        bn = stability<true>(q,a,h,below,below,mid,wrf_rdzw(q,0,j,i),0.f,dzlo);
        real us = ADD(u[iu],u[iu+1]);
        real vs = ADD(v[iv],v[iv+nx]);
        real cd = cd0, speed = MUL(0.5f,sqrtf(FMA(us,us,sq(vs))));
        if (isfflx) {
            speed = ADD(speed,1.e-15f);
            cd = DIV(sq(use_ustm ? ustm[h] : 0.f),sq(speed));
        }
        drag_x = MUL(MUL(MUL(us,0.5f),cd),speed);
        drag_y = MUL(MUL(MUL(vs,0.5f),cd),speed);
        real flux = heat;
        if (isfflx != 0 && isfflx != 2) {
            real cp = MUL(CP,FMA(0.8f,qv[h],1.f));
            real rho = MUL(DIV(1.f,alt[h]),ADD(1.f,qv[h]));
            flux = DIV(DIV(use_hfx ? hfx[h] : 0.f,cp),rho);
        }
        buoy0 = MUL(DIV(-G,below.theta),flux);
    }
    real lid_weight = DIV(MUL(-0.5f,dnw[nz-1]),dn[nz-1]);
    Wind cur = wind(q,0,j,i,j,i), one = wind(q,1,j,i,j,i), two = wind(q,2,j,i,j,i);
    Faces lower{ground(q,cur.x,one.x,two.x), ground(q,cur.y,one.y,two.y),
                ground(q,cur.u,one.u,two.u), ground(q,cur.v,one.v,two.v)};
    Faces previous{};
    Slopes ground_slope = slopes(q,0,j,i,j,i);
    Faces low{ADD(ground_slope.x,ground_slope.east),ADD(ground_slope.y,ground_slope.north),
              ADD(ground_slope.west,ground_slope.y),ADD(ground_slope.south,ground_slope.x)};
    Vertical w0 = vertical(q,0,j,i), w1 = vertical(q,1,j,i);
    real ur = u[iu], vr = v[iv], wr = w[h], wr1 = w[h+plane];
    real base = phb[phb3d ? h+plane : 1], pert = php[h+plane];
    real z = wrf_exact_z_at_w(q,0,j,i), z1 = DIV(ADD(base,pert),G);
    real bx = inside ? rise(q,h,1) : 0.f, by = inside ? rise(q,h,nx) : 0.f;
    real xlo = 0.f, xright = 0.f, ylo = 0.f, ytop = 0.f;
    __shared__ Plane s;
    __shared__ real corner[sx*sy], xz[sx*sy], yz[sx*sy], zx[sx*sy], zy[sx*sy];

    #pragma unroll 1
    for (int k=0; k<nz; ++k) {
        int kw = k+1, at = h+k*plane;
        bool lid = kw == nz;
        int next = min(kw,nz-1), above = h+next*plane, face = above+plane;
        real un = u[next*up+iu], vn = v[next*vp+iv], wr2 = w[face];
        real base2 = phb[phb3d ? face : next+1], pert2 = php[face];
        real wn = fnm[next], wp = fnp[next];
        real energy = tke[at], c1k = c1[k], c2k = c2[k];
        real vapor = qv[above], cloud = qc[above], ice = qi[above];
        real pressure = p[above], theta0 = thb[thb3d ? above : next], theta1 = thp[above];

        real z2 = DIV(ADD(base2,pert2),G);
        real rz = DIV(1.f,SUB(z1,z)), zu = DIV(2.f,SUB(z2,z));
        s.u[t] = DIV(un,mu); s.v[t] = DIV(vn,mv); s.w[t] = DIV(wr2,map);
        s.base[t] = base; s.pert[t] = pert; s.rz[t] = rz; s.zu[t] = zu;
        __syncthreads();

        Wind upper_wind{{s.u[t],s.u[east]}, {s.v[t],s.v[north]},
                        {s.u[down],s.u[t]}, {s.v[left],s.v[t]}};
        Faces center = sums(cur), upper;
        if (lid) {
            real c = lid_weight;
            upper = interpolate(c,previous,SUB(1.f,c),center);
        } else {
            upper = interpolate(wn,sums(upper_wind),wp,center);
        }
        real hx = i ? slope(s,t,left,rdx) : 0.f, hy = j ? slope(s,t,down,rdy) : 0.f;
        real south = slope(s,down,sw,rdx), west = slope(s,left,sw,rdy);
        zx[t] = hx; zy[t] = hy;
        real gu = gradient(cur.u,rdy,upper.u,lower.u,MUL(0.25f,ADD(ADD(low.u,west),hy)),
                           ADD(ADD(ADD(rz,s.rz[left]),s.rz[sw]),s.rz[down]),true);
        real gv = gradient(cur.v,rdx,upper.v,lower.v,MUL(0.25f,ADD(ADD(low.v,south),hx)),
                           ADD(ADD(ADD(rz,s.rz[down]),s.rz[sw]),s.rz[left]),true);
        real xy = FMA(mm,gu,MUL(mm,gv));
        corner[t] = xy;
        Vertical w2{s.w[t],s.w[left],s.w[down]};
        real xs = 0.f, ys = 0.f;
        if (!lid) {
            xs = shear(w0.w,w1.w,w2.w,w0.west,w1.west,w2.west,mu,rdx,hx,
                       MUL(0.5f,ADD(zu,s.zu[left])),SUB(un,ur));
            ys = shear(w0.w,w1.w,w2.w,w0.south,w1.south,w2.south,mv,rdy,hy,
                       MUL(0.5f,ADD(zu,s.zu[down])),SUB(vn,vr));
        }
        real rx1 = phb3d ? fmaxf(fabsf(SUB(base,s.base[left])),fabsf(SUB(s.base[east],base))) : 0.f;
        real ry1 = phb3d ? fmaxf(fabsf(SUB(base,s.base[down])),fabsf(SUB(s.base[north],base))) : 0.f;
        xz[t] = xs;
        yz[t] = ys;
        __syncthreads();
        Slopes high{hx,i == nx-1 ? hx : zx[east],hy,j == ny-1 ? hy : zy[north],south,west};
        if (owner) {
            real scale = MUL(ADD(map,map),map);
            real xx = MUL(scale,gradient(cur.x,rdx,upper.x,lower.x,
                                         MUL(0.25f,ADD(ADD(low.x,hx),high.east)),rz,false));
            real yy = MUL(scale,gradient(cur.y,rdy,upper.y,lower.y,
                                         MUL(0.25f,ADD(ADD(low.y,hy),high.north)),rz,false));
            d11[at] = xx;
            d22[at] = yy;
            // The west and south ring copy the adjacent interior corner.
            d12[at] = corner[t+(i==0)+sx*(j==0)];
            if (!inside) {
                kmh[at] = khh[at] = kmv[at] = khv[at] = rhs[at] = 0.f;
            } else {
                real b = corner[t+sx], c = corner[t+1], d = corner[t+sx+1];
                real right = xz[t+1], top = yz[t+sx];
                // The lid copies BN2 from the preceding mass level.
                if (k && !lid) {
                    Sample above = sample_values(a,vapor,cloud,ice,pressure,theta0,theta1);
                    real dzhi = DIV(1.f,zu);
                    bn = stability<false>(q,a,at,below,mid,above,rz,dzlo,dzhi);
                    dzlo = dzhi;
                    below = mid;
                    mid = above;
                }
                real safe = fmaxf(energy,1.e-6f);
                real delta = gfk_pow(DIV(area,rz),0.33333333f);
                real length = delta;
                if (bn > 1.e-6f) {
                    real l = DIV(MUL(0.76f,sqrtf(safe)),sqrtf(bn));
                    length = fmaxf(fminf(l,delta),MUL(0.001f,delta));
                }
                real rx = MUL(DIV(fmaxf(bx,rx1),G),rz);
                real ry = MUL(DIV(fmaxf(by,ry1),G),rz);
                real hc = DIV(cap,FMA(0.25f,FMA(rx,rx,sq(ry)),1.f));
                real vc = DIV(DIV(DIV(limit,rz),rz),dt);
                real coeff = MUL(MUL(ck,sqrtf(fmaxf(energy,seed))),length);
                real mh = fminf(hc,coeff), mv = fminf(vc,coeff);
                real pr = ADD(1.f,DIV(ADD(length,length),delta));
                real hv = fminf(vc,MUL(mv,pr));
                kmh[at] = mh;
                kmv[at] = mv;
                khh[at] = fminf(hc,MUL(mh,pr));
                khv[at] = hv;

                real chm = FMA(c1k,mass,c2k);
                real half = MUL(0.5f,chm);
                real dw = SUB(wr1,wr);
                real zz = MUL(ADD(dw,dw),rz);
                real total = FMA(MUL(half,mh),sq(xx),0.f);
                total = FMA(MUL(half,mh),sq(yy),total);
                total = FMA(MUL(half,mv),sq(zz),total);
                real corners = FMA(d,d,FMA(c,c,FMA(xy,xy,sq(b))));
                total = FMA(MUL(chm,mh),MUL(0.25f,corners),total);
                total = shear_term(total,MUL(chm,mv),xs,xlo,right,xright);
                if (!k) total = drag(total,chm,drag_x,xs,right);
                total = shear_term(total,MUL(chm,mv),ys,ylo,top,ytop);
                if (!k) {
                    total = drag(total,chm,drag_y,ys,top);
                    real buoy = FMA(hv,bn,buoy0);
                    total = SUB(total,MUL(MUL(chm,buoy),0.5f));
                } else {
                    total = SUB(total,MUL(MUL(chm,hv),bn));
                }
                real ce = 3.9f;
                if (k && !lid) {
                    ce = FMA(ratio,0.19f,DIV(MUL(ce2,length),delta));
                }
                total = SUB(total,DIV(MUL(MUL(chm,ce),gfk_pow(safe,1.5f)),length));
                rhs[at] = fmaxf(total,DIV(MUL(-chm,fmaxf(0.f,energy)),dt));
                xlo = xs; xright = right; ylo = ys; ytop = top;
            }
        }
        ur = un; vr = vn; wr = wr1; wr1 = wr2;
        base = base2; pert = pert2; z = z1; z1 = z2; bx = rx1; by = ry1;
        previous = center; cur = upper_wind; lower = upper;
        low = {ADD(hx,high.east),ADD(hy,high.north),ADD(west,hy),ADD(south,hx)};
        w0 = w1; w1 = w2;
    }
}
"""
