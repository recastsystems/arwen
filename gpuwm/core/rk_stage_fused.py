"""Bounded mapped moist-theta RK stage fusion."""

import os
import re
from threading import RLock

_images = {}
_aux_images = {}
_lock = RLock()

G = 'extern "C" __global__'
D = '__device__ __forceinline__'


def edit(s, a, b, n=1):
    if s.count(a) != n:
        raise RuntimeError(f"RK stage source moved at {a!r}")
    return s.replace(a, b)


def device(s, name, index, field, n):
    start = s.index(G + '\nvoid ' + name + '(')
    f = s[start:s.index('\n}', start) + 2]
    f = edit(f, G, D)
    f = edit(
        f, 'void ' + name + '(',
        'void ' + name + '(int linear, ')

    f, count = re.subn(
        r'(?:size_t tid|int t) = (?:\(size_t\))?'
        r'blockIdx\.x \* blockDim\.x \+ threadIdx\.x;',
        'int ' + index + ' = linear;', f)

    if count != n:
        raise RuntimeError(name)

    return edit(
        f, field + '[ix]', field + '[0]',
        2*n if name != 'slow_buoyancy' else 4)


def transport(kernels):
    a = kernels.module_source('advection')
    a = a[a.index('// gpuwm/core/kernels/advection.cu'):]

    a, count = re.subn(
        r'tend_out\[(?:I3|IDX3)\(k,\s*j,\s*i'
        r'(?:,[^\]\n]+)?\)\]',
        'tend_out[0]', a)

    if count != 33:
        raise RuntimeError('advection output changed')

    a = edit(edit(a, G, D, 5),
             'out_arr[idx]', 'out_arr[0]', 2)

    return ''.join(
        f'\n#define GPUWM_ADVECTION_RECIPROCAL {tier}\n'
        f'namespace A{tier} {{\n'
        + a.replace('size_t', 'int')
        + '\n}\n#undef ADV_DIV60\n#undef ADV_DIV12\n'
          '#undef GPUWM_ADVECTION_RECIPROCAL\n'
        for tier in (0, 1))


def _level_strips(shape, wide):
    # A three-level neighbourhood of the wide stencils spans about
    # 48 MiB at 128K columns. Keep full planes on the smaller windows.
    nz, ny, nx = shape
    return wide and nx * ny >= 128 * 1024


def _stage_grid(shape, wide, rows):
    nz, ny, nx = shape
    gx, gy, gz = (nx + 32) // 32, (ny + rows) // rows, nz + 1
    return (gx, gz, gy) if _level_strips(shape, wide) else (gx, gy, gz)


def _with_orders(text, orders):
    """``text`` with the vertical orders ``(scalars and w, u and v)`` of its three momentum terms.

    They are written into the text, as order 3 is.  Theta takes its order as an argument.
    """
    scalar, momentum = orders
    for spacing, factor, order in (
            ('rdnw', 'msfu', momentum), ('rdnw', 'msfv', momentum), ('rdn', 'msft', scalar)):
        call = f'{spacing},fzm,fzp,{factor},\n        rdx,rdy,nz,ny,nx,1,1,1,1,'
        text = edit(text, call + '3);', call + f'{int(order)});')
    return text


def source(shape, wide, first, orders=(3, 3)):
    from gpuwm.core import kernels, rk_increments as inc
    from gpuwm.core import dycore_fast

    body = CUDA if first or tuple(orders) == (3, 3) else _with_orders(CUDA, orders)

    nz, ny, nx = shape
    y = kernels.module_source('dycore')
    o = kernels.module_source('openbc')

    g = device(y, 'slow_geopotential', 'tid', 'rph_t', 2)
    b = device(y, 'slow_buoyancy', 'tid', 'rw_t', 1)
    d = device(o, 'w_damp', 't', 'rw_t', 1)

    a = o.index('#define W_DAMP_ALPHA ')
    d = o[a:o.index('\n', a)] + '\n' + d

    parts = [
        y[:y.index(G + '\nvoid slow_pgf(')],

        y[y.index(
            'static __device__ __forceinline__\nreal q_total('):
          y.index(G + '\nvoid slow_buoyancy(')],

        y[y.index(
            'static __device__ __forceinline__\nreal ph_total('):
          y.index(G + '\nvoid slow_geopotential_vertical(')],

        g, b, d,
    ]

    rotation = ''

    if first:
        unit = dycore_fast.unit_source('dycore_slow_fast')
        seed = unit[unit.index(
            G + '\nvoid small_step_init_3d_fast('):]
        parts.append(edit(seed, G, D))

    elif wide:
        m = inc._mapped_source(shape)

        parts += [
            m[m.index(
                'static __device__ __forceinline__\nreal rw_at('):
              m.index(
                G + '\nvoid __launch_bounds__(128, 8) '
                'mapped_dry_increment(')],
            transport(kernels),
        ]

        rotation = m[
            m.index('    // WRF open/specified bounds'):
            m.index('    // On the first and last normal faces')]

        rotation = edit(
            edit(rotation, 'ru_t[out]', 'tu', 5),
            'rv_t[out]', 'tv', 5)
        rotation = edit(
            edit(rotation, 'cqu[out]', 'cqu_reg', 1),
            'cqv[out]', 'cqv_reg', 1)

    unit = (
        '\n'.join(parts).replace('size_t', 'int')
        + f'\n#define WIDE {int(wide)}\n'
        + f'\n#define FIRST {int(first)}\n'
        + f'\n#define DIMS constexpr int nz={nz}, '
          f'ny={ny}, nx={nx};\n'
        + edit(body, '@ROTATION@', rotation)
    )
    if _level_strips(shape, wide):
        # Apply the permutation to the inlined transport and acoustic
        # seed too. Their barriers and shuffles stay within the same CTA.
        axes = {"blockIdx.y": "blockIdx.z", "blockIdx.z": "blockIdx.y"}
        unit = re.sub(r"\bblockIdx\.[yz]\b", lambda m: axes[m[0]], unit)
    return unit


CUDA = r"""
#define RIN const float* __restrict__
#define WR float* __restrict__

#define CELL \
    DIMS \
    int i=blockIdx.x*blockDim.x+threadIdx.x; \
    int j=blockIdx.y*blockDim.y+threadIdx.y; \
    int k=blockIdx.z; \
    constexpr int nxf=nx+1, nyf=ny+1, st=ny*nx; \
    int r=j*nx+i, idx=k*st+r; \
    int iu=(k*ny+j)*nxf+i, iv=(k*nyf+j)*nx+i; \
    bool U=k<nz && j<ny && i<=nx; \
    bool V=k<nz && i<nx && j<=ny; \
    bool C=i<nx && j<ny, M=C && k<nz;

__device__ __forceinline__
float add_ftz(float a,float b) {
    float v;
    asm("add.rn.ftz.f32 %0, %1, %2;"
        : "=f"(v) : "f"(a), "f"(b));
    return v;
}

__device__ __forceinline__
float inner(float a,int i,int j,int x,int y,int d) {
    return i>=d && j>=d && i<x-d && j<y-d
        ? add_ftz(a,0.f) : a;
}

__device__ __forceinline__
void change(float* p,float a,float b) {
    if (__float_as_uint(a)!=__float_as_uint(b))
        *p=b;
}

// A bit-preserving compiler boundary at a former memory edge.
__device__ __forceinline__
float word(float v) {
    float a;
    asm volatile("mov.b32 %0, %1;"
                 : "=f"(a) : "f"(v));
    return a;
}

// Exact non-FTZ round-to-nearest helpers matching acoustic.cu calc_cq.
__device__ __forceinline__
float cq_arn_add(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__
float cq_finish(float qtot) {
    float den, res;
    float half = 0.5f, one = 1.0f;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(den) : "f"(half), "f"(qtot), "f"(one));
    asm("div.rn.f32 %0, %1, %2;" : "=f"(res) : "f"(one), "f"(den));
    return res;
}

#if FIRST

extern "C" __global__
void __launch_bounds__(128,8) stage_a(
    WR ru_t, WR rv_t, WR rw_t,
    WR th, WR ph, WR mu, WR theta,
    RIN thb, RIN thp, RIN ww,
    RIN w, RIN u, RIN v,
    RIN php, RIN phb, RIN mup, RIN mub2d,
    RIN rdnw, RIN fnm, RIN fnp,
    RIN c1f, RIN c2f,
    float cfn, float cfn1,
    RIN msft, RIN msfu, RIN msfv,
    float qx, float qy, int d,
    WR upp, WR vpp, WR wpp, WR tpp, WR pph,
    WR mpp, WR app, WR ppp, WR oldp,
    RIN u0, RIN v0, RIN w0,
    RIN thp0, RIN php0,
    RIN p, RIN alt, RIN mup0,
    RIN c1h, RIN c2h)
{
    CELL

    // Exact existing 3-D ordered acoustic seed.
    // It reads no tendency and no neighboring *_pp output.
    small_step_init_3d_fast(
        upp,vpp,wpp,tpp,pph,mpp,app,ppp,oldp,
        u0,v0,u,v,w0,w,thp0,thp,php0,php,
        p,alt,mup0,mup,mub2d,thb,
        c1h,c2h,c1f,c2f,rdnw,
        msft,msfu,msfv,
        1,1,1,1,nz,ny,nx);

#if !WIDE
    // Original advection kernels accumulate into these.
    if(U) ru_t[iu]=0.f;
    if(V) rv_t[iv]=0.f;
    if(C) rw_t[idx]=0.f;
    if(M) th[idx]=0.f;
#endif

    if(!C) return;

    if(!k) mu[r]=0.f;

    // This is the existing glue_total_theta expression.
    // theta aliases the still-dead acoustic_c2a workspace.
    if(M) theta[idx]=add_ftz(thb[idx],thp[idx]);

    // The original geopotential kernel enumerates levels
    // 1 through nz with tid=(k-1)*st+r.
    float tp=0.f;

    if(k) {
        slow_geopotential(
            idx-st,&tp,ww,w,u,v,php,phb,mup,mub2d,
            rdnw,fnm,fnp,c1f,c2f,cfn,cfn1,
            msft,msfu,msfv,qx,qy,
            1,1,1,2,5,1,1,nz,ny,nx);
    }

    ph[idx]=inner(tp,i,j,nx,ny,d);
}

#else

extern "C" __global__
void __launch_bounds__(256,4) stage_b(
    WR ru_t, WR rv_t, WR rw_t, WR th,
    RIN ww, RIN w, RIN mup, RIN mub2d,
    RIN c1f, RIN c2f, RIN rdnw,
    float dt, float onset, float crit,
    int damp, int d, int do_w
#if WIDE
    ,RIN theta, RIN ru, RIN rv,
    RIN u, RIN v, RIN mut,
    RIN msft, RIN msfu, RIN msfv,
    RIN f, RIN e, RIN sina, RIN cosa,
    RIN fzm, RIN fzp,
    float rdx, float rdy,
    RIN pu, RIN pv, RIN pt,
    RIN fu, RIN fv, RIN fw, RIN ft, RIN hd,
    RIN p, RIN pb, RIN al, RIN alt,
    RIN php, RIN phb,
    RIN c1h, RIN c2h,
    float cf1, float cf2, float cf3,
    int top_lid, float cfn, float cfn1,
    WR cqu, WR cqv, WR cqw,
    RIN qv, RIN qc, RIN qr,
    RIN qi, RIN qs, RIN qg, RIN qh,
    RIN rdn, int mode, int has_msf, int vorder, int scamode
#endif
    )
{
    CELL

#if WIDE

    // Fused calc_cq + interior slow_buoyancy BEFORE advection so u, v, w, ru, rv
    // stay L1-resident from advection straight into rotation/PGF, while qv..qh
    // are read once for cqu, cqv, cqw, and buoyancy, and cqu/cqv stay in registers.
    float cqu_reg = 1.0f, cqv_reg = 1.0f, buoy_reg = 0.0f;
    {
        int tx = threadIdx.x;
        float v0=0.f, c0=0.f, r0=0.f, i0=0.f, s0=0.f, g0=0.f, h0=0.f;
        int ia = (i == nx) ? 0 : i;
        int ja = (j == ny) ? 0 : j;
        if (k < nz && i <= nx && j <= ny) {
            int a = k * st + ja * nx + ia;
            v0 = qv[a]; c0 = qc[a]; r0 = qr[a]; i0 = qi[a]; s0 = qs[a]; g0 = qg[a];
            if (mode == 3) h0 = qh[a];
        }
        float vl = __shfl_up_sync(0xffffffffu, v0, 1);
        float cl = __shfl_up_sync(0xffffffffu, c0, 1);
        float rl = __shfl_up_sync(0xffffffffu, r0, 1);
        float il = __shfl_up_sync(0xffffffffu, i0, 1);
        float sl = __shfl_up_sync(0xffffffffu, s0, 1);
        float gl = __shfl_up_sync(0xffffffffu, g0, 1);
        float hl = __shfl_up_sync(0xffffffffu, h0, 1);
        if (U) {
            if (tx == 0) {
                int ib = (i == 0) ? nx - 1 : i - 1;
                int b = k * st + j * nx + ib;
                vl = qv[b]; cl = qc[b]; rl = qr[b]; il = qi[b]; sl = qs[b]; gl = qg[b];
                if (mode == 3) hl = qh[b];
            }
            float q = 0.0f;
            q = cq_arn_add(q, v0); q = cq_arn_add(q, vl);
            q = cq_arn_add(q, c0); q = cq_arn_add(q, cl);
            q = cq_arn_add(q, r0); q = cq_arn_add(q, rl);
            q = cq_arn_add(q, i0); q = cq_arn_add(q, il);
            q = cq_arn_add(q, s0); q = cq_arn_add(q, sl);
            q = cq_arn_add(q, g0); q = cq_arn_add(q, gl);
            if (mode == 3) { q = cq_arn_add(q, h0); q = cq_arn_add(q, hl); }
            cqu_reg = cq_finish(q);
            cqu[iu] = cqu_reg;
        }
        if (V) {
            int jb = (j == 0) ? ny - 1 : j - 1;
            int b = k * st + jb * nx + i;
            float q = 0.0f;
            q = cq_arn_add(q, v0); q = cq_arn_add(q, qv[b]);
            q = cq_arn_add(q, c0); q = cq_arn_add(q, qc[b]);
            q = cq_arn_add(q, r0); q = cq_arn_add(q, qr[b]);
            q = cq_arn_add(q, i0); q = cq_arn_add(q, qi[b]);
            q = cq_arn_add(q, s0); q = cq_arn_add(q, qs[b]);
            q = cq_arn_add(q, g0); q = cq_arn_add(q, qg[b]);
            if (mode == 3) { q = cq_arn_add(q, h0); q = cq_arn_add(q, qh[b]); }
            cqv_reg = cq_finish(q);
            cqv[iv] = cqv_reg;
        }
        if (C) {
            if (k == 0 || k == nz) {
                cqw[idx] = 1.0f;
            } else {
                int bm = idx - st;
                float vm = qv[bm], cm = qc[bm], rm = qr[bm], im = qi[bm], sm = qs[bm], gm = qg[bm];
                float hm = (mode == 3) ? qh[bm] : 0.0f;
                float q = 0.0f;
                q = cq_arn_add(q, v0); q = cq_arn_add(q, vm);
                q = cq_arn_add(q, c0); q = cq_arn_add(q, cm);
                q = cq_arn_add(q, r0); q = cq_arn_add(q, rm);
                q = cq_arn_add(q, i0); q = cq_arn_add(q, im);
                q = cq_arn_add(q, s0); q = cq_arn_add(q, sm);
                q = cq_arn_add(q, g0); q = cq_arn_add(q, gm);
                if (mode == 3) { q = cq_arn_add(q, h0); q = cq_arn_add(q, hm); }
                cqw[idx] = cq_finish(q);
                float qt_hi = rn_add(rn_add(rn_add(rn_add(rn_add(v0, c0), r0), i0), s0), g0);
                float qt_lo = rn_add(rn_add(rn_add(rn_add(rn_add(vm, cm), rm), im), sm), gm);
                if (mode == 3) { qt_hi = rn_add(qt_hi, h0); qt_lo = rn_add(qt_lo, hm); }
                float cqw_b = rn_mul(0.5f, rn_add(qt_hi, qt_lo));
                float cq1 = rn_div(1.0f, rn_add(1.0f, cqw_b));
                float dp = rn_sub(pp_value(p, pb, k, r, st, 1), pp_value(p, pb, k - 1, r, st, 1));
                float term = rn_mul(rn_mul(cq1, rdn[k]), dp);
                term = rn_sub(term, rn_mul(c1f[k], mup[r]));
                float loading = rn_mul(cqw_b, cq1);
                float base_mass = rn_add(rn_mul(c1f[k], mub2d[r]), c2f[k]);
                term = rn_sub(term, rn_mul(loading, base_mass));
                buoy_reg = rn_div(rn_mul(G, term), msft[r]);
            }
        }
    }

    float z=word(0.f);
    float tt=z, tu=z, tv=z, tw=z;

    // Mandatory participation of every lane.
    // The original body contains __syncthreads and
    // __shfl_down_sync(0xffffffffu,...).
    A1::flux_div_scalar_shfl(
        theta,ru,rv,ww,&tt,
        theta,theta,theta,
        rdnw,fzm,fzp,c1h,c2h,
        msft,msft,msft,
        rdx,rdy,0.f,
        nz,ny,nx,has_msf,vorder,scamode,0,0);

    if(!U && !V && !C) return;

    if(M) {
        tt=word(tt);

        float mass=__fadd_rn(
            __fmul_rn(c1h[k],mut[r]),c2h[k]);

        float heat=__fdiv_rn(
            __fmul_rn(mass,hd[idx]),msft[r]);

        tt=__fadd_rn(
            __fadd_rn(
                __fadd_rn(tt,pt[idx]),heat),
            ft[idx]);

        th[idx]=inner(tt,i,j,nx,ny,d);
    }

    // U uses the reciprocal tier.
    A1::flux_div_u(
        u,ru,rv,ww,&tu,
        rdnw,fzm,fzp,msfu,
        rdx,rdy,nz,ny,nx,1,1,1,1,3);

    // V and W preserve the ordinary division tier.
    A0::flux_div_v(
        v,ru,rv,ww,&tv,
        rdnw,fzm,fzp,msfv,
        rdx,rdy,nz,ny,nx,1,1,1,1,3);

    A0::flux_div_w(
        w,ru,rv,ww,&tw,
        rdn,fzm,fzp,msft,
        rdx,rdy,nz,ny,nx,1,1,1,1,3);

    tu=word(tu);
    tv=word(tv);
    tw=word(tw);

    if(C && k) {
        if (k == nz) {
            slow_buoyancy(
                idx-st,&tw,
                p,pb,mup,mub2d,
                qv,qc,qr,qi,qs,qg,qh,
                rdn,rdnw,c1f,c2f,msft,
                mode,1,1,nz,ny,nx);
        } else {
            tw = rn_add(tw, buoy_reg);
        }
    }

    float du=0.f,dv=0.f,dw=0.f;

    if(M) {
        constexpr int boundary_x=1,boundary_y=1;
@ROTATION@
    }

    // First and last normal U faces have no PGF/rotation.
    if(U) {
        float x=__fadd_rn(
            __fadd_rn(
                i && i<nx ? du : tu,
                pu[iu]),
            fu[iu]);

        ru_t[iu]=inner(x,i,j,nxf,ny,d);
    }

    // First and last normal V faces have no PGF/rotation.
    if(V) {
        float x=__fadd_rn(
            __fadd_rn(
                j && j<ny ? dv : tv,
                pv[iv]),
            fv[iv]);

        rv_t[iv]=inner(x,i,j,nx,nyf,d);
    }

    if(!C) return;

    // Rotation is absent at both vertical endpoints.
    tw=__fadd_rn(
        k && k<nz ? tw+dw : tw,
        fw[idx]);

#else

    // Retain the existing compiled advection and mapped kernels.
    // Combine their final interior-zero corrections.
    if(U) {
        float a=ru_t[iu];
        change(ru_t+iu,a,inner(a,i,j,nxf,ny,d));
    }

    if(V) {
        float a=rv_t[iv];
        change(rv_t+iv,a,inner(a,i,j,nx,nyf,d));
    }

    if(M) {
        float a=th[idx];
        change(th+idx,a,inner(a,i,j,nx,ny,d));
    }

    if(!C || (!do_w && !(damp && k && k<nz)))
        return;

    float old=rw_t[idx];
    float tw=old;

#endif

    if(damp && k && k<nz) {
        w_damp(
            idx-st,&tw,ww,w,mup,mub2d,
            c1f,c2f,rdnw,dt,onset,crit,
            nz,ny,nx);
    }

    if(do_w)
        tw=inner(tw,i,j,nx,ny,d);

#if WIDE
    rw_t[idx]=tw;
#else
    change(rw_t+idx,old,tw);
#endif
}

#endif
"""


# Fused Stage C (small_step_finish + next-stage EOS + next-stage couple_momentum_faces)
_AUX_STAGE_C_CUDA = r"""
#define RIN const float* __restrict__
#define WR float* __restrict__

extern "C" __global__
void __launch_bounds__(256, 6) stage_c_uv(
    WR u, WR v, WR ru, WR rv,
    RIN mup, RIN u_pp, RIN v_pp, RIN mu_pp,
    RIN mub2d, RIN c1h, RIN c2h, RIN msfu, RIN msfv,
    int nz, int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k >= nz) return;
    const int nxf = nx + 1, nyf = ny + 1;
    float c1hk = c1h[k], c2hk = c2h[k];
    if (j < ny) {
        int ia = i < nx ? i : nx - 1;
        int ib = i > 0 ? i - 1 : 0;
        int ca = j * nx + ia, cb = j * nx + ib;
        float muba = mub2d[ca], mupa = mup[ca], mppa = mu_pp[ca];
        float mubb = mub2d[cb], mupb = mup[cb], mppb = mu_pp[cb];
        float sa = __fadd_rn(muba, mupa), sb = __fadd_rn(mubb, mupb);
        float mus_u = __fmul_rn(0.5f, __fadd_rn(sa, sb));
        float mun_u = __fmul_rn(0.5f, __fadd_rn(__fadd_rn(sa, mppa), __fadd_rn(sb, mppb)));
        float msfu_u = msfu[j * nxf + i];
        int uix = (k * ny + j) * nxf + i;
        float cs = __fadd_rn(__fmul_rn(c1hk, mus_u), c2hk);
        float cn = __fadd_rn(__fmul_rn(c1hk, mun_u), c2hk);
        float unew = __fdiv_rn(__fadd_rn(__fmul_rn(cs, u[uix]), __fmul_rn(u_pp[uix], msfu_u)), cn);
        u[uix] = unew;
        float ra = __fadd_rn(muba, __fadd_rn(mupa, mppa));
        float rb = __fadd_rn(mubb, __fadd_rn(mupb, mppb));
        float mass_u = (i == 0) ? ra : (i == nx ? rb : __fmul_rn(0.5f, __fadd_rn(ra, rb)));
        ru[uix] = __fdiv_rn(__fmul_rn(__fadd_rn(__fmul_rn(c1hk, mass_u), c2hk), unew), msfu_u);
    }
    if (i < nx) {
        int ja = j < ny ? j : ny - 1;
        int jb = j > 0 ? j - 1 : 0;
        int ca = ja * nx + i, cb = jb * nx + i;
        float muba = mub2d[ca], mupa = mup[ca], mppa = mu_pp[ca];
        float mubb = mub2d[cb], mupb = mup[cb], mppb = mu_pp[cb];
        float sa = __fadd_rn(muba, mupa), sb = __fadd_rn(mubb, mupb);
        float mus_v = __fmul_rn(0.5f, __fadd_rn(sa, sb));
        float mun_v = __fmul_rn(0.5f, __fadd_rn(__fadd_rn(sa, mppa), __fadd_rn(sb, mppb)));
        float msfv_v = msfv[j * nx + i];
        int vix = (k * nyf + j) * nx + i;
        float cs = __fadd_rn(__fmul_rn(c1hk, mus_v), c2hk);
        float cn = __fadd_rn(__fmul_rn(c1hk, mun_v), c2hk);
        float vnew = __fdiv_rn(__fadd_rn(__fmul_rn(cs, v[vix]), __fmul_rn(v_pp[vix], msfv_v)), cn);
        v[vix] = vnew;
        float ra = __fadd_rn(muba, __fadd_rn(mupa, mppa));
        float rb = __fadd_rn(mubb, __fadd_rn(mupb, mppb));
        float mass_v = (j == 0) ? ra : (j == ny ? rb : __fmul_rn(0.5f, __fadd_rn(ra, rb)));
        rv[vix] = __fdiv_rn(__fmul_rn(__fadd_rn(__fmul_rn(c1hk, mass_v), c2hk), vnew), msfv_v);
    }
}

extern "C" __global__
void __launch_bounds__(256, 4) stage_c_mass_col(
    WR w, WR thp, WR php, WR p, WR al, WR alt,
    RIN mup, RIN w_pp, RIN th_pp, RIN ph_pp, RIN mu_pp,
    RIN mub2d, RIN thb, RIN phb, RIN dphbr, RIN alb,
    RIN rdnw, RIN c1h, RIN c2h, RIN c1f, RIN c2f,
    RIN c3h, RIN c4h, RIN c3f, RIN c4f, RIN dc3f, RIN dc4f,
    RIN msft, float p_top, int hypso, int nz, int ny, int nx)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int st = ny * nx;
    if (col >= st) return;
    float mub_c = mub2d[col], mup_c = mup[col], mpp_c = mu_pp[col];
    float mus_c = __fadd_rn(mub_c, mup_c);
    float mun_c = __fadd_rn(mus_c, mpp_c);
    float mu_eos = __fadd_rn(mub_c, __fadd_rn(mup_c, mpp_c));
    float msft_c = msft[col];
    float php_cur = __fadd_rn(php[col], ph_pp[col]);
    php[col] = php_cur;
    float phb_cur = phb[col];
    int f = col;
    for (int k = 0; k < nz; ++k) {
        int fn = f + st;
        float c1fk = c1f[k], c2fk = c2f[k];
        w[f] = __fdiv_rn(
            __fadd_rn(__fmul_rn(__fadd_rn(__fmul_rn(c1fk, mus_c), c2fk), w[f]),
                      __fmul_rn(w_pp[f], msft_c)),
            __fadd_rn(__fmul_rn(c1fk, mun_c), c2fk));
        float php_next = __fadd_rn(php[fn], ph_pp[fn]);
        php[fn] = php_next;
        float c1hk = c1h[k], c2hk = c2h[k];
        float cs = __fadd_rn(__fmul_rn(c1hk, mus_c), c2hk);
        float cn = __fadd_rn(__fmul_rn(c1hk, mun_c), c2hk);
        float thb_k = thb[f];
        float num = __fadd_rn(__fmul_rn(cs, __fadd_rn(thb_k, thp[f])), th_pp[f]);
        float thp_new = __fsub_rn(__fdiv_rn(num, cn), thb_k);
        thp[f] = thp_new;

        float phb_next = phb[fn];
        float dphb = (phb_next - phb_cur) + dphbr[f];
        float dph = dphb + (php_next - php_cur);
        float alb_v = alb[f];
        float a, ap;
        if (hypso == 2) {
            float pfu = c3f[k + 1] * mu_eos + c4f[k + 1] + p_top;
            float dpf = dc3f[k] * mu_eos + dc4f[k];
            float phm = c3h[k] * mu_eos + c4h[k] + p_top;
            ap = dph / (phm * log1pf(dpf / pfu)) - alb_v;
            a = ap + alb_v;
        } else {
            a = -dph * rdnw[k] / (c1hk * mu_eos + c2hk);
            ap = a - alb_v;
        }
        alt[f] = a;
        al[f] = ap;
        float x = (287.0f * (thb_k + thp_new)) / (100000.0f * a);
        p[f] = 100000.0f * (x * exp2f(0.4f * __log2f(x)));
        phb_cur = phb_next;
        php_cur = php_next;
        f = fn;
    }
    float c1fk = c1f[nz], c2fk = c2f[nz];
    w[f] = __fdiv_rn(
        __fadd_rn(__fmul_rn(__fadd_rn(__fmul_rn(c1fk, mus_c), c2fk), w[f]),
                  __fmul_rn(w_pp[f], msft_c)),
        __fadd_rn(__fmul_rn(c1fk, mun_c), c2fk));
}
"""

_ORDERED = (
    "-std=c++17",
    "--ftz=false",
    "--fmad=false",
    "--prec-div=true",
    "-DGPUWM_BLOCK_EDGES_NO_CONTRACTION=1",
)


def _allowed():
    from gpuwm.core import regional_speed as rs

    return (
        rs.fast_defaults_active()
        and rs._mode_now() == "fast"
        and not rs.wrf_exact_requested()
        and not rs._adjoint_attached()
    )


def _aux_kernels():
    import cupy as cp
    from gpuwm.core import kernels, dycore_fast as df

    dev = int(cp.cuda.Device().id)
    with _lock:
        if dev in _aux_images:
            return _aux_images[dev]
        stream = cp.cuda.get_current_stream()
        if stream.ptr and stream.is_capturing():
            return None
        mod_c = kernels._load_module_preserving_subnormals(
            'rk_stage_c_aux', _AUX_STAGE_C_CUDA, df.FAST_UNIT_OPTIONS)
        _aux_images[dev] = (
            mod_c.get_function('stage_c_uv'),
            mod_c.get_function('stage_c_mass_col'),
        )
        return _aux_images[dev]


def holds_orders(wide, orders):
    """Whether the stage has these vertical orders. The safe stage launches the mapped transport, which holds order 3."""
    return set(orders) <= {3, 5} if wide else tuple(orders) == (3, 3)


def stage_tag(shape, mode, orders=(3, 3)):
    """The name of a domain's stage units, for the run and for what is compiled ahead."""
    return (f'rk_stage_r3_{mode}_' + '_'.join(map(str, shape))
            + ('' if tuple(orders) == (3, 3) else '_v{}{}'.format(*orders)))


def load(shape, wide, first, orders=(3, 3)):
    """Stage a or b. Its text names the size and the orders (moving_compile builds it ahead)."""
    from gpuwm.core import kernels, dycore_fast as df

    name = 'stage_a' if first else 'stage_b'
    # The first kernel moves nothing: one text for all orders.
    its = (3, 3) if first else orders
    mod = kernels._load_module_preserving_subnormals(
        stage_tag(shape, 'wide' if wide else 'safe', its) + '_' + name,
        source(shape, wide, first, its),
        _ORDERED if first else df.FAST_UNIT_OPTIONS)
    return mod.get_function(name)


def prewarm(shape, wide=False, orders=(3, 3)):
    if not _allowed():
        return None

    import cupy as cp
    from gpuwm.core import kernels, lbc_nest_units as lu

    key = (
        int(cp.cuda.Device().id),
        tuple(shape), bool(wide), tuple(orders))

    with _lock:
        if key in _images:
            return _images[key]

        stream = cp.cuda.get_current_stream()

        if stream.ptr and stream.is_capturing():
            return None

        if cp.cuda.Device().compute_capability != "120":
            return None

        a, b = load(shape, wide, True), load(shape, wide, False, orders)

        strip = lu.get_kernel(
            'state_specified_relaxation_one_pass', rk_stage=True)

        kernels.get_kernel(
            'lbc_state',
            'state_specified_relaxation',
            (1, *shape[1:]))

        _aux_kernels()

        _images[key] = a, b, strip

        return _images[key]


def _tail(s, cfg, stage, strip):
    import numpy as np
    from gpuwm.ingest import lateral_bc as l

    if stage == 0:
        l.lateral_outflow.new_step(s)

    di, kw, weights = l._relaxation_context(s, cfg)
    mask = l._relax_side_mask(s.lateral_boundaries)

    rows = [
        ('u',     0, s.ru_t,  s.u0),
        ('v',     1, s.rv_t,  s.v0),
        ('theta', 2, s.rth_t, s.thp0),
        ('phi',   3, s.rph_t, s.php0),
    ]

    if cfg.nested or l.specified_relaxes_w(cfg):
        if 'w' not in di.fields:
            raise RuntimeError(
                "relax_w = true needs a w boundary table, and this "
                "domain's lateral forcing carries none (its source "
                "supplies no vertical velocity).  Set relax_w = false "
                "for this forcing, or force the domain from parent "
                "history, which carries W.")
        rows.append(('w', 6, s.rw_t, s.w0))

    for name, kind, t, src in rows:
        z, y, x = t.shape
        field = di.fields[name]
        width = field.west.value.shape[-1]

        if width < cfg.spec_zone + cfg.relax_zone:
            raise ValueError(
                "boundary width is smaller than "
                "spec_zone + relax_zone")

        l._validate_relaxation_window(
            y, x, cfg.relax_zone, mask, name)

        n = l._perimeter_count(y, x, cfg.relax_zone)

        sides = tuple(
            a
            for side in (
                field.west, field.east,
                field.south, field.north)
            for a in (side.value, side.tendency))

        args = (
            t, t, s.mub2d, s.mup0,
            s.u0 if kind == 0 else s.u,
            s.v0 if kind == 1 else s.v,
            s.w0 if kind == 6 else s.w,
            s.thp0 if kind == 2 else s.thp,
            s.thb,
            s.php0 if kind == 3 else s.php,
            src,
            s.c1h, s.c2h, s.c1f, s.c2f,
            s.msft, s.msfu, s.msfv,
            *sides, *weights,
            np.float32(kw['dtbc']),
            *map(np.int32, (
                width, cfg.spec_zone, cfg.relax_zone,
                1, 2, 0,
                kind in (2, 3),
                1, 1, kind,
                z, y, x, n, mask)),
        )

        strip(
            ((n*z + l._THREADS - 1)//l._THREADS,),
            (l._THREADS,),
            args)

    # The mass boundary and the heat of its mass, as the unfused stage launches them.
    l.apply_column_mass_boundary(s, cfg, stage, di, kw, weights)


def stage_mode():
    """The word GPUWM_RK_STAGE_FUSED chooses, for the run and for the early compile of its kernels."""
    mode = os.environ.get('GPUWM_RK_STAGE_FUSED', '').strip().lower()
    return 'wide' if mode in ('', '1', 'true', 'yes', 'on') else mode


def prepare(s, cfg, phys):
    mode = stage_mode()

    if (mode not in ('safe', 'wide') or not _allowed()
            or not getattr(cfg, 'use_theta_m', False)):
        return None

    import numpy as np
    import cupy as cp

    from gpuwm.core import (
        advection,
        arwen_plus,
        arwen_plus_advection as aa,
        arwen_plus_rk3_slow as slow_rk3,
        diagnostics as diag,
        dycore as dy,
        dycore_fast,
        ieva,
        regional_speed as rs,
        rk3_graph,
        rk_increments as inc,
    )

    from gpuwm.ingest import lateral_bc as l

    wide = mode == 'wide'
    orders = advection.vertical_orders(cfg)
    z, y, x = shape = s.p.shape

    if (
        cfg.rk_ord != 3
        or shape != (cfg.nz, cfg.ny, cfg.nx)
        or cfg.dt <= 0
        or cfg.open_x or cfg.open_y
        or not (cfg.specified or cfg.nested)
        or not (3 <= z < 65535
                and min(y, x) >= 7
                and y <= 4*65535-1)
        or (z+1)*(y+1)*(x+1) >= 2**30
        or not (
            # A and B only test the distance to the interior. The tail
            # tiles that distance or falls back to the frame walker.
            1 <= cfg.spec_zone <= cfg.relax_zone
            and min(y, x) > 2*cfg.relax_zone)
        or not getattr(cfg, 'moist_cq', True)
        or s.qv is None
        or getattr(s, '_registered_mass_slots', ())
        or s.lateral_boundaries is None
        or getattr(s, '_lateral_boundary_device', None) is None
        or (
            (getattr(s, 'qh', None) is not None)
            != (cfg.mp_physics == 18))
        or not dy._can_join_dry_increments(s, cfg, phys)
        or not dy._can_defer_momentum(s, cfg)
        or not arwen_plus.moist_part(
            'ARWEN_PLUS_ADVECTION', cfg)
        or not arwen_plus.on('ARWEN_PLUS_ACOUSTIC')
        or not dycore_fast.advection_enabled()
        or (cfg.h_sca_adv_order, cfg.h_mom_adv_order)
            != (5, 5)
        or not holds_orders(wide, orders)
        or advection.integrating_backward()
        or getattr(cfg, 'momentum_adv_opt', 1) == 3
        or dy._theta_weno(cfg)
        or ieva.enabled(cfg)
        or rk3_graph.is_capturing()
        or rk3_graph.enabled()
        or not l.fused_relaxation_enabled()
        or l._inflow_only_theta(s, cfg)
        or getattr(s, 'rthften', None) is not None
    ):
        return None

    image = prewarm(shape, wide, orders)

    if image is None:
        return None

    a, b, strip = image

    U = (z, y, x+1)
    V = (z, y+1, x)
    W = (z+1, y, x)
    H = (y, x)

    scratch = (
        ('rk_ru', U),
        ('rk_rv', V),
        ('rk_ww', W),
        ('acoustic_cqu', U),
        ('acoustic_cqv', V),
        ('acoustic_cqw', W),
        ('acoustic_c2a', shape),
        ('smag_ru', U),
        ('smag_rv', V),
        ('smag_rw', W),
        ('smag_rth', shape),
    )

    stream = cp.cuda.get_current_stream()

    if stream.ptr and stream.is_capturing() and any(
            s.existing_scratch(n) is None
            for n, _ in scratch):
        return None

    tmp = {
        n: s.scratch(sh, n)
        for n, sh in scratch
    }

    theta = tmp['acoustic_c2a']

    fixed = tuple(
        tmp[n] for n, _ in scratch[-4:])

    qh = s.qh if cfg.mp_physics == 18 else s.p

    def fields(names):
        return tuple(
            getattr(s, name, None)
            for name in names.split())

    groups = [
        (U, fields('u u0 u_pp ru_t') + (phys.ru,)),
        (V, fields('v v0 v_pp rv_t') + (phys.rv,)),

        (W, fields(
            'w w0 php php0 phb rw_t rph_t w_pp ph_pp')),

        (H, fields(
            'mup mup0 mub2d rmu_t mu_pp '
            'msft f e sina cosa')),

        (shape, fields(
            'p pb al alt thp thp0 thb '
            'th_pp al_pp p_pp p_pp_old rth_t '
            'qv qc qr qi qs qg h_diabatic')
            + (phys.rtheta, qh)),

        ((z,), fields('rdn rdnw c1h c2h fnm fnp')),
        ((z+1,), fields('c1f c2f')),
        (U[1:], (s.msfu,)),
        (V[1:], (s.msfv,)),
    ]

    groups += [
        (sh, (tmp[n],))
        for n, sh in scratch]

    dev = int(cp.cuda.Device().id)

    if any(
        not inc._dense(t, sh)
        or t.device.id != dev
        for sh, row in groups
        for t in row
    ):
        return None

    outputs = fields(
        'ru_t rv_t rw_t rth_t rph_t rmu_t '
        'u_pp v_pp w_pp th_pp ph_pp mu_pp '
        'al_pp p_pp p_pp_old') + (theta,)
    if wide:
        outputs += (tmp['acoustic_cqu'], tmp['acoustic_cqv'], tmp['acoustic_cqw'])

    writes = {id(t) for t in outputs}

    ranges = sorted(
        (t.data.ptr,
         t.data.ptr + t.nbytes,
         id(t) in writes)
        for _, row in groups
        for t in row)

    end = written = 0

    for lo, hi, out in ranges:
        if lo < (end if out else written):
            return None
        end = max(end, hi)
        if out:
            written = hi

    I, F = np.int32, np.float32
    d = I(cfg.relax_zone)

    dx = 1.0 / cfg.dx
    dyinv = 1.0 / cfg.dy

    do_w = I(cfg.nested or l.specified_relaxes_w(cfg))

    first = (
        s.ru_t, s.rv_t, s.rw_t,
        s.rth_t, s.rph_t, s.rmu_t,
        theta,
        s.thb, s.thp, tmp['rk_ww'],
        s.w, s.u, s.v,
        s.php, s.phb,
        s.mup, s.mub2d,
        s.rdnw, s.fnm, s.fnp,
        s.c1f, s.c2f,
        s.cfn, s.cfn1,
        s.msft, s.msfu, s.msfv,
        F(.25*dx), F(.25*dyinv), d,
        s.u_pp, s.v_pp, s.w_pp,
        s.th_pp, s.ph_pp,
        s.mu_pp, s.al_pp,
        s.p_pp, s.p_pp_old,
        s.u0, s.v0, s.w0,
        s.thp0, s.php0,
        s.p, s.alt, s.mup0,
        s.c1h, s.c2h,
    )

    second = (
        s.ru_t, s.rv_t, s.rw_t, s.rth_t,
        tmp['rk_ww'],
        s.w, s.mup, s.mub2d,
        s.c1f, s.c2f, s.rdnw,
        F(cfg.dt),
        F(dy.w_damp_onset(cfg)),
        F(cfg.w_crit_cfl),
        I(cfg.w_damping == 1),
        d, do_w,
    )

    grid_a = _stage_grid(shape, wide, 4)
    grid_b = _stage_grid(shape, wide, 8)
    cq_tuple = (tmp['acoustic_cqu'], tmp['acoustic_cqv'], tmp['acoustic_cqw'], True)

    aux = _aux_kernels()
    finish_next_fn = None
    if aux is not None:
        k_c_uv, k_c_ms = aux
        can_stage_c = (
            wide
            and y < 65535  # one grid row per v face, including the closing face
            and dycore_fast.slow_enabled()
            and not diag.DIAGNOSTICS_ENABLED
            and arwen_plus.on("ARWEN_PLUS_RK3_SLOW", cfg)
            and rs.stage_face_flux_enabled()
            and getattr(s, "use_theta_m", 0) == 1
            and cfg.hypsometric_opt in (1, 2)
            and (cfg.hypsometric_opt != 2 or s.p_top is not None)
            and s.thb.ndim == 3
            and all(
                inc._dense(arr, sh) and arr.device.id == dev
                for arr, sh in (
                    (s.dphb_resid, shape), (s.alb, shape),
                    (s.c3h, (z,)), (s.c4h, (z,)),
                    (s.c3f, (z + 1,)), (s.c4f, (z + 1,)),
                    (s.dc3f, (z,)), (s.dc4f, (z,)),
                )
            )
        )
        if can_stage_c:
            k_mup = slow_rk3.get_kernel("arwen_plus_small_step_finish_mup_2d")
            st = y * x
            uv_grid = ((x + 256) // 256, y + 1, z)
            ms_grid = ((st + 255) // 256,)
            c_uv_args = (
                s.u, s.v, tmp['rk_ru'], tmp['rk_rv'],
                s.mup, s.u_pp, s.v_pp, s.mu_pp,
                s.mub2d, s.c1h, s.c2h, s.msfu, s.msfv,
                I(z), I(y), I(x),
            )
            c_ms_args = (
                s.w, s.thp, s.php, s.p, s.al, s.alt,
                s.mup, s.w_pp, s.th_pp, s.ph_pp, s.mu_pp,
                s.mub2d, s.thb, s.phb, s.dphb_resid, s.alb,
                s.rdnw, s.c1h, s.c2h, s.c1f, s.c2f,
                s.c3h, s.c4h, s.c3f, s.c4f, s.dc3f, s.dc4f,
                s.msft, F(0.0 if s.p_top is None else s.p_top),
                I(cfg.hypsometric_opt), I(z), I(y), I(x),
            )
            c_mup_args = (s.mup, s.mu_pp, np.uint64(st))

            def finish_next_fn():
                k_c_uv(uv_grid, (256, 1, 1), c_uv_args)
                k_c_ms(ms_grid, (256,), c_ms_args)
                k_mup(ms_grid, (256,), c_mup_args)

    def launch(ru, rv, ww, cq, stage):
        if not cq[3] or ww.data.ptr != tmp['rk_ww'].data.ptr:
            raise RuntimeError("RK operand changed")

        a(
            grid_a,
            (32, 4, 1),
            first)

        args = second

        if wide:
            args += (
                theta, ru, rv,
                s.u, s.v, s.total_mu(),
                s.msft, s.msfu, s.msfv,
                s.f, s.e, s.sina, s.cosa,
                s.fnm, s.fnp,
                F(dx), F(dyinv),

                phys.ru, phys.rv, phys.rtheta,
                *fixed, s.h_diabatic,

                s.p, s.pb, s.al, s.alt,
                s.php, s.phb,
                s.c1h, s.c2h,
                s.cf1, s.cf2, s.cf3,
                I(cfg.top_lid),
                s.cfn, s.cfn1,

                cq[0], cq[1], cq[2],
                s.qv, s.qc, s.qr,
                s.qi, s.qs, s.qg, qh,
                s.rdn,
                I(3 if cfg.mp_physics == 18 else 2),
                I(1), I(orders[0]), I(0),
            )

        else:
            accepted = aa.launch_moist(
                s, cfg, theta,
                ru, rv, ww,
                3, 3, False)

            if not accepted:
                raise RuntimeError(
                    "RK advection eligibility changed")

            dy._launch_slow_buoyancy(s, cfg)

            inc.launch_mapped(
                s, cfg, phys, ru, rv, cq)

        b(
            grid_b,
            (32, 8, 1),
            args)

        dy.record_wrf_vertical_cfl(s, cfg, ww)

        _tail(s, cfg, stage, strip)

    launch.fuses_cq = wide
    launch.cq = cq_tuple
    launch.ru_rv = (tmp['rk_ru'], tmp['rk_rv'])
    launch.finish_next = finish_next_fn
    return launch
