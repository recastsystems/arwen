"""The explicit Runge-Kutta stage of potential temperature in three launches.

``gpuwm.core.rk_stage_fused`` does this for moist theta (``use_theta_m = 1``).  This one is for the other coordinate, the
one ``gpuwm domain`` and the HRRR suites write (``use_theta_m = 0``), with third- or fifth-order vertical advection.  With
``zadvect_implicit = 1`` it takes the stages before the last; the last one solves columns and keeps the ordinary launches.

What a stage launched one after another, eight or nine times over the whole domain, and wrote back in between:

* ``dry_stage_seed``: the acoustic seed, total theta and the geopotential's forcing;
* ``dry_stage_uv``: the water loading ``cqu``, ``cqv``, ``cqw``, and for u and v the held rates, advection, pressure
  gradient, rotation and curvature;
* ``dry_stage_thw``: for theta and w the held rates, advection, buoyancy, rotation and curvature.

A column is walked upwards in pieces, so a value read for one level serves the next.  Every sum is formed in the order of
the ordinary launches (held rates, then advection, then the slow forcing), so every word stays what it was.  The advection
stencils are ``arwen_plus_advection``'s own text.  ``GPUWM_RK_STAGE_FUSED=0`` turns both fused stages off.
"""
from __future__ import annotations

import numpy as np

from gpuwm.core.settled import by_card

#: A column of 49 levels is walked in this many pieces, one block each.
PIECES = 7

_LEVELS = r"""
#define DRY_PIECE \
    int tx = threadIdx.x, ty = threadIdx.y; \
    int i = blockIdx.x * 32 + tx, j = blockIdx.y * 8 + ty; \
    int chunk = (nz + pieces - 1) / pieces; \
    int k0 = blockIdx.z * chunk, k1 = min(nz, k0 + chunk); \
    if (k0 >= nz) return; \
    const int st = ny * nx, nxs = nx + 1, nys = ny + 1, col = j * nx + i; \
    const bool in_x = i < nx, in_y = j < ny, active = in_x && in_y;

// A number whose sums and products each round by themselves.  The advection's unit contracts them and the slow
// forcing's does not, so in one unit the slow forcing is written in this type.
struct Each {
    real v;
    Each() = default;
    __device__ __forceinline__ Each(real a) : v(a) {}
};
__device__ __forceinline__ Each operator+(Each a, Each b) { return __fadd_rn(a.v, b.v); }
__device__ __forceinline__ Each operator-(Each a, Each b) { return __fsub_rn(a.v, b.v); }
__device__ __forceinline__ Each operator*(Each a, Each b) { return __fmul_rn(a.v, b.v); }
__device__ __forceinline__ Each operator/(Each a, Each b) { return __fdiv_rn(a.v, b.v); }
__device__ __forceinline__ Each operator-(Each a) { return -a.v; }

// The relaxation of the frame adds a zero to every word inside it; only a negative zero changes.
__device__ __forceinline__
real dry_inner(real a, int i, int j, int x, int y, int width) {
    if (i < width || j < width || i >= x - width || j >= y - width) return a;
    real b;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(b) : "f"(a), "f"(0.0f));
    return b;
}
"""

_SEED = r"""
extern "C" __global__
void dry_stage_seed(
    real* __restrict__ rph_t, real* __restrict__ rmu_t, real* __restrict__ theta,
    real* __restrict__ u_pp, real* __restrict__ v_pp,
    real* __restrict__ w_pp, real* __restrict__ th_pp, real* __restrict__ ph_pp,
    real* __restrict__ mu_pp, real* __restrict__ al_pp,
    real* __restrict__ p_pp, real* __restrict__ p_pp_old,
    const real* __restrict__ u0, const real* __restrict__ v0,
    const real* __restrict__ u,  const real* __restrict__ v,
    const real* __restrict__ w0, const real* __restrict__ w,
    const real* __restrict__ thp0, const real* __restrict__ thp,
    const real* __restrict__ php0, const real* __restrict__ php,
    const real* __restrict__ p, const real* __restrict__ alt,
    const real* __restrict__ mup0, const real* __restrict__ mup,
    const real* __restrict__ mub2d, const real* __restrict__ thb,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ c1f, const real* __restrict__ c2f,
    const real* __restrict__ rdnw,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ ww, const real* __restrict__ phb,
    const real* __restrict__ fnm, const real* __restrict__ fnp,
    real cfn, real cfn1, real quarter_rdx, real quarter_rdy,
    int has_msf, int base3d, int bx, int by, int specified, int order, int add_vertical, int overwrite,
    int first, int width, int nz, int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (first)
        small_step_zero_pp_3d_fast(u_pp, v_pp, w_pp, th_pp, ph_pp, mu_pp, al_pp, p_pp, p_pp_old, nz, ny, nx);
    else
        small_step_init_3d_fast(u_pp, v_pp, w_pp, th_pp, ph_pp, mu_pp, al_pp, p_pp, p_pp_old,
                                u0, v0, u, v, w0, w, thp0, thp, php0, php, p, alt, mup0, mup, mub2d, thb,
                                c1h, c2h, c1f, c2f, rdnw, msft, msfu, msfv, has_msf, base3d, bx, by, nz, ny, nx);
    if (i < nx && j < ny && k < nz) {
        size_t ix = ((size_t)k * ny + j) * nx + i;
        theta[ix] = thb[ix] + thp[ix];
        if (k == 0) rmu_t[ix] = 0.0f;
    }
    slow_geopotential_3d_fast(rph_t, ww, w, u, v, php, phb, mup, mub2d, rdnw, fnm, fnp, c1f, c2f, cfn, cfn1,
                              msft, msfu, msfv, quarter_rdx, quarter_rdy, has_msf, bx, by, specified, order, add_vertical, overwrite, width, base3d, nz, ny, nx);
}
"""

_UV = r"""
__device__ __forceinline__
real dry_cq_add(real a, real b) {
    real r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// 1/(1 + half the water on both sides) as the acoustic unit's calc_cq rounds it.
__device__ __forceinline__
real dry_cq(const real* a, const real* b) {
    real q = 0.0f, d, r;
    for (int n = 0; n < WATERS; ++n) { q = dry_cq_add(q, a[n]); q = dry_cq_add(q, b[n]); }
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(0.5f), "f"(q), "f"(1.0f));
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(1.0f), "f"(d));
    return r;
}

// The weight buoyancy gives the water where a scheme's w equation sums it by itself, not through cqw.
__device__ __forceinline__
Each dry_water(const real* q) {
    Each s = Each(q[0]) + q[1] + q[2];
    s = s + (Each(q[3]) + q[4] + q[5]);
#if WATERS == 7
    s = s + q[6];
#endif
    return s;
}

struct DryCell { Each phs, phh, pp, qt, alt, al, pb, vx, rw; };

extern "C" __global__ __launch_bounds__(256, 2)
void dry_stage_uv(
    real* __restrict__ ru_t, real* __restrict__ rv_t, real* __restrict__ rw_t,
    real* __restrict__ cqu, real* __restrict__ cqv, real* __restrict__ cqw,
    const real* __restrict__ fix_ru, const real* __restrict__ fix_rv,
    const real* __restrict__ u, const real* __restrict__ v, const real* __restrict__ w,
    const real* __restrict__ ru, const real* __restrict__ rv, const real* __restrict__ rw,
    const real* __restrict__ p, const real* __restrict__ pb,
    const real* __restrict__ al, const real* __restrict__ alt,
    const real* __restrict__ php, const real* __restrict__ phb,
    const real* __restrict__ qv, const real* __restrict__ qc, const real* __restrict__ qr,
    const real* __restrict__ qi, const real* __restrict__ qs, const real* __restrict__ qg,
    const real* __restrict__ qh,
    const real* __restrict__ mup, const real* __restrict__ mub2d,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ c1f, const real* __restrict__ c2f,
    const real* __restrict__ rdnw, const real* __restrict__ fnm, const real* __restrict__ fnp,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ f_arr, const real* __restrict__ e_arr,
    const real* __restrict__ sa_arr, const real* __restrict__ ca_arr,
    real cf1, real cf2, real cf3, real cfn, real cfn1,
    real rdx, real rdy, real half_rdx, real half_rdy,
    int has_msf, int top_lid, int has_fix, int own_water, int width, int nz, int ny, int nx, int pieces)
{
    __shared__ real sy[9][32];
    __shared__ real s_ru[9][33];
    __shared__ real s_rv[9][33];
    __shared__ real sc[9][9][32];
    DRY_PIECE
    const bool u_face = in_y && i <= nx, v_face = in_x && j <= ny;
    const bool u_on = active && i >= 1, v_on = active && j >= 1;
    const bool in_x_int = i >= 1 && i <= nx - 2, in_y_int = j >= 1 && j <= ny - 2;

    // What a column keeps for all its levels.
    const real mu_s = u_on && has_msf ? msfu[j * nxs + i] : 1.0f;
    const real mv_s = v_on && has_msf ? msfv[j * nx + i] : 1.0f;
    Each mup_A = 0.0f, mut_A = 0.0f, inv_A = 0.0f, dv_A = 0.0f, du_A = 0.0f, mut_L = 0.0f, mut_S = 0.0f;
    Each f_u = 0.0f, e_u = 0.0f, f_v = 0.0f, e_v = 0.0f;
    if (active) {
        mup_A = mup[col];
        mut_A = mub2d[col] + mup_A;
        inv_A = Each(1.0f) / msft[col];
        dv_A = Each(msfv[(j + 1) * nx + i]) - msfv[j * nx + i];
        du_A = Each(msfu[j * nxs + i + 1]) - msfu[j * nxs + i];
    }
    if (u_on) {
        const int l = col - 1;
        mut_L = Each(mub2d[l]) + mup[l];
        f_u = 0.5f * (Each(f_arr[col]) + f_arr[l]);
        e_u = 0.5f * (Each(e_arr[col]) + e_arr[l]) * (0.5f * (Each(ca_arr[col]) + ca_arr[l]));
    }
    if (v_on) {
        const int s = col - nx;
        mut_S = Each(mub2d[s]) + mup[s];
        f_v = 0.5f * (Each(f_arr[col]) + f_arr[s]);
        e_v = 0.5f * (Each(e_arr[col]) + e_arr[s]) * (0.5f * (Each(sa_arr[col]) + sa_arr[s]));
    }

    // The cell west of a block's first column and south of its first row, from memory.
    auto beside = [&](int jj, int ii, int k) -> DryCell {
        DryCell n;
        const int c = jj * nx + ii, a = k * st + c;
        const Each php0 = php[a], php1 = php[a + st];
        n.phs = php0 + php1;
        n.phh = 0.5f * ((php0 + php1) + (Each(phb[a]) + phb[a + st]));
        n.pb = pb[a];
        n.pp = p[a] - n.pb;
        n.alt = alt[a];
        n.al = al[a];
        auto pp_at = [&](int kk) -> Each { const int h = kk * st + c; return Each(p[h]) - pb[h]; };
        Each up, dn;
        if (k + 1 == nz) up = top_lid ? (cfn * n.pp + cfn1 * pp_at(nz - 2)) : 0.0f;
        else             up = fnm[k + 1] * pp_at(k + 1) + fnp[k + 1] * n.pp;
        if (k == 0) dn = cf1 * n.pp + cf2 * pp_at(1) + cf3 * pp_at(2);
        else        dn = fnm[k] * n.pp + fnp[k] * pp_at(k - 1);
        n.qt = rdnw[k] * (up - dn) - Each(c1h[k]) * mup[c];
        const Each mut_c = Each(mub2d[c]) + mup[c], inv_m = Each(1.0f) / msft[c];
        n.rw = ((c1f[k] * mut_c + c2f[k]) * w[a] + (c1f[k + 1] * mut_c + c2f[k + 1]) * w[a + st]) * inv_m;
        const int u0 = (k * ny + jj) * nxs + ii, v0 = (k * nys + jj) * nx + ii;
        const Each ub = 0.5f * (Each(u[u0]) + u[u0 + 1]), vb = 0.5f * (Each(v[v0]) + v[v0 + nx]);
        n.vx = ub * (Each(msfv[(jj + 1) * nx + ii]) - msfv[jj * nx + ii]) * rdy
             - vb * (Each(msfu[jj * nxs + ii + 1]) - msfu[jj * nxs + ii]) * rdx;
        return n;
    };
    auto water = [&](int a, real* q) {
        q[0] = qv[a]; q[1] = qc[a]; q[2] = qr[a]; q[3] = qi[a]; q[4] = qs[a]; q[5] = qg[a];
#if WATERS == 7
        q[6] = qh[a];
#endif
    };

    // What the level below leaves.
    Each php_lo = 0.0f, phb_lo = 0.0f, w_lo = 0.0f, pb_A = 0.0f, pp_A = 0.0f, pp_dn = 0.0f, dpn_dn = 0.0f;
    real q_dn[WATERS] = {0};
    real fz_u_prev = 0.0f, fz_v_prev = 0.0f;
    if (active) {
        const int a = k0 * st + col;
        php_lo = php[a]; phb_lo = phb[a]; w_lo = w[a];
        pb_A = pb[a]; pp_A = p[a] - pb_A;
        if (k0 > 0) {
            pp_dn = Each(p[a - st]) - pb[a - st];
            dpn_dn = fnm[k0] * pp_A + fnp[k0] * pp_dn;
            water(a - st, q_dn);
        }
    }

    for (int k = k0; k < k1; ++k) {
        const int ix = k * st + col;
        const real rdnw_k = rdnw[k], c1k = c1h[k], c2k = c2h[k];
        if (u_face) {
            s_ru[ty + 1][tx] = ru[(k * ny + j) * nxs + i];
            if (tx == 31 && i + 1 <= nx) s_ru[ty + 1][32] = ru[(k * ny + j) * nxs + i + 1];
            if (ty == 0) {
                int jm = max(0, j - 1);
                s_ru[0][tx] = ru[(k * ny + jm) * nxs + i];
                if (tx == 31 && i + 1 <= nx) s_ru[0][32] = ru[(k * ny + jm) * nxs + i + 1];
            }
        }
        if (v_face) {
            s_rv[ty][tx + 1] = rv[(k * nys + j) * nx + i];
            if (tx == 0) s_rv[ty][0] = rv[(k * nys + j) * nx + max(0, i - 1)];
            if (ty == 7 && j + 1 <= ny) {
                s_rv[8][tx + 1] = rv[(k * nys + j + 1) * nx + i];
                if (tx == 0) s_rv[8][0] = rv[(k * nys + j + 1) * nx + max(0, i - 1)];
            }
        }

        // The water loading of the three faces; the acoustic substeps read it too.
        real q_A[WATERS] = {0}, q_L[WATERS];
        real cqu_A = 1.0f, cqv_A = 1.0f;
        const int ja = j == ny ? 0 : j, ia = i == nx ? 0 : i;
        if (i <= nx && j <= ny) water((k * ny + ja) * nx + ia, q_A);
        for (int n = 0; n < WATERS; ++n) q_L[n] = __shfl_up_sync(0xffffffffu, q_A[n], 1);
        if (u_face) {
            if (tx == 0) water((k * ny + j) * nx + (i == 0 ? nx - 1 : i - 1), q_L);
            cqu_A = dry_cq(q_A, q_L);
            cqu[(k * ny + j) * nxs + i] = cqu_A;
        }
        if (v_face) {
            real q_S[WATERS];
            water((k * ny + (j == 0 ? ny - 1 : j - 1)) * nx + i, q_S);
            cqv_A = dry_cq(q_A, q_S);
            cqv[(k * nys + j) * nx + i] = cqv_A;
        }
        if (active) {
            cqw[ix] = k == 0 ? 1.0f : dry_cq(q_A, q_dn);
            // rw_t carries this weight to dry_stage_thw, which writes the tendency over it.
            if (own_water && k > 0) rw_t[ix] = (1.0f / (1.0f + 0.5f * (dry_water(q_A) + dry_water(q_dn)))).v;
        }
        for (int n = 0; n < WATERS; ++n) q_dn[n] = q_A[n];

        // The cell's own values for the pressure gradient and the rotation.
        DryCell A = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        Each pb_up = 0.0f, pp_up = 0.0f;
        if (active) {
            const Each php_hi = php[ix + st], phb_hi = phb[ix + st], w_hi = w[ix + st];
            A.phs = php_lo + php_hi;
            A.phh = 0.5f * ((php_lo + php_hi) + (phb_lo + phb_hi));
            A.pp = pp_A; A.pb = pb_A; A.alt = alt[ix]; A.al = al[ix];
            Each dpn_up;
            if (k + 1 == nz) {
                dpn_up = top_lid ? (cfn * pp_A + cfn1 * pp_dn) : 0.0f;
            } else {
                pb_up = pb[ix + st]; pp_up = p[ix + st] - pb_up;
                dpn_up = fnm[k + 1] * pp_up + fnp[k + 1] * pp_A;
            }
            if (k == 0) dpn_dn = cf1 * pp_A + cf2 * pp_up + cf3 * (Each(p[2 * st + col]) - pb[2 * st + col]);
            A.qt = rdnw_k * (dpn_up - dpn_dn) - c1k * mup_A;
            A.rw = ((c1f[k] * mut_A + c2f[k]) * w_lo + (c1f[k + 1] * mut_A + c2f[k + 1]) * w_hi) * inv_A;
            const int u0 = (k * ny + j) * nxs + i, v0 = (k * nys + j) * nx + i;
            const Each ub = 0.5f * (Each(u[u0]) + u[u0 + 1]), vb = 0.5f * (Each(v[v0]) + v[v0 + nx]);
            A.vx = ub * dv_A * rdy - vb * du_A * rdx;
            php_lo = php_hi; phb_lo = phb_hi; w_lo = w_hi;
            dpn_dn = dpn_up;
            sc[0][ty + 1][tx] = A.phs.v; sc[1][ty + 1][tx] = A.phh.v; sc[2][ty + 1][tx] = A.pp.v;
            sc[3][ty + 1][tx] = A.qt.v;  sc[4][ty + 1][tx] = A.alt.v; sc[5][ty + 1][tx] = A.al.v;
            sc[6][ty + 1][tx] = A.pb.v;  sc[7][ty + 1][tx] = A.vx.v;  sc[8][ty + 1][tx] = A.rw.v;
            if (ty == 0 && j > 0) {
                const DryCell S = beside(j - 1, i, k);
                sc[0][0][tx] = S.phs.v; sc[1][0][tx] = S.phh.v; sc[2][0][tx] = S.pp.v;
                sc[3][0][tx] = S.qt.v;  sc[4][0][tx] = S.alt.v; sc[5][0][tx] = S.al.v;
                sc[6][0][tx] = S.pb.v;  sc[7][0][tx] = S.vx.v;  sc[8][0][tx] = S.rw.v;
            }
        }
        __syncthreads();

        // The mass fluxes of the cell, of its west and of its south neighbour.
        const Each ru_A = Each(s_ru[ty + 1][tx]) + s_ru[ty + 1][tx + 1], ru_S = Each(s_ru[ty][tx]) + s_ru[ty][tx + 1];
        const Each rv_A = Each(s_rv[ty][tx + 1]) + s_rv[ty + 1][tx + 1], rv_L = Each(s_rv[ty][tx]) + s_rv[ty + 1][tx];

        DryCell L;
        L.phs = __shfl_up_sync(0xffffffffu, A.phs.v, 1); L.phh = __shfl_up_sync(0xffffffffu, A.phh.v, 1);
        L.pp = __shfl_up_sync(0xffffffffu, A.pp.v, 1);   L.qt = __shfl_up_sync(0xffffffffu, A.qt.v, 1);
        L.alt = __shfl_up_sync(0xffffffffu, A.alt.v, 1); L.al = __shfl_up_sync(0xffffffffu, A.al.v, 1);
        L.pb = __shfl_up_sync(0xffffffffu, A.pb.v, 1);   L.vx = __shfl_up_sync(0xffffffffu, A.vx.v, 1);
        L.rw = __shfl_up_sync(0xffffffffu, A.rw.v, 1);
        if (tx == 0 && u_on) L = beside(j, i - 1, k);

        // u: advection, then pressure gradient, rotation and curvature.
        real fx_r = 0.0f;
        if (active) {
            real velx = 0.5f * (s_ru[ty + 1][tx] + s_ru[ty + 1][tx + 1]);
            fx_r = u_xface_mass(u, velx, k, j, i, nx, ny);
        }
        real fx_l = __shfl_up_sync(0xffffffffu, fx_r, 1);
        if (tx == 0 && u_on) {
            real velx_l = 0.5f * (ru[(k * ny + j) * nxs + i - 1] + s_ru[ty + 1][0]);
            fx_l = u_xface_mass(u, velx_l, k, j, i - 1, nx, ny);
        }
        real fy_b = 0.0f;
        if (u_on && j >= 1) {
            real vely = 0.5f * (s_rv[ty][tx] + s_rv[ty][tx + 1]);
            fy_b = yface_open_s(u, vely, k, j, i, ny, ny, nxs);
        }
        sy[ty][tx] = fy_b;
        if (ty == 7) {
            real fy_t = 0.0f;
            if (u_on && j + 1 <= ny - 1) {
                real vely = 0.5f * (s_rv[8][tx] + s_rv[8][tx + 1]);
                fy_t = yface_open_s(u, vely, k, j + 1, i, ny, ny, nxs);
            }
            sy[8][tx] = fy_t;
        }
        __syncthreads();
        if (u_face) {
            const int out = (k * ny + j) * nxs + i;
            real t = has_fix ? fix_ru[out] : 0.0f;
            if (u_on) {
                real h = -(fx_r - fx_l) * rdx;
                if (in_y_int) h += -(sy[ty + 1][tx] - fy_b) * rdy;
                real fz0 = fz_u_prev;
                if (k == k0) {
                    real velz0 = 0.5f * (rw[ix - 1] + rw[ix]);
                    fz0 = zface_half_s(u, velz0, k, j, i, nz, ny, nxs, fnm, fnp, VMOM);
                }
                real velz1 = 0.5f * (rw[ix + st - 1] + rw[ix + st]);
                real fz1 = zface_half_s(u, velz1, k + 1, j, i, nz, ny, nxs, fnm, fnp, VMOM);
                fz_u_prev = fz1;
                t += (has_msf ? mu_s * h : h) - (fz1 - fz0) * rdnw_k;
                const Each mass_A = c1k * mut_A + c2k, mass_L = c1k * mut_L + c2k;
                Each term = Each(0.5f) * half_rdx * (mass_A + mass_L)
                          * ((A.phs - L.phs) + (A.alt + L.alt) * (A.pp - L.pp) + (A.al + L.al) * (A.pb - L.pb))
                          + Each(0.5f) * rdx * (A.phh - L.phh) * (A.qt + L.qt);
                term = cqu_A * term;
                Each add = -term;
                add = add + ((f_u + 0.5f * (A.vx + L.vx)) * (0.25f * (rv_A + rv_L))
                     - (e_u + Each(u[out]) * RERADIUS) * (0.25f * (A.rw + L.rw)));
                t = __fadd_rn(t, add.v);
            }
            ru_t[out] = dry_inner(t, i, j, nxs, ny, width);
        }
        __syncthreads();

        // v
        real fy_t = 0.0f;
        if (active) {
            real vely = 0.5f * (s_rv[ty][tx + 1] + s_rv[ty + 1][tx + 1]);
            fy_t = v_yface_mass(v, vely, k, j, i, ny, nx);
        }
        sy[ty + 1][tx] = fy_t;
        if (ty == 0) {
            real fy_v = 0.0f;
            if (v_on) {
                real vely_b = 0.5f * (rv[(k * nys + j - 1) * nx + i] + s_rv[0][tx + 1]);
                fy_v = v_yface_mass(v, vely_b, k, j - 1, i, ny, nx);
            }
            sy[0][tx] = fy_v;
        }
        __syncthreads();
        real gx_l = 0.0f;
        if (v_on && i >= 1) {
            real velx = 0.5f * (s_ru[ty][tx] + s_ru[ty + 1][tx]);
            gx_l = xface_open_s(v, velx, k, j, i, nx, nys, nx);
        }
        real gx_r = __shfl_down_sync(0xffffffffu, gx_l, 1);
        if (tx == 31 && v_on && i + 1 <= nx - 1) {
            real velx = 0.5f * (s_ru[ty][32] + s_ru[ty + 1][32]);
            gx_r = xface_open_s(v, velx, k, j, i + 1, nx, nys, nx);
        }
        if (v_face) {
            const int out = (k * nys + j) * nx + i;
            real t = has_fix ? fix_rv[out] : 0.0f;
            if (v_on) {
                real h = -(fy_t - sy[ty][tx]) * rdy;
                if (in_x_int) h += -(gx_r - gx_l) * rdx;
                real fz0 = fz_v_prev;
                if (k == k0) {
                    real velz0 = 0.5f * (rw[ix - nx] + rw[ix]);
                    fz0 = zface_half_s(v, velz0, k, j, i, nz, nys, nx, fnm, fnp, VMOM);
                }
                real velz1 = 0.5f * (rw[ix + st - nx] + rw[ix + st]);
                real fz1 = zface_half_s(v, velz1, k + 1, j, i, nz, nys, nx, fnm, fnp, VMOM);
                fz_v_prev = fz1;
                t += (has_msf ? mv_s * h : h) - (fz1 - fz0) * rdnw_k;
                const Each phs = sc[0][ty][tx], phh = sc[1][ty][tx], pp = sc[2][ty][tx], qt = sc[3][ty][tx];
                const Each altS = sc[4][ty][tx], alS = sc[5][ty][tx], pbS = sc[6][ty][tx];
                const Each vxS = sc[7][ty][tx], rwS = sc[8][ty][tx];
                const Each mass_A = c1k * mut_A + c2k, mass_S = c1k * mut_S + c2k;
                Each term = Each(0.5f) * half_rdy * (mass_A + mass_S)
                          * ((A.phs - phs) + (A.alt + altS) * (A.pp - pp) + (A.al + alS) * (A.pb - pbS))
                          + Each(0.5f) * rdy * (A.phh - phh) * (A.qt + qt);
                term = cqv_A * term;
                Each add = -term;
                add = add + (-(f_v + 0.5f * (A.vx + vxS)) * (0.25f * (ru_A + ru_S))
                     + (e_v - Each(v[out]) * RERADIUS) * (0.25f * (A.rw + rwS)));
                t = __fadd_rn(t, add.v);
            }
            rv_t[out] = dry_inner(t, i, j, nx, nys, width);
        }
        __syncthreads();
        pp_dn = pp_A; pp_A = pp_up; pb_A = pb_up;
    }
    if (k1 == nz && active) cqw[nz * st + col] = 1.0f;
}
"""

_THW = r"""
extern "C" __global__ __launch_bounds__(256, 3)
void dry_stage_thw(
    real* __restrict__ rth_t, real* __restrict__ rw_t,
    const real* __restrict__ fix_rth, const real* __restrict__ fix_rw, const real* __restrict__ h_diab,
    const real* __restrict__ th, const real* __restrict__ u, const real* __restrict__ v, const real* __restrict__ w,
    const real* __restrict__ ru, const real* __restrict__ rv, const real* __restrict__ rw,
    const real* __restrict__ p, const real* __restrict__ pb, const real* __restrict__ cqw,
    const real* __restrict__ mup, const real* __restrict__ mub2d,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ c1f, const real* __restrict__ c2f,
    const real* __restrict__ rdn, const real* __restrict__ rdnw,
    const real* __restrict__ fnm, const real* __restrict__ fnp,
    const real* __restrict__ msft, const real* __restrict__ e_arr,
    const real* __restrict__ sa_arr, const real* __restrict__ ca_arr,
    real dx_inv, real dy_inv,
    int has_msf, int has_fix, int has_hdiab, int own_water, int zero_w, int width, int nz, int ny, int nx, int pieces)
{
    __shared__ real sy[9][32];
    __shared__ real s_rv[9][32];
    __shared__ real s_v[9][32];
    DRY_PIECE
    const bool in_x_int = i >= 1 && i <= nx - 2, in_y_int = j >= 1 && j <= ny - 2;
    const bool has_y_bot = active && j >= 1;
    const bool has_y_top = ty == 7 && in_x && j + 1 <= ny - 1;
    const bool has_x_l = active && i >= 1;
    const bool has_x_r = tx == 31 && active && i + 1 <= nx - 1;

    real m = 1.0f;
    Each mup_c = 0.0f, mub_c = 0.0f, mut_c = 0.0f, e_c = 0.0f, sa_c = 0.0f, ca_c = 0.0f;
    if (active) {
        if (has_msf) m = msft[col];
        mup_c = mup[col]; mub_c = mub2d[col]; mut_c = mub_c + mup_c;
        e_c = e_arr[col]; sa_c = sa_arr[col]; ca_c = ca_arr[col];
    }

    real ru0_prev = 0.0f, ru1_prev = 0.0f, rv0_prev = 0.0f, rv1_prev = 0.0f;
    Each rus_prev = 0.0f, us_prev = 0.0f, rvs_prev = 0.0f, vs_prev = 0.0f, pp_prev = 0.0f;
    if (k0 > 0) {
        int km = k0 - 1;
        if (has_x_l) ru0_prev = ru[(km * ny + j) * nxs + i];
        if (has_x_r) ru1_prev = ru[(km * ny + j) * nxs + i + 1];
        if (has_y_bot) rv0_prev = rv[(km * nys + j) * nx + i];
        if (has_y_top) rv1_prev = rv[(km * nys + j + 1) * nx + i];
        if (active) {
            const int a = (km * ny + j) * nxs + i, b = (km * nys + j) * nx + i;
            rus_prev = Each(ru[a]) + ru[a + 1]; us_prev = Each(u[a]) + u[a + 1];
            rvs_prev = Each(rv[b]) + rv[b + nx]; vs_prev = Each(v[b]) + v[b + nx];
            pp_prev = Each(p[km * st + col]) - pb[km * st + col];
        }
    }
    real rw_k = active ? rw[k0 * st + col] : 0.0f;
    real rw_km1 = (active && k0 > 0) ? rw[(k0 - 1) * st + col] : 0.0f;
    real fz_th_prev = 0.0f, fz_w_prev = 0.0f;
    Each cq_top = 1.0f;

    for (int k = k0; k < k1; ++k) {
        const int idx = k * st + col;
        real ru_i = 0.0f, u_i = 0.0f, rv_j = 0.0f, v_j = 0.0f;
        if (in_y && i <= nx) { ru_i = ru[(k * ny + j) * nxs + i]; u_i = u[(k * ny + j) * nxs + i]; }
        real ru_e = __shfl_down_sync(0xffffffffu, ru_i, 1), u_e = __shfl_down_sync(0xffffffffu, u_i, 1);
        if (tx == 31 && active) { ru_e = ru[(k * ny + j) * nxs + i + 1]; u_e = u[(k * ny + j) * nxs + i + 1]; }
        if (in_x && j <= ny) { rv_j = rv[(k * nys + j) * nx + i]; v_j = v[(k * nys + j) * nx + i]; }
        s_rv[ty][tx] = rv_j; s_v[ty][tx] = v_j;
        real rv_7 = 0.0f;
        if (ty == 7 && active) {
            rv_7 = rv[(k * nys + j + 1) * nx + i];
            s_rv[8][tx] = rv_7; s_v[8][tx] = v[(k * nys + j + 1) * nx + i];
        }
        real ru0 = has_x_l ? ru_i : 0.0f, ru1 = has_x_r ? ru_e : 0.0f;
        real rv0 = has_y_bot ? rv_j : 0.0f, rv1 = has_y_top ? rv_7 : 0.0f;
        real rw_kp1 = active ? rw[idx + st] : 0.0f;

        // theta: the held rate, the latent heat, advection
        real fy_b = has_y_bot ? yface_open_s(th, rv0, k, j, i, ny, ny, nx) : 0.0f;
        sy[ty][tx] = fy_b;
        if (ty == 7) sy[8][tx] = has_y_top ? yface_open_s(th, rv1, k, j + 1, i, ny, ny, nx) : 0.0f;
        __syncthreads();
        const Each rvs = Each(s_rv[ty][tx]) + s_rv[ty + 1][tx], vs = Each(s_v[ty][tx]) + s_v[ty + 1][tx];
        const Each rus = Each(ru_i) + ru_e, us = Each(u_i) + u_e;

        real fx_l = has_x_l ? xface_open_s(th, ru0, k, j, i, nx, ny, nx) : 0.0f;
        real fx_r = __shfl_down_sync(0xffffffffu, fx_l, 1);
        if (has_x_r) fx_r = xface_open_s(th, ru1, k, j, i + 1, nx, ny, nx);
        if (active) {
            real h = 0.0f;
            if (in_x_int) h += -(fx_r - fx_l) * dx_inv;
            if (in_y_int) h += -(sy[ty + 1][tx] - fy_b) * dy_inv;
            real fz0 = (k == k0) ? zface_half_s(th, rw_k, k, j, i, nz, ny, nx, fnm, fnp, VSCA) : fz_th_prev;
            real fz1 = zface_half_s(th, rw_kp1, k + 1, j, i, nz, ny, nx, fnm, fnp, VSCA);
            fz_th_prev = fz1;
            real t = has_fix ? fix_rth[idx] : 0.0f;
            if (has_hdiab) {
                Each hd = (c1h[k] * mut_c + c2h[k]) * h_diab[idx];
                if (has_msf) hd = hd / m;
                t = __fadd_rn(t, hd.v);
            }
            t += (has_msf ? m * h : h) - (fz1 - fz0) * rdnw[k];
            rth_t[idx] = dry_inner(t, i, j, nx, ny, width);
        }
        __syncthreads();

        // w at the level under theta's: the held rate, advection, buoyancy, rotation and curvature
        const Each pp = active ? Each(p[idx]) - pb[idx] : Each(0.0f);
        if (k >= 1) {
            real fm = fnm[k], fp = fnp[k];
            real rvw0 = fm * rv0 + fp * rv0_prev;
            real rvw1 = fm * rv1 + fp * rv1_prev;
            real ruw0 = fm * ru0 + fp * ru0_prev;
            real ruw1 = fm * ru1 + fp * ru1_prev;
            real wy_b = has_y_bot ? yface_open_s(w, rvw0, k, j, i, ny, ny, nx) : 0.0f;
            sy[ty][tx] = wy_b;
            if (ty == 7) sy[8][tx] = has_y_top ? yface_open_s(w, rvw1, k, j + 1, i, ny, ny, nx) : 0.0f;
            __syncthreads();
            real wx_l = has_x_l ? xface_open_s(w, ruw0, k, j, i, nx, ny, nx) : 0.0f;
            real wx_r = __shfl_down_sync(0xffffffffu, wx_l, 1);
            if (has_x_r) wx_r = xface_open_s(w, ruw1, k, j, i + 1, nx, ny, nx);
            if (active) {
                real h = 0.0f;
                if (in_x_int) h += -(wx_r - wx_l) * dx_inv;
                if (in_y_int) h += -(sy[ty + 1][tx] - wy_b) * dy_inv;
                real fz0 = fz_w_prev;
                if (k == k0 || k == 1) {
                    real velz0 = 0.5f * (rw_km1 + rw_k);
                    fz0 = zface_w_mass(w, velz0, k - 1, j, i, nz, ny, nx, VSCA);
                }
                real velz1 = 0.5f * (rw_k + rw_kp1);
                real fz1 = zface_w_mass(w, velz1, k, j, i, nz, ny, nx, VSCA);
                fz_w_prev = fz1;
                real t = has_fix ? fix_rw[idx] : 0.0f;
                t += (has_msf ? m * h : h) - (fz1 - fz0) * rdn[k];
                const Each cq1 = own_water ? rw_t[idx] : cqw[idx];
                cq_top = cq1;
                const Each base_mass = c1f[k] * mub_c + c2f[k];
                const Each term = (cq1 * rdn[k]) * (pp - pp_prev) - c1f[k] * mup_c - (1.0f - cq1) * base_mass;
                Each add = G * term;
                if (has_msf) add = add / m;
                const Each ruf = 0.5f * (fm * rus + fp * rus_prev);
                const Each uf  = 0.5f * (fm * us + fp * us_prev);
                const Each rvf = 0.5f * (fm * rvs + fp * rvs_prev);
                const Each vf  = 0.5f * (fm * vs + fp * vs_prev);
                add = add + (e_c * (ca_c * ruf - sa_c * rvf) + RERADIUS * (ruf * uf + rvf * vf));
                t = __fadd_rn(t, add.v);
                rw_t[idx] = zero_w ? dry_inner(t, i, j, nx, ny, width) : t;
            }
            __syncthreads();
        } else if (active) {
            real t = has_fix ? fix_rw[idx] : 0.0f;
            rw_t[idx] = zero_w ? dry_inner(t, i, j, nx, ny, width) : t;
        }

        ru0_prev = ru0; ru1_prev = ru1; rv0_prev = rv0; rv1_prev = rv1;
        rus_prev = rus; us_prev = us; rvs_prev = rvs; vs_prev = vs; pp_prev = pp;
        rw_km1 = rw_k; rw_k = rw_kp1;
    }

    // The lid, by the last piece.
    if (k1 == nz) {
        real c0 = 2.0f - fnm[nz - 1], c1 = fnp[nz - 1];
        int k2 = nz - 2;
        real rvw0 = has_y_bot ? (c0 * rv0_prev - c1 * rv[(k2 * nys + j) * nx + i]) : 0.0f;
        real rvw1 = has_y_top ? (c0 * rv1_prev - c1 * rv[(k2 * nys + j + 1) * nx + i]) : 0.0f;
        real ruw0 = has_x_l ? (c0 * ru0_prev - c1 * ru[(k2 * ny + j) * nxs + i]) : 0.0f;
        real ruw1 = has_x_r ? (c0 * ru1_prev - c1 * ru[(k2 * ny + j) * nxs + i + 1]) : 0.0f;
        real wy_b = has_y_bot ? yface_open_s(w, rvw0, nz, j, i, ny, ny, nx) : 0.0f;
        sy[ty][tx] = wy_b;
        if (ty == 7) sy[8][tx] = has_y_top ? yface_open_s(w, rvw1, nz, j + 1, i, ny, ny, nx) : 0.0f;
        __syncthreads();
        real wx_l = has_x_l ? xface_open_s(w, ruw0, nz, j, i, nx, ny, nx) : 0.0f;
        real wx_r = __shfl_down_sync(0xffffffffu, wx_l, 1);
        if (has_x_r) wx_r = xface_open_s(w, ruw1, nz, j, i + 1, nx, ny, nx);
        if (active) {
            real h = 0.0f;
            if (in_x_int) h += -(wx_r - wx_l) * dx_inv;
            if (in_y_int) h += -(sy[ty + 1][tx] - wy_b) * dy_inv;
            const int top = nz * st + col;
            real top_flux = 0.25f * (rw_k + rw_km1) * (w[top] + w[top - st]);
            real t = has_fix ? fix_rw[top] : 0.0f;
            t += (has_msf ? m * h : h) + 2.0f * rdn[nz - 1] * top_flux;
            const Each cq1 = cq_top;        // the lid takes the weight of the level under it
            const Each base_mass = c1f[nz] * mub_c + c2f[nz];
            const Each term = (cq1 * 2.0f * rdnw[nz - 1]) * (-pp_prev) - c1f[nz] * mup_c - (1.0f - cq1) * base_mass;
            Each add = G * term;
            if (has_msf) add = add / m;
            t = __fadd_rn(t, add.v);
            rw_t[top] = zero_w ? dry_inner(t, i, j, nx, ny, width) : t;
        }
    }
}
"""


def _replaced(text, old, new):
    if text.count(old) != 1:
        raise ValueError("a kernel the dry stage is made of changed: " + old.strip().splitlines()[0])
    return text.replace(old, new)


def seed_source() -> str:
    """The acoustic seed, total theta and the geopotential's forcing: ``dycore_slow_fast``'s own three kernels as functions."""
    from gpuwm.core import dycore_fast
    text = dycore_fast.unit_source("dycore_slow_fast")
    wrap = text.index("static __device__ __forceinline__ int dsf_wrap(")
    parts = [text[:text.index('extern "C" __global__')], text[wrap:text.index("\n}\n", wrap) + 3], _LEVELS]
    for name in ("slow_geopotential_3d_fast", "small_step_zero_pp_3d_fast", "small_step_init_3d_fast"):
        start = text.index('extern "C" __global__\nvoid ' + name + "(")
        part = text[start:text.index("\n}\n", start) + 3].replace('extern "C" __global__', "__device__ __forceinline__", 1)
        if name.startswith("slow"):
            part = _replaced(part, "int add_vertical, int overwrite,\n    int base3d,",
                             "int add_vertical, int overwrite, int width,\n    int base3d,")
            part = _replaced(part, "    rph_t[ix] = tendency - (hx + hy);\n",
                             "    rph_t[ix] = dry_inner(tendency - (hx + hy), i, j, nx, ny, width);\n")
        parts.append(part)
    return "\n".join(parts) + _SEED


def march_source(vsca: int, vmom: int, waters: int) -> str:
    """The two launches that walk the columns, after the advection's own stencils."""
    from gpuwm.core import arwen_plus_advection, kernels
    stencils = arwen_plus_advection._KERNELS
    stencils = _replaced(stencils[:stencils.index("// Kernel A:")], "typedef float real;\n", "")
    unit = kernels.module_source("dycore")
    return (unit[:unit.index('extern "C" __global__')] + f"\n#define VSCA {int(vsca)}\n#define VMOM {int(vmom)}\n#define WATERS {int(waters)}\n"
            + stencils + _LEVELS + _UV + _THW)


def options() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Both units contract, as ``dycore_slow_fast`` does and as fast numerics compiles the advection
    (gpuwm.numerics.effective_options); what must not is written in ``Each``."""
    from gpuwm.core import dycore_fast
    return dycore_fast.FAST_UNIT_OPTIONS, dycore_fast.FAST_UNIT_OPTIONS


@by_card()
def _kernels(vsca: int, vmom: int, waters: int):
    from gpuwm.core import kernels
    seeds, walks = options()
    seed = kernels._load_module_preserving_subnormals("rk_stage_fused_dry_seed", seed_source(), seeds)
    march = kernels._load_module_preserving_subnormals(f"rk_stage_fused_dry_{vsca}{vmom}{waters}", march_source(vsca, vmom, waters), walks)
    return tuple(module.get_function(name) for module, name in (
        (seed, "dry_stage_seed"), (march, "dry_stage_uv"), (march, "dry_stage_thw")))


def _waters(state, cfg):
    """The water species of the face loading and of buoyancy, which are the same for a scheme with ice; None otherwise."""
    from gpuwm.core import dycore_fast
    if not getattr(cfg, "moist_cq", True) or state.qv is None:
        return None
    mode, *species = dycore_fast._buoyancy_species(state, cfg, False)
    if mode not in (2, 3) or (mode == 3) != (cfg.mp_physics in (7, 9, 18, 24, 26, 27, 56)):
        return None
    return tuple(species[:4 + mode])


#: Schemes no comparison of this stage could run: the table of RCON (29) was on no machine.  Every other scheme with ice
#: ended in the words of the ordinary launches.
_NEVER_RUN = frozenset({29})


def refuses(state, cfg) -> str | None:
    """Why this domain's explicit stages keep their ordinary launches, in words; None when the three kernels hold them."""
    from gpuwm.core import advection, arwen_plus, dycore as dy, dycore_fast, regional_speed, rk3_graph, rk_stage_fused
    from gpuwm.ingest import lateral_bc
    nz, ny, nx = shape = state.p.shape
    width = max(cfg.spec_zone, cfg.relax_zone)
    arrays = tuple(getattr(state, name, None) for name in ("ru_t", "rv_t", "rw_t", "rth_t", "rph_t"))
    copies = tuple(getattr(state, name, None) for name in ("u0", "v0", "w0", "thp0", "php0", "mup0"))
    orders = (dy.scalar_horizontal_order(cfg), getattr(cfg, "h_mom_adv_order", 5), cfg.h_sca_adv_order)
    for holds, why in (
            (rk_stage_fused.stage_mode() in ("safe", "wide"), "GPUWM_RK_STAGE_FUSED"),
            (not dy.WRF_EXACT and not regional_speed._adjoint_attached(), "strict numerics or an adjoint"),
            (type(state) is dy.DomainState, "another kind of state"),
            (not getattr(cfg, "use_theta_m", 0), "use_theta_m = 1"),
            (arwen_plus.on("ARWEN_PLUS_ADVECTION", cfg), "ARWEN_PLUS_ADVECTION is off"),
            (arwen_plus.on("ARWEN_PLUS_RK3_SLOW", cfg), "ARWEN_PLUS_RK3_SLOW is off"),
            (dycore_fast.slow_enabled(), "GPUWM_DYCORE_FAST_SLOW is off"),
            (not rk3_graph.enabled() and not rk3_graph.is_capturing(), "a captured step"),
            (cfg.rk_ord == 3 and cfg.dt > 0 and not advection.integrating_backward(), "the time step's scheme or sign"),
            (cfg.specified or cfg.nested, "boundaries that are not forced"),
            (shape == (cfg.nz, cfg.ny, cfg.nx) and 3 <= nz < 65535 and (nz + 1) * (ny + 1) * (nx + 1) < 2**30, "the grid's size"),
            (width >= 1 and 2 * width < min(ny, nx) and min(ny, nx) >= 7, "a grid too small for its frame"),
            (state.has_msf and state.rotational, "no map factors or no rotation"),
            (state.phb.ndim == state.thb.ndim == state.pb.ndim == 3, "a base state of one column"),
            (not dy._theta_weno(cfg), "WENO advection of theta"),
            (getattr(cfg, "momentum_adv_opt", 1) != 3, "WENO advection of momentum"),
            (orders == (5, 5, 5), f"horizontal advection orders {orders}"),
            (all(order in (3, 5) for order in advection.vertical_orders(cfg)),
             f"vertical advection orders {advection.vertical_orders(cfg)}"),
            (cfg.mp_physics not in _NEVER_RUN, f"mp_physics = {cfg.mp_physics}, which this stage has not run with"),
            (_waters(state, cfg) is not None, "a cloud scheme with other water species"),
            (state.lateral_boundaries is not None and lateral_bc.fused_relaxation_enabled(), "no one-pass boundary relaxation"),
            (getattr(state, "_dfi_diagnostics", None) is None, "the digital filter's diagnostics"),
            (all(a is not None and lateral_bc._fast_boundary_array(a) for a in arrays), "tendencies that are not dense"),
            (all(a is not None for a in copies), "no copies of the step's start")):
        if not holds:
            return why
    return None


def prepare(state, cfg, held):
    """``launch(ru, rv, ww, cq, stage)`` for the explicit stages of a step whose held rates are ``held``; None when they
    are not this module's."""
    if held is None or refuses(state, cfg) is not None:
        return None
    from gpuwm.core import advection, dycore as dy, dycore_fast
    from gpuwm.ingest import lateral_bc
    s, i32, f32 = state, np.int32, np.float32
    seed, uv, thw = _kernels(*advection.vertical_orders(cfg), len(_waters(s, cfg)))
    own_water = dycore_fast._buoyancy_species(s, cfg, True)[0] != -1
    nz, ny, nx = s.p.shape
    width = max(cfg.spec_zone, cfg.relax_zone)
    theta = s.scratch(s.p.shape, "acoustic_c2a")        # dead until the stage's acoustic coefficients
    cq = (s.scratch(s.u.shape, "acoustic_cqu"), s.scratch(s.v.shape, "acoustic_cqv"), s.scratch(s.w.shape, "acoustic_cqw"), True)
    fix_ru, fix_rv, fix_rw, fix_rth, has_fix = held
    if not has_fix:
        fix_ru = fix_rv = fix_rw = fix_rth = s.p        # never read
    has_hdiab = cfg.mp_physics != 0
    rdx, rdy = 1.0 / cfg.dx, 1.0 / cfg.dy
    pieces = min(PIECES, nz)
    # With damping behind it, w takes the frame's zero after the damping.
    relaxes_w = bool(cfg.nested or lateral_bc.specified_relaxes_w(cfg))
    zero_w = relaxes_w and cfg.w_damping != 1
    size = (i32(nz), i32(ny), i32(nx))
    # Not constants of the kernel: a branch that is folded away lets the compiler contract across it.
    flags = tuple(map(i32, (s.has_msf, 1, 1, 1, 1, cfg.h_sca_adv_order, 1, 1)))
    faces, cells = ((nx + 32) // 32, (ny + 8) // 8), ((nx + 31) // 32, (ny + 7) // 8)
    block = (32, 8, 1)

    def launch(ru, rv, ww, _, stage):
        # Taken at every stage: with spectral bins the water changes places with its saved copy between the stages
        # (scalar_pack.rolling_sources), so the arrays of the step's start hold another stage's water.
        water = (*_waters(s, cfg), s.p)[:7]             # a scheme without hail never reads the seventh
        seed((*faces, nz + 1), block, (
            s.rph_t, s.rmu_t, theta, s.u_pp, s.v_pp, s.w_pp, s.th_pp, s.ph_pp, s.mu_pp, s.al_pp, s.p_pp, s.p_pp_old,
            s.u0, s.v0, s.u, s.v, s.w0, s.w, s.thp0, s.thp, s.php0, s.php, s.p, s.alt, s.mup0, s.mup, s.mub2d, s.thb,
            s.c1h, s.c2h, s.c1f, s.c2f, s.rdnw, s.msft, s.msfu, s.msfv, ww, s.phb, s.fnm, s.fnp, s.cfn, s.cfn1,
            f32(0.25 * rdx), f32(0.25 * rdy), *flags, i32(stage == 0), i32(width), *size))
        uv((*faces, pieces), block, (
            s.ru_t, s.rv_t, s.rw_t, *cq[:3], fix_ru, fix_rv, s.u, s.v, s.w, ru, rv, ww, s.p, s.pb, s.al, s.alt, s.php, s.phb,
            *water, s.mup, s.mub2d, s.c1h, s.c2h, s.c1f, s.c2f, s.rdnw, s.fnm, s.fnp,
            s.msft, s.msfu, s.msfv, s.f, s.e, s.sina, s.cosa, s.cf1, s.cf2, s.cf3, s.cfn, s.cfn1,
            f32(rdx), f32(rdy), f32(0.5 * rdx), f32(0.5 * rdy), flags[0], i32(cfg.top_lid), i32(has_fix),
            i32(own_water), i32(width),
            *size, i32(pieces)))
        thw((*cells, pieces), block, (
            s.rth_t, s.rw_t, fix_rth, fix_rw, s.h_diabatic if has_hdiab else s.p, theta, s.u, s.v, s.w, ru, rv, ww,
            s.p, s.pb, cq[2], s.mup, s.mub2d, s.c1h, s.c2h, s.c1f, s.c2f, s.rdn, s.rdnw, s.fnm, s.fnp,
            s.msft, s.e, s.sina, s.cosa, f32(rdx), f32(rdy), flags[0], i32(has_fix), i32(has_hdiab), i32(own_water),
            i32(zero_w), i32(width),
            *size, i32(pieces)))
        dy.apply_w_damping(s, cfg, ww)
        dy.record_wrf_vertical_cfl(s, cfg, ww)
        if relaxes_w and not zero_w:
            lateral_bc._add_interior_zero(s.rw_t, width)
        lateral_bc.apply_prepared_dry_boundaries(s, cfg, stage, width)

    launch.fuses_cq, launch.cq, launch.finish_next, launch.seeds_acoustics = True, cq, None, True
    return launch
