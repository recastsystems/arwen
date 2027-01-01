// Severe weather fields, three launches per step, one thread per mass column.
//
//   UH25, UH03_NOW   updraft helicity 2-5 km and 0-3 km AGL of this step, made as WRF makes UP_HELI_MAX
//   UH25_MIN, UH03_MIN, UH02_MIN   minima of 2-5, 0-3 and 0-2 km helicity: anticyclonic updrafts
//   GUST10           10 m gust: the maps' own (rw-post gust.rs), or a downdraft's where that is more; MAX_GUST10
//                    its maximum
//   LTG_LPI          lightning potential index (Yair et al. 2010), 0 to -20 C
//   LTG_RATE         flash rate (McCaul et al. 2009); LTG_MAX its maximum
//   LTG_JUMP         largest rise of the flash rate, in standard deviations of its recent change
//   HAIL_DIAM_2D     largest hailstone in the column; HAIL_DIAM_MAX its maximum
//   MSLP_MIN, MSLP_MAX   extremes of sea-level pressure; 0 where no step has counted yet
//
// Maxima run since the last history write and are folded only when `fold` is set. The two filter
// planes behind LTG_JUMP move with the 0-6 km mean wind, so that a storm that keeps its flash rate
// while it travels shows no jump. Single precision throughout.

#define SV_PI          3.14159265f
#define SV_INV_G       0.10193680f
#define SV_KAPPA       0.28571429f
#define SV_RV_OVER_RD  1.60836237f
#define SV_VMIN_HAIL   1.4137167e-11f  // (pi/6) * (0.3 mm)^3
#define SV_VMAX_HAIL   3.3510322e-5f   // (pi/6) * (40.0 mm)^3
#define SV_CBRT24      2.88449914f     // 24^(1/3) for alpha=1 gamma distribution
#define SV_CBRT6       1.81712059f     // 6^(1/3) for the exponential distribution
#define SV_G           9.81f
#define SV_CP          1004.5f
#define SV_DOWN_TOP    3000.0f         // m AGL, highest air a downdraft brings to the ground
#define SV_DOWN_SHARE  0.75f           // most it adds to the 10 m wind, over its own speed
// The boundary layer's gust, constants of rw-post's group_e (gust.rs and column.rs)
#define SV_KARMAN      0.4f
#define SV_RI_CRIT     0.25f           // bulk Richardson number at the boundary layer's top
#define SV_B_UST       100.0f          // its friction velocity term (Vogelezang and Holtslag 1996)
#define SV_E_SHEAR     3.75f           // turbulence energy of the neutral surface layer over u*^2
#define SV_C_UGN       7.71f           // the similarity gust: 10 m wind + 7.71 sigma_u (ECMWF IFS Part IV)
#define SV_NTAIL       5.0e-4f         // 5e-4 m^-3 observable tail threshold

__device__ __forceinline__ float sv_pos(float x) {
    return x > 0.0f ? x : 0.0f;
}

__device__ __forceinline__ float sv_sqrt_mix(float a, float b) {
    float s = a + b;
    return (a > 0.0f && b > 0.0f && s > 1.0e-12f) ? (sqrtf(a * b) / s) : 0.0f;
}

// One layer of WRF's updraft helicity in the band `bit` stands for: a layer inside it without an updraft through both
// its levels ends the band for this column and step.
__device__ __forceinline__ void sv_band(bool inside, bool rising, float layer, int bit, float& sum, int& bands) {
    if (!inside) return;
    if (rising) {
        sum = __fadd_rn(sum, layer);
    } else {
        sum = 0.0f;
        bands &= ~bit;
    }
}

// WRF's nine-point smoother, in its order of terms (uh_smooth_max of uh_diag.cu).
__device__ __forceinline__ float sv_smooth(const float* a, int c, int nx) {
    float edge = __fadd_rn(a[c + 1], a[c - 1]);
    edge = __fadd_rn(edge, a[c + nx]);
    edge = __fadd_rn(edge, a[c - nx]);
    float corner = __fadd_rn(a[c + nx + 1], a[c - nx + 1]);
    corner = __fadd_rn(corner, a[c + nx - 1]);
    corner = __fadd_rn(corner, a[c - nx - 1]);
    return __fadd_rn(__fadd_rn(__fmul_rn(0.25f, a[c]), __fmul_rn(0.125f, edge)), __fmul_rn(0.0625f, corner));
}

// Solve (1 + x) * exp(-x) = SV_NTAIL / N_h  <=>  x - ln(1 + x) = ln(N_h / SV_NTAIL)
// Four guarded Newton iterations.
__device__ __forceinline__ float sv_gamma_tail_x(float nh) {
    if (nh <= SV_NTAIL * 1.001f) {
        return 1.0f;
    }
    float b = __logf(nh * 2000.0f);  // 1 / 5e-4 = 2000
    if (b <= 0.0f) return 1.0f;
    float x = b + sqrtf(2.0f * b);
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        float xp1 = 1.0f + x;
        float f = x - __logf(xp1) - b;
        x = fmaxf(0.1f, x - f * xp1 / fmaxf(x, 0.1f));
    }
    return x;
}

// Updraft helicity of the three layers in one walk up the column: WRF's cal_helicity (uh_columns of uh_diag.cu), whose
// layer is 2-5 km, with the same helpers and rounding. Planes 0-2 of `out` hold 2-5, 0-3 and 0-2 km before the
// smoother; plane 3 holds the bands (bits 1, 2, 4) whose layers all rise. With `low` it gets 0-1 km, bit 8.
extern "C" __global__ void severe_helicity_columns(
    const float* __restrict__ u,       // (nz, ny, nx+1)
    const float* __restrict__ v,       // (nz, ny+1, nx)
    const float* __restrict__ w,       // (nz+1, ny, nx)
    const float* __restrict__ php,     // (nz+1, ny, nx)
    const float* __restrict__ phb,     // (nz+1, ny, nx) or (nz+1,)
    int phb3d,
    const float* __restrict__ msfu,    // (ny, nx+1)
    const float* __restrict__ msfv,    // (ny+1, nx)
    const float* __restrict__ ht,      // (ny, nx)
    const float* __restrict__ dn,      // (nz,)
    const float* __restrict__ dnw,     // (nz,)
    const float* __restrict__ fnm,     // (nz,)
    const float* __restrict__ fnp,     // (nz,)
    float cf1, float cf2, float cf3, float rdx, float rdy,
    int nx, int ny, int nz,
    float* __restrict__ out,           // (4, ny, nx)
    float* __restrict__ low            // (ny, nx) or null
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int n2d = nx * ny;
    if (c >= n2d) return;
    const int cy = c / nx, cx = c - cy * nx;
    float uh25 = 0.0f, uh03 = 0.0f, uh02 = 0.0f, uh01 = 0.0f;
    int bands = 15;
    if (cx > 0 && cy > 0) {            // corner points, as WRF stores them
        const float cft2 = -__fdiv_rn(__fmul_rn(0.5f, dnw[nz - 1]), dn[nz - 1]);
        const float cft1 = __fsub_rn(1.0f, cft2);
        const float mm = __fmul_rn(__fmul_rn(0.25f, __fadd_rn(msfu[(cy - 1) * (nx + 1) + cx], msfu[cy * (nx + 1) + cx])),
                                   __fadd_rn(msfv[c - 1], msfv[c]));
        float zl = uh_agl(php, phb, phb3d, ht, 0, cy, cx, ny, nx);
        float wa = 0.0f, ra = 0.0f;
        int have = 0;                  // whether wa and ra are those of level k
        for (int k = 0; k < nz && zl < 5000.0f; ++k) {
            const float zu = uh_agl(php, phb, phb3d, ht, k + 1, cy, cx, ny, nx);
            const bool in25 = zl >= 2000.0f && zu <= 5000.0f;
            const bool in03 = zl >= 0.0f && zu <= 3000.0f;
            const bool in02 = zl >= 0.0f && zu <= 2000.0f;
            const bool in01 = zl >= 0.0f && zu <= 1000.0f;
            const int need = in25 || in03;
            if (need) {
                if (!have) {
                    wa = uh_wavg(w, k, cy, cx, ny, nx);
                    ra = uh_rvort(u, v, php, phb, phb3d, msfu, msfv, fnm, fnp, cf1, cf2, cf3, cft1, cft2,
                                  rdx, rdy, mm, k, cy, cx, nz, ny, nx);
                }
                float wb = 0.0f, rb = 0.0f;
                if (k + 1 < nz) {
                    wb = uh_wavg(w, k + 1, cy, cx, ny, nx);
                    rb = uh_rvort(u, v, php, phb, phb3d, msfu, msfv, fnm, fnp, cf1, cf2, cf3, cft1, cft2,
                                  rdx, rdy, mm, k + 1, cy, cx, nz, ny, nx);
                }
                const bool rising = wa > 0.0f && wb > 0.0f;
                const float layer = __fmul_rn(__fmul_rn(__fadd_rn(__fmul_rn(wa, ra), __fmul_rn(wb, rb)), 0.5f),
                                              __fsub_rn(zu, zl));
                sv_band(in25, rising, layer, 1, uh25, bands);
                sv_band(in03, rising, layer, 2, uh03, bands);
                sv_band(in02, rising, layer, 4, uh02, bands);
                sv_band(in01, rising, layer, 8, uh01, bands);
                wa = wb;
                ra = rb;
            }
            have = need;
            zl = zu;
        }
    }
    out[c] = uh25;
    out[n2d + c] = uh03;
    out[2 * n2d + c] = uh02;
    out[3 * n2d + c] = (float)bands;
    if (low) low[c] = uh01;
}

// The running maxima of one step's helicity in one launch: per target uh_smooth_max of uh_diag.cu and the two boundary
// copies behind it. A cell of the west column or the south row takes the value of the cell inward of it, whether that
// one is folded already or not: the maximum with the same sample twice is the same.
__device__ __forceinline__ void sv_fold(float* t, const float* uh, bool open, bool turned, int c, int cs, int nx) {
    if (!t) return;
    float most = t[cs];
    if (open) {
        float now = sv_smooth(uh, cs, nx);
        if (turned) now = -now;
        if (now > most) most = now;
    }
    t[c] = most;
}
extern "C" __global__ void severe_helicity_maxima(
    const float* __restrict__ helicity,  // (4, ny, nx) of severe_helicity_columns
    const float* __restrict__ low,       // (ny, nx), its 0-1 km plane; null without max01
    const float* __restrict__ f,         // Coriolis, null: WRF's own fold
    float* max25, float* also25,         // two windows of 2-5 km, each null or (ny, nx)
    float* max01, float* max02, float* max03,
    int nx, int ny
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int n2d = nx * ny;
    if (c >= n2d) return;
    const int cy = c / nx, cx = c - cy * nx;
    const int js = cy > 0 ? cy : 1, is = cx > 0 ? cx : 1, cs = js * nx + is;
    const int bands = (is <= nx - 2 && js <= ny - 2) ? (int)helicity[3 * n2d + cs] : 0;
    const bool turned = f && f[cs] < 0.0f;
    sv_fold(max25, helicity, bands & 1, turned, c, cs, nx);
    sv_fold(also25, helicity, bands & 1, turned, c, cs, nx);
    sv_fold(max03, helicity + n2d, bands & 2, turned, c, cs, nx);
    sv_fold(max02, helicity + 2 * n2d, bands & 4, turned, c, cs, nx);
    sv_fold(max01, low, bands & 8, turned, c, cs, nx);
}

// The large eddies sample ground stress and buoyancy over a neighbourhood.
// Sum in row order even at tile seams. Physical edges contribute no padding.
__device__ __forceinline__ void sv_gust_surface(
    int i, int j, int nx, int ny, int periodic_x, int periodic_y, float speed,
    const float* u10, const float* v10, const float* ust, const float* t2, const float* q2,
    const float* hfx, const float* qfx, const float* qv, const float* alt, const float* p,
    const float* php, const float* phb, int phb3d, float& us, float& wthv, float& thvg
) {
    const int n2d = nx * ny;
    const int radius = u10 && v10 ? 2 : 0;  // no measured wind: retain the local surface
    float stress = 0.0f, wind2 = 0.0f, heat = 0.0f, theta = 0.0f;
    int count = 0;
    for (int y = j - radius; y <= j + radius; ++y) {
        if ((y < 0 || y >= ny) && !periodic_y) continue;
        const int row = (y < 0 || y >= ny ? PERIODIC(y, ny) : y) * nx;
        for (int x = i - radius; x <= i + radius; ++x) {
            if ((x < 0 || x >= nx) && !periodic_x) continue;
            const int c = row + (x < 0 || x >= nx ? PERIODIC(x, nx) : x);
            if (radius) {
                stress += ust[c] * ust[c];
                // Floor only the drag denominator at (0.5 m/s)^2, never the local speed.
                wind2 += fmaxf(0.25f, fmaf(u10[c], u10[c], v10[c] * v10[c]));
            }
            const float qv0 = qv ? sv_pos(qv[c]) : 0.0f, rho0 = (1.0f + qv0) / alt[c];
            const float depth = (php[n2d + c] - php[c] + (phb3d ? phb[n2d + c] - phb[c] : phb[1] - phb[0])) * SV_INV_G;
            const float ps = p[c] + 0.5f * SV_G * rho0 * depth;
            const float r2 = sv_pos(q2[c]), vf = (1.0f + SV_RV_OVER_RD * r2) / (1.0f + r2);
            const float thg = t2[c] * __expf(-SV_KAPPA * __logf(ps * 1.0e-5f));
            const float rho = ps / (287.0f * t2[c] * vf);
            theta += thg * vf;
            heat += hfx[c] / (rho * SV_CP) * (1.0f + (SV_RV_OVER_RD - 1.0f) * (r2 / (1.0f + r2)))
                  + (SV_RV_OVER_RD - 1.0f) * thg * qfx[c] / rho;
            ++count;
        }
    }
    us = radius ? speed * sqrtf(stress / wind2) : ust[j * nx + i];
    wthv = heat / count;
    thvg = theta / count;
}

extern "C" __global__ void __launch_bounds__(256, 3)
severe_diagnostics_step(
    // Dynamics & thermodynamics (read-only)
    const float* __restrict__ u,       // (nz, ny, nx+1)
    const float* __restrict__ v,       // (nz, ny+1, nx)
    const float* __restrict__ w,       // (nz+1, ny, nx)
    const float* __restrict__ php,     // (nz+1, ny, nx)
    const float* __restrict__ phb,     // (nz+1, ny, nx) or (nz+1,)
    int phb3d,
    const float* __restrict__ thp,     // (nz, ny, nx)
    const float* __restrict__ thb,     // (nz, ny, nx) or (nz,)
    int thb3d,
    int use_theta_m,
    const float* __restrict__ p,       // (nz, ny, nx)
    const float* __restrict__ alt,     // (nz, ny, nx)
    const float* __restrict__ ht,      // (ny, nx)
    const float* __restrict__ msft,    // (ny, nx) or nullptr
    const float* __restrict__ f_cor,   // (ny, nx) or nullptr
    // Moisture & microphysics (optional pointers may be nullptr)
    const float* __restrict__ qv,      // (nz, ny, nx)
    const float* __restrict__ qc,      // (nz, ny, nx)
    const float* __restrict__ qr,      // (nz, ny, nx)
    const float* __restrict__ qi,      // (nz, ny, nx)
    const float* __restrict__ qs,      // (nz, ny, nx)
    const float* __restrict__ qg,      // (nz, ny, nx)
    const float* __restrict__ qh,      // (nz, ny, nx)
    // The category the hail size is read from, hail where the scheme has it and graupel else, with the
    // number and volume the scheme carries for it (nullptr where it carries none)
    const float* __restrict__ stones,  // (nz, ny, nx) mass
    const float* __restrict__ stone_n, // (nz, ny, nx) number
    const float* __restrict__ stone_v, // (nz, ny, nx) volume
    // PBL & surface (optional pointers may be nullptr)
    const float* __restrict__ u10,     // (ny, nx)
    const float* __restrict__ v10,     // (ny, nx)
    const float* __restrict__ ust,     // (ny, nx)
    const float* __restrict__ t2,      // (ny, nx)
    const float* __restrict__ q2,      // (ny, nx)
    const float* __restrict__ hfx,     // (ny, nx)
    const float* __restrict__ qfx,     // (ny, nx)
    const float* __restrict__ qke,     // (nz, ny, nx) twice the turbulence energy, of a scheme that evolves it
    // Grid & step parameters
    float stone_rho,                   // density where no volume is carried
    float stone_n0,                    // the scheme's intercept (m^-4) where no number is; 0: Thompson's, from the mass
    int stone_shape,                   // 1: NSSL hail's gamma distribution; 0: exponential
    int nx, int ny, int nz,
    float rdx, float rdy, float dt,
    float frame_u, float frame_v,      // what a moving frame's own speed adds to u and v
    int periodic_x, int periodic_y,    // only periodic axes have neighbours across the boundary
    int fold,                          // 0 before the maxima begin after a cold start
    int own_hemisphere,                // 1: helicity is positive for the cell's own cyclonic sense; 0: as WRF has it
    const float* __restrict__ helicity,  // (4, ny, nx) of severe_helicity_columns
    // Output 2D fields (all (ny, nx), C-contiguous)
    float* __restrict__ out_uh25,
    float* __restrict__ out_uh03,
    float* __restrict__ out_uh25_min,
    float* __restrict__ out_uh03_min,
    float* __restrict__ out_uh02_min,
    float* __restrict__ out_gust10,
    float* __restrict__ out_max_gust10,
    float* __restrict__ out_lpi,
    float* __restrict__ out_ltg_rate,
    float* __restrict__ out_ltg_max,
    float* __restrict__ out_ltg_jump,
    float* __restrict__ out_hail_diam_2d,
    float* __restrict__ out_hail_diam_max,
    // Filter planes of LTG_JUMP, never reset by a history write; prev_* are their values before this step
    float* __restrict__ st_ltg_ema,
    float* __restrict__ st_ltg_dvar,
    const float* __restrict__ prev_ema,
    const float* __restrict__ prev_dvar
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;

    const int n2d = nx * ny;
    const int c = j * nx + i;
    const int nxu = nx + 1;

    const float terrain = ht[c];
    const float msf = msft ? msft[c] : 1.0f;

    // Clamped horizontal neighbours
    const int im = (i > 0) ? (i - 1) : 0;
    const int ip = (i + 1 < nx) ? (i + 1) : (nx - 1);
    const int jm = (j > 0) ? (j - 1) : 0;
    const int jp = (j + 1 < ny) ? (j + 1) : (ny - 1);

    // Helicity of this step. As in UP_HELI_MAX the west and south edges repeat the row inside them and the east and
    // north edges stay 0.
    const int is = max(i, 1), js = max(j, 1), cs = js * nx + is;
    const int bands = (is <= nx - 2 && js <= ny - 2) ? (int)helicity[3 * n2d + cs] : 0;
    const bool turned = own_hemisphere && f_cor && f_cor[cs] < 0.0f;
    float uh25 = (bands & 1) ? sv_smooth(helicity, cs, nx) : 0.0f;
    float uh03 = (bands & 2) ? sv_smooth(helicity + n2d, cs, nx) : 0.0f;
    float uh02 = (bands & 4) ? sv_smooth(helicity + 2 * n2d, cs, nx) : 0.0f;
    if (turned) {
        uh25 = -uh25;
        uh03 = -uh03;
        uh02 = -uh02;
    }

    // Gust accumulators
    float v10_spd = 0.0f;
    const int have_uv10 = (u10 != nullptr && v10 != nullptr);
    if (have_uv10) {
        float uu10 = u10[c];
        float vv10 = v10[c];
        v10_spd = sqrtf(fmaf(uu10, uu10, vv10 * vv10));
    }
    float down_inc = 0.0f;
    int sinking = 1;                   // every interface so far above the ground moves down
    // Boundary layer: the ground's fluxes, then running sums from the ground up to its top
    const int fluxes = ust && t2 && q2 && hfx && qfx;
    int inside = fluxes || qke;
    float top = 0.0f, carried = v10_spd, us = 0.0f, wthv = 0.0f, thvg = 0.0f;
    float thv0 = 0.0f, uu0 = 0.0f, vv0 = 0.0f, z0 = 0.0f;
    float e_int = 0.0f, r_int = 0.0f, z_prev = 0.0f, e_prev = 0.0f, r_prev = 0.0f, ri_prev = 0.0f;
    if (fluxes)
        sv_gust_surface(i, j, nx, ny, periodic_x, periodic_y, v10_spd, u10, v10, ust, t2, q2, hfx, qfx,
                        qv, alt, p, php, phb, phb3d, us, wthv, thvg);
    float um6 = 0.0f, vm6 = 0.0f, dz6 = 0.0f;   // mean wind 0-6 km AGL

    // Lightning accumulators
    float lpi_num = 0.0f;
    float lpi_den = 0.0f;
    float iwp = 0.0f;
    float flux_m15 = 0.0f;
    float prev_tc = 100.0f;
    float prev_flux = 0.0f;
    int got_m15 = 0;
    float best_m15_dist = 1.0e9f;
    float best_m15_flux = 0.0f;

    // Hail (mm)
    float hail_col_mm = 0.0f;

    // Initial bottom interface height & w
    float phb_bot = phb3d ? phb[c] : phb[0];
    float z_bot = (php[c] + phb_bot) * SV_INV_G - terrain;
    float w_bot = w[c];

    for (int k = 0; k < nz; ++k) {
        const int idx = k * n2d + c;
        const int idx_top = (k + 1) * n2d + c;

        const float phb_top = phb3d ? phb[idx_top] : phb[k + 1];
        const float z_top = (php[idx_top] + phb_top) * SV_INV_G - terrain;
        const float dz = z_top - z_bot;
        const float z_mid = 0.5f * (z_bot + z_top);
        const float w_top = w[idx_top];
        const float w_mid = 0.5f * (w_bot + w_top);

        if (dz > 1.0e-3f) {
            // 1. Gust and the mean wind (0-6 km)
            if (w_top >= 0.0f) sinking = 0;
            const int need_wind = inside || (z_bot < 6000.0f);
            if (need_wind) {
                const int u_row = (k * ny + j) * nxu;
                const int v_row0 = (k * (ny + 1) + j) * nx;
                const int v_row1 = v_row0 + nx;
                const float uc = 0.5f * (u[u_row + i] + u[u_row + i + 1]);
                const float vc = 0.5f * (v[v_row0 + i] + v[v_row1 + i]);
                const float spd = sqrtf(fmaf(uc, uc, vc * vc));

                if (k == 0 && !have_uv10) {
                    v10_spd = spd;
                }

                // The boundary layer's gust: the fastest wind the turbulence below it can carry to the ground against
                // the stability (Brasseur 2001). With b = thv (1/thv_l - 1/thv0) summed over the layers l below,
                // the buoyancy is g (thv r_int + (thv / thv0 - 1) z).
                if (inside) {
                    const float r = qv ? sv_pos(qv[idx]) : 0.0f;
                    const float th = (thp[idx] + (thb3d ? thb[idx] : thb[k])) / (use_theta_m ? 1.0f + SV_RV_OVER_RD * r : 1.0f);
                    const float thv = th * (1.0f + SV_RV_OVER_RD * r) / (1.0f + r);
                    if (k == 0) {
                        thv0 = thv; uu0 = uc; vv0 = vc; z0 = z_mid;
                        if (!fluxes) thvg = thv;
                        r_prev = (thv0 - thvg) / (thv0 * thvg);
                    } else {
                        const float du = uc - uu0, dv = vc - vv0;
                        const float ri = SV_G / thv0 * (thv - thv0) * (z_mid - z0)
                                       / fmaxf(fmaf(du, du, dv * dv) + SV_B_UST * us * us, 1.0e-10f);
                        if (ri >= SV_RI_CRIT) {
                            top = z_prev + (SV_RI_CRIT - ri_prev) / (ri - ri_prev) * (z_mid - z_prev);
                            inside = 0;
                        }
                        ri_prev = ri;
                    }
                    if (inside || z_mid <= top) {
                        float e = qke ? 0.5f * qke[idx] : 0.0f;
                        if (fluxes && (!qke || have_uv10)) {
                            const float lift = wthv > 0.0f ? cbrtf(SV_KARMAN * z_mid * SV_G * wthv / thvg) : 0.0f;
                            e = fmaxf(e, SV_E_SHEAR * us * us + lift * lift);
                        }
                        if (k == 0) e_prev = e;
                        const float rr = (thv0 - thv) / (thv0 * thv), dzm = z_mid - z_prev;
                        e_int += 0.5f * (e_prev + e) * dzm;
                        r_int += 0.5f * (r_prev + rr) * dzm;
                        e_prev = e;
                        r_prev = rr;
                        if (spd > carried && e_int >= SV_G * z_mid * (thv * r_int + (thv - thv0) / thv0 * z_mid))
                            carried = spd;
                    }
                    z_prev = z_mid;
                    if (k == nz - 1) top = z_mid;
                }

                // A downdraft that reaches the ground brings the wind of the air it sinks from: what that wind exceeds
                // the 10 m wind by, all of it near the ground and half of it from 1 km up, and never more than
                // SV_DOWN_SHARE of the downdraft's own speed there.
                if (sinking && z_mid <= SV_DOWN_TOP)
                    down_inc = fmaxf(down_inc, fminf(SV_DOWN_SHARE * sv_pos(-w_mid),
                                                     sv_pos(spd - v10_spd) * (1.0f - fminf(0.5f, sv_pos(z_mid) * 5.0e-4f))));
                if (z_mid <= 6000.0f) {
                    um6 = fmaf(uc, dz, um6);
                    vm6 = fmaf(vc, dz, vm6);
                    dz6 += dz;
                }
            }

            // 2. Lightning and hail (up to 12.5 km AGL)
            if (z_bot < 12500.0f) {
                const float qv_k = qv ? sv_pos(qv[idx]) : 0.0f;
                const float qg_k = qg ? sv_pos(qg[idx]) : 0.0f;
                const float qh_k = qh ? sv_pos(qh[idx]) : 0.0f;
                const float q_rimed = qg_k + qh_k;
                const float qi_k = qi ? sv_pos(qi[idx]) : 0.0f;
                const float qs_k = qs ? sv_pos(qs[idx]) : 0.0f;
                const float qice_tot = qi_k + qs_k + q_rimed;

                // Only load alt/p/th/qc/qr in levels with ice or hail or near the charging layer
                float rho = 0.0f;
                const int need_rho = (qice_tot > 1.0e-7f);
                if (need_rho) {
                    rho = (1.0f + qv_k) / fmaxf(alt[idx], 1.0e-5f);
                    iwp = fmaf(rho * qice_tot, dz, iwp);
                }

                // Temperature, LPI and the graupel flux through -15 C, where rimed ice exists or -15 C is not yet found
                if (z_mid < 11500.0f && (q_rimed > 1.0e-7f || !got_m15)) {
                    float th_k = thp[idx] + (thb3d ? thb[idx] : thb[k]);
                    float th_dry = use_theta_m ? (th_k / (1.0f + SV_RV_OVER_RD * qv_k)) : th_k;
                    const float p_ratio = fmaxf(p[idx] * 1.0e-5f, 1.0e-3f);
                    const float T_c = th_dry * __expf(SV_KAPPA * __logf(p_ratio)) - 273.15f;

                    const float cur_flux = sv_pos(w_mid) * q_rimed;
                    const float dist15 = fabsf(T_c + 15.0f);
                    if (dist15 < best_m15_dist) {
                        best_m15_dist = dist15;
                        best_m15_flux = cur_flux;
                    }
                    if (!got_m15 && k > 0 && prev_tc > -15.0f && T_c <= -15.0f) {
                        float frac = (-15.0f - prev_tc) / fminf(-1.0e-4f, T_c - prev_tc);
                        frac = fminf(1.0f, fmaxf(0.0f, frac));
                        flux_m15 = fmaf(frac, cur_flux - prev_flux, prev_flux);
                        got_m15 = 1;
                    }
                    prev_tc = T_c;
                    prev_flux = cur_flux;

                    if (T_c <= 0.0f && T_c >= -20.0f) {
                        lpi_den += dz;
                        if (q_rimed > 1.0e-7f) {
                            const float qc_k = qc ? sv_pos(qc[idx]) : 0.0f;
                            const float qr_k = qr ? sv_pos(qr[idx]) : 0.0f;
                            const float q_l = qc_k + qr_k;
                            if (q_l > 1.0e-7f) {
                                const float q_i_eff = q_rimed * (
                                    sv_sqrt_mix(qs_k, q_rimed) + sv_sqrt_mix(qi_k, q_rimed));
                                if (q_i_eff > 1.0e-9f) {
                                    const float eps = 2.0f * sv_sqrt_mix(q_i_eff, q_l);
                                    lpi_num = fmaf(eps * w_mid * w_mid, dz, lpi_num);
                                }
                            }
                        }
                    }
                }

                // Largest hailstone (mm): the size that 5e-4 stones per cubic metre reach in the scheme's own
                // distribution, as HAIL_MAX2D states it.
                const float q_st = stones ? sv_pos(stones[idx]) : 0.0f;
                if (stone_n != nullptr) {
                    float nh = q_st > 1.0e-7f ? rho * sv_pos(stone_n[idx]) : 0.0f;
                    if (nh > 1.0e-9f) {
                        float rho_h = stone_rho;
                        if (stone_v != nullptr) {
                            float qvh = stone_v[idx];
                            if (qvh > 1.0e-12f) {
                                rho_h = fminf(900.0f, fmaxf(stone_shape ? 300.0f : 50.0f, q_st / qvh));
                            }
                        }
                        float mass_h = rho * q_st;
                        float v_mean = mass_h / (rho_h * nh);
                        if (stone_shape && (v_mean < SV_VMIN_HAIL || v_mean > SV_VMAX_HAIL)) {
                            v_mean = fminf(SV_VMAX_HAIL, fmaxf(SV_VMIN_HAIL, v_mean));
                            nh = mass_h / (v_mean * rho_h);
                        }
                        float dmh = cbrtf(__fdiv_rn(6.0f * v_mean, SV_PI));
                        float lam = (stone_shape ? SV_CBRT24 : SV_CBRT6) / fmaxf(dmh, 1.0e-5f);
                        float x_tail = stone_shape ? sv_gamma_tail_x(nh) : sv_pos(__logf(nh * 2000.0f));
                        float d_mm = fminf(150.0f, 1000.0f * x_tail / lam);
                        if (d_mm > hail_col_mm) hail_col_mm = d_mm;
                    }
                } else if (rho * q_st > 1.0e-6f) {
                    const float mass_g = rho * q_st;
                    float n0 = stone_n0;
                    if (n0 == 0.0f) {
                        const float zans = 3.0f + (2.0f / 7.0f) * (__logf(mass_g) * 0.43429448f + 8.0f);
                        n0 = __expf(fminf(6.0f, fmaxf(2.0f, zans)) * 2.30258509f);
                    }
                    const float lam = sqrtf(sqrtf(n0 * stone_rho * SV_PI / mass_g));
                    const float x_tail = sv_pos(__logf(n0 / (lam * SV_NTAIL)));
                    const float d_mm = fminf(150.0f, 1000.0f * x_tail / lam);
                    if (d_mm > hail_col_mm) hail_col_mm = d_mm;
                }
            }
        }

        z_bot = z_top;
        w_bot = w_top;
    }

    out_uh25[c] = uh25;
    out_uh03[c] = uh03;
    if (fold) {
        out_uh25_min[c] = fminf(out_uh25_min[c], uh25);
        out_uh03_min[c] = fminf(out_uh03_min[c], uh03);
        out_uh02_min[c] = fminf(out_uh02_min[c], uh02);
    }

    // The ground lets through no more than its own turbulence allows.
    if (fluxes) {
        float sigma = sv_pos(us);
        if (wthv > 0.0f) sigma = cbrtf(sigma * sigma * sigma + top * SV_KARMAN * SV_G * wthv / (24.0f * thvg));
        carried = fminf(carried, v10_spd + SV_C_UGN * sigma);
    }
    const float gust10 = fmaxf(carried, v10_spd + down_inc);
    out_gust10[c] = gust10;
    // Until its maximum begins the plane holds the gust of the moment: a map of 0 would say calm.
    if (!fold || gust10 > out_max_gust10[c]) out_max_gust10[c] = gust10;

    const float lpi_val = (lpi_den > 1.0f) ? (lpi_num / lpi_den) : 0.0f;
    const float f_m15_use = got_m15 ? flux_m15 : (best_m15_dist < 10.0f ? best_m15_flux : 0.0f);
    const float f1 = 51.24f * f_m15_use;
    const float f2 = 0.244f * iwp;
    const float ltg_rate = 0.2f * sv_pos(fmaf(0.95f, f1, 0.05f * f2));   // from flashes in 5 min

    out_lpi[c] = lpi_val;
    out_ltg_rate[c] = ltg_rate;
    if (fold && ltg_rate > out_ltg_max[c]) out_ltg_max[c] = ltg_rate;

    // The rise of the flash rate against its own recent changes, after Schultz et al. (2009): a one minute
    // mean and a three minute variance, both read where this air column's storm was one step ago.
    const float cx = dz6 > 0.0f ? fminf(1.0f, fmaxf(-1.0f, (um6 / dz6 - frame_u) * dt * rdx * msf)) : 0.0f;
    const float cy = dz6 > 0.0f ? fminf(1.0f, fmaxf(-1.0f, (vm6 / dz6 - frame_v) * dt * rdy * msf)) : 0.0f;
    const int iu = cx > 0.0f ? im : ip, ju = cy > 0.0f ? jm : jp;
    const float ax = fabsf(cx), ay = fabsf(cy);
    const float w00 = (1.0f - ax) * (1.0f - ay), w10 = ax * (1.0f - ay), w01 = (1.0f - ax) * ay, w11 = ax * ay;
    float old_ema = w00 * prev_ema[c] + w10 * prev_ema[j * nx + iu] + w01 * prev_ema[ju * nx + i] + w11 * prev_ema[ju * nx + iu];
    float old_var = w00 * prev_dvar[c] + w10 * prev_dvar[j * nx + iu] + w01 * prev_dvar[ju * nx + i] + w11 * prev_dvar[ju * nx + iu];
    if (dt > 0.0f) {
        if (old_ema == 0.0f && old_var == 0.0f && ltg_rate > 0.0f) {
            // the first flashes seed the mean; they are not a jump
            st_ltg_ema[c] = ltg_rate;
            float init_sig = fmaxf(0.05f * ltg_rate, 0.02f);
            st_ltg_dvar[c] = init_sig * init_sig;
        } else {
            float alpha_e = 1.0f - __expf(__fdiv_rn(-dt, 60.0f));
            float alpha_v = 1.0f - __expf(__fdiv_rn(-dt, 180.0f));
            float innov = ltg_rate - old_ema;
            float dfdt = (60.0f * alpha_e / dt) * innov;  // flashes km-2 min-2
            float sig = sqrtf(fmaxf(old_var, 4.0e-4f));
            float jump_sig = (ltg_rate > 0.01f && dfdt > 0.0f) ? fminf(12.0f, dfdt / sig) : 0.0f;
            if (fold && jump_sig > out_ltg_jump[c]) out_ltg_jump[c] = jump_sig;
            st_ltg_ema[c] = fmaf(alpha_e, innov, old_ema);
            st_ltg_dvar[c] = fmaf(alpha_v, dfdt * dfdt - old_var, old_var);
        }
    } else {
        st_ltg_ema[c] = old_ema;
        st_ltg_dvar[c] = old_var;
    }

    out_hail_diam_2d[c] = hail_col_mm;
    if (fold && hail_col_mm > out_hail_diam_max[c]) out_hail_diam_max[c] = hail_col_mm;
}

// Reduce the lowest mass level to sea level. Sample the temperature and height 100 hPa above it.
// Keep the least and most pressure since the last history write. Zero marks a column without a counted step.
#define SV_SLP_DP      10000.0f
#define SV_SLP_PREF    100000.0f
#define SV_SLP_GZ      9.80665f
#define SV_SLP_DG      0.00335f       // 9.81 - 9.80665
#define SV_SLP_RD      287.0f
#define SV_SLP_LAPSE   0.0065f
#define SV_SLP_TC      290.66f
#define SV_SLP_QUAD    0.005f
#define SV_SLP_VIRT    0.608f
#define SV_SLP_FMAX    3.402823466e+38f

__device__ __forceinline__ float sv_slp_tv(float pk, float theta, float r, int use_theta_m) {
    // Keep the signed mixing ratio for moist potential temperature.
    const float m = use_theta_m ? SV_RV_OVER_RD * r : 0.0f;
    const float v = SV_SLP_VIRT * sv_pos(r);
    const float e = expm1f(SV_KAPPA * log1pf(__fdiv_rn((pk - SV_SLP_PREF), SV_SLP_PREF)));
    const float change = (fmaf(e, v, e) + (v - m)) / (1.0f + m);
    return fmaf(theta, change, theta);
}

extern "C" __global__ void severe_sea_level_pressure(
    const float* __restrict__ p,      // (nz, ny, nx) full pressure, Pa
    const float* __restrict__ php,    // (nz+1, ny, nx) perturbation geopotential, m2 s-2, on the interfaces
    const float* __restrict__ phb,    // (nz+1, ny, nx) or (nz+1,) base geopotential
    int phb3d,
    const float* __restrict__ thp,    // (nz, ny, nx) potential temperature, K, less thb
    const float* __restrict__ thb,    // (nz, ny, nx) or (nz,)
    int thb3d,
    int use_theta_m,                  // 1: thp + thb is moist, theta (1 + Rv/Rd qv)
    const float* __restrict__ qv,     // (nz, ny, nx) kg/kg, or null: dry
    int nx, int ny, int nz,           // nz >= 5
    int counted_only,                 // 1: leave cells alone whose planes hold no counted step (0)
    float* __restrict__ least,        // (ny, nx) Pa, in and out; 0: no counted step yet
    float* __restrict__ most          // (ny, nx) Pa, in and out; 0: no counted step yet
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int n2d = nx * ny;
    if (c >= n2d) return;
    const float old_min = least[c];
    if (counted_only && old_min == 0.0f) return;

    // Keep the last pair if the column ends before the pressure falls by 100 hPa.
    const float p0 = p[c];
    const float pr = p0 - SV_SLP_DP;
    int a = 1;
    float pb = p0, pa = p[n2d + c];
    while (a < nz - 1 && p0 - pa < SV_SLP_DP) {
        pb = pa;
        ++a;
        pa = p[a * n2d + c];
    }
    const int b = a - 1;
    const int ia = a * n2d + c, ib = ia - n2d;
    const float f = log1pf((pr - pb) / pb) / log1pf((pa - pb) / pb);

    const float tb = thp[ib] + (thb3d ? thb[ib] : thb[b]);
    const float ta = thp[ia] + (thb3d ? thb[ia] : thb[a]);
    const float tvb = sv_slp_tv(pb, tb, qv ? qv[ib] : 0.0f, use_theta_m);
    const float tva = sv_slp_tv(pa, ta, qv ? qv[ia] : 0.0f, use_theta_m);
    const float tr = fmaf(f, tva - tvb, tvb);

    // The two mass levels share interface a. Reuse the lowest interfaces where they overlap.
    const float ph0 = php[c] + (phb3d ? phb[c] : phb[0]);
    const float ph1 = php[n2d + c] + (phb3d ? phb[n2d + c] : phb[1]);
    const float lower = b == 0 ? ph0 : (b == 1 ? ph1 : php[ib] + (phb3d ? phb[ib] : phb[b]));
    const float middle = a == 1 ? ph1 : php[ia] + (phb3d ? phb[ia] : phb[a]);
    const float upper = php[ia + n2d] + (phb3d ? phb[ia + n2d] : phb[a + 1]);
    const float zb = __fdiv_rn(0.5f * (lower + middle), SV_SLP_GZ);
    const float za = __fdiv_rn(0.5f * (middle + upper), SV_SLP_GZ);
    const float zr = fmaf(f, za - zb, zb);

    const float power = SV_SLP_LAPSE * SV_SLP_RD / SV_G;
    const float ts = fmaf(tr, expm1f(power * log1pf(SV_SLP_DP / pr)), tr);
    float tl = fmaf(SV_SLP_LAPSE, zr, tr);
    if (ts <= SV_SLP_TC && tl >= SV_SLP_TC) {
        tl = SV_SLP_TC;
    } else {
        const float d = ts - SV_SLP_TC;
        tl = fmaf(-SV_SLP_QUAD, d * d, SV_SLP_TC);
    }

    // Twice the lowest height is (ph0 + ph1) / SV_SLP_GZ.
    // Carry the division remainders into the small correction for the two values of gravity.
    const float sum = tl + ts;
    const float y = (ph0 + ph1) / sum;
    const float dy = (fmaf(-y, tl, ph0) + fmaf(-y, ts, ph1)) / sum;
    const float x = __fdiv_rn(y, SV_SLP_RD);
    const float dx = __fdiv_rn((fmaf(-x, SV_SLP_RD, y) + fmaf(y, SV_SLP_DG / SV_SLP_GZ, dy)), SV_SLP_RD);
    const float slp = fmaf(p0, expm1f(x + dx), p0);

    if (!(slp > 0.0f && slp <= SV_SLP_FMAX)) return;
    if (old_min == 0.0f || slp < old_min) least[c] = slp;
    if (slp > most[c]) most[c] = slp;
}
