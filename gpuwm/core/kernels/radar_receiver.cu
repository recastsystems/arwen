// What a WSR-88D's receiver makes of a model atmosphere, in single precision.
//
// Five entry points, run in this order for each radar (gpuwm/radar_receiver.py):
//
//   radar_receiver_intrinsic   hydrometeors of one block of model levels ->
//                              additive S-band scattering of each cell
//   radar_receiver_horizon     terrain -> the elevation angle below which a
//                              ray is blocked, per azimuth and range
//   radar_receiver_sample      cells -> the power-weighted mean of the beam at
//                              each gate (azimuth x elevation Gauss-Hermite)
//   radar_receiver_propagate   two-way attenuation and differential phase
//                              along each ray
//   radar_receiver_detect      noise, sensitivity, range folding, velocity
//                              folding and the Level II codes
//
// Scattering is the S-band bulk operator the simulated-radar door already uses
// (tools/rustwx/vendor/bowecho, wrf_radar_physics.rs, Apache-2.0/MIT), term for
// term but one: the loss in liquid water, which that door does not apply at S
// band, is RR_LIQUID below.  The sampling errors are the pulse-pair and power-estimate variances of
// Doviak and Zrnic (Doppler Radar and Weather Observations, 1993, ch. 6) and,
// for the dual-polarization moments, of Melnikov and Zrnic (2004, 2007).

#define RR_AE 8494666.7f            /* 4/3 of the 6371 km Earth radius, m */
#define RR_PI 3.14159265358979f
#define RR_DEG 0.017453292519943f
#define RR_DB 4.342944819f          /* 10 / ln 10 */
#define RR_ZMAX 1.0e15f
// One-way loss in liquid water at 2.8 GHz and 10 C, dB km-1 per g m-3: ITU-R
// P.840 for small drops.  With the drop-shape factor below it gives 0.028
// dB/km at 100 mm/h, where ITU-R P.838-3 has 0.033.
#define RR_LIQUID 0.0054f

__device__ __forceinline__ float rr_clamp(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

struct RrSpecies {
    float density, mu, n0, number, fall_a, fall_b, fall_max;
    float g_num, g_mass, g_m6, fall1, fall2;   // gamma-function constants
};

struct RrOut { float zh, zv, cre, cim, kdp, ah, av, zfall; };

// kind: 0 cloud water, 1 rain, 2 cloud ice, 3 snow, 4 graupel, 5 hail
__device__ __forceinline__ float rr_axis_ratio(float d_mm) {
    if (d_mm < 0.5f) return 1.0f;
    const float d = fminf(d_mm, 8.0f);
    return rr_clamp(0.9951f + d * (0.02510f + d * (-0.03644f + d * (0.005303f - 0.0002492f * d))),
                    0.56f, 1.0f);
}

__device__ __forceinline__ void rr_species(
    int kind, const RrSpecies s, float q, float n, float vol, float t, float rho_air,
    float penalty, RrOut& o)
{
    if (!(q > 0.0f) || !(rho_air > 0.0f) || !(q < 1.0f)) return;
    const float mass = q * rho_air;
    float density = s.density;
    if (vol > 0.0f) density = q / vol;
    density = rr_clamp(density, 50.0f, 1000.0f);
    const float mc = __fdiv_rn(RR_PI * density, 6.0f);
    float number = 0.0f;
    if (n > 0.0f) number = n * rho_air;
    else if (s.number > 0.0f) number = s.number;
    float lam;
    if (number > 0.0f) {
        lam = cbrtf(mc * number * (s.g_mass / s.g_num) / mass);
    } else {
        lam = powf(mc * s.n0 * s.g_mass / mass, 1.0f / (s.mu + 4.0f));
        number = s.n0 * s.g_num / powf(lam, s.mu + 1.0f);
    }
    if (!(lam > 0.0f) || !(lam < 1.0e12f) || !(number > 0.0f)) return;
    const float d1 = 1000.0f / lam;                      // 1/lambda, mm
    const float d3 = d1 * d1 * d1;
    const float diam = rr_clamp((s.mu + 4.0f) * d1, 0.001f, 8.0f);

    float wet = 0.0f;
    if (kind <= 1) wet = 1.0f;
    else if (kind >= 3) {
        const float x = rr_clamp(__fdiv_rn(t - 268.15f, 6.0f), 0.0f, 1.0f);
        wet = x * x * (3.0f - 2.0f * x);
    }
    float diel = 1.0f;
    if (kind >= 2) {
        const float a = (1.0f - wet) * 0.43474130238568f * __fdiv_rn(density, 917.0f) + wet;  // sqrt(0.189)
        diel = a * a;
    }
    const float zh = rr_clamp(number * (s.g_m6 / s.g_num) * d3 * d3 * diel, 0.0f, RR_ZMAX);
    if (!(zh > 0.0f)) return;

    const float aniso = kind <= 1 ? 1.0f - rr_axis_ratio(diam) : 0.0f;
    const float mixed = 4.0f * wet * (1.0f - wet);
    float zdr = 0.0f, rho = 0.9995f, phase = 0.0f, kdp = 0.0f, ah = 0.0f;
    const float wc = mass * 1000.0f;                     // g m-3
    switch (kind) {
        case 0: ah = RR_LIQUID * wc; break;
        case 1: zdr = rr_clamp(15.0f * aniso, 0.0f, 5.0f); rho = 0.998f;
                kdp = 8.0f * wc * aniso; ah = RR_LIQUID * wc * (1.0f + 2.0f * aniso); break;
        case 2: zdr = 0.6f; rho = 0.985f; phase = -0.5f; break;
        case 3: zdr = 0.35f * (1.0f - wet) + 0.1f * wet; rho = 0.98f - 0.11f * mixed;
                phase = 2.0f * wet; kdp = 0.25f * wc * wet; ah = 0.008f * wc * wet; break;
        case 4: zdr = 0.15f * (1.0f - wet) + 0.05f * wet; rho = 0.985f - 0.09f * mixed;
                phase = 4.0f * wet; kdp = 0.2f * wc * wet; ah = 0.01f * wc * wet; break;
        default: zdr = 0.05f * (1.0f - wet); rho = 0.99f - 0.08f * mixed;
                phase = 6.0f * wet; kdp = 0.1f * wc * wet; ah = 0.012f * wc * wet; break;
    }
    rho = rr_clamp(rho - penalty, 0.0f, 1.0f);
    const float zv = zh * expf(__fdiv_rn(-zdr, RR_DB));
    const float cov = rho * sqrtf(zh) * sqrtf(zv);
    const float ph = phase * RR_DEG;
    const float corr = rr_clamp(powf(1.225f / rho_air, 0.4f), 0.7f, 2.0f);
    const float fall = fminf(s.fall_a * powf(d1, s.fall_b) * s.fall1 * corr, s.fall_max);

    o.zh += zh; o.zv += zv;
    o.cre += cov * cosf(ph); o.cim += cov * sinf(ph);
    o.kdp += kdp; o.ah += ah; o.av += ah * rr_clamp(1.0f - 0.08f * zdr, 0.5f, 1.0f);
    o.zfall += zh * fall;
}

// One block of nk levels of a cropped box.  Species pointers may be null.
// `refl` is the scheme's own 10 cm reflectivity (REFL_10CM, dBZ), or null.
// Where the history has it, the cell's echo is that strong: the scheme knows
// its own size distributions, which the operator's fixed ones miss by 10 dB in
// the snow and ice of a Thompson storm.  The species then set only how the
// echo is shared, so its ZDR, correlation, phase and fall speed; propagation
// follows their mass and is left as it is.
// a = (zh, zv, cov_re, cov_im); b = (kdp, ah, av, zh * fall speed);
// c = (wind along local east and north turned to the radar's own, w, 0).
extern "C" __global__ void radar_receiver_intrinsic(
    const float* __restrict__ temp, const float* __restrict__ rho_air,
    const float* __restrict__ u, const float* __restrict__ v, const float* __restrict__ w,
    const float* __restrict__ cosg, const float* __restrict__ sing,
    const float* refl,
    const float* q0, const float* n0, const float* v0,
    const float* q1, const float* n1, const float* v1,
    const float* q2, const float* n2, const float* v2,
    const float* q3, const float* n3, const float* v3,
    const float* q4, const float* n4, const float* v4,
    const float* q5, const float* n5, const float* v5,
    const float* __restrict__ constants,     // [6][12], one RrSpecies per kind
    float4* __restrict__ a, float4* __restrict__ b, float4* __restrict__ c,
    float penalty, int n2d, int nk)
{
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)n2d * nk) return;
    const float* q[6] = {q0, q1, q2, q3, q4, q5};
    const float* n[6] = {n0, n1, n2, n3, n4, n5};
    const float* vo[6] = {v0, v1, v2, v3, v4, v5};
    const int col = (int)(id % n2d);
    RrOut o = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const float t = temp[id], ra = rho_air[id];
    for (int kind = 0; kind < 6; ++kind) {
        if (!q[kind]) continue;
        const float* k = constants + 12 * kind;
        const RrSpecies s = {k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], k[8], k[9], k[10], k[11]};
        rr_species(kind, s, q[kind][id], n[kind] ? n[kind][id] : 0.0f,
                   vo[kind] ? vo[kind][id] : 0.0f, t, ra, penalty, o);
    }
    if (refl) {
        const float own = refl[id] > -30.0f ? expf(__fdiv_rn(fminf(refl[id], 90.0f), RR_DB)) : 0.0f;
        if (o.zh > 0.0f) {
            const float s = own / o.zh;
            o.zh = own; o.zv *= s; o.cre *= s; o.cim *= s; o.zfall *= s;
        } else {
            o.zh = o.zv = own; o.cre = 0.99f * own;
        }
    }
    a[id] = make_float4(o.zh, o.zv, o.cre, o.cim);
    b[id] = make_float4(o.kdp, o.ah, o.av, o.zfall);
    // The great circle from the radar arrives at a cell turned by g from the
    // azimuth it left on; turning the wind by -g lets every gate use its own
    // ray's azimuth.
    const float ue = u[id], vn = v[id], cg = cosg[col], sg = sing[col];
    c[id] = make_float4(ue * cg - vn * sg, ue * sg + vn * cg, w[id], 0.0f);
}

// ---------------------------------------------------------------- geometry

struct RrGrid {
    const float* e; const float* n;     // cell positions about the radar, m
    int nx, ny;                         // of the cropped box
    float fit[12];                      // first guess: i and j as quadratics
};

// Fractional (i, j) of a point e, n metres east and north of the radar.
// Newton on the cells' own positions, so any map projection serves.  Returns
// 0 where the point is outside the box.
__device__ __forceinline__ int rr_locate(const RrGrid& g, float pe, float pn, float& fi, float& fj)
{
    const float x = pe * 1.0e-5f, y = pn * 1.0e-5f;
    fi = g.fit[0] + x * g.fit[1] + y * g.fit[2] + x * x * g.fit[3] + x * y * g.fit[4] + y * y * g.fit[5];
    fj = g.fit[6] + x * g.fit[7] + y * g.fit[8] + x * x * g.fit[9] + x * y * g.fit[10] + y * y * g.fit[11];
    float step = 1.0e9f;
    bool flat = false;
    // One way out, the loop's own condition: the threads of a warp then meet again after it on every compiler.
    for (int it = 0; it < 6 && !flat && !(step < 1.0e-3f); ++it) {
        int i = (int)floorf(fi), j = (int)floorf(fj);
        i = i < 0 ? 0 : (i > g.nx - 2 ? g.nx - 2 : i);
        j = j < 0 ? 0 : (j > g.ny - 2 ? g.ny - 2 : j);
        const int c00 = j * g.nx + i, c10 = c00 + 1, c01 = c00 + g.nx, c11 = c01 + 1;
        const float a = fi - i, b = fj - j;
        const float e00 = g.e[c00], e10 = g.e[c10], e01 = g.e[c01], e11 = g.e[c11];
        const float n00 = g.n[c00], n10 = g.n[c10], n01 = g.n[c01], n11 = g.n[c11];
        const float exx = e11 - e10 - e01 + e00, nxx = n11 - n10 - n01 + n00;
        const float re = pe - (e00 + a * (e10 - e00) + b * (e01 - e00) + a * b * exx);
        const float rn = pn - (n00 + a * (n10 - n00) + b * (n01 - n00) + a * b * nxx);
        const float ea = e10 - e00 + b * exx, eb = e01 - e00 + a * exx;
        const float na = n10 - n00 + b * nxx, nb = n01 - n00 + a * nxx;
        const float det = ea * nb - eb * na;
        flat = !(fabsf(det) > 0.0f);
        if (!flat) {
            const float da = (re * nb - eb * rn) / det, db = (ea * rn - re * na) / det;
            fi += da; fj += db;
            step = fabsf(da) + fabsf(db);
        }
    }
    // A cell's edge is held to a thousandth of a cell, the last step's size.
    if (flat || !(step < 0.02f)) return 0;
    if (!(fi >= -1.0e-3f && fj >= -1.0e-3f && fi <= g.nx - 1 + 1.0e-3f && fj <= g.ny - 1 + 1.0e-3f)) return 0;
    fi = rr_clamp(fi, 0.0f, g.nx - 1.0f);
    fj = rr_clamp(fj, 0.0f, g.ny - 1.0f);
    return 1;
}

// Height above the antenna and ground range of slant range r at elevation el,
// written so that no two large numbers are subtracted.
__device__ __forceinline__ void rr_beam(float r, float sinel, float cosel, float& h, float& s)
{
    const float q = r * r + 2.0f * r * RR_AE * sinel;
    h = q / (sqrtf(RR_AE * RR_AE + q) + RR_AE);
    s = RR_AE * asinf(rr_clamp(r * cosel / (RR_AE + h), -1.0f, 1.0f));
}

extern "C" __global__ void radar_receiver_horizon(
    const float* __restrict__ e, const float* __restrict__ n, const float* __restrict__ terrain,
    const float* __restrict__ fit, float* __restrict__ horizon,
    int nx, int ny, int az0, int naz, int nr, float az_step, float dr, float skip_m, float antenna)
{
    const int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= naz) return;
    RrGrid g; g.e = e; g.n = n; g.nx = nx; g.ny = ny;
    for (int k = 0; k < 12; ++k) g.fit[k] = fit[k];
    const float az = (az0 + row + 0.5f) * az_step * RR_DEG;
    const float sa = sinf(az), ca = cosf(az);
    float top = -RR_PI;
    for (int k = 0; k < nr; ++k) {
        horizon[(size_t)row * nr + k] = top;       // ground nearer than this gate
        const float s = (k + 0.5f) * dr;
        float fi, fj;
        if (s < skip_m || !rr_locate(g, s * sa, s * ca, fi, fj)) continue;
        const int i = min((int)fi, nx - 2), j = min((int)fj, ny - 2);
        const float a = fi - i, b = fj - j;
        const int c = j * nx + i;
        const float ht = (1.f - b) * ((1.f - a) * terrain[c] + a * terrain[c + 1])
                       + b * ((1.f - a) * terrain[c + nx] + a * terrain[c + nx + 1]);
        if (!(ht > -1000.0f)) continue;
        top = fmaxf(top, (ht - antenna) / s - __fdiv_rn(0.5f * s, RR_AE));
    }
}

// Beam mean at each gate of one cut.  Fields that leave here:
// p = (zh, zv, cov_re, cov_im), all zero where there is no echo and zh = -1
// where the beam's centre is outside the model: nothing is ever drawn there.
// m = (kdp, ah, av, unused);  d = (radial velocity, its variance in the beam)
extern "C" __global__ void radar_receiver_sample(
    const float* __restrict__ e, const float* __restrict__ n, const float* __restrict__ fit,
    const float* __restrict__ z,
    const float4* __restrict__ a, const float4* __restrict__ b, const float4* __restrict__ c,
    const float* __restrict__ horizon,
    const float* __restrict__ ray_azimuth,
    const float* __restrict__ quad,          // [3] azimuth (offset, weight) then [5] elevation
    float4* __restrict__ p, float4* __restrict__ m, float2* __restrict__ d,
    int nx, int ny, int nz, int naz, int ng, int haz0, int hnaz, int hnr,
    float haz_step, float first_m, float gate_m, float elevation, float antenna)
{
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)naz * ng) return;
    const int ray = (int)(id / ng), gate = (int)(id % ng);
    RrGrid g; g.e = e; g.n = n; g.nx = nx; g.ny = ny;
    for (int k = 0; k < 12; ++k) g.fit[k] = fit[k];
    const float r = first_m + gate * gate_m;
    const size_t n2d = (size_t)nx * ny;

    float total = 0.f, zh = 0.f, zv = 0.f, cre = 0.f, cim = 0.f, kdp = 0.f, ah = 0.f, av = 0.f;
    // Velocities are summed about the first one, so that their variance is not
    // the difference of two large numbers.
    float v0 = 0.f, vs = 0.f, vv = 0.f;
    int inside = 0, seen = 0;
    for (int ia = 0; ia < 3; ++ia) {
        const float az = (ray_azimuth[ray] + quad[2 * ia]) * RR_DEG;
        const float wa = quad[2 * ia + 1];
        const float sa = sinf(az), ca = cosf(az);
        // Row of the horizon table this azimuth falls in.
        float hz = (ray_azimuth[ray] + quad[2 * ia]) / haz_step - haz0;
        const float turn = 360.0f / haz_step;
        if (hz < 0.0f) hz += turn;
        if (hz >= turn) hz -= turn;
        const int hrow = min((int)hz, hnaz - 1);
        for (int ie = 0; ie < 5; ++ie) {
            const float el = (elevation + quad[6 + 2 * ie]) * RR_DEG;
            const float wt = wa * quad[7 + 2 * ie];
            const float sinel = sinf(el), cosel = cosf(el);
            float h, s;
            rr_beam(r, sinel, cosel, h, s);
            float fi, fj;
            const int centre = (ia == 1 && ie == 2);
            if (!rr_locate(g, s * sa, s * ca, fi, fj)) continue;
            const float height = h + antenna;
            const int i = min((int)fi, nx - 2), j = min((int)fj, ny - 2);
            const float x = fi - i, y = fj - j;
            const float wc[4] = {(1.f - x) * (1.f - y), x * (1.f - y), (1.f - x) * y, x * y};
            const size_t col[4] = {(size_t)j * nx + i, (size_t)j * nx + i + 1,
                                   (size_t)(j + 1) * nx + i, (size_t)(j + 1) * nx + i + 1};
            float good = 0.f;
            float4 sa4 = make_float4(0.f, 0.f, 0.f, 0.f), sb4 = sa4, sc4 = sa4;
            for (int k4 = 0; k4 < 4; ++k4) {
                if (!(wc[k4] > 0.0f)) continue;
                const float* zc = z + col[k4];
                if (!(zc[0] > -2000.0f)) continue;       // a cell the model does not cover
                good += wc[k4];
                if (height >= zc[(size_t)(nz - 1) * n2d]) continue;   // above the model: no echo
                int lo = 0, hi = nz - 1;
                while (hi - lo > 1) {
                    const int mid = (lo + hi) >> 1;
                    if (zc[(size_t)mid * n2d] <= height) lo = mid; else hi = mid;
                }
                const float zl = zc[(size_t)lo * n2d], zu = zc[(size_t)hi * n2d];
                const float f = rr_clamp((height - zl) / (zu - zl), 0.0f, 1.0f);
                const size_t cl = (size_t)lo * n2d + col[k4], cu = (size_t)hi * n2d + col[k4];
                const float wl = wc[k4] * (1.f - f), wu = wc[k4] * f;
                const float4 al = a[cl], au = a[cu], bl = b[cl], bu = b[cu], ul = c[cl], uu = c[cu];
                sa4.x += wl * al.x + wu * au.x; sa4.y += wl * al.y + wu * au.y;
                sa4.z += wl * al.z + wu * au.z; sa4.w += wl * al.w + wu * au.w;
                sb4.x += wl * bl.x + wu * bu.x; sb4.y += wl * bl.y + wu * bu.y;
                sb4.z += wl * bl.z + wu * bu.z; sb4.w += wl * bl.w + wu * bu.w;
                sc4.x += wl * ul.x + wu * uu.x; sc4.y += wl * ul.y + wu * uu.y;
                sc4.z += wl * ul.z + wu * uu.z;
            }
            if (!(good > 0.5f)) continue;
            if (centre) inside = 1;
            total += wt;
            // A blocked part of the beam brings no power back: it stays in the
            // beam's weight and adds nothing.
            const int hr = min((int)(s / gate_m), hnr - 1);
            if (el < horizon[(size_t)hrow * hnr + hr]) continue;
            const float norm = wt / good;
            zh += norm * sa4.x; zv += norm * sa4.y; cre += norm * sa4.z; cim += norm * sa4.w;
            kdp += norm * sb4.x; ah += norm * sb4.y; av += norm * sb4.z;
            if (sa4.x > 0.0f) {
                const float loc = el + __fdiv_rn(s, RR_AE);
                const float vr = (sc4.x * sa + sc4.y * ca) / good * cosf(loc)
                               + (sc4.z / good - sb4.w / sa4.x) * sinf(loc);
                if (!seen) { v0 = vr; seen = 1; }
                vs += norm * sa4.x * (vr - v0);
                vv += norm * sa4.x * (vr - v0) * (vr - v0);
            }
        }
    }
    if (!inside || !(total > 0.0f)) {
        p[id] = make_float4(-1.f, 0.f, 0.f, 0.f);
        m[id] = make_float4(0.f, 0.f, 0.f, 0.f);
        d[id] = make_float2(0.f, 0.f);
        return;
    }
    const float in = 1.0f / total;
    p[id] = make_float4(zh * in, zv * in, cre * in, cim * in);
    m[id] = make_float4(kdp * in, ah * in, av * in, 0.f);
    const float vm = zh > 0.0f ? vs / zh : 0.0f;
    d[id] = make_float2(zh > 0.0f ? v0 + vm : 0.0f, zh > 0.0f ? fmaxf(vv / zh - vm * vm, 0.0f) : 0.0f);
}

// Along each ray: the two-way loss of each channel, and of their covariance the
// geometric mean of the two (the covariance is a product of one H and one V
// amplitude).  Scaling it by one channel's loss alone would lower the
// correlation coefficient behind every storm.
// p becomes (zh, zv, |covariance|, differential phase in degrees), attenuated.
extern "C" __global__ void radar_receiver_propagate(
    float4* __restrict__ p, const float4* __restrict__ m,
    int naz, int ng, float gate_km, float first_km, float phase0)
{
    const int ray = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ray >= naz) return;
    float lh = 0.f, lv = 0.f, phi = 0.f;                  // dB, dB, degrees; two-way
    for (int k = 0; k < ng; ++k) {
        const size_t id = (size_t)ray * ng + k;
        const float4 x = p[id], y = m[id];
        // Half a gate to its centre, half a gate to its far edge.
        lh += y.y * gate_km; lv += y.z * gate_km; phi += y.x * gate_km;
        if (x.x > 0.0f) {
            const float cov = sqrtf(x.z * x.z + x.w * x.w);
            float deg = phase0 + phi + __fdiv_rn(atan2f(x.w, x.z), RR_DEG);
            deg -= 360.0f * floorf(__fdiv_rn(deg, 360.0f));
            p[id] = make_float4(x.x * expf(__fdiv_rn(-lh, RR_DB)), x.y * expf(__fdiv_rn(-lv, RR_DB)),
                                cov * expf(__fdiv_rn(-0.5f * (lh + lv), RR_DB)), deg);
        }
        lh += y.y * gate_km; lv += y.z * gate_km; phi += y.x * gate_km;
    }
}

// ---------------------------------------------------------------- receiver

__device__ __forceinline__ unsigned int rr_mix(unsigned int h) {
    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16;
    return h;
}

// A standard normal number that depends only on the seed, gate and channel, so
// the same request always writes the same file.
__device__ __forceinline__ float rr_normal(unsigned int seed, unsigned int id, unsigned int channel) {
    const unsigned int h = rr_mix(rr_mix(seed + 0x9e3779b9u * channel) ^ id);
    const unsigned int k = rr_mix(h + 0x7f4a7c15u);
    const float u1 = ((h >> 8) + 0.5f) * (1.0f / 16777216.0f);
    const float u2 = (k >> 8) * (1.0f / 16777216.0f);
    return rr_clamp(sqrtf(-2.0f * logf(u1)) * cosf(2.0f * RR_PI * u2), -3.0f, 3.0f);
}

struct RrPulses { float t; float count; };

// Variance of a power estimate from `count` pulses, relative to the power,
// at high signal: one over the number of independent samples among them.
__device__ __forceinline__ float rr_dependent(float lambda, float width, RrPulses q) {
    const float x = lambda / (4.0f * 1.7724539f * width * q.t * q.count);
    return fminf(x, 1.0f);
}

// Codes: 0 below threshold or outside the model, 1 range folded, 2.. value.
extern "C" __global__ void radar_receiver_detect(
    const float4* __restrict__ p, const float2* __restrict__ d,
    unsigned char* __restrict__ ref, unsigned char* __restrict__ zdr,
    unsigned short* __restrict__ phi, unsigned char* __restrict__ rho,
    unsigned char* __restrict__ vel, unsigned char* __restrict__ sw,
    int naz, int ng, int ray0, int ng_ref, int ng_vel, int trip_gates, int sz2,
    float first_m, float gate_m, float lambda, float dbz0, float turbulence,
    float t_surv, float n_surv, float t_dop, float n_dop, int ref_from_doppler,
    float snr_db, float snr_vel_db, float overlay_db, unsigned int seed)
{
    const long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (long long)naz * ng) return;
    const int ray = (int)(id / ng), gate = (int)(id % ng);
    const float4 x = p[id];
    const unsigned int key = (unsigned int)(ray0 + ray) * 4096u + (unsigned int)gate;
    unsigned char c_ref = 0, c_zdr = 0, c_rho = 0, c_vel = 0, c_sw = 0;
    unsigned short c_phi = 0;
    const float r = first_m + gate * gate_m;
    const float r_km = 0.001f * r;
    // Reflectivity whose echo equals the receiver's noise at this range.
    const float znoise = expf(__fdiv_rn(dbz0, RR_DB)) * r_km * r_km;
    const float snr = x.x > 0.0f ? x.x / znoise : 0.0f;
    const float width = sqrtf(d[id].y + turbulence * turbulence);
    const float floor_snr = 0.5f;

    if (ref && gate < ng_ref && snr > floor_snr) {
        const int doppler = ref_from_doppler && gate < trip_gates;
        const RrPulses q = {doppler ? t_dop : t_surv, doppler ? n_dop : n_surv};
        const float dep = rr_dependent(lambda, width, q);
        const float is = 1.0f / snr;
        const float sd = sqrtf(dep + (2.0f * is + is * is) / q.count);
        const float gain = RR_DB * sd * rr_normal(seed, key, 1u);
        if (RR_DB * logf(snr) + gain >= snr_db) {
            const float dbz = RR_DB * logf(x.x) + gain;
            c_ref = (unsigned char)rr_clamp(rintf(2.0f * dbz + 66.0f), 2.0f, 255.0f);
            if (x.y > 0.0f) {
                const float iv = znoise / x.y;
                const float co = rr_clamp(x.z / (sqrtf(x.x) * sqrtf(x.y)), 0.05f, 1.0f);
                const float lost = 1.0f - co * co;
                const float cross = (is + iv + is * iv) / (2.0f * q.count);
                const float sz = sqrtf(2.0f * lost * dep + (2.0f * is + 2.0f * iv + is * is + iv * iv) / q.count);
                const float zd = RR_DB * (logf(x.x) - logf(x.y) + sz * rr_normal(seed, key, 2u));
                const float sr = sqrtf(0.5f * lost * lost * dep + cross);
                const float rh = co + sr * rr_normal(seed, key, 3u);
                const float sp = __fdiv_rn(sqrtf(0.5f * lost * dep + cross) / co, RR_DEG);
                float ph = x.w + sp * rr_normal(seed, key, 4u);
                ph -= 360.0f * floorf(__fdiv_rn(ph, 360.0f));
                c_zdr = (unsigned char)rr_clamp(rintf(16.0f * zd + 128.0f), 2.0f, 255.0f);
                c_rho = (unsigned char)rr_clamp(rintf(300.0f * rh - 60.5f), 2.0f, 255.0f);
                c_phi = (unsigned short)rr_clamp(rintf(2.8361f * ph + 2.0f), 2.0f, 1023.0f);
            }
        }
    }
    if (vel && gate < ng_vel && snr > floor_snr) {
        // Echoes of earlier pulses arrive together with this gate's own.
        const float own = x.x / (r_km * r_km);
        float first = 0.0f, rest = 0.0f;            // strongest other trip, all the others
        for (int k = gate % trip_gates; k < ng; k += trip_gates) {
            if (k == gate) continue;
            const float zk = p[(size_t)ray * ng + k].x;
            if (!(zk > 0.0f)) continue;
            const float rk = 0.001f * (first_m + k * gate_m);
            const float pk = zk / (rk * rk);
            if (pk > first) { rest += first; first = pk; } else rest += pk;
        }
        const float need = expf(__fdiv_rn(overlay_db, RR_DB));
        int clear = own >= need * (first + rest);
        float leak = first + rest;
        if (!clear && sz2) {
            // SZ-2 phase coding separates the two strongest trips, the weaker
            // one while it is within 30 dB of the stronger.
            clear = own >= need * rest && own * 1000.0f >= first;
            leak = rest + 1.0e-4f * first;
        }
        const float is = (expf(__fdiv_rn(dbz0, RR_DB)) + leak) / own;
        const float va = lambda / (4.0f * t_dop);
        const float wn = 2.0f * RR_PI * width / (2.0f * va);         // pi w / va
        const float rho1 = expf(-0.5f * wn * wn);
        const float rho2 = rho1 * rho1 * rho1 * rho1;
        const float amp = __fdiv_rn(va, RR_PI);
        const float noise = amp * amp * (is * is + 2.0f * is * (1.0f - rho2)) / (2.0f * n_dop * rho1 * rho1);
        const float span = 8.0f * 1.7724539f * n_dop * t_dop;
        const float sv = fminf(sqrtf(lambda * width / span + noise), va);
        const float swd = sqrtf(3.0f * lambda * width / (8.0f * span) + 0.5f * noise);
        if (RR_DB * logf(snr) >= snr_vel_db) {
            if (clear) {
                float f = d[id].x + sv * rr_normal(seed, key, 5u);
                f -= 2.0f * va * floorf((f + va) / (2.0f * va));
                c_vel = (unsigned char)rr_clamp(rintf(2.0f * f + 129.0f), 2.0f, 255.0f);
                const float s = rr_clamp(width + swd * rr_normal(seed, key, 6u), 0.0f, va);
                c_sw = (unsigned char)rr_clamp(rintf(2.0f * s + 129.0f), 2.0f, 255.0f);
            } else {
                c_vel = 1; c_sw = 1;
            }
        }
    }
    if (ref) { ref[id] = c_ref; zdr[id] = c_zdr; rho[id] = c_rho; phi[id] = c_phi; }
    if (vel) { vel[id] = c_vel; sw[id] = c_sw; }
}
