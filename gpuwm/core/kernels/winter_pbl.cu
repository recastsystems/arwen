/*
 * Winter boundary layer of the hrrr_next suite: gpuwm's own code, Apache License 2.0.
 * Warm daytime columns over snow-free land keep MYNN's own tendencies.  32-bit throughout, no #include.
 */

typedef struct HexPblField {
    float *data;
    long long sc;
    long long sk;
} HexPblField;

typedef struct HexPblJob {
    unsigned int abi_version;
    unsigned int struct_bytes;
    int ncell;
    int nlev;
    float dt;
    unsigned int flags;

    HexPblField theta;
    HexPblField temp;
    HexPblField pressure;
    HexPblField rho;
    HexPblField dz;
    HexPblField u;
    HexPblField v;
    HexPblField w;
    HexPblField qv;
    HexPblField qke;

    HexPblField qc;
    HexPblField qi;
    HexPblField qr;
    HexPblField qs;
    HexPblField qg;
    HexPblField cloud;

    HexPblField dx_m;
    HexPblField hfx;
    HexPblField qfx;
    HexPblField ust;
    HexPblField hpbl;
    HexPblField xland;
    HexPblField tskin;
    HexPblField snowc;
    HexPblField u10;
    HexPblField v10;

    HexPblField kzh;
    HexPblField kzm;

    HexPblField strain;
    HexPblField div_h;
    HexPblField zeta;
    HexPblField grad_thv;
    HexPblField lap_theta;
    HexPblField lap_qv;
    HexPblField lap_u;
    HexPblField lap_v;

    HexPblField rthblten;
    HexPblField rqvblten;
    HexPblField rublten;
    HexPblField rvblten;

    HexPblField gust10;
    HexPblField uh_2_5km;
    HexPblField scp;
    HexPblField stp;
    HexPblField vis_m;
    HexPblField ceil_m;
    HexPblField sbcape;
    HexPblField sbcin;
    HexPblField srh01;
    HexPblField srh03;
    HexPblField shear06;
    HexPblField p_sgs;
    HexPblField maxmf_ng;
    HexPblField ztop_ng;
    HexPblField trigger;
    HexPblField kzh_eff;
    HexPblField kzm_eff;
    HexPblField dqke;
} HexPblJob;

typedef struct HexPblSolarArgs {
    HexPblJob job;
    HexPblField gsw;
    HexPblField snowc;
} HexPblSolarArgs;

namespace hex_pbl {

#define HD __device__ __forceinline__

HD float bound(float x, float lo, float hi)
{
    return fminf(hi, fmaxf(lo, x));
}

HD float clean(float x, float fallback)
{
    return ((__float_as_uint(x) & 0x7f800000u) == 0x7f800000u)
        ? fallback : x;
}

HD float sq(float x)
{
    return x * x;
}

HD long long offset(const HexPblField &a, int c, int k)
{
    return static_cast<long long>(c) * a.sc
         + static_cast<long long>(k) * a.sk;
}

HD float read(
    const HexPblField &a,
    int c,
    int k,
    float fallback,
    float lo,
    float hi)
{
    if (!a.data)
        return fallback;

    return bound(clean(a.data[offset(a, c, k)], fallback), lo, hi);
}

HD void write(
    const HexPblField &a,
    int c,
    int k,
    float x,
    float lo,
    float hi)
{
    if (a.data)
        a.data[offset(a, c, k)] = bound(clean(x, lo), lo, hi);
}

HD void scale_and_add(
    const HexPblField &a,
    int c,
    int k,
    float scale,
    float delta,
    float delta_limit,
    float total_limit)
{
    const long long i = offset(a, c, k);
    const float old = bound(
        clean(a.data[i], 0.0f), -total_limit, total_limit);

    const float s = bound(clean(scale, 1.0f), 0.25f, 1.0f);
    const float d = bound(
        clean(delta, 0.0f), -delta_limit, delta_limit);

    a.data[i] = bound(s * old + d, -total_limit, total_limit);
}

HD float speed(float u, float v)
{
    return sqrtf(u * u + v * v);
}

HD float sat_pressure(float t)
{
    const float tc = bound(t - 273.15f, -100.0f, 60.0f);

    return 611.2f * __expf(
        bound(17.67f * tc / (tc + 243.5f), -20.0f, 8.0f));
}

HD float sat_q(float t, float p)
{
    const float e = fminf(sat_pressure(t), 0.95f * p);
    return bound(0.622f * e / fmaxf(p - e, 1.0f), 0.0f, 0.12f);
}

struct Level {
    float th;
    float t;
    float p;
    float r;
    float dz;
    float u;
    float v;
    float w;
    float q;
    float e;
    float qc;
    float qi;
    float tv;
};

HD Level load_level(const HexPblJob &j, int c, int k)
{
    Level a;

    a.th = read(j.theta, c, k, 300.0f, 120.0f, 1200.0f);
    a.t  = read(j.temp, c, k, 280.0f, 130.0f, 380.0f);
    a.p  = read(j.pressure, c, k, 90000.0f, 10.0f, 120000.0f);
    a.r  = read(j.rho, c, k, 1.0f, 0.001f, 4.0f);
    a.dz = read(j.dz, c, k, 50.0f, 0.5f, 10000.0f);
    a.u  = read(j.u, c, k, 0.0f, -200.0f, 200.0f);
    a.v  = read(j.v, c, k, 0.0f, -200.0f, 200.0f);
    a.w  = read(j.w, c, k, 0.0f, -150.0f, 150.0f);
    a.q  = read(j.qv, c, k, 0.0f, 0.0f, 0.10f);
    a.e  = read(j.qke, c, k, 0.0f, 0.0f, 800.0f);
    a.qc = read(j.qc, c, k, 0.0f, 0.0f, 0.10f);
    a.qi = read(j.qi, c, k, 0.0f, 0.0f, 0.10f);

    a.tv = a.th * (1.0f + 0.61f * a.q - a.qc - a.qi);

    return a;
}

struct Flux {
    float th;
    float q;
    float u;
    float v;
};

HD Flux zero_flux()
{
    return Flux{0.0f, 0.0f, 0.0f, 0.0f};
}

struct Plume {
    float th;
    float q;
    float u;
    float v;
    float w2;
    float area;
};

HD void initialize_plume(
    Plume &p,
    const Level &s,
    float amplitude,
    float area,
    float thermal,
    float moisture,
    float velocity)
{
    p.th = s.th + thermal * amplitude;
    p.q = bound(s.q + moisture * amplitude, 0.0f, 0.10f);
    p.u = s.u;
    p.v = s.v;
    p.w2 = sq(velocity * amplitude);
    p.area = area;
}

HD float advance_plume(
    Plume &p,
    const Level &a,
    float z,
    float ds,
    float eps0,
    float envelope,
    Flux &flux)
{
    const float eps = eps0 / (z + 40.0f);
    const float mix = bound(eps * ds, 0.0f, 0.85f);

    p.th += mix * (a.th - p.th);
    p.q += mix * (a.q - p.q);
    p.u += mix * (a.u - p.u);
    p.v += mix * (a.v - p.v);

    const float virtual_plume = p.th * (1.0f + 0.61f * p.q);
    const float buoy = bound(
        9.80665f * (virtual_plume - a.tv) / fmaxf(a.tv, 100.0f),
        -1.0f, 1.0f);

    p.w2 = bound(
        (p.w2 + 2.0f * buoy * ds) /
        (1.0f + 2.0f * eps * ds),
        0.0f, 2500.0f);

    const float sorting = 1.0f /
        (1.0f + 0.03f * ds * fmaxf(-buoy, 0.0f));

    p.area *= sorting;

    if (p.w2 < 0.0025f)
        p.area = 0.0f;

    const float mf = bound(
        p.area * sqrtf(p.w2) * envelope, 0.0f, 2.0f);

    const float mass = mf * a.r;

    flux.th += mass * (p.th - a.th);
    flux.q  += mass * (p.q - a.q);
    flux.u  += mass * (p.u - a.u);
    flux.v  += mass * (p.v - a.v);

    return mf;
}

HD float visibility(
    const HexPblJob &j,
    int c,
    const Level &s)
{
    const float qr = read(j.qr, c, 0, 0.0f, 0.0f, 0.10f);
    const float qs = read(j.qs, c, 0, 0.0f, 0.0f, 0.10f);
    const float qg = read(j.qg, c, 0, 0.0f, 0.0f, 0.10f);

    const float factor = 1000.0f * s.r;
    const float rh = bound(
        s.q / fmaxf(sat_q(s.t, s.p), 1.0e-7f),
        0.0f, 1.20f);

    const float fog = bound((rh - 0.94f) * 16.666667f, 0.0f, 1.0f);

    const float beta =
        144.7f * powf(factor * s.qc, 0.88f) +
        2.24f * powf(factor * qr, 0.75f) +
        327.8f * factor * s.qi +
        10.36f * powf(factor * (qs + qg), 0.7776f) +
        0.12f * fog * fog +
        0.01f;

    return bound(3912.0f / fmaxf(beta, 0.001f), 50.0f, 24000.0f);
}

struct Hodograph {
    float cross;
    float du;
    float dv;
};

HD void integrate_hodo(
    Hodograph &h,
    float u,
    float v,
    float du,
    float dv,
    float fraction)
{
    const float x = fraction * du;
    const float y = fraction * dv;

    h.cross += v * x - u * y;
    h.du += x;
    h.dv += y;
}

HD float helicity(const Hodograph &h, float cu, float cv)
{
    return bound(
        h.cross + cu * h.dv - cv * h.du,
        -10000.0f, 10000.0f);
}

__device__ __forceinline__ void fused_kernel_impl(
    const HexPblJob &j, HexPblField gsw, HexPblField snowc_arg)
{
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);

    if (c >= j.ncell)
        return;

    const Level s = load_level(j, c, 0);

    const float dt = bound(clean(j.dt, 30.0f), 0.01f, 3600.0f);
    const float invdt = 1.0f / dt;
    const float dx = read(j.dx_m, c, 0, 3000.0f, 10.0f, 1000000.0f);
    const float h = read(j.hpbl, c, 0, 250.0f, 5.0f, 12000.0f);
    const float hf = read(j.hfx, c, 0, 0.0f, -2000.0f, 3000.0f);
    const float qf = read(j.qfx, c, 0, 0.0f, -0.01f, 0.01f);
    const float ust = read(j.ust, c, 0, 0.1f, 0.0f, 8.0f);
    const float skin = read(j.tskin, c, 0, s.t, 130.0f, 380.0f);
    // The snow cover given beside the job closes the warm daytime rule only; the winter rule
    // below reads the job's own snow cover.
    const HexPblField snowc_use = snowc_arg.data ? snowc_arg : j.snowc;
    const float snow_gate = read(snowc_use, c, 0, 0.0f, 0.0f, 1.0f);
    const float snow = read(j.snowc, c, 0, 0.0f, 0.0f, 1.0f);
    const bool keep_mynn_warm =
        (s.t > 278.15f) && (skin > 278.15f)
        && (j.xland.data != nullptr && read(j.xland, c, 0, 0.0f, 0.0f, 2.0f) == 1.0f)
        && (gsw.data != nullptr && read(gsw, c, 0, 0.0f, 0.0f, 1600.0f) > 0.0f)
        && (snow_gate == 0.0f);

    const float ratio = dx / h;
    const float r2 = sq(ratio);
    const float psgs = bound(r2 / (1.0f + r2), 0.015f, 1.0f);

    const float b0 = bound(
        (9.80665f / fmaxf(s.tv, 100.0f)) *
        (hf / (1004.5f * s.r) + 0.61f * s.th * qf / s.r),
        -2.0f, 2.0f);

    const float ws = powf(
        fmaxf(b0 * h, 0.0f), 0.33333334f);

    const float div = read(j.div_h, c, 0, 0.0f, -0.10f, 0.10f);
    const float grad = read(j.grad_thv, c, 0, 0.0f, 0.0f, 0.10f);

    const float front = bound(grad * dx * 0.5f, 0.0f, 1.0f);
    const float converge = bound(
        (-div - 0.0002f) * 2500.0f, 0.0f, 1.0f);

    float trigger = front * converge;
    float lift = trigger * 5.0f;

    const float thermal = bound(
        fmaxf(hf, 0.0f) /
        (1004.5f * s.r * fmaxf(ws, 0.2f)),
        0.0f, 4.0f);

    const float moisture = bound(
        fmaxf(qf, 0.0f) /
        (s.r * fmaxf(ws, 0.2f)),
        0.0f, 0.005f);

    /*
     * Stock MYNN-EDMF (v6.1.1) already runs full background convective EDMF
     * plumes across the warm sector. Gate winter boundary layer's additional non-local
     * plume strictly on resolved gust-front / outflow-boundary convergence
     * (trigger > 0) so it never counts twice the background warm-sector mixing
     * or starve supercell inflow moisture.
     */
    const float area = psgs *
        bound(0.018f * trigger, 0.0f, 0.05f);

    Plume weak, mean, strong;

    initialize_plume(
        weak, s, 0.65f, 0.50f * area,
        thermal, moisture, ws + lift);

    initialize_plume(
        mean, s, 1.0f, 0.35f * area,
        thermal, moisture, ws + lift);

    initialize_plume(
        strong, s, 1.65f, 0.15f * area,
        thermal, moisture, ws + lift);

    const float us = read(j.u10, c, 0, s.u, -200.0f, 200.0f);
    const float vs = read(j.v10, c, 0, s.v, -200.0f, 200.0f);

    const float wind10 = speed(us, vs);

    float gust = wind10 + 1.5f * sqrtf(0.5f * s.e);
    float down = 0.0f;
    float uh = 0.0f;
    float ceiling = 30000.0f;
    float cape = 0.0f;
    float cin = 0.0f;
    float maxmf = 0.0f;
    float plume_top = 0.0f;

    float z = 0.0f;
    float last_z = 0.0f;
    float last_u = us;
    float last_v = vs;

    float sum_u = 0.0f;
    float sum_v = 0.0f;
    float depth = 0.0f;
    float u6 = us;
    float v6 = vs;

    Hodograph h1{0.0f, 0.0f, 0.0f};
    Hodograph h3{0.0f, 0.0f, 0.0f};

    float parcel_t = s.t;
    float parcel_q = s.q;
    float parcel_p = s.p;

    const float vapor = bound(
        s.p * s.q / (0.622f + s.q),
        0.1f, 20000.0f);

    const float ln_vapor = logf(__fdiv_rn(vapor, 611.2f));

    const float dew = bound(
        273.15f + 243.5f * ln_vapor /
        fmaxf(17.67f - ln_vapor, 1.0f),
        130.0f, s.t);

    const float tlcl = bound(
        1.0f /
        (1.0f / fmaxf(dew - 56.0f, 1.0f) +
         __fdiv_rn(logf(s.t / dew), 800.0f)) + 56.0f,
        130.0f, s.t);

    const float lcl = bound(
        (s.t - tlcl) * 102.4f, 0.0f, 15000.0f);

    bool reached_lfc = false;
    bool inversion = false;
    float stable_height = h;
    float warm_nose = 0.0f;

    Flux previous = zero_flux();
    Level a = s;

    for (int k = 0; k < j.nlev; ++k) {
        const bool top = k + 1 == j.nlev;
        const Level b = top ? a : load_level(j, c, k + 1);

        const float upper = z + a.dz;
        const float mid = z + 0.5f * a.dz;
        const float ds = fmaxf(0.5f * (a.dz + b.dz), 0.5f);
        const float mass = fmaxf(a.r * a.dz, 0.0005f);

        const float dth = b.th - a.th;
        const float dq = b.q - a.q;
        const float du = b.u - a.u;
        const float dv = b.v - a.v;

        const float shear2 = (sq(du) + sq(dv)) / sq(ds);
        const float n2 = 9.80665f * (b.tv - a.tv) /
            (fmaxf(100.0f, a.tv) * ds);

        const float ri = bound(
            n2 / (shear2 + 1.0e-6f), -10.0f, 100.0f);

        const float stable = fmaxf(ri, 0.0f);

        const float fm = 0.025f +
            0.975f / sqrtf(1.0f + 12.0f * stable);

        const float fh = 0.008f +
            0.992f / (1.0f + 10.0f * stable);

        const float bulk_ri = bound(
            9.80665f * (a.tv - s.tv) * mid /
            (fmaxf(s.tv, 100.0f) *
             (sq(a.u - s.u) + sq(a.v - s.v) +
              sq(ust) + 0.25f)),
            -100.0f, 100.0f);

        if (!inversion && bulk_ri > 0.25f && mid < h) {
            stable_height = fmaxf(mid, 10.0f);
            inversion = true;
        }

        if (skin < 274.0f && upper < 4000.0f &&
            fmaxf(a.t, b.t) > 273.15f)
            warm_nose = 1.0f;

        const float winter =
            (skin < 274.0f && (snow > 0.1f || warm_nose > 0.0f))
            ? bound((fmaxf(bulk_ri, ri) - 0.5f) * 2.0f, 0.0f, 1.0f)
            : 0.0f;

        const float weight = bound(
            (1.5f * h - upper) / fmaxf(0.5f * h, 1.0f),
            0.0f, 1.0f);

        const float kh0 = read(j.kzh, c, k, 0.0f, 0.0f, 3000.0f);
        const float km0 = read(j.kzm, c, k, 0.0f, 0.0f, 3000.0f);

        /*
         * winter boundary layer v2 TVD Convex Tendency Scaling:
         * NEVER apply explicit backward-heat-equation anti-diffusion (dkh < 0,
         * dkm < 0) on top of stock MYNN's implicit solver, which amplified 2*dz
         * sawtooth oscillations in k=1..4 wind shear & moisture.
         *
         * Instead, multiply stock MYNN's existing implicit tendencies by a
         * strictly convex factor alpha in [0.35, 1.0]:
         *   - Winter snow / freezing-rain warm-nose & strong nocturnal
         *     inversions: damp over-mixing smoothly without oscillations.
         *   - Convective gray-zone (dx/h < 3): gentle scalar-only partition
         *     (alpha_h >= 0.92), keeping convective momentum (0-1 / 0-3 km
         *     supercell hodograph & SRH) 100% unperturbed (alpha_m = 1.0).
         */
        const float noct = (b0 < -0.0002f && upper < 600.0f)
            ? bound((fmaxf(bulk_ri, ri) - 0.5f) * 0.5f, 0.0f, 1.0f)
            : 0.0f;

        const float stab_damp_h = bound(
            0.55f * winter + 0.22f * noct, 0.0f, 0.65f);

        const float stab_damp_m = bound(
            0.30f * winter + 0.12f * noct, 0.0f, 0.35f);

        const float gz_damp_h = (b0 > 0.0f)
            ? 0.08f * (1.0f - psgs) * weight *
              bound(1.0f - 4.0f * stable, 0.0f, 1.0f)
            : 0.0f;

        const float alpha_h = 1.0f - bound(
            stab_damp_h + gz_damp_h, 0.0f, 0.65f);

        const float alpha_m = 1.0f - stab_damp_m;

        write(j.kzh_eff, c, k, kh0 * alpha_h, 0.0f, 3000.0f);
        write(j.kzm_eff, c, k, km0 * alpha_m, 0.0f, 3000.0f);

        Flux next = zero_flux();

        if (!top) {
            if (mid < 1500.0f && a.w > 0.75f && front > 0.0f) {
                const float t = front *
                    bound((a.w - 0.75f) * 0.4f, 0.0f, 1.0f);

                if (t > trigger) {
                    const float injection = t - trigger;
                    trigger = t;
                    strong.w2 = fminf(
                        strong.w2 + 12.0f * injection, 900.0f);
                    strong.area = fminf(
                        strong.area + 0.012f * injection * psgs, 0.05f);
                    strong.th = fmaxf(strong.th, s.th + thermal);
                    strong.q = fmaxf(strong.q, s.q);
                }
            }

            if (trigger > 0.05f && upper < 1.35f * h + 500.0f) {
                const float envelope = bound(
                    (1.35f * h + 500.0f - upper) /
                    fmaxf(0.5f * h, 100.0f), 0.0f, 1.0f);

                float mf = advance_plume(
                    weak, a, upper, a.dz, 0.75f, 0.5f * envelope, next);

                mf += advance_plume(
                    mean, a, upper, a.dz, 0.50f, 0.5f * envelope, next);

                mf += advance_plume(
                    strong, a, upper, a.dz, 0.35f, 0.5f * envelope, next);

                /* Preserve supercell low-level wind shear: gust-front plume
                   acts on thermodynamics only, zero momentum distortion. */
                next.u = 0.0f;
                next.v = 0.0f;

                maxmf = fmaxf(maxmf, mf);

                if (mf > 0.001f)
                    plume_top = upper;
            }

            const float min_mass = fminf(mass, b.r * b.dz);

            const float heat_cap = 0.25f * min_mass *
                fminf(0.015f, 0.3f * invdt);

            const float water_cap = 0.25f * min_mass *
                fminf(0.00003f, 0.0005f * invdt);

            next.th = bound(next.th, -heat_cap, heat_cap);
            next.u = 0.0f;
            next.v = 0.0f;

            next.q = bound(
                next.q,
                -fminf(water_cap, 0.25f * b.q * b.r * b.dz * invdt),
                 fminf(water_cap, 0.25f * a.q * mass * invdt));
        }

        const float strain = read(
            j.strain, c, k, 0.0f, 0.0f, 0.20f);

        const float front_k = read(
            j.grad_thv, c, k, 0.0f, 0.0f, 0.10f);

        const float limiter = 1.0f /
            (1.0f + sq(front_k * dx * 0.5f) + 2.0f * stable);

        const float khoriz = weight * limiter *
            fminf(0.04f * dx * dx * strain,
                  0.10f * dx * dx * invdt);

        const float ht = khoriz *
            read(j.lap_theta, c, k, 0.0f, -10.0f, 10.0f);

        const float hq = khoriz *
            read(j.lap_qv, c, k, 0.0f, -0.01f, 0.01f);

        const float hu = khoriz *
            read(j.lap_u, c, k, 0.0f, -10.0f, 10.0f);

        const float hv = khoriz *
            read(j.lap_v, c, k, 0.0f, -10.0f, 10.0f);

        const float invmass = 1.0f / mass;

        const float dtth = (previous.th - next.th) * invmass +
            bound(ht, -0.005f, 0.005f);

        const float dtq = (previous.q - next.q) * invmass +
            bound(hq, -0.1f * a.q * invdt, 0.00001f);

        const float dtu = bound(hu, -0.025f, 0.025f);
        const float dtv = bound(hv, -0.025f, 0.025f);

        if (!keep_mynn_warm) {
            scale_and_add(j.rthblten, c, k, alpha_h, dtth,
                fminf(0.02f, invdt), 5.0f);

            scale_and_add(j.rqvblten, c, k, alpha_h, dtq,
                fminf(0.00004f, 0.001f * invdt), 0.01f);
        }

        scale_and_add(j.rublten, c, k, alpha_m, dtu,
            fminf(0.05f, 1.5f * invdt), 20.0f);

        scale_and_add(j.rvblten, c, k, alpha_m, dtv,
            fminf(0.05f, 1.5f * invdt), 20.0f);

        const float dkh_diag = kh0 * (alpha_h - 1.0f);
        const float dkm_diag = km0 * (alpha_m - 1.0f);

        const float production = 2.0f *
            (dkm_diag * shear2 - dkh_diag * n2);

        write(j.dqke, c, k,
            bound(production, -0.5f * a.e * invdt, 2.0f),
            -2.0f, 2.0f);

        previous = next;

        if (mid <= h) {
            const float barrier = fmaxf(
                0.0f, 9.80665f * (a.tv - s.tv) *
                mid / fmaxf(s.tv, 100.0f));

            const float available = 0.5f * a.e +
                0.5f * sq(ws) + sq(ust);

            const float transport = bound(
                available / (available + barrier + 0.05f),
                0.0f, 1.0f);

            const float candidate = wind10 +
                transport * fmaxf(speed(a.u, a.v) - wind10, 0.0f) +
                1.5f * sqrtf(0.5f * a.e);

            gust = fmaxf(gust, candidate);
            down = fmaxf(down, -a.w);
        }

        const float overlap = fmaxf(
            0.0f, fminf(upper, 5000.0f) - fmaxf(z, 2000.0f));

        if (overlap > 0.0f) {
            const float zeta = read(
                j.zeta, c, k, 0.0f, -1.0f, 1.0f);

            uh += overlap * fmaxf(a.w, 0.0f) * zeta;
        }

        const float cloud = read(
            j.cloud, c, k, 0.0f, 0.0f, 1.0f);

        if (a.qc + a.qi > 1.0e-5f || cloud > 0.5f)
            ceiling = fminf(ceiling, z);

        const float segment = fmaxf(mid - last_z, 0.01f);
        const float d_u = a.u - last_u;
        const float d_v = a.v - last_v;

        const float f1 = bound(
            (1000.0f - last_z) / segment, 0.0f, 1.0f);

        const float f3 = bound(
            (3000.0f - last_z) / segment, 0.0f, 1.0f);

        const float f6 = bound(
            (6000.0f - last_z) / segment, 0.0f, 1.0f);

        integrate_hodo(h1, last_u, last_v, d_u, d_v, f1);
        integrate_hodo(h3, last_u, last_v, d_u, d_v, f3);

        if (f6 > 0.0f) {
            const float thickness = f6 * segment;

            u6 = last_u + f6 * d_u;
            v6 = last_v + f6 * d_v;

            sum_u += 0.5f * (last_u + u6) * thickness;
            sum_v += 0.5f * (last_v + v6) * thickness;
            depth += thickness;
        }

        last_z = mid;
        last_u = a.u;
        last_v = a.v;

        if (mid < 22000.0f && a.p > 1000.0f) {
            if (k > 0) {
                const float pressure_ratio = bound(
                    a.p / parcel_p, 0.01f, 1.0f);

                const float dry = parcel_t *
                    powf(pressure_ratio, 0.2854f);

                if (dry >= tlcl && mid <= lcl) {
                    parcel_t = dry;
                } else {
                    const float qs = sat_q(parcel_t, parcel_p);
                    const float numerator =
                        1.0f + 2500000.0f * qs /
                        (287.05f * parcel_t);

                    const float denominator =
                        1.0f + 6.25e12f * qs /
                        (461.5f * 1004.5f * sq(parcel_t));

                    const float moist = 0.00976272f *
                        numerator / denominator;

                    parcel_t = fmaxf(
                        dry, parcel_t - moist * segment);

                    parcel_q = fminf(
                        parcel_q, sat_q(parcel_t, a.p));
                }

                parcel_t = bound(parcel_t, 130.0f, 380.0f);
                parcel_p = a.p;
            }

            const float tpv = parcel_t * (1.0f + 0.61f * parcel_q);
            const float tev = a.t *
                (1.0f + 0.61f * a.q - a.qc - a.qi);

            const float buoyancy = bound(
                9.80665f * (tpv - tev) / fmaxf(tev, 100.0f),
                -5.0f, 5.0f);

            if (mid >= lcl && buoyancy > 0.0f)
                reached_lfc = true;

            if (reached_lfc)
                cape += fmaxf(buoyancy, 0.0f) * a.dz;
            else
                cin += fminf(buoyancy, 0.0f) * a.dz;
        }

        z = upper;
        a = b;
    }

    const float shear_u = u6 - us;
    const float shear_v = v6 - vs;
    const float shear = speed(shear_u, shear_v);
    const float rotate = 7.5f / fmaxf(shear, 0.5f);

    const float storm_u = sum_u / fmaxf(depth, 0.01f) +
        rotate * shear_v;

    const float storm_v = sum_v / fmaxf(depth, 0.01f) -
        rotate * shear_u;

    const float srh1 = helicity(h1, storm_u, storm_v);
    const float srh3 = helicity(h3, storm_u, storm_v);

    cape = bound(cape, 0.0f, 30000.0f);
    cin = bound(cin, -10000.0f, 0.0f);

    const float scp_shear = shear < 10.0f
        ? 0.0f : fminf(shear * 0.05f, 1.0f);

    const float stp_shear = shear < 12.5f
        ? 0.0f : fminf(shear * 0.05f, 1.5f);

    const float scp = cape * 0.001f *
        fmaxf(srh3, 0.0f) * 0.02f * scp_shear;

    const float stp = (__fdiv_rn(cape, 1500.0f)) *
        (__fdiv_rn(fmaxf(srh1, 0.0f), 150.0f)) *
        stp_shear *
        bound((2000.0f - lcl) * 0.001f, 0.0f, 1.0f);

    /* Only nudge hpbl downward in genuinely stable nocturnal/winter inversions;
       preserve stock MYNN daytime convective boundary-layer depth. */
    const float stable_adjustment = (b0 < -0.0005f && inversion)
        ? 0.05f * (stable_height - h) : 0.0f;

    const float h_new = h + bound(
        stable_adjustment,
        -0.05f * h, 0.0f);

    write(j.hpbl, c, 0, h_new, 5.0f, 12000.0f);
    write(j.gust10, c, 0, gust + 0.35f * down, 0.0f, 200.0f);
    write(j.uh_2_5km, c, 0, uh, -100000.0f, 100000.0f);
    write(j.scp, c, 0, scp, 0.0f, 1000.0f);
    write(j.stp, c, 0, stp, 0.0f, 1000.0f);

    if (j.vis_m.data)
        write(j.vis_m, c, 0, visibility(j, c, s), 50.0f, 24000.0f);

    write(j.ceil_m, c, 0, ceiling, 0.0f, 30000.0f);
    write(j.sbcape, c, 0, cape, 0.0f, 30000.0f);
    write(j.sbcin, c, 0, cin, -10000.0f, 0.0f);
    write(j.srh01, c, 0, srh1, -10000.0f, 10000.0f);
    write(j.srh03, c, 0, srh3, -10000.0f, 10000.0f);
    write(j.shear06, c, 0, shear, 0.0f, 500.0f);
    write(j.p_sgs, c, 0, psgs, 0.0f, 1.0f);
    write(j.maxmf_ng, c, 0, maxmf, 0.0f, 6.0f);
    write(j.ztop_ng, c, 0, plume_top, 0.0f, 30000.0f);
    write(j.trigger, c, 0, trigger, 0.0f, 1.0f);
}


#undef HD
}  // namespace hex_pbl

extern "C" __global__ void winter_pbl_step_fused_solar_ptr(
    const HexPblSolarArgs *args)
{
    hex_pbl::fused_kernel_impl(args->job, args->gsw, args->snowc);
}
