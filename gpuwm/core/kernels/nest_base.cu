// The base state of a nest that is born or moved, on the card, in the words
// of the host's Rust route (tools/grib1_bridge/src/real_init.rs, nest_fields.rs
// and host_arrays.rs): every operation rounds as written there, and the
// transcendentals are portable_libm64.cuh's.
// real_init_common.cuh and portable_libm64.cuh come through EXTRA_HEADERS.

// The FP32 profile of a column's base geopotential, what the kernels' FP32
// layer difference misses, and the thinnest distance of two half levels.
// thinnest[0] is the least spacing (words of a positive double order as the
// numbers do), thinnest[1] counts columns with a spacing that is no positive
// number; the host then takes its own route for the reduction.
__device__ __forceinline__ void split_level(
    double value, double next, int k, int ncol, int i, float* stored, float* residual,
    double gravity, double* below, double* least, bool* unusual) {
    float here = real_float(value), above = real_float(next);
    stored[k * ncol + i] = here;
    stored[(k + 1) * ncol + i] = above;
    residual[k * ncol + i] = real_float(real_sub(real_sub(next, value), real_double(real_fsub(above, here))));
    double height = real_div(real_mul(0.5, real_add(value, next)), gravity);
    if (k > 0) {
        double spacing = real_sub(height, *below);
        if (!isfinite(spacing) || !(spacing > 0.0)) *unusual = true;
        else if (spacing < *least) *least = spacing;
    }
    *below = height;
}

__device__ __forceinline__ void put_thinnest(unsigned long long* thinnest, double least, bool unusual) {
    atomicMin(thinnest, (unsigned long long)__double_as_longlong(least));
    if (unusual) atomicAdd(thinnest + 1, 1ULL);
}

extern "C" __global__ void nest_base_split(
    const double* phb, float* stored, float* residual, unsigned long long* thinnest,
    int ncol, int nz, double gravity) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    double below = 0.0, least = __longlong_as_double(0x7ff0000000000000LL);
    bool unusual = false;
    for (int k = 0; k < nz; ++k)
        split_level(phb[k * ncol + i], phb[(k + 1) * ncol + i], k, ncol, i, stored, residual,
                    gravity, &below, &least, &unusual);
    put_thinnest(thinnest, least, unusual);
}

// What the launch below takes beside its fields, in the order of
// gpuwm/core/nest_base.py: the first nine numbers are those of
// gpuwm_real_base_state_f64, then the top of the blended base; the last six
// whole numbers are blend_terrain's.
struct NestBaseConstants {
    double p_top, base_temp, lapse, iso, squared, g, rd, p0, rcp, blended_p_top;
};
struct NestBaseShape {
    int ncol, nz, nx, hypsometric, domain_ny, domain_nx, j0, i0, specified, width;
};

// One thread owns a column: the child's analytic base on its own terrain
// (WRF real.exe), the blend of its terrain, column mass and geopotential with
// the parent's (blend_terrain), and the base state on the blended mass
// (start_domain_em).  coef holds c1h, c2h, c3h, c4h, dnw (nz each), then
// c3f and c4f (nz + 1 each).
extern "C" __global__ void nest_base_blended(
    const double* terrain, const float* coarse_ht, const float* coarse_mub, const float* coarse_phb,
    const double* coef, float* ht, float* mub, float* pb, float* thb, float* alb,
    double* phb64, float* stored, float* residual, unsigned long long* thinnest, unsigned int* bad,
    const NestBaseConstants* numbers, const NestBaseShape* whole) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const NestBaseShape n = *whole;
    if (i >= n.ncol) return;
    const NestBaseConstants c = *numbers;
    const int nz = n.nz, ncol = n.ncol;
    const double *c1h = coef, *c2h = coef + nz, *c3h = coef + 2 * nz, *c4h = coef + 3 * nz, *dnw = coef + 4 * nz;
    const double *c3f = coef + 5 * nz, *c4f = c3f + nz + 1;

    // The weight of the blend: at most 0 inside the specified zone, more than
    // `width` where the child keeps its own.
    int y = i / n.nx + n.j0 + 1, x = i % n.nx + n.i0 + 1;
    int row = min(y - n.specified, n.domain_ny + 1 - n.specified - y);
    int cell = min(row, min(x - n.specified, n.domain_nx + 1 - n.specified - x));
    const double reciprocal = real_div(1.0, (double)(n.width + 1));
    #define NEST_BLEND(fine, coarse) \
        (cell > n.width ? (fine) : cell <= 0 ? (coarse) \
         : real_mul(real_add(real_mul((double)cell, (fine)), real_mul((double)(n.width + 1 - cell), (coarse))), reciprocal))

    unsigned int wrong = 0u;
    double z = terrain[i];
    double root = real_sub(c.squared, real_div(real_mul(real_mul(2.0, c.g), z), real_mul(c.lapse, c.rd)));
    if (root <= 0.0) wrong |= 1u;
    double ps = real_mul(c.p0, plm_exp(real_add(real_div(-c.base_temp, c.lapse), __dsqrt_rn(root))));
    double own = real_sub(ps, c.p_top), phi = real_mul(c.g, z);
    double mass = NEST_BLEND(own, real_double(coarse_mub[i]));
    ht[i] = real_float(NEST_BLEND(z, real_double(coarse_ht[i])));
    mub[i] = real_float(mass);

    double value = NEST_BLEND(phi, real_double(coarse_phb[i]));
    phb64[i] = value;
    double below = 0.0, least = __longlong_as_double(0x7ff0000000000000LL);
    double previous = 0.0;
    bool unusual = false;
    for (int k = 0; k < nz; ++k) {
        double hydrostatic = 0.0;
        // Pass 0: the analytic base on the child's own terrain.  Pass 1: the
        // base on the blended mass.
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            double mu = pass ? mass : own, top = pass ? c.blended_p_top : c.p_top;
            double p = real_add(real_add(real_mul(c3h[k], mu), c4h[k]), top);
            if (p <= 0.0) wrong |= 1u << pass;
            double t = real_add(c.base_temp, real_mul(pass ? 50.0 : c.lapse, plm_log(real_div(p, c.p0))));
            double iso = pass ? 200.0 : c.iso;
            t = (iso > t || isnan(iso)) ? iso : t;
            double th = real_mul(t, plm_pow(real_div(c.p0, p), c.rcp));
            double al = real_div(real_mul(real_mul(c.rd, th), plm_pow(real_div(p, c.p0), c.rcp)), p);
            if (pass) {
                if (k + 1 < nz) {
                    double next = real_add(real_add(real_mul(c3h[k + 1], mu), c4h[k + 1]), top);
                    if (!(real_sub(next, p) < 0.0)) wrong |= 2u;
                }
                pb[k * ncol + i] = real_float(p);
                thb[k * ncol + i] = real_float(th);
                alb[k * ncol + i] = real_float(al);
            } else {
                double upper = real_add(real_add(real_mul(c3f[k + 1], mu), c4f[k + 1]), top);
                double lower = real_add(real_add(real_mul(c3f[k], mu), c4f[k]), top);
                if (!(real_sub(upper, lower) < 0.0)) wrong |= 1u;
                if (k > 0 && !(real_sub(p, previous) < 0.0)) wrong |= 1u;
                previous = p;
                hydrostatic = n.hypsometric == 1
                    ? real_sub(phi, real_mul(real_mul(dnw[k], real_add(real_mul(c1h[k], mu), c2h[k])), al))
                    : real_add(phi, real_mul(real_mul(al, p), plm_log(real_div(lower, upper))));
            }
        }
        phi = hydrostatic;
        double next = NEST_BLEND(phi, real_double(coarse_phb[(k + 1) * ncol + i]));
        phb64[(k + 1) * ncol + i] = next;
        split_level(value, next, k, ncol, i, stored, residual, c.g, &below, &least, &unusual);
        value = next;
    }
    #undef NEST_BLEND
    put_thinnest(thinnest, least, unusual);
    if (wrong) atomicOr(bad, wrong);
}
