
// One thread owns a complete column. At level k, pass s needs its own
// running pressure and total water from k+1 and the local qv of pass s-1.
// Carry those six scalars down the column instead of writing intermediate
// temperature, pressure, saturation and cap volumes to global memory.
extern "C" __global__ void real_rh_balance(
    const double *theta, const double *rh, const double *initial_q,
    const double *condensate, int has_cloud, const double *mu,
    const double *mub, const double *pb, const double *c1f, const double *c2f,
    const double *rdnw, const double *rdn, double *pressure, double *vapour,
    unsigned int *bad, int ncol, int nz, double p0, double rcp,
    double svp1hpa, double svp2, double svpt0, double svp3) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    double mup = real_sub(mu[i], mub[i]);
    double above[3] = {}, running[3] = {};
    for (int k = nz - 1; k >= 0; --k) {
        int a = k * ncol + i, kw = k + 1;
        double q = initial_q[a], p = 0.0;
        double dry = real_mul(c1f[kw], mup);
        double mass = real_add(real_mul(c1f[kw], mub[i]), c2f[kw]);
        double qi = rh[a];
        double bounded = isnan(qi) ? qi : (qi < 0.0 ? 0.0 : (qi > 100.0 ? 100.0 : qi));
        double factor = real_mul(real_mul(bounded, 0.01), svp1hpa);
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            double total = has_cloud ? real_add(q, condensate[a]) : q;
            double qt = kw == nz ? total : real_mul(0.5, real_add(total, above[s]));
            above[s] = total;
            double cq = real_div(1.0, real_add(1.0, qt));
            double row = real_add(dry, real_mul(real_mul(qt, cq), mass));
            running[s] = kw == nz
                ? real_div(real_div(real_mul(-0.5, row), rdnw[k]), cq)
                : real_sub(running[s], real_div(real_div(row, cq), rdn[kw]));
            p = real_add(pb[a], running[s]);
            if (!isfinite(p) || p <= 0.0) {
                atomicOr(bad, 1u);
                return;
            }
            // Same operations and argument order as real_thermo(1, 3).
            if (s < 2) {
                double t = real_mul(theta[a], plm_pow(real_div(p, p0), rcp));
                double expo = real_div(real_mul(svp2, real_sub(t, svpt0)), real_sub(t, svp3));
                double es = real_mul(factor, plm_exp(expo));
                double phpa = real_div(p, 100.0);
                double candidate = real_div(real_mul(0.622, es), real_sub(phpa, es));
                double floored = isnan(candidate) ? candidate : (candidate > 1.e-6 ? candidate : 1.e-6);
                q = t != 0.0 && isfinite(es) && es < phpa ? floored : 1.e-6;
            }
            if (p < 10000.0 && q > 1.e-5) q = 3.e-6;
        }
        pressure[a] = p;
        vapour[a] = q;
    }
}
