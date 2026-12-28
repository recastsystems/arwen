// Default MP18, convert either prognostic thermal variable to dry theta. Match the separate CuPy additions
// and divisions, including the rounding of each interface height before dz.
// SM 12.0 uses the same binary32 pressure division and power in this
// launch. Pass both operands (especially p0) as values, so the division
// is not strength-reduced to multiplication by a rounded reciprocal.
extern "C" __global__ void nssl2_prepare_theta(
    const float* thb, const float* thp, const float* phb, const float* php,
    const float* alt, float* exner, float* theta, float* rho, float* dz,
    float* saved, float* temperature, int n, int ncol, int full_thb,
    int full_phb, float gravity, const float* qv, float* saved_vapour, float ratio
#ifdef NSSL2_INLINE_EXNER
    , const float* pressure, float p0, float rcp
#endif
    )
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const int k = idx / ncol;
    const int base = full_phb ? idx : k;
    const float lo = __fdiv_rn(__fadd_rn(phb[base], php[idx]), gravity);
    const float hi = __fdiv_rn(__fadd_rn(phb[base + (full_phb ? ncol : 1)],
                                          php[idx + ncol]), gravity);
    float th = __fadd_rn(thb[full_thb ? idx : k], thp[idx]);
    if (saved_vapour) {
        const float vapour = qv[idx];
        saved_vapour[idx] = vapour;
        th = __fdiv_rn(th, __fadd_rn(1.0f, __fmul_rn(ratio, vapour)));
    }
    theta[idx] = th;
    saved[idx] = th;
#ifdef NSSL2_INLINE_EXNER
    const float pii = powf(__fdiv_rn(pressure[idx], p0), rcp);
    exner[idx] = pii;
    temperature[idx] = th * pii;
#else
    temperature[idx] = th * exner[idx];
#endif
    rho[idx] = __fdiv_rn(1.0f, alt[idx]);
    dz[idx] = hi - lo;
}
