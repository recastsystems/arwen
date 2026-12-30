// A face participates in different rounded expressions at adjacent points.
// M denotes a fused fnm product and P a fused fnp product. The two letters
// give the density and coefficient choices, respectively. Keep the unsigned
// factor and the shear apart until the horizontal subtraction.
struct MixwFace {
    real mm, mp, shear;
#ifdef GPUWM_MIX_W_SPLIT
    real pm;
#endif
};

__device__ __forceinline__
MixwFace mixw_face(const real* what, const real* density, const real* coef,
                   int p, int stride, real fm, real fp, real map, real rz,
                   real slope, real spacing_inv, real du) {
    const int a = p - stride, l = p - 85, b = l - stride;
    const real ru = density[a] + density[p], rl = density[b] + density[l];
    const real ku = coef[a] + coef[p], kl = coef[b] + coef[l];
    const real rm = 0.5f * __fmaf_rn(fm, ru, __fmul_rn(fp, rl));
    const real km = 0.5f * __fmaf_rn(fm, ku, __fmul_rn(fp, kl));
    const real kp = 0.5f * __fmaf_rn(fp, kl, __fmul_rn(fm, ku));
    const real hi = ((what[p] + what[p+85]) + what[a]) + what[a+85];
    const real lo = ((what[l] + what[p]) + what[b]) + what[a];
    const real tilt = __fmul_rn(mixw_delta4(hi, lo) * slope, rz);
    const real grad = __fmaf_rn(spacing_inv, what[p] - what[a], -tilt);
    const real shear = __fmaf_rn(du, rz, __fmul_rn(map * map, grad));
    MixwFace f;
    f.mm = __fmul_rn(rm, km);
    f.mp = __fmul_rn(rm, kp);
    f.shear = shear;
#ifdef GPUWM_MIX_W_SPLIT
    const real rp = 0.5f * __fmaf_rn(fp, rl, __fmul_rn(fm, ru));
    f.pm = __fmul_rn(rp, km);
#endif
    return f;
}

__device__ __forceinline__
real mixw_difference(const MixwFace* t, int s, int d) {
    const MixwFace plus = t[s+d], minus = t[s];
#ifdef GPUWM_MIX_W_SPLIT
    const real hi = d == 1 ? plus.mm : plus.mp;
    const real lo = minus.mm;
#else
    const real hi = plus.mm, lo = minus.mp;
#endif
    return __fmaf_rn(lo, minus.shear, __fmul_rn(-hi, plus.shear));
}

__device__ __forceinline__
real mixw_stress_delta(const MixwFace* t, int s, int d) {
    const MixwFace up = t[s+64+d], um = t[s+64];
    const MixwFace cp = t[s+d], cm = t[s];
    const MixwFace lp = t[s-64+d], lm = t[s-64];
    // The ordinary binary contracts the second stress into the first
    // in both four-face sums. The split form also contracts the two
    // middle faces of the upper sum. The lower sum rounds both tail
    // products individually on both builds.
    const real top = __fmaf_rn(-um.mp, um.shear, __fmul_rn(-up.mm, up.shear));
#ifdef GPUWM_MIX_W_SPLIT
    const real third = __fmaf_rn(-cp.mm, cp.shear, top);
    const real upper = __fmaf_rn(d == 1 ? -cm.pm : -cm.mm, cm.shear, third);
    const real lower_right = __fmul_rn(d == 1 ? -cp.mm : -cp.pm, cp.shear);
#else
    const real lower_right = __fmul_rn(-cp.mm, cp.shear);
    const real upper = __fadd_rn(__fadd_rn(top, lower_right), __fmul_rn(-cm.mp, cm.shear));
#endif
    const real bottom = __fmaf_rn(-cm.mp, cm.shear, lower_right);
    const real lower = __fadd_rn(__fadd_rn(bottom, __fmul_rn(-lp.mm, lp.shear)),
                                 __fmul_rn(-lm.mp, lm.shear));
    return mixw_delta4(upper, lower);
}
