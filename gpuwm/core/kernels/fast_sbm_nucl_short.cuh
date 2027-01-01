// Drop activation and new crystals in 32 bit: the statements of fast_sbm_nucl_fast.cuh with the last digits given up.
//
// In a default run (fast_sbm_cuda.in_32_bits).  Temperature and vapour stay in 64 bit and take the change of
// the drops' and crystals' own numbers, so the water that leaves the vapour is the water that is added.
#ifndef WOOF_FAST_SBM_NUCL_SHORT_CUH
#define WOOF_FAST_SBM_NUCL_SHORT_CUH

struct NuclShort {
  float four_b, radius[44], inverse[44], peak[44];      // of the aerosol: radius, its inverse, 4/(27 r^3 b)
  float x2[34], per[9], xi[4], ice[4];                  // of the drops: mass squared, one over 3 col mass; of the crystals: the same
};

__device__ void nucl_short_build(const FsbmTab<float>& T, NuclShort& N) {
  typedef float R;
  const double col = (double)FSBM_COL;
  double b = (double)(3.0f * 4.3f / 115.0f);
  b = b * (4.0 / 3.0) * 3.141593 * (double)1.79f;
  N.four_b = (float)(4.0 / b);
#pragma unroll 1
  for (int k = 1; k <= FSBM_NKR_AERO; ++k) {
    const double r = (double)T.rccn[k - 1];
    N.radius[k] = T.rccn[k - 1]; N.inverse[k] = (float)(1.0 / r); N.peak[k] = (float)(4.0 / (27.0 * r * r * r * b));
  }
#pragma unroll 1
  for (int k = 1; k <= FSBM_NKR; ++k) {
    const double x = (double)T.xl[k - 1];
    N.x2[k] = (float)(x * x);
    if (k <= 8) N.per[k] = (float)(1.0 / (3.0 * col * x));
  }
  for (int h = 1; h <= 3; ++h) { const double x = (double)T2(T.xi, 1, h, FSBM_NKR); N.xi[h] = (float)x; N.ice[h] = (float)(1.0 / (3.0 * x * col)); }
}

namespace nucl_short_detail {
constexpr float col = 0.23105f, ln_min = 9.21034037f;      // the smallest radius stands 10000 below the first
template <class... A> __device__ __forceinline__ float poly(float x, float a, A... rest) {      // highest power first
  float s = a; const float c[] = {rest...};
  for (float v : c) s = fmaf(s, x, v);
  return s;
}
// supmax_coeff: akoe cubed and the peak supersaturation of the ascent win.
__device__ __forceinline__ void ascent(float t, float pp, float win, float& akoe3, float& pr) {
  const float rv = 461.5e4f, cp = 1005.0e4f, g = 9.8e2f, rd = 287.0e4f, tpc = t - 273.15f;
  const float alw = 1.0e4f * poly(tpc, -6.143419998e-2f, 1.58927f, -2.36418e3f, 2.50079e6f);
  const float sw = 1.0e3f * (tpc < -5.5f ? poly(tpc, 5.285e-11f, 6.283e-9f, 2.933e-7f, 6.511e-6f, 6.818e-5f, 1.15e-4f, 7.593e-2f)
                                        : fmaf(-1.55e-4f, tpc, 7.566165e-2f));
  const float ro_w = 1.0e-3f * (tpc < 0.f ? poly(tpc, -7.497e-9f, -3.6449e-7f, -6.9987e-6f, 1.518e-4f, -8.486e-3f, 6.69e-2f, 9.9986e2f)
                                          : poly(tpc, -3.932952e-10f, 1.497562e-7f, -5.544846e-5f, -7.92221e-3f, 1.8224944e1f, 9.998396e2f)
                                            / fmaf(1.8159725e-2f, tpc, 1.f));
  const float hc = 1.0e5f * fmaf(7.1128e-5f, tpc, 2.380696e-2f);
  const float ew = 10.f * poly(tpc, 6.38780966e-9f, 2.03886313e-6f, 3.02246994e-4f, 2.65027242e-2f, 1.43053301f, 4.43986062e1f, 6.1117675e2f);
  const float akoe = 2.f * sw / (rv * ro_w * t), ro_v = ew / (rv * t), ro_a = 1.01325e6f / (t * rd);
  const float dv = 0.211f * (1.01325e6f / pp) * powf(__fdiv_rn(t, 273.15f), 1.94f), lt = alw / t;
  const float f = ro_w * lt * (lt / (hc * rv)) + ro_w * rv * t / (ew * dv);
  const float a1 = g * (lt / (cp * rv)) / t - g / (rd * t), a2 = ro_a / ro_v + lt * (lt / (cp * rv));
  const float q = __fdiv_rn(f * a1, 3.f), up = q * win;
  pr = 1.058f * sqrtf(up * sqrtf(up)) * sqrtf(3.f * ro_a / (4.f * 3.141593f * ro_w * a2));
  akoe3 = akoe * akoe * akoe;
}
__device__ __forceinline__ float vapour_pressure(double q, float pp) { const float v = (float)q; return v * pp / fmaf(0.378f, v, 0.622f); }
__device__ __forceinline__ float over(float ew, float t, int ice) { const float es = (float)polysvp<float>(t, ice); return (ew - es) / es; }
}  // namespace nucl_short_detail

// 0: done. Else not handled, nothing written. base: the cell is a cloud base, win its ascent. top: its highest aerosol bin above zero
// (above 43: not for this form). st: which species are there. Only bins that change are read and written, as in nucl_fast.
__device__ int nucl_short(const NuclShort& N, const NuclBins& B, int& top, int& st, double& tt, double& qq, float ror, float pp,
                          double& sup1, double& sup2, float sup2_old, float dsupice, bool base, float win) {
  using namespace nucl_short_detail;
  if (!(top <= FSBM_NKR_AERO && ror > 0.f && pp > 0.f && tt > 100.0 && tt < 500.0 && isfinite(qq) && isfinite(sup1) && isfinite(sup2))) return 1;
  const float per = 3.f * col / ror;
  double t = tt, q = qq;
  float s1 = (float)sup1, s2 = (float)sup2, ew = 0.f, ts = 0.f;      // ts: where the vapour changed the saturation was last taken
  const bool water = sup1 > 0.0 && t - 273.15 > -80.0, freeze = water && t - 273.15 <= -38.0;
  float drop[9] = {}, rest[FSBM_NKR_AERO + 1];
  int bottom = FSBM_NKR_AERO + 1;
  unsigned changed = 0;      // bins of drops that gained
  if (water && top) {
    float r = 0.f, pr = 0.f, akoe3 = 0.f;
    if (base) {
      if (!(win >= 0.f)) return 2;
      ascent((float)t, pp, win, akoe3, pr);
#pragma unroll 1
      for (int k = 1; k <= top; ++k) rest[k] = B.aero(k);
    } else r = 1.1e-5f / (float)t * cbrtf(N.four_b / s1 / s1);
    if (!(r >= 0.f && pr >= 0.f)) return 3;
#pragma unroll 1
    for (int k = top; k >= 1; --k) {
      if (base) {      // the radius follows the aerosol that is left: the first bin whose peak lies below that of the ascent
        float sum[FSBM_NKR_AERO + 2];
        sum[top + 1] = 0.f;
#pragma unroll 1
        for (int n = top; n >= 2; --n) sum[n] = fmaf(col, rest[n], sum[n + 1]);
        int nn = 2;
        while (nn <= top && akoe3 * N.peak[nn] * sum[nn] > pr * pr) ++nn;
        if (nn > FSBM_NKR_AERO) return 4;
        const float below = nn > 2 ? sqrtf(akoe3 * N.peak[nn - 1] * sum[nn - 1]) : 0.f, at = nn <= top ? sqrtf(akoe3 * N.peak[nn] * sum[nn]) : 0.f;
        const float d1 = fabsf(below - pr), d2 = fabsf(at - pr);
        if (!(d1 + d2 > 0.f)) return 5;
        r = N.radius[nn - 1] * expf(col * (d1 / (d1 + d2)));
      }
      if (!(r < N.radius[k])) break;
      bottom = k;
      const float f = base ? rest[k] : B.aero(k);
      if (!(f >= 0.f)) return 8;
      float width = col, left = 0.f;
      if (k == 2) {
        const float ln = logf(r * N.inverse[1]);
        width = -ln; left = f * ((ln + ln_min) / ln_min);
      } else if (k > 2 && r > N.radius[k - 1]) {
        const float ln = logf(r * N.inverse[k - 1]);
        width = col - ln; left = f * __fdiv_rn(ln, col);
      }
      const int j = k <= 36 ? 1 : k - 35;
      drop[j] = fmaf(width, f, drop[j]);
      rest[k] = left;
    }
    float all = 0.f, gain = 0.f;
    for (int j = 1; j <= 8; ++j) all += drop[j];
    if (all > 0.f)
#pragma unroll 1
      for (int j = 1; j <= 8; ++j) {
        if (drop[j] == 0.f) continue;
        const float old = B.drop(j), now = fmaf(drop[j], N.per[j], old);
        gain = fmaf(now - old, N.x2[j], gain); drop[j] = now; changed |= 1u << j;
      }
    if (!isfinite(gain) || !isfinite(all)) return 6;
    gain *= per;
    if (gain != 0.f) { q = q - (double)gain; t = t + 2500.0 * (double)gain; ts = (float)t; }
  }
  auto drops = [&](int k) { return k <= 8 && (changed & 1u << k) ? drop[k] : B.drop(k); };
  if (ts > 0.f) { ew = vapour_pressure(q, pp); s2 = over(ew, ts, 1); }
  if (freeze) {
    float mass = 0.f;
#pragma unroll 1
    for (int k = 1; k <= FSBM_NKR; ++k) mass = fmaf(drops(k), N.x2[k], mass);
    t = t + 334.0 * (double)(mass * per);
    if (!(t - 273.15 < -37.0)) return 7;
  }
  float ice = 0.f;
  const double tpc = t - 273.15;
  if (tpc < 0.0 && tpc >= -37.0 && s2 > 0.f) {
    if (tpc < -5.0) {
      const float full = 1.0e-3f * expf(fmaf(0.1296f, fminf(100.f * s2, 59.f), -0.639f));
      const float rise = (float)((ts > 0.f ? (double)s2 : sup2) - (double)sup2_old + (double)dsupice) * 100.f;      // where this is not a number no crystals form, as in 64 bit
      if (rise > 0.f) {
        const float delta = fminf(full * 0.1296f * fminf(rise, 59.f), full);
        const int habit = (tpc <= -8.1 && tpc > -12.7) || (tpc <= -17.8 && tpc > -22.4) ? 2 : tpc > -8.1 || tpc <= -22.4 ? 1 : 3;
        ice = delta * N.ice[habit];
        const double mass = (double)(ice * N.xi[habit] * N.xi[habit] * per);
        q = q - mass; t = t + 2834.0 * mass;
      }
    }
    ts = (float)t; ew = vapour_pressure(q, pp); s2 = over(ew, ts, 1);
  }
  if (ts > 0.f) s1 = over(ew, ts, 0);
  // Everything is checked: write.
  if (bottom <= top) {
#pragma unroll 1
    for (int k = bottom; k <= top; ++k) B.aero(k) = rest[k];
    while (top > 0 && !((top < bottom ? B.aero(top) : rest[top]) > 0.f)) --top;
  }
  if (freeze) {
    float most = 0.f;
#pragma unroll 1
    for (int k = 1; k <= FSBM_NKR; ++k) {
      const float v = B.snow(k) + drops(k);
      B.snow(k) = v; B.drop(k) = 0.f; most = fmaxf(v, most);
    }
    st &= ~(GROW_DROP | GROW_SNOW);
    if (most > 1.E-10f) st |= GROW_SNOW;
  } else if (changed) {
#pragma unroll 1
    for (int k = 1; k <= 8; ++k)
      if (changed & 1u << k) { B.drop(k) = drop[k]; if (drop[k] > 0.f) st |= GROW_DROP; }
  }
  if (ice != 0.f) {
    const float v = B.snow(1) + ice;
    B.snow(1) = v;
    if (v > 1.E-10f) st |= GROW_SNOW;
  }
  tt = t; qq = q;
  if (ts > 0.f) { sup1 = (double)s1; sup2 = (double)s2; }
  return 0;
}
#endif  // WOOF_FAST_SBM_NUCL_SHORT_CUH
