#ifndef WOOF_FAST_SBM_COND_SHORT_CUH
#define WOOF_FAST_SBM_COND_SHORT_CUH

#define SHORT_INLINE __device__ __forceinline__

struct CondShort {
  float re[3][36], root[3][36], cc[3][36];
  float x[36], x2[36], x2lo[36], dm[36], tq[36], rx[36], sk[36];
  float m[36], rm[36], rD[36], w1[36], w2[36], c1[36], c2[36], c3[36];
};
static_assert(sizeof(CondShort) <= 16384, "Condensation tables too large");

// Every loop here ends by its own condition: tools/kernel_lane_exits.py says why none may leave from within.
namespace cond_short_detail {
constexpr float col = 0.23105f;
SHORT_INLINE float scale(int n) { return __int_as_float((n + 127) << 23); }
}

__device__ void cond_short_build(const FsbmTab<float>& T, int hail, CondShort& C) {
  using namespace cond_short_detail;
  const double deg = (double)(1.0f / 3.0f);
  double b = 2.0 * fx_pow(3.0 / 4.0 / 3.141593, deg) / 0.13;
  // The bin scale keeps the working masses close together even at opposite ends of the grid.
  for (int k = 1; k <= 33; ++k) C.m[k] = T.xl[k-1] * scale(36-k);
  C.m[34] = C.m[33] * 512.0f;
#pragma unroll 1
  for (int k = 1; k <= 33; ++k) {
    int j = k - 1;
    double x = T.xl[j], m = C.m[k], width = 2.0 * C.m[k+1] - m;
    C.x[k] = T.xl[j];
    C.x2[k] = (float)(x * x);
    C.x2lo[k] = (float)(x * x - C.x2[k]);
    C.dm[k] = (float)(x * 3.0 * col);
    C.tq[k] = (float)((2.0 / 3.0) / x);
    C.rx[k] = (float)(1.0 / x);
    C.sk[k] = (float)(1.0e-16 / x);
    C.rm[k] = (float)(1.0 / m);
    C.rD[k] = (float)(1.0 / width);
    C.w1[k] = (float)(m / width);
    if (k >= 2) C.w2[k] = (float)(m / (m - 0.5 * C.m[k-1]));
    if (k >= 2 && k <= 32) {
      double xp = T.xl[j+1], xm = T.xl[j-1], d = xp - x, prev = x - xm, span = xp - xm;
      C.c1[k] = (float)(2.0 * d * d / (span * prev));
      C.c2[k] = (float)(d / prev);
      C.c3[k] = (float)(0.5 * d / span);
    }
    for (int sp = 0; sp < 3; ++sp) {
      const float* vr = sp == 0 ? T.vr1 : sp == 1 ? T.vr3 : hail ? T.vr5 : T.vr4;
      const float* ro = sp == 0 ? T.ro1bl : sp == 1 ? T.ro3bl : hail ? T.ro5bl : T.ro4bl;
      const float* cap = sp == 0 ? T.rlec : sp == 1 ? T.rsec : hail ? T.rhec : T.rgec;
      double re = b * fx_pow(x / ro[j], deg) * vr[j];
      C.re[sp][k] = (float)re;
      C.root[sp][k] = (float)fx_sqrt(re);
      C.cc[sp][k] = (float)(12.566372 * cap[j]);
    }
  }
}

namespace cond_short_detail {
struct Vent { float factor, k1, k2; };

SHORT_INLINE float inverse_resistance(float t, float rv_diff, float esat, float al) {
  float fk = (al / (461.5e4f * t) - 1.0f) * al / (2400.0f * t);
  return 1.0f / (fk + rv_diff / esat);
}

// The growth rate of bin k at saturation one.
template<int SP>
SHORT_INLINE float rate(const CondShort& C, int k, Vent v, float inv) {
  float re = C.re[SP][k] * v.factor;
  float vent = re < 2.5f ? fmaf(v.k1, re, 1.0f) : fmaf(v.k2, C.root[SP][k], 0.78f);
  return (C.cc[SP][k] * (vent > 5.0f ? 5.0f : vent)) * inv;
}

template<int SP>
SHORT_INLINE bool rates(const CondShort& C, const float* f, bool active, Vent v, float inv, float cf, float& sfn) {
  float s = 0;
  bool good = true;
#pragma unroll 1
  for (int k = 1; k <= 33; ++k) {
    float a = f[k];
    good = good & (__float_as_uint(a) <= __float_as_uint(0x1p62f));
    if (active & (__float_as_uint(a) != 0)) s = fmaf(a * C.dm[k], rate<SP>(C, k, v, inv), s);
  }
  sfn = cf * s;
  return good & (bool)isfinite(sfn);
}

// The series gives (1 - phi(y)) / y without subtracting nearly equal numbers.
SHORT_INLINE float phi_tail(float y) {
  float p = fmaf(y, 1.0f/40320.0f, -1.0f/5040.0f);
  p = fmaf(y, p, 1.0f/720.0f);
  p = fmaf(y, p, -1.0f/120.0f);
  p = fmaf(y, p, 1.0f/24.0f);
  return fmaf(y, fmaf(y, p, -1.0f/6.0f), 0.5f);
}
SHORT_INLINE float phi(float y) {
  return fabsf(y) < 0.5f ? fmaf(-y, phi_tail(y), 1.0f) : (1.0f - expf(-y)) / y;
}

SHORT_INLINE void coupled(float rw, float pw, float ri, float pi, float det, float del1, float del2, float dt,
                          float& d1, float& d2) {
  float D = rw - pi, cross = pw * ri;
  float alfa = sqrtf(fmaf(D, D, 4.0f * cross));
  float beta = 0.5f * (alfa + rw + pi), gama = -det / beta;
  float large = 0.5f * (alfa + fabsf(D)), small = cross / large;
  float hm = D > 0 ? small : large, hp = D > 0 ? large : small;
  float inv = 1.0f / alfa, r = ri * del2, p = pw * del1;
  float c11 = fmaf(hm, del1, -r) * inv, c21 = fmaf(hp, del1, r) * inv;
  float c12 = fmaf(hp, del2, -p) * inv, c22 = fmaf(hm, del2, p) * inv;
  float yg = -gama * dt, yb = beta * dt;
  if (yb < 0.5f) {
    // Keep the known sums of the coefficients when both exponentials are near one.
    float g = -yg * phi_tail(yg), b = -yb * phi_tail(yb);
    d1 = dt * fmaf(c21, b, fmaf(c11, g, del1));
    d2 = dt * fmaf(c22, b, fmaf(c12, g, del2));
  } else {
    float g = phi(yg), b = phi(yb);
    d1 = dt * fmaf(c11, g, c21 * b);
    d2 = dt * fmaf(c12, g, c22 * b);
  }
}

template<bool WATER, bool ICE>
SHORT_INLINE void solve(float rw, float pw, float ri, float pi, float det, float del1, float del2, float dt,
                        float& d1, float& d2) {
  bool water = WATER && fmaxf(rw, pw) >= 1e-10f;
  bool ice = ICE && fmaxf(ri, pi) >= 1e-10f;
  if (!water && !ice) return;
  bool weak = rw <= 1e-20f;
  if constexpr (WATER && ICE) {
    if (water) {
      rw = fmaxf(rw, 1e-20f);
      pw = fmaxf(pw, 1e-20f);
      ice = fmaf(pi, 1e4f, -pw) > 0 || fmaf(ri, 1e4f, -rw) > 0;
      if (ice && fmaf(pw, 1e4f, -pi) < 0 && fmaf(rw, 1e4f, -ri) < 0) water = false;
    }
    if (water && ice && !weak) {
      coupled(rw, pw, ri, pi, det, del1, del2, dt, d1, d2);
      return;
    }
  }
  if (ice) {
    float y = pi * dt, h = phi(y);
    d2 = del2 * dt * h;
    if (water) {
      // A clamped water rate disables water relaxation but leaves the drops active.
      float tail = fabsf(y) < 0.5f ? phi_tail(y) : (1.0f - h) / y;
      d1 = dt * fmaf(-ri * del2, dt * tail, del1);
    }
  } else if (water) {
    d1 = del1 * dt * (weak ? 1.0f : phi(rw * dt));
  }
}

SHORT_INLINE float source(const CondShort& C, float f, int k) {
  return (f * 0x1p64f) * C.m[k];
}

template<int LAST>
SHORT_INLINE float upper_weight(const CondShort& C, int k, float gamma, float z, int& i) {
  i = k;
  if (i == LAST || z < 2.0f * C.m[i+1]) return gamma * C.w1[k];
  do {
    ++i;
    z *= 0.5f;
  } while ((i < LAST) & (z >= 2.0f * C.m[i+1]));
  return (z - C.m[i]) * C.rD[i];
}

SHORT_INLINE void grow_bin(const CondShort& C, int k, float G, float gamma, float* A) {
  int i;
  float z = fmaf(gamma, C.m[k], C.m[k]);
  float wu = upper_weight<33>(C, k, gamma, z, i);
  float g = G * scale(k-i), up = g * wu;
  A[i] += g - up;
  if (i < 33) A[i+1] = fmaf(0.5f, up, A[i+1]);
}

SHORT_INLINE void shrink_bin(const CondShort& C, int k, float G, float gamma, float z, float* A) {
  if (k > 1 && z > 0.5f * C.m[k-1]) {
    float down = G * (-gamma * C.w2[k]);
    A[k-1] = fmaf(2.0f, down, A[k-1]);
    A[k] += G - down;
    return;
  }
  int i = k;
  while ((i > 1) & (z <= C.m[i])) {
    z *= 2.0f;
    --i;
  }
  float g = G * scale(k-i);
  if (i == 1 && z <= C.m[1]) {
    A[1] = fmaf(g, z * C.rm[1], A[1]);
    return;
  }
  float up = g * ((z - C.m[i]) * C.rD[i]);
  A[i] += g - up;
  A[i+1] = fmaf(0.5f, up, A[i+1]);
}

SHORT_INLINE void correct(const CondShort& C, const float* f, const float* gamma, float* A) {
  bool more = true;
#pragma unroll 1
  for (int k = 1; (k <= 32) & more; ++k) {
    if (!f[k]) continue;
    float G = source(C, f[k], k), a = gamma[k];
    if (a < C.sk[k]) { A[k] = G; continue; }
    float z = fmaf(a, C.m[k], C.m[k]);
    if (z * scale(k-2) <= C.m[2]) continue;
    int i;
    // The three-point stencil needs a right neighbour even for a jump past bin 33.
    float wu = upper_weight<32>(C, k, a, z, i);
    float Q = (G * scale(k-i)) * (wu * (1.0f - wu));
    float pm = fmaf(-Q, C.c1[i], A[i-1]);
    float pp = fmaf(-Q, C.c3[i], A[i+1]);
    more = !((pm <= 0) | (pp <= 0));
    if (!more | (i == 2)) continue;
    float a2 = 0.25f * A[i-2], am = 0.5f * pm, center = fmaf(Q, C.c2[i], A[i]);
    if (a2 < A[i]) {
      if (am <= a2) continue;
      float next = center;
      if (f[k+1] > 0) {
        float v = fmaf(gamma[k+1], C.m[k+1], C.m[k+1]) * scale(k-i);
        float hi = 2.0f * C.m[i+2], mid = C.m[i+1], lo = 0.5f * C.m[i];
        float w = (hi-v) * (mid-v) / ((hi-lo) * (mid-lo));
        next = fmaf(w, source(C, f[k+1], k+1) * scale(k+1-i), center);
      }
      if (am >= next) continue;
    }
    A[i-1] = pm;
    A[i] = center;
    A[i+1] = pp;
  }
  // Above the highest occupied bin, merging zero has no effect.
  for (int k = 11; k >= 6; --k) {
    if (2.0f * A[k+1] < 0.0066667f * A[k]) {
      A[k] = fmaf(2.0f, A[k+1], A[k]);
      A[k+1] = 0;
    }
  }
}

// b: what the correction of growing drops needs, the growth of every bin.
template<int SP>
SHORT_INLINE bool remap(const CondShort& C, const float* f, Vent v, float inv, float d, float* A) {
  constexpr bool DROP = SP == 0;
  float b[DROP ? 36 : 1];
  bool good = true;
  for (int k = 1; k <= 33; ++k) A[k] = 0;
#pragma unroll 1
  for (int k = 1; (k <= 33) & good; ++k) {
    if (!f[k]) continue;
    float inc = d * rate<SP>(C, k, v, inv), gamma, z;
    if constexpr (DROP) {
      float q = inc * C.tq[k], u = 1.0f + q;
      if (u <= 0) {
        good = isfinite(u);
        continue;
      }
      float root = sqrtf(u), h = q / (1.0f + root);
      gamma = fmaf(q, h, q + h);
      b[k] = gamma;
      // Near evaporation the remaining mass can be much smaller than an ulp of gamma.
      z = C.m[k] * (u * root);
    } else {
      if (inc <= -C.x[k]) {
        good = isfinite(inc);
        continue;
      }
      gamma = inc * C.rx[k];
      z = (C.x[k] + inc) * scale(36-k);
    }
    good = isfinite(gamma);
    if (!good) continue;
    float G = source(C, f[k], k);
    // A stationary bin replaces any earlier arrivals.
    if (fabsf(gamma) < C.sk[k]) A[k] = G;
    else if (d > 0) grow_bin(C, k, G, gamma, A);
    else shrink_bin(C, k, G, gamma, z, A);
  }
  if (DROP && good && d > 0) correct(C, f, b, A);
  return good;
}

// Only the water budget needs the parts lost to rounding.
struct Mass { float hi, lo; };
SHORT_INLINE Mass two_sum(float a, float b) {
  float s = a + b, t = s - a;
  return {s, (a - (s - t)) + (b - t)};
}
SHORT_INLINE Mass add(Mass a, Mass b) {
  Mass s = two_sum(a.hi, b.hi);
  return two_sum(s.hi, s.lo + (a.lo + b.lo));
}
SHORT_INLINE Mass product(Mass a, float b, float tail = 0) {
  float h = a.hi * b;
  float l = fmaf(a.hi, b, -h);
  return {h, fmaf(a.hi, tail, fmaf(a.lo, b, l))};
}
SHORT_INLINE Mass mass_factor(float ror, float cf) {
  float c = 3.0f * col, h = c * cf;
  float r = fmaf(-h, ror, c) + fmaf(3.0f, col, -c);
  return two_sum(h, r * cf);
}

template<bool AFTER>
SHORT_INLINE bool output(const CondShort& C, float* f, const float* A, Mass& sum, float& la) {
  bool good = true;
#pragma unroll 1
  for (int k = 1; (k <= 33) & good; ++k) {
    float old = f[k], a = A[k];
    if (old == 0 && a == 0) continue;
    // Avoid an artificial mass change on a round trip through the bin scale.
    float g = a == source(C, old, k) ? old : (a * C.rm[k]) * 0x1p-64f;
    good = (g >= 0) & (bool)isfinite(g);
    if (!good) continue;
    f[k] = g;
    if constexpr (AFTER) la = fmaf(g, C.x2[k], la);
    Mass term = product(two_sum(g, -old), C.x2[k], C.x2lo[k]);
    Mass t = two_sum(sum.hi, term.hi);
    sum = {t.hi, sum.lo + (t.lo + term.lo)};
  }
  return good;
}
}

// 0: done, tt, qq and the bins are those behind the pass. Else not handled: tt and qq are as they were, the bins are spoiled.
template<bool WATER, bool ICE>
__device__ __forceinline__ int cond_short(const CondShort& C, double& tt, double& qq, float pp, float ror, float factor_p,
    double del1in, double del2in, float dtcond, int isym3, int isym6, float* f1, float* f3, float* f6) {
  using namespace cond_short_detail;
  static_assert(WATER || ICE, "Missing phase");
  constexpr bool mixed = WATER && ICE;
  float t = (float)tt, q = (float)qq, del1 = (float)del1in, del2 = (float)del2in;
  if (!(t >= 100 && t <= 540 && pp >= 4000 && pp <= 4.0e6f)) return 1;
  if (ICE && isym3 && t >= 273.15f) return 1;
  if (!(q >= 0x1p-60f && q <= 4.0f && ror > 0 && isfinite(ror) && factor_p >= 0 && isfinite(factor_p))) return 1;
  if (!isfinite(del1) || !isfinite(del2)) return 1;

  float L = log2f(__fdiv_rn(t, 273.15f)), P = log2f(__fdiv_rn(pp, 1.013e6f));
  float s = exp2f(fmaf(-1.94f, L, P - 0.69873137568f) * (1.0f / 3.0f));
  Vent v = {factor_p, 0.108f * s * s, 0.308f * s * sqrtf(factor_p)};
  float rv_diff = 21.59135036f * (t * pp) * exp2f(-1.94f * L);
  float cf = 1.0f / ror, sfnl = 0, sfni = 0;
  float invl = 0, invi = 0;
  if constexpr (WATER) {
    invl = inverse_resistance(t, rv_diff, (float)polysvp<float>(t, 0), 2.5e10f);
    if (!rates<0>(C, f1, true, v, invl, cf, sfnl)) return 1;
  }
  if constexpr (ICE) {
    invi = inverse_resistance(t, rv_diff, (float)polysvp<float>(t, 1), 2.834e10f);
    float s3, s6;
    if (!rates<1>(C, f3, isym3, v, invi, cf, s3) || !rates<2>(C, f6, isym6, v, invi, cf, s6)) return 1;
    sfni = s3 + s6;
  }

  float invt2 = 1.0f / (t * t), b5l = 5420.0f * invt2, b5i = 6130.0f * invt2;
  float op = 0.622f / (fmaf(0.378f, q, 0.622f) * q);
  float dopl = 1.0f + del1, dopi = 1.0f + del2;
  float rw = fmaf(b5l, 2500.0f, op) * dopl * sfnl, pw = fmaf(b5i, 2500.0f, op) * dopi * sfnl;
  float ri = fmaf(b5l, 2834.0f, op) * dopl * sfni, pi = fmaf(b5i, 2834.0f, op) * dopi * sfni;
  if (!isfinite(rw) || !isfinite(pw) || !isfinite(ri) || !isfinite(pi)) return 1;
  if (mixed && (del1 == 0 || del2 == 0 || (del1 > 0 && del2 < 0))) return 0;
  if (!(dtcond >= 0 && isfinite(dtcond))) return 1;
  float det = (dopl * sfnl) * (dopi * sfni) * op * (710.0f * invt2) * 334.0f;
  float d1 = 0, d2 = 0;
  solve<WATER, ICE>(rw, pw, ri, pi, det, del1, del2, dtcond, d1, d2);
  if (!isfinite(d1) || !isfinite(d2)) return 1;

  float A[36], la = 0;
  Mass dl = {}, di = {};
  if constexpr (WATER) {
    if (d1 != 0) {
      if (!remap<0>(C, f1, v, invl, d1, A) || !output<!ICE>(C, f1, A, dl, la)) return 1;
    } else if (!ICE) {
      for (int k = 1; k <= 33; ++k) la = fmaf(f1[k], C.x2[k], la);
    }
  }
  if constexpr (ICE) {
    if (isym3 && d2 != 0 && (!remap<1>(C, f3, v, invi, d2, A) || !output<false>(C, f3, A, di, la))) return 1;
    if (isym6 && d2 != 0 && (!remap<2>(C, f6, v, invi, d2, A) || !output<false>(C, f6, A, di, la))) return 1;
  }
  Mass factor = mass_factor(ror, cf);
  if (WATER) dl = product(dl, factor.hi, factor.lo);
  if (ICE) di = product(di, factor.hi, factor.lo);
  Mass dq = add(dl, di), heat = add(product(dl, 2500.0f), product(di, 2834.0f));
  if (!isfinite(dq.hi) || !isfinite(dq.lo) || !isfinite(heat.lo)) return 1;
  if constexpr (ICE) {
    if (!(fabsf(heat.hi) <= 4.9f)) return 1;
  } else {
    if (!(fmaf(50.0f, la * factor.hi, fabsf(heat.hi)) < 2.89999f)) return 1;
  }
  qq -= (double)dq.hi + (double)dq.lo;
  tt += (double)heat.hi + (double)heat.lo;
  return 0;
}

#undef SHORT_INLINE
#endif
