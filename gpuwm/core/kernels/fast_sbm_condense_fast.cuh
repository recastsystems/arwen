// Advance a water, ice or mixed cell with checked scalar and bin rounding.
// Two floats carry each growth rate and remap weight through rounding.
// Margins protect branch choices and error bounds certify the output words.
// Mass sums and thermodynamic updates retain the original precision and order.
// On uncertainty leave the whole cell untouched for the original routine.
#ifndef WOOF_FAST_SBM_COND_FAST_CUH
#define WOOF_FAST_SBM_COND_FAST_CUH

#define COND_INLINE __device__ __forceinline__
#ifdef COND_WHY
#define COND_CODE(n) (n)
#else
#define COND_CODE(n) 1
#endif
#define COND_FAIL(n) return COND_CODE(n)
// A loop ends by its own condition alone. A warp whose threads leave one at different places can go on in two parts and then
// share an address (tools/kernel_lane_exits.py; compute capability 7.5 to 9.0).
#define COND_STOP(n) { err = COND_CODE(n); continue; }

COND_INLINE double cond_f2d(float f) {
  unsigned u = __float_as_uint(f);
  if ((u << 1) == 0u) return 0.0;
  if ((u & 0x7f800000u) == 0u) return (double)f;
  return __hiloint2double((int)((((u & 0x7fffffffu) >> 3) + 0x38000000u) | (u & 0x80000000u)),
                          (int)(u << 29));
}
COND_INLINE float cond_p2(int n) { return __int_as_float((n + 127) << 23); }

struct F2 { float h, l; };
struct CondPairs {
  float h[36], l[36];
  COND_INLINE F2 operator[](int k) const { return {h[k], l[k]}; }
  COND_INLINE void put(int k, F2 a) { h[k] = a.h; l[k] = a.l; }
};
struct CondTab {
  double x2[36], x1d, rx1d, gm50;
  float m[36], dm[36], ek[36], sk[36], vr[3][36];
  CondPairs linear[3], sq[3], cc[3], tq, rx, rD, w1, w2, rm, c1, c2, c3;
  float cap5[3][36], center_inv[36], grow_limit[36], fall_limit[36];
  F2 v0;
  int hail;
  float center[128];
  F2 log_center[128], log_scale[11], exp_scale[64], step_tail;
  F2 third, sixth, fourth_fact;
  F2 inv_p0, inv_t0, log_sh, power, vent1, vent2, diffusion;
};
static_assert(sizeof(CondTab) <= 16384, "Condensation tables too large");

// The exact functions of the 64 bit parts, one copy a kernel. This and the loops over bins kept as loops take 2.9 ms off a call (RTX 5090).
__device__ __noinline__ double grow_exp(double x) { return fx_exp(x); }
__device__ __noinline__ double grow_log(double x) { return fx_log(x); }
__device__ __noinline__ double grow_pow(double x, double y) { return fx_pow(x, y); }
__device__ __noinline__ double grow_svp(float t, int ice) { return polysvp<float>(t, ice); }

namespace cond_detail {
constexpr float col = 0.23105f;
COND_INLINE F2 split(double d) {
  float h = (float)d;
  return {h, (float)__dsub_rn(d, cond_f2d(h))};
}
COND_INLINE F2 quick_two_sum(float a, float b) {
  float h = __fadd_rn(a, b);
  return {h, __fsub_rn(b, __fsub_rn(h, a))};
}
COND_INLINE F2 two_sum(float a, float b) {
  float h = __fadd_rn(a, b), t = __fsub_rn(h, a);
  return {h, __fadd_rn(__fsub_rn(a, __fsub_rn(h, t)), __fsub_rn(b, t))};
}
COND_INLINE F2 two_prod(float a, float b) {
  float h = __fmul_rn(a, b);
  return {h, __fmaf_rn(a, b, -h)};
}
COND_INLINE F2 add(float a, F2 b) {
  F2 s = two_sum(a, b.h);
  return quick_two_sum(s.h, __fadd_rn(s.l, b.l));
}
COND_INLINE F2 one_plus(F2 x) {
  // Above two, h-1 stays exact through 2^24. For a negative sum x dominates.
  float h = __fadd_rn(1.0f, x.h);
  float e = x.h - (h-1.0f);
  if (__float_as_uint(h) > __float_as_uint(0x1p24f)) e = 1.0f - (h-x.h);
  return quick_two_sum(h, e + x.l);
}
// Keep the scalar series on their original error budget.
COND_INLINE F2 scalar_add(F2 a, F2 b) {
  F2 s = two_sum(a.h, b.h), t = two_sum(a.l, b.l);
  s = quick_two_sum(s.h, __fadd_rn(s.l, t.h));
  return quick_two_sum(s.h, __fadd_rn(s.l, t.l));
}
// For S = |a|+|b| the two low roundings cost less than 3.01*u^2*S together.
COND_INLINE F2 add(F2 a, F2 b) {
  F2 s = two_sum(a.h, b.h);
  return quick_two_sum(s.h, __fadd_rn(s.l, __fadd_rn(a.l, b.l)));
}
// The leading words must be ordered by magnitude.
COND_INLINE F2 add_large(F2 a, F2 b) {
  F2 s = quick_two_sum(a.h, b.h);
  return quick_two_sum(s.h, __fadd_rn(s.l, __fadd_rn(a.l, b.l)));
}
COND_INLINE F2 complement(F2 x) {
  F2 s = quick_two_sum(1.0f, -x.h);
  return quick_two_sum(s.h, __fsub_rn(s.l, x.l));
}
COND_INLINE F2 neg(F2 a) { return {-a.h, -a.l}; }
COND_INLINE F2 mul(F2 a, float b) {
  F2 p = two_prod(a.h, b);
  return quick_two_sum(p.h, __fmaf_rn(a.l, b, p.l));
}
COND_INLINE F2 mul(F2 a, F2 b) {
  F2 p = two_prod(a.h, b.h);
  return quick_two_sum(p.h, __fmaf_rn(a.l, b.h, __fmaf_rn(a.h, b.l, p.l)));
}
COND_INLINE F2 scale(F2 a, int n) {
  float s = cond_p2(n);
  return {__fmul_rn(a.h, s), __fmul_rn(a.l, s)};
}
COND_INLINE F2 divide(F2 a, F2 b) {
  float h = __fdiv_rn(a.h, b.h);
  float r = __fadd_rn(__fmaf_rn(-h, b.h, a.h), __fmaf_rn(-h, b.l, a.l));
  return quick_two_sum(h, __fdiv_rn(r, b.h));
}
COND_INLINE F2 root(F2 a) {
  float h = __fsqrt_rn(a.h);
  float r = __fadd_rn(__fmaf_rn(-h, h, a.h), a.l);
  return quick_two_sum(h, __fdiv_rn(r, __fadd_rn(h, h)));
}
COND_INLINE bool sure(F2 a, float e) {
  return __fadd_rn(a.h, __fadd_rn(a.l, e)) == a.h &&
         __fadd_rn(a.h, __fsub_rn(a.l, e)) == a.h;
}

// Keep both carries until the last low word is rounded.
COND_INLINE F2 sum_parts(F2 a, F2 b) {
  F2 s = two_sum(a.h, b.h), t = two_sum(a.l, b.l);
  F2 v = two_sum(s.l, t.h), w = two_sum(s.h, v.h);
  return quick_two_sum(w.h, __fadd_rn(w.l, __fadd_rn(t.l, v.l)));
}

// In units of 2^-48, tables cost <2.7, reduction and degree six <0.3, final low words cost 0.5+4.
COND_INLINE F2 log2part(const CondTab& C, F2 x) {
  unsigned bits = __float_as_uint(x.h);
  int e = int(bits >> 23) - 127, i = (bits >> 16) & 127;
  F2 m = scale(x, -e);
  float c = C.center[i];
  // Half a bin plus half a factor step gives |r| < .006 on a 2^-31 grid.
  F2 r = add(__fmaf_rn(m.h, c, -1.0f), two_prod(m.l, c));
  float t = __fmaf_rn(r.h, -1.0f/6.0f, 0.2f);
  t = __fmul_rn(r.h, __fmaf_rn(r.h, t, -0.25f));
  F2 p = add(-0.5f, mul(r, add(t, C.third)));
  F2 l = scalar_add(r, mul(mul(r, r), p));
  return sum_parts(C.log_scale[e+8], sum_parts(C.log_center[i], l));
}

// For |x| <= .031251 the relative tail is < x^8/350000, float terms cost < 7u*x^4/120.
COND_INLINE F2 small_expm1(const CondTab& C, F2 x) {
  float t = __fmaf_rn(x.h, 1.0f/40320.0f, 1.0f/5040.0f);
  t = __fmaf_rn(x.h, t, 1.0f/720.0f);
  t = __fmul_rn(x.h, __fmaf_rn(x.h, t, 1.0f/120.0f));
  F2 p = scalar_add(C.sixth, mul(x, add(t, C.fourth_fact)));
  p = add(0.5f, mul(x, p));
  return scalar_add(x, mul(mul(x, x), p));
}

// Before scaling, relative error is below (0.1 reduction + 0.2 series and product + 1.2 table + 3.1 sum) * 2^-48.
__device__ __noinline__ F2 exp2part(const CondTab& C, F2 x) {
  if (x.h < -80.0f) return {0x1p-120f, 0};
  int k = __float2int_rn(__fmul_rn(x.h, 92.3324826f));
  float fk = (float)k;
  // For nonzero k the leading difference is below .00544 on a 2^-31 grid.
  float a = __fmaf_rn(-fk, 0x1.62e430p-7f, x.h);
  F2 r = add(a, add(x.l, mul(C.step_tail, -fk)));
  F2 b = C.exp_scale[k & 63];
  F2 v = scalar_add(b, mul(b, small_expm1(C, r)));
  int n = k >> 6;
  // Dropping a subnormal tail costs less than 2^-126 absolute. Callers only need x >= -40.
  if (n < 0 && fabsf(v.l) < cond_p2(-126-n)) v.l = 0;
  return scale(v, n);
}
} // namespace cond_detail

__device__ void cond_tables_build(const FsbmTab<float>& T, int hail, CondTab& C) {
  using namespace cond_detail;
  const double deg = (double)(1.0f / 3.0f);
  double b = 2.0 * grow_pow(3.0 / 4.0 / 3.141593, deg) / 0.13;
  C.hail = hail;
  C.v0 = split(0.78);
  double ln2 = grow_log(2.0);
#pragma unroll 1
  for (int i = 0; i < 128; ++i) {
    double c = (int)(256.0 / (1.0 + (i + 0.5) / 128.0) + 0.5) / 256.0;
    C.center[i] = (float)c;
    C.log_center[i] = split(-grow_log(c));
  }
#pragma unroll 1
  for (int e = -8; e <= 2; ++e) C.log_scale[e+8] = split(e * ln2);
#pragma unroll 1
  for (int i = 0; i < 64; ++i) C.exp_scale[i] = split(grow_exp(i * ln2 / 64.0));
  // ln(2)/64 minus its leading float, rounded directly from the full constant.
  C.step_tail = split(-0x1.05c610ca86c39p-35);
  C.third = split(1.0 / 3.0);
  C.sixth = split(1.0 / 6.0);
  C.fourth_fact = split(1.0 / 24.0);
  C.inv_p0 = split(1.0 / 1.013e6);
  C.inv_t0 = split(1.0 / 273.15);
  C.log_sh = split(grow_log(0.13 / 0.211));
  C.power = split(1.94);
  C.vent1 = split(0.108);
  C.vent2 = split(0.308);
  C.diffusion = split(461.5e4 / (0.211 * 1.013e6));
  C.x1d = cond_f2d(T.xl[0]);
  C.rx1d = 1.0 / C.x1d;
  C.gm50 = 1.0e-50 / C.x1d;
  for (int k = 1; k <= 33; ++k) C.m[k] = T.xl[k-1] * cond_p2(36-k);
  C.m[34] = C.m[33] * 512.0f;
#pragma unroll 1
  for (int k = 1; k <= 33; ++k) {
    int j = k - 1;
    double x = cond_f2d(T.xl[j]), m = cond_f2d(C.m[k]);
    C.x2[k] = x * x;
    C.dm[k] = (float)(x * 3.0 * (double)col);
    double x13 = grow_pow(x, 1.0/3.0), x23 = grow_pow(x, 2.0/3.0);
    C.tq.put(k, split(((2.0/3.0) / x13) / x23));
    C.ek[k] = (float)(__dsub_rn(grow_pow(x23, 1.5), x) / x);
    C.rx.put(k, split(1.0 / x));
    C.sk[k] = (float)(1.0e-16 / x);
    double D = 2.0 * cond_f2d(C.m[k+1]) - m;
    // Reserve twice the edge margin on the doubling grid.
    C.grow_limit[k] = (float)(D/m - 0x1p-18);
    C.fall_limit[k] = k == 1 ? 0 : (float)(1.0 - 0.5*cond_f2d(C.m[k-1])/m - 0x1p-20);
    C.rD.put(k, split(1.0 / D));
    C.w1.put(k, split(m / D));
    C.rm.put(k, split(1.0 / m));
    if (k >= 2) C.w2.put(k, split(m / (m - 0.5 * cond_f2d(C.m[k-1]))));
    if (k >= 2 && k <= 32) {
      double xp = cond_f2d(T.xl[j+1]), xm = cond_f2d(T.xl[j-1]);
      double d = xp - x, prev = x - xm, span = xp - xm;
      C.c1.put(k, split(2.0*d*d / (span*prev)));
      C.c2.put(k, split(d / prev));
      C.c3.put(k, split(0.5*d / span));
      double hi = 2.0 * cond_f2d(C.m[k+2]), mid = cond_f2d(C.m[k+1]);
      C.center_inv[k] = (float)(1.0 / ((hi-0.5*m)*(mid-0.5*m)));
    }
    for (int sp = 0; sp < 3; ++sp) {
      const float* vr = sp == 0 ? T.vr1 : sp == 1 ? T.vr3 : hail ? T.vr5 : T.vr4;
      const float* ro = sp == 0 ? T.ro1bl : sp == 1 ? T.ro3bl : hail ? T.ro5bl : T.ro4bl;
      const float* cap = sp == 0 ? T.rlec : sp == 1 ? T.rsec : hail ? T.rhec : T.rgec;
      // A zero speed has zero linear coefficient and needs no correction.
      C.vr[sp][k] = vr[j] == 0 ? 1.0f : vr[j];
      double lin = b * grow_pow(x / cond_f2d(ro[j]), deg) * cond_f2d(vr[j]);
      double cc = 12.566372 * cond_f2d(cap[j]);
      // With the cell factor in range, the speed residual stays normal.
      if (!(C.vr[sp][k] >= 0x1p-68f && C.vr[sp][k] <= 0x1p92f)) lin = -1;
      C.linear[sp].put(k, split(lin));
      C.sq[sp].put(k, split(lin > 0 ? fx_sqrt(lin) : 0));
      C.cc[sp].put(k, split(cc));
      C.cap5[sp][k] = (float)(5.0 * cc);
    }
  }
}

namespace cond_detail {
struct Bins {
  int lo, hi;
  float b[34]; // Rates, then output with implicit zeros outside lo..hi.
  COND_INLINE bool scan(const float* f) {
    lo = 34; hi = 0;
    bool fine = true;
#pragma unroll 1
    for (int k = 1; k <= 33; ++k) {
      fine &= __float_as_uint(f[k]) <= __float_as_uint(0x1p62f);
      if (f[k] > 0) { if (lo == 34) lo = k; hi = k; }
    }
    return fine;
  }
  // The ice sum reads the union of both ranges.
  COND_INLINE void pad(int low, int high) {
#pragma unroll 1
    for (int k = low; k < lo && k <= high; ++k) b[k] = 0;
    if (hi == 0) return;
#pragma unroll 1
    for (int k = hi+1; k <= high; ++k) b[k] = 0;
  }
};
// Leave room for the low-word rounding in sure and keep its margin normal.
COND_INLINE bool rounded(F2 x, float tol, float& out) {
  float a = fabsf(x.h);
  if (!(a >= 0x1p-76f && isfinite(a)) || !sure(x, a * tol)) return false;
  out = x.h;
  return true;
}
COND_INLINE bool resistance(F2 tp, F2 rvt, F2 rv_diff, float esat, float al, float& det) {
  if (!(esat > 0 && isfinite(esat))) return false;
  F2 fd = divide(rv_diff, F2{esat, 0});
  F2 t = add(-1.0f, divide(F2{al, 0}, rvt));
  F2 fk = divide(divide(mul(t, al), F2{2.4e3f, 0}), tp);
  float fd1, fk1;
  if (!rounded(fd, 0x1p-41f, fd1) || !rounded(fk, 0x1p-42f, fk1)) return false;
  det = fk1 + fd1;
  return true;
}
COND_INLINE bool coefficient(F2 op, float b, float al, float dop, float sfn, float& out) {
  if (sfn == 0 || dop == 0) { out = 0; return true; }
  F2 a = add(__fmul_rn(b, al), op);
  // A trace of water gives 1e-25 and less: tested 2^40 times larger, and exact on the way back while it stays normal.
  if (!rounded(mul(mul(a, dop), __fmul_rn(sfn, 0x1p40f)), 0x1p-42f, out) || !(fabsf(out) >= 0x1p-84f)) return false;
  out *= 0x1p-40f;
  return true;
}

template<bool DROP>
__device__ int rates(const CondTab& C, int sp, F2 K1, F2 K2, float factor, float det,
                     float cf, const float* f, Bins& r, float& sfn) {
  // With the rounded reciprocal of a divisor without a full fraction one step brings the quotient within its last place, the next rounds it.
  if (!(det >= 1 && det <= 0x1p100f) ||
      (__float_as_uint(det) & 0x7fffffu) == 0x7fffffu) COND_FAIL(4);
  float rd = __fdiv_rn(1.0f, det);
  float s = 0;
  int err = 0;
#pragma unroll 1
  for (int j = r.lo - (DROP && r.lo > 1); j <= r.hi && !err; ++j) {
    int k = j < r.lo ? 1 : j;
    float vr = C.vr[sp][k], v = __fmul_rn(vr, factor);
    float R = C.linear[sp].h[k] * factor;
    if (!(R >= 0 && isfinite(R) && fabsf(R-2.5f) >= 1e-5f)) COND_STOP(3);
    // Restore the rounding of the speed, to first order on the root branch.
    float d = __fdividef(__fmaf_rn(-vr, factor, v), v);
    bool linear = R < 2.5f;
    F2 a = linear ? C.linear[sp][k] : C.sq[sp][k];
    F2 b = linear ? K1 : K2, base = linear ? F2{1, 0} : C.v0;
    F2 p = two_prod(a.h, b.h);
    p.l = __fmaf_rn(a.l, b.h, __fmaf_rn(a.h, b.l, p.l));
    p.l = __fmaf_rn(p.h, linear ? d : 0.5f*d, p.l);
    F2 h = two_sum(base.h, p.h);
    F2 V = quick_two_sum(h.h, h.l + (base.l + p.l));
    float y = C.cap5[sp][k];
    if (!(V.h > 5.001f)) {
      if (!sure(V, V.h * 0x1p-40f)) COND_STOP(3);
      F2 Y = mul(C.cc[sp][k], fminf(V.h, 5.0f));
      if (!sure(Y, Y.h * 0x1p-45f)) COND_STOP(4);
      y = Y.h;
    }
    float q = __fmul_rn(y, rd);
    // The product residual is a multiple of at least y * 2^-48.
    if (!(q >= 0x1p-76f && y <= 0x1p100f) && y != 0) COND_STOP(4);
    q = __fmaf_rn(__fmaf_rn(-q, det, y), rd, q);
    float rate = __fmaf_rn(__fmaf_rn(-q, det, y), rd, q);
    r.b[k] = rate;
    s = __fmaf_rn(__fmul_rn(f[k], C.dm[k]), rate, s);
  }
  if (err) return err;
  sfn = __fmul_rn(cf, s);
  return 0;
}

// Return (1+q)^(3/2)-1. Keep the last carry for the table correction.
COND_INLINE F2 drop_power(F2 q, F2 x) {
  float inv = rsqrtf(x.h), s = x.h * inv, half = 0.5f * inv;
  if (x.h < 0.25f || x.h > 2.0f) {
    // Here the cube can be formed directly, even just before evaporation.
    s = __fmaf_rn(half, __fmaf_rn(-s, s, x.h) + x.l, s);
    float r = __fmaf_rn(-s, s, x.h) + x.l;
    F2 p = two_prod(s, x.h);
    p.l = __fmaf_rn(0.5f*s, r, __fmaf_rn(s, x.l, p.l));
    F2 h = x.h < 0.25f ? quick_two_sum(-1.0f, p.h) : quick_two_sum(p.h, -1.0f);
    return {h.h, h.l + p.l};
  }
  // Refine the seed first. Both q.h - 2*t differences are exact here.
  float t = __fdividef(q.h, 1.0f+s);
  float r = __fmaf_rn(-t, t, q.h - 2.0f*t) + q.l;
  t = __fmaf_rn(half, r, t);
  r = __fmaf_rn(-t, t, q.h - 2.0f*t) + q.l;
  // t*(3+t*(3+t)) = q + x*t at the root. Apply the correction to x*t.
  F2 p = two_prod(x.h, t);
  p.l = __fmaf_rn(0.5f*(1.0f+t), r, __fmaf_rn(x.l, t, p.l));
  F2 h = quick_two_sum(q.h, p.h);
  return {h.h, h.l + (q.l + p.l)};
}

template<bool MIXED>
COND_INLINE int drop_growth(const CondTab& C, int k, float b, float d, F2& gamma, bool& gone) {
  F2 B = MIXED ? two_prod(d, b) : F2{__fmul_rn(b, d), 0};
  if (!(fabsf(B.h) > 1e-27f)) COND_FAIL(7); // Small drop increment
  F2 q = MIXED ? mul(B, C.tq[k]) : mul(C.tq[k], B.h);
  F2 x = one_plus(q);
  if (!(fabsf(x.h) >= 1e-12f && isfinite(x.h))) COND_FAIL(8);
  gone = x.h < 0;
  if (gone) { gamma = {-1, 0}; return 0; }
  F2 p = drop_power(q, x);
  F2 g = quick_two_sum(p.h, p.l);
  gamma = quick_two_sum(g.h, __fmaf_rn(C.ek[k], 1.0f + g.h, g.l));
  return 0;
}

// mag includes 44 units per new term and four per previous partial sum.
// Shares cover errors proportional to the source rather than the result.
#define COND_EPS 0x1p-42f
#define SHARE_GROW 0x1p-8f
#define SHARE_FALL 0x1p-7f
#define SHARE_ICE 0x1p-9f
#define SHARE_MOVE 0x1p-7f
COND_INLINE float budget(float mag, float prev, float c, float g, float pad) {
  return __fmaf_rn(0.0625f, prev, mag) + __fmaf_rn(0.6875f, fabsf(c), g*pad);
}
// The same error bounds cover either order of the positive terms.
struct BinSum {
  F2 p;
  float mag;
  COND_INLINE void start(F2 c, float g, float pad) {
    p = c;
    mag = __fmaf_rn(0.625f, fabsf(c.h), g*pad);
  }
  COND_INLINE void push(F2 c, float g, float pad) {
    mag = budget(mag, p.h, c.h, g, pad);
    p = add(p, c);
  }
};
COND_INLINE F2 source(const CondTab& C, const float* f, int k) {
  return two_prod(__fmul_rn(f[k], 0x1p64f), C.m[k]);
}
COND_INLINE bool near_edge(float x, float m) { return fabsf(x - m) <= m * 0x1p-20f; }

// Multiplying by 1.5 puts the scaled mass between 2/3 and 4/3 of edge j.
// Even 32 steps of mesh drift leave just this one possible crossing.
COND_INLINE int crossed_weights(const CondTab& C, int k, bool grow, F2 gamma,
                                int& i, F2& wl, F2& wu, float& sl, float& su) {
  F2 ratio = one_plus(gamma), z = mul(ratio, C.m[k]);
  if (!(z.h > 0 && isfinite(z.h))) COND_FAIL(11);
  int j = k + int(__float_as_uint(1.5f*ratio.h) >> 23) - 127;
  if (grow) {
    if (j <= k) j = k+1;
    if (j > 33) j = 33;
  } else {
    if (j < 1) j = 1;
    if (j >= k) j = k-1;
  }
  if (j > 0) {
    float x = z.h * cond_p2(k-j), m = C.m[j];
    float margin = grow ? 0.0f : cond_p2(k-j-42);
    if (fabsf(x-m) <= __fmaf_rn(m, 0x1p-20f, margin)) COND_FAIL(11);
    i = j - (x < m);
  } else {
    i = 0;
  }
  sl = su = grow ? 1.0f : cond_p2(k-i);
  if (i == 0) {
    wu = mul(scale(z, k-1), C.rm[1]);
    su = cond_p2(k-1);
    wl = {0, 0};
  } else if (i == 33) {
    // The last interval spans a factor of 1024.
    wu = mul(add(-C.m[33], scale(z, k-33)), C.rD[33]);
    if (!(wu.h <= 1)) COND_FAIL(18);
    wl = complement(wu);
  } else {
    F2 y = scale(z, k-i);
    // Form the smaller weight from an exact difference of leading words.
    float lo = C.m[i], hi = 2.0f*C.m[i+1];
    bool upper = y.h > 0.5f*(lo+hi);
    F2 dx = upper ? quick_two_sum(hi-y.h, -y.l) : quick_two_sum(y.h-lo, y.l);
    F2 w = mul(dx, C.rD[i]), other = complement(w);
    if (!(w.h >= 0)) COND_FAIL(18);
    wl = upper ? w : other;
    wu = upper ? other : w;
  }
  return 0;
}

COND_INLINE int weights(const CondTab& C, int k, bool grow, F2 gamma, float share,
                        int& i, F2& wl, F2& wu, float& sl, float& su) {
  float limit = grow ? C.grow_limit[k] : C.fall_limit[k];
  if (!(fabsf(gamma.h) < limit))
    return crossed_weights(C, k, grow, gamma, i, wl, wu, sl, su);
  i = grow ? k : k-1;
  F2 w = mul(grow ? gamma : neg(gamma), grow ? C.w1[k] : C.w2[k]);
  F2 other = complement(w);
  wl = grow ? other : w;
  wu = grow ? w : other;
  sl = grow ? (k == 33 ? 0.625f : 0.5f) : share;
  su = grow ? share : 0.5f;
  return 0;
}

// Include earlier cancellations in the comparison budget.
COND_INLINE bool close_pair(float a, float b, float mag) {
  return fabsf(a-b) <= (a+b)*0x1p-18f + mag*COND_EPS;
}
template<bool MIXED>
__device__ int correct(const CondTab& C, const float* f, const Bins& r, float d, BinSum* A) {
  // Bins below the first source are zero. Load the rest as the center moves.
  int at = r.lo-2;
  BinSum outer = {}, minus = {}, mid = {}, plus = {};
  F2 next = {};
  int err = 0;
  bool more = true;
#pragma unroll 1
  for (int j = r.lo; j <= r.hi+1 && j <= 33 && more && !err; ++j) {
    // Reuse the rate to recover both words, one source ahead.
    int k = j-1;
    F2 gamma = next;
    if (f[j] > 0) {
      bool gone;
      err = drop_growth<MIXED>(C, j, r.b[j], d, next, gone);
      if (err) continue;
    }
    if (k < r.lo || f[k] == 0) continue;
    if (k <= 2) {
      float z2 = C.m[k] * (1.0f + gamma.h) * cond_p2(k-2);
      if (near_edge(z2, C.m[2])) COND_STOP(11);
      if (z2 < C.m[2]) continue;
    }
    int i;
    F2 wl, wu;
    float sl, su;
    err = weights(C, k, true, gamma, SHARE_MOVE, i, wl, wu, sl, su);
    if (err) continue;
    if (i == 33) COND_STOP(12); // A lower bin grown past the last one
    if (i < at) COND_STOP(21);
#pragma unroll 1
    while (at < i) {
      if (at-1 >= r.lo) A[at-1] = minus;
      outer = minus;
      minus = mid;
      mid = plus;
      plus = A[at+2];
      ++at;
    }
    float left = minus.p.h, right = plus.p.h;
    if (left == 0) { more = false; continue; }
    F2 g = scale(source(C, f, k), k-i), Q = mul(g, mul(wl, wu));
    // Split the weight error between w*(1-w) and w*w near the far edge.
    if (su < 1) su = __fmaf_rn(wu.h, __fmaf_rn(0.4375f, wu.h, 0.0625f), su);
    F2 Am = mul(Q, C.c1[i]);
    float mm = budget(minus.mag, left, Am.h, g.h, 3.0f*su);
    if (!(fabsf(left-Am.h) > __fmaf_rn(left+Am.h, 0x1p-18f, mm*COND_EPS)))
      COND_STOP(13);
    if (left <= Am.h || right == 0) { more = false; continue; }
    F2 Ap = mul(Q, C.c3[i]);
    float mp = budget(plus.mag, right, Ap.h, g.h, 0.5f*su);
    if (!(fabsf(right-Ap.h) > __fmaf_rn(right+Ap.h, 0x1p-18f, mp*COND_EPS)))
      COND_STOP(13);
    if (right <= Ap.h) { more = false; continue; }
    if (i == 2) continue;
    F2 pm = add_large(minus.p, neg(Am));
    float a2 = outer.p.h*0.25f, ai = mid.p.h, am = pm.h*0.5f;
    float m2 = outer.mag*0.25f;
    if ((a2 || ai) && close_pair(a2, ai, m2 + mid.mag)) COND_STOP(14); // Outer order
    if (a2 < ai) {
      if (close_pair(am, a2, mm*0.5f + m2)) COND_STOP(14); // Left order
      if (am <= a2) continue;
      float gn = 0, e1 = 0;
      if (f[k+1] > 0) {
        float v = C.m[k+1]*(1.0f + next.h)*cond_p2(k-i);
        float hi = 2.0f*C.m[i+2], m = C.m[i+1];
        float gn1p = (hi-v)*(m-v)*C.center_inv[i];
        gn = source(C, f, k+1).h * cond_p2(k+1-i);
        e1 = gn1p * gn;
      }
      float center = Q.h*C.c2.h[i], pi = ai + center + e1;
      float margin = (am + ai + center + gn)*0x1p-16f + (0.5f*mm + mid.mag)*COND_EPS;
      if (!(fabsf(am-pi) > margin)) COND_STOP(15); // Center order
      if (am >= pi) continue;
    }
    minus = {pm, mm};
    mid.push(mul(Q, C.c2[i]), g.h, 2.01f*su);
    plus = {add_large(plus.p, neg(Ap)), mp};
  }
  if (err) return err;
  if (at-1 >= r.lo) A[at-1] = minus;
  if (at >= r.lo) A[at] = mid;
  if (at+1 >= r.lo) A[at+1] = plus;
  return 0;
}

__device__ __noinline__ bool small_output(F2 a, float margin, float& out) {
  double o = (double)a.h + (double)a.l;
  double e = (double)margin + 0x1p-140;
  out = (float)((o+e)*0x1p-64);
  return out == (float)((o-e)*0x1p-64);
}

COND_INLINE int output_bin(const CondTab& C, int k, BinSum a, float& out) {
  if (a.mag == 0 && a.p.h == 0) { out = 0; return 0; }
  F2 rm = C.rm[k], O = mul(a.p, rm);
  // Convert the mass error to output units and allow ten for the last product.
  float margin = __fmaf_rn(a.mag, rm.h, 0.15625f*O.h) * COND_EPS;
  if (!(O.h >= 0x1p-61f && isfinite(O.h))) {
    if (!(O.h > 0 && isfinite(O.h)) || !small_output(O, margin, out)) COND_FAIL(18);
  } else {
    if (!sure(O, margin)) COND_FAIL(19);
    out = O.h * 0x1p-64f;
  }
  return 0;
}

template<bool DROP, bool STAGE>
COND_INLINE int finish_bin(const CondTab& C, Bins& r, BinSum* A, int k, BinSum a,
                           float& first, float& first_mag) {
  // The two ends beyond the grid carry no output.
  if (k < 1 || k > 33) return 0;
  if constexpr (STAGE) { A[k] = a; return 0; }
  if (DROP && k == 1) { first = a.p.h; first_mag = a.mag; }
  return output_bin(C, k, a, r.b[k]);
}

// Only growing drops need the sums after the remap.
template<bool DROP, bool MIXED, bool STAGE>
__device__ int stream_bins(const CondTab& C, const float* f, Bins& r, float d, BinSum* A) {
  const bool grow = STAGE || (!DROP && d > 0);
  const bool reverse = !DROP && grow;
  const int step = reverse ? -1 : 1;
  const int lo = r.lo, hi = r.hi;
  const int begin = lo - (DROP && lo > 1);
  const float share = !DROP ? SHARE_ICE : STAGE ? SHARE_GROW : SHARE_FALL;
  double tiny = 0;
  bool any_gone = false;
  float first = 0, first_mag = 0;
  // Even a first target of 0 or 34 starts a fresh pair.
  const int empty = reverse ? 36 : -2;
  int pos = empty, err = 0;
  BinSum head = {}, next = {};
#pragma unroll 1
  for (int n = 0; n <= hi-begin && !err; ++n) {
    int j = reverse ? hi-n : begin+n;
    int k = j < lo ? 1 : j;
    if (!f[k] && !(DROP && k == 1)) continue;
    F2 gamma;
    if constexpr (DROP) {
      bool gone;
      err = drop_growth<MIXED>(C, k, r.b[k], d, gamma, gone);
      if (err) continue;
      if (k == 1 && !(fabsf(gamma.h) > 1e-13f)) COND_STOP(7); // Drop mode
      if (!f[k]) continue;
      if (gone) {
        if constexpr (STAGE) COND_STOP(7);
        double x = cond_f2d(C.m[k]*cond_p2(k-36));
        tiny = __fma_rn(__dmul_rn(cond_f2d(f[k]), x), C.gm50, tiny);
        any_gone = true;
        continue;
      }
    } else {
      float inc = __fmul_rn(d, r.b[k]), x = C.m[k]*cond_p2(k-36);
      if (inc < -x) continue;
      if (inc == -x) COND_STOP(9);
      gamma = mul(C.rx[k], inc);
    }
    // A static bin would replace contributions from earlier sources.
    float a = fabsf(gamma.h);
    if (!(a-C.sk[k] > 2e-15f + C.sk[k]*1e-5f)) COND_STOP(10);
    int i;
    F2 wl, wu;
    float sl, su;
    err = weights(C, k, grow, gamma, share, i, wl, wu, sl, su);
    if (err) continue;

    // Walk growing ice backward so each rate is read before its slot is reused.
    int target = i + reverse;
    int advance = (target-pos)*step;
    if (advance < 0) COND_STOP(21);
    F2 G = source(C, f, k);
    F2 g0 = scale(G, k-target), g1 = scale(G, k-target-step);
    F2 c0 = mul(g0, reverse ? wu : wl), c1 = mul(g1, reverse ? wl : wu);
    float s0 = reverse ? su : sl, s1 = reverse ? sl : su;
    if (advance == 0) {
      head.push(c0, g0.h, s0);
      next.push(c1, g1.h, s1);
      continue;
    }
    err = finish_bin<DROP, STAGE>(C, r, A, pos, head, first, first_mag);
    if (err) continue;
    if (advance == 1) {
      head = next;
      head.push(c0, g0.h, s0);
    } else {
      int b = pos+2*step;
      if (pos == empty) {
        // Only the first target can extend the range on this side.
        b = reverse ? hi : lo;
        if constexpr (!STAGE) {
          if (reverse && target > hi) r.hi = target > 33 ? 33 : target;
          if (!reverse && target < lo) r.lo = target < 1 ? 1 : target;
        }
      } else {
        err = finish_bin<DROP, STAGE>(C, r, A, pos+step, next, first, first_mag);
        if (err) continue;
      }
#pragma unroll 1
      for (; (target-b)*step > 0; b += step) {
        if constexpr (STAGE) A[b] = {};
        else r.b[b] = 0;
      }
      head.start(c0, g0.h, s0);
    }
    next.start(c1, g1.h, s1);
    pos = target;
  }
  if (err) return err;
  err = finish_bin<DROP, STAGE>(C, r, A, pos, head, first, first_mag);
  if (err) return err;
  err = finish_bin<DROP, STAGE>(C, r, A, pos+step, next, first, first_mag);
  if (err) return err;
  if constexpr (STAGE) {
    err = correct<MIXED>(C, f, r, d, A);
    if (err) return err;
    r.hi = pos < 33 ? pos+1 : 33;
  } else {
    int b = pos == empty ? (reverse ? hi : lo) : pos+2*step;
    int last = reverse ? lo : hi;
#pragma unroll 1
    for (; (last-b)*step >= 0; b += step) r.b[b] = 0;
    if (DROP && any_gone) {
      if (first_mag != 0) {
        // Shift the exponent before comparing, even below the float range.
        long long scaled = __double_as_longlong(tiny) + (149LL << 52);
        if (scaled > __double_as_longlong(cond_f2d(first))) COND_FAIL(17);
      } else {
        double q0 = __dmul_rn(tiny, C.rx1d);
        double e = __fma_rn(-C.x1d, q0, tiny);
        r.b[1] = (float)__fma_rn(e, C.rx1d, q0);
#pragma unroll 1
        for (int k = 2; k < r.lo; ++k) r.b[k] = 0;
        r.lo = 1;
      }
    }
  }
  return 0;
}

template<bool MIXED>
__device__ __noinline__ int growing_drops(const CondTab& C, const float* f, Bins& r, float d) {
  BinSum A[34];
  int err = stream_bins<true, MIXED, true>(C, f, r, d, A);
  if (err) return err;
  // Hold the upper bin until the next lower bin has had its chance to merge.
  BinSum upper = {};
  bool found = false;
#pragma unroll 1
  for (int k = r.hi; k >= r.lo && !err; --k) {
    BinSum cur = A[k];
    if (k <= 12 && k >= 6 && cur.p.h > 0) {
      if (found) {
        float lhs = 2.0f*upper.p.h, rhs = 0.0066667f*cur.p.h;
        if (close_pair(lhs, rhs, 2.0f*upper.mag + 0.0066667f*cur.mag)) COND_STOP(16);
        if (lhs < rhs) {
          cur.p = add_large(cur.p, scale(upper.p, 1));
          cur.mag += __fmaf_rn(0.0625f, cur.p.h, 2.0f*upper.mag);
          upper = {};
        }
      }
      found = true;
    }
    if (k < r.hi) {
      err = output_bin(C, k+1, upper, r.b[k+1]);
      if (err) continue;
    }
    upper = cur;
  }
  if (err) return err;
  return output_bin(C, r.lo, upper, r.b[r.lo]);
}

template<bool DROP, bool MIXED = false>
__device__ int remap(const CondTab& C, const float* f, Bins& r, float d) {
  if (d == 0 || !isfinite(d)) COND_FAIL(7);
  if constexpr (DROP) {
    if (d > 0 && r.lo <= r.hi) return growing_drops<MIXED>(C, f, r, d);
  }
  return stream_bins<DROP, MIXED, false>(C, f, r, d, nullptr);
}

COND_INLINE void copy_bins(const float* src, float* dst, int lo = 1, int hi = 33) {
  if (src == dst) return;
#pragma unroll 1
  for (int k = lo; k <= hi; ++k) dst[k] = src[k];
}
COND_INLINE void commit(const Bins& r, const float* f, const float* src, float* dst) {
  // The scan rejects negative zero, so untouched outer words are already +0.
  if (dst == f) copy_bins(src, dst, r.lo, r.hi);
  else if (src == f) copy_bins(src, dst);
  else {
#pragma unroll 1
    for (int k = 1; k <= 33; ++k) dst[k] = k < r.lo || k > r.hi ? 0.0f : src[k];
  }
}
COND_INLINE int sign_of(double d) {
  long long bits = __double_as_longlong(d), mag = bits & 0x7fffffffffffffffLL;
  if (!mag || mag > 0x7ff0000000000000LL) return 0;
  return bits < 0 ? -1 : 1;
}

template<bool WATER>
COND_INLINE int single_solver(const CondTab& C, float rate, float other, float del, float dt,
                              float& d, int& isym1, int& isym3, int& isym6) {
  // 1e-10 rounds up to float, 1e-20 and the squared cutoff round down.
  if (fmax2(rate, other) < 1e-10f) {
    isym1 = isym3 = isym6 = 0;
    return 0;
  }
  if (rate <= 1e-20f || (WATER && other <= 1e-20f)) COND_FAIL(6);
  if (del == 0 || dt == 0) { d = 0; return 0; }
  if (fabsf(del) < 0x1p-76f) COND_FAIL(6); // Keep the division residual normal.
  F2 y = two_prod(rate, dt);
  if (!(y.h >= 0x1p-76f && isfinite(y.h))) COND_FAIL(6);
  bool z = y.h > 1e-6f || (y.h == 1e-6f && y.l > 0);
  F2 h;
  bool small = y.h < 0x1p-5f;
  if (small) h = neg(small_expm1(C, neg(y)));
  else if (y.h >= 40) h = {1, 0}; // The omitted tail is below 2^-57.
  else h = add(1.0f, neg(exp2part(C, neg(y))));
  F2 q = divide(F2{del, 0}, F2{rate, 0});
  if (!(fabsf(q.h) >= 0x1p-76f && isfinite(q.h))) COND_FAIL(6);
  F2 v = mul(q, h);
  if (!(fabsf(v.h) >= 0x1p-76f && isfinite(v.h))) COND_FAIL(6);
  // Charge the exponential's absolute error before cancellation and the old subtraction only above the cutoff.
  float bound = fabsf(v.h) * 0x1p-43f;
  if (!small) bound += fabsf(q.h) * 0x1p-44f;
  if (z) bound += fabsf(q.h) * 0x1p-50f;
  if (!sure(v, bound)) COND_FAIL(6);
  d = v.h;
  return 0;
}

__device__ __noinline__ int mixed_fallback(double del1, double del2, double rw, double pw,
                                           double ri, double pi, float dt, double& d1, double& d2,
                                           int& isym1, int& isym3, int& isym4, int& isym5) {
  double next1, next2;
  int isym2[4] = {};
  return jersupsat_ks<float>(del1, del2, next1, next2, rw, pw, ri, pi, dt, d1, d2,
                             0.0f, 0.0f, isym1, isym2, isym3, isym4, isym5, 1);
}

COND_INLINE bool all_ones(double b) {
  constexpr long long mask = 0x000fffffffffffffLL;
  return (__double_as_longlong(b) & mask) == mask;
}
COND_INLINE bool normal_exp_range(double x) {
  long long bits = __double_as_longlong(x);
  return !bits || (bits >= __double_as_longlong(0x1p-256) && bits <= __double_as_longlong(0x1p256));
}
// The old text may round the sums inside the two roots and coefficients in another order. With u = 2^-53 that moves a coefficient by less
// than 16u n/alfa, a root by 5u of the larger one, and the integrals by less than 32u n/alfa ((1+e)/gama + dt e (2 + alfa dt)), with
// n = (alfa+beta+r)|own|+s|other| and e = exp(gama dt). The float result stands only where twice that does not change it.
COND_INLINE bool settled(double d, float n, float grow, float& out) {
  double e = cond_f2d(n * grow * 0x1p-47f);
  out = (float)(d + e);
  return out == (float)(d - e);
}
COND_INLINE double quotient(double a, double b, double r) {
  double q = __dmul_rn(a, r);
  return __fma_rn(__fma_rn(-b, q, a), r, q);
}
// Which formula the old solver takes: both phases, or one alone where the other's coefficients are nothing beside it.
COND_INLINE int mixed_solver(const CondTab& C, float del1f, float del2f, float rwf, float pwf, float rif, float pif,
                             float dt, float& d1, float& d2, int& isym1, int& isym3, int& isym4, int& isym5) {
  double rw = cond_f2d(rwf), pw = cond_f2d(pwf), ri = cond_f2d(rif), pi = cond_f2d(pif);
  bool water = fmax2(rwf, pwf) >= 1e-10f;
  if (!water && fmax2(rif, pif) < 1e-10f) { isym1 = isym3 = isym4 = isym5 = 0; return 0; }
  if (water && (rwf <= 1e-20f || pwf <= 1e-20f)) COND_FAIL(6);
  // Products with 10000 need at most 38 bits. Unequal ratios miss a cutoff by more than a double ulp.
  bool ice = !water || pi * 10000.0 > pw || ri * 10000.0 > rw;
  if (water && ice && pi > pw * 10000.0 && ri > rw * 10000.0) water = false;
  int none = 0;
  if (!ice) {
    isym3 = isym4 = isym5 = 0;
    return single_solver<true>(C, rwf, pwf, del1f, dt, d1, isym1, none, none);
  }
  if (!water) {
    isym1 = 0;
    return single_solver<false>(C, pif, rif, del2f, dt, d2, none, isym3, isym4);
  }
  double del1 = cond_f2d(del1f), del2 = cond_f2d(del2f);
  if (ri > 0 && pi > 0) {
    double DT = cond_f2d(dt);
    double alfa = fx_sqrt((rw - pi) * (rw - pi) + 4.0 * pw * ri);
    double beta = 0.5 * (alfa + rw + pi);
    double gama = 0.5 * (alfa - rw - pi);
    if (fabs_(gama * DT) > (double)1.0e-6f) {
      if (all_ones(alfa) || all_ones(beta) || all_ones(gama)) COND_FAIL(6);
      double expb = grow_exp(-beta * DT);
      double expg = grow_exp(gama * DT);
      // Keep nonzero products, divisions and their residuals in the normal range.
      if (!normal_exp_range(expb) || !normal_exp_range(expg)) COND_FAIL(6);
      double ra = __ddiv_rn(1.0, alfa), rb = __ddiv_rn(1.0, beta), rg = __ddiv_rn(1.0, gama);
      // A changed zero sign only propagates to zeros. No coefficient is a divisor and remap rejects both signs.
      double c11 = quotient(beta * del1 - rw * del1 - ri * del2, alfa, ra);
      double c21 = quotient(gama * del1 + rw * del1 + ri * del2, alfa, ra);
      double c12 = quotient(beta * del2 - pw * del1 - pi * del2, alfa, ra);
      double c22 = quotient(gama * del2 + pw * del1 + pi * del2, alfa, ra);
      double s1 = quotient(c11 * expg, gama, rg) - quotient(c21 * expb, beta, rb) +
                  (quotient(c21, beta, rb) - quotient(c11, gama, rg));
      double s2 = quotient(c12 * expg, gama, rg) - quotient(c22 * expb, beta, rb) +
                  (quotient(c22, beta, rb) - quotient(c12, gama, rg));
      float af = (float)alfa, ef = (float)expg, both = af + (float)beta, a1 = fabsf(del1f), a2 = fabsf(del2f);
      float span = ((1.0f + ef) * (float)rg + dt * ef * (2.0f + af * dt)) * (float)ra;
      if (settled(s1, (both + rwf) * a1 + rif * a2, span, d1) && settled(s2, (both + pif) * a2 + pwf * a1, span, d2)) return 0;
    }
  }
  double dw, di;
  if (mixed_fallback(del1, del2, rw, pw, ri, pi, dt, dw, di, isym1, isym3, isym4, isym5)) COND_FAIL(6);
  d1 = (float)dw; d2 = (float)di;
  return 0;
}

template<bool ICE>
COND_INLINE double mass_change(const CondTab& C, int lo, int hi, double col3, double rori,
                               const float* f, const float* g, const float* fd, const float* gd,
                               double& aa) {
  double bb = 0;
  aa = 0;
  // Widening is exact. Zero terms leave these nonnegative sums unchanged.
#pragma unroll 1
  for (int k = lo; k <= hi; ++k) {
    double x2 = C.x2[k];
    bb = __fma_rn((double)f[k], x2, bb);
    aa = __fma_rn((double)g[k], x2, aa);
    if constexpr (ICE) {
      bb = __fma_rn((double)fd[k], x2, bb);
      aa = __fma_rn((double)gd[k], x2, aa);
    }
  }
  bb = bb * col3 * rori;
  aa = aa * col3 * rori;
  if (__double_as_longlong(bb) < 0) bb = 0;
  if (__double_as_longlong(aa) < 0) aa = 0;
  return aa - bb;
}
} // namespace cond_detail

template<bool WATER, bool ICE>
__device__ int cond_fast(const CondTab& C, double& tt, double& qq, double pp, float ror, float factor_p,
                         double del1in, double del2in, float dtcond, int isym3, int isym6,
                         const float* f1, const float* f3, const float* f6, float* g1, float* g3, float* g6) {
  using namespace cond_detail;
  static_assert(WATER || ICE, "Missing phase");
  constexpr bool mixed = WATER && ICE;
  Bins drops, snow, dense;
  if ((WATER && !drops.scan(f1)) || (ICE && (!snow.scan(f3) || !dense.scan(f6))))
    COND_FAIL(1); // Input range
  F2 T = split(tt), pressure = split(pp), vapor = split(qq);
  if (!(T.h >= 100 && T.h <= 540 && pressure.h >= 4000 && pressure.h <= 4.0e6f))
    COND_FAIL(3); // Keep both logs in range.
  if (ICE && isym3 && T.h >= 273.15f) COND_FAIL(4); // Warm snow uses water resistance.
  if (mixed && T.h >= 273.15f - 0.187f) COND_FAIL(4); // The original mixed pass may skip growth.
  if (!(vapor.h >= 0x1p-60f && vapor.h <= 4.0f)) COND_FAIL(5);
  F2 P = log2part(C, mul(pressure, C.inv_p0));
  F2 Q = log2part(C, mul(T, C.inv_t0));
  F2 L = neg(mul(C.power, Q));
  F2 sh3 = exp2part(C, mul(scalar_add(scalar_add(C.log_sh, P), L), 1.0f/3.0f));
  F2 K1 = mul(mul(C.vent1, sh3), sh3), K2 = mul(C.vent2, sh3);
  if (!(factor_p >= 0x1p-8f && factor_p <= 0x1p8f)) COND_FAIL(3);
  K1 = mul(K1, factor_p);
  K2 = mul(K2, root({factor_p, 0}));
  F2 rvt = mul(T, 461.5e4f);
  F2 rv_diff = mul(mul(C.diffusion, mul(T, pressure)), exp2part(C, L));
  float cf = __fdiv_rn(1.0f, ror);
  float sfnl = 0, sfni = 0;
  int err = 0;
  if constexpr (WATER) {
    float det;
    if (!resistance(T, rvt, rv_diff, (float)grow_svp((float)tt, 0), 2.5e10f, det))
      COND_FAIL(4);
    err = rates<true>(C, 0, K1, K2, factor_p, det, cf, f1, drops, sfnl);
    if (err) return err;
  }
  if constexpr (ICE) {
    float det;
    if (!resistance(T, rvt, rv_diff, (float)grow_svp((float)tt, 1), 2.834e10f, det))
      COND_FAIL(4);
    float s3 = 0, s6 = 0;
#pragma unroll 1
    for (int turn = 0; turn < (isym3 != 0) + (isym6 != 0) && !err; ++turn) {
      int sp = turn == 0 && isym3 ? 1 : 2;
      float s = 0;
      err = rates<false>(C, sp, K1, K2, factor_p, det, cf,
                         sp == 1 ? f3 : f6, sp == 1 ? snow : dense, s);
      if (sp == 1) s3 = s;
      else s6 = s;
    }
    if (err) return err;
    sfni = __fadd_rn(s3, s6);
  }
  const float al1 = 2500.0f, al2 = 2834.0f;
  F2 tt2 = mul(T, T);
  float b5l, b5i;
  if (!rounded(divide(F2{5420, 0}, tt2), 0x1p-43f, b5l) ||
      !rounded(divide(F2{6130, 0}, tt2), 0x1p-43f, b5i)) COND_FAIL(5);
  float del1 = (float)del1in, del2 = (float)del2in;
  if (!isfinite(del1) || !isfinite(del2) || !isfinite(sfnl) || !isfinite(sfni)) COND_FAIL(5);
  float dopl = 1.0f + del1, dopi = 1.0f + del2;
  F2 denom = add(0.622f, mul(vapor, 0.378f));
  F2 op = divide(divide(F2{0.622f, 0}, denom), vapor);
  float rw, pw, ri = 0, pi = 0;
  if constexpr (WATER) {
    if (!coefficient(op, b5l, al1, dopl, sfnl, rw) ||
        !coefficient(op, b5i, al1, dopi, sfnl, pw)) COND_FAIL(5);
    if constexpr (ICE) {
      if (!coefficient(op, b5l, al2, dopl, sfni, ri) ||
          !coefficient(op, b5i, al2, dopi, sfni, pi)) COND_FAIL(5);
    }
  } else {
    float operq;
    if (!rounded(op, 0x1p-42f, operq)) COND_FAIL(5);
    rw = (operq + b5l * al1) * dopl * sfnl;
    pw = (operq + b5i * al1) * dopi * sfnl;
    ri = (operq + b5l * al2) * dopl * sfni;
    pi = (operq + b5i * al2) * dopi * sfni;
  }
  if (!isfinite(rw) || !isfinite(pw) || !isfinite(ri) || !isfinite(pi))
    COND_FAIL(5); // Relaxation coefficients
  if constexpr (mixed) {
    int a = sign_of(del1in), b = sign_of(del2in);
    if (!a || !b || (a > 0 && b < 0)) {
      copy_bins(f1, g1); copy_bins(f3, g3); copy_bins(f6, g6);
      return 0;
    }
  }
  if (!(dtcond >= 0 && isfinite(dtcond))) COND_FAIL(6);
  int isym1 = WATER;
  if (!ICE) isym3 = isym6 = 0;
  float d1 = 0, d2 = 0;
  if constexpr (mixed) {
    int isym4 = C.hail ? 0 : isym6, isym5 = C.hail ? isym6 : 0;
    err = mixed_solver(C, del1, del2, rw, pw, ri, pi, dtcond, d1, d2, isym1, isym3, isym4, isym5);
    if (err) return err;
    isym6 = isym4 + isym5;
  } else {
    err = single_solver<WATER>(C, WATER ? rw : pi, WATER ? pw : ri, WATER ? del1 : del2,
                               dtcond, WATER ? d1 : d2, isym1, isym3, isym6);
    if (err) return err;
  }
  if (WATER && isym1) {
    err = remap<true, mixed>(C, f1, drops, d1);
    if (err) return err;
  }
  if constexpr (ICE) {
#pragma unroll 1
    for (int turn = 0; turn < (isym3 != 0) + (isym6 != 0) && !err; ++turn) {
      int sp = turn == 0 && isym3 ? 1 : 2;
      err = remap<false>(C, sp == 1 ? f3 : f6, sp == 1 ? snow : dense, d2);
    }
    if (err) return err;
  }
  const float *a1 = isym1 ? drops.b : f1, *a3 = isym3 ? snow.b : f3, *a6 = isym6 ? dense.b : f6;
  double col3 = mixed ? 3.0 * (double)col : (double)(3.0f * col);
  double rori = mixed ? 1.0 / cond_f2d(ror) : cond_f2d(cf);
  double la, ia, dl = 0, di = 0;
  if constexpr (WATER)
    dl = mass_change<false>(C, drops.lo, drops.hi, col3, rori, f1, a1, nullptr, nullptr, la);
  if constexpr (ICE) {
    int lo = snow.lo < dense.lo ? snow.lo : dense.lo;
    int hi = snow.hi > dense.hi ? snow.hi : dense.hi;
    if (isym3) snow.pad(lo, hi);
    if (isym6) dense.pad(lo, hi);
    di = mass_change<true>(C, lo, hi, col3, rori, f3, a3, f6, a6, ia);
  }
  double tpn, qpn;
  if constexpr (mixed) {
    qpn = qq - (dl + di);
    tpn = tt + 2500.0 * dl + 2834.0 * di;
  } else if constexpr (WATER) {
    qpn = qq - dl;
    tpn = __dadd_rn(tt, __dmul_rn(2500.0, dl));   // Two roundings: the old text uses the product twice.
  } else {
    qpn = qq - di;
    tpn = tt + 2834.0 * di;
  }
  if constexpr (ICE) {
    double change = mixed ? 2500.0 * dl + 2834.0 * di : 2834.0 * di;
    if ((__double_as_longlong(change) & 0x7fffffffffffffffLL) > __double_as_longlong(4.9))
      COND_FAIL(20); // Excess heating or cooling
  } else {
    if (!(2500.0f*fabsf((float)dl) + 50.0f*(float)la < 2.89999f))
      COND_FAIL(20); // Include the skipped drop remap
  }
  if (WATER) commit(drops, f1, a1, g1);
  if (ICE) { commit(snow, f3, a3, g3); commit(dense, f6, a6, g6); }
  tt = tpn;
  qq = qpn;
  return 0;
}

#undef COND_STOP
#undef COND_FAIL
#undef COND_CODE
#undef COND_INLINE
#endif
