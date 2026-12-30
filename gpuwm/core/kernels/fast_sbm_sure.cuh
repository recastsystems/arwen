// The collisions of a cell in pairs of 32-bit numbers, with a bound on what they miss: the words of fsbm_collide_cell, or false.
//
// WRF does these sums in 64 bits and rounds the bins to 32 at the end.  Cards for players do 64-bit work at 1/64 of the 32-bit rate, so here
// a number is an unevaluated sum of two floats (ff, about 48 bits) and each bin also carries a radius e: the 64-bit program's number lies
// within e of it.  The radius takes up the rounding of both programs, step by step, always rounded upwards.  At the end the interval is
// turned into the 32-bit word the scheme stores.  If the whole interval gives one word, that is WRF's word.  If not, or if a test of the scheme
// falls inside an interval, the cell is left as it was and fsbm_collide_f32 does it in 64 bits.  No cell's words come from a guess.
//
// The bounds of the sums and products of pairs, with u = 2^-24, and the numbers of the algorithms are those of M. Joldes, J.-M. Muller and
// V. Popescu, Tight and rigorous error bounds for basic building blocks of double-word arithmetic, ACM Trans. Math. Softw. 44 (2017), article 15res.
// tests/test_fast_sbm_cells.py runs both programs side by side and asks that every bin lies inside its bound after each routine.
#ifndef WOOF_FAST_SBM_SURE_CUH
#define WOOF_FAST_SBM_SURE_CUH

struct ff { float h, l; };
struct FsbmLine { float4 a, b; };
struct FsbmWeight { ff v; int n; };
struct FsbmBin { ff v; float e; };
struct FsbmSure {
  FsbmLine table[6][32 * 32];
  float4 grid[3][34];
  ff rden[3][34];
  FsbmWeight fa[18], step[18];
  FsbmBin floor[2];
  ff eps, log_eps, sqrt_eps, sixth, third, ln2, logs[256], powers[64], shifts[257];
  bool grid_ok, positive_breakup;
};

static_assert(sizeof(FsbmSure) <= 480 * 1000, "collision table too large");

#define SURE_FN __device__ __forceinline__
namespace fsbm_sure {
constexpr float U = 0x1p-46f, D = 0x1p-53f, tiny = 3.e-45f, scale = 0x1p100f;
constexpr ff zero = {0.f, 0.f}, one = {1.f, 0.f};

// The low word rounds by at most 2^-49 relative to the input, plus one subnormal unit.
SURE_FN ff split(double a) {
  float h = (float)a;
  return {h, (float)(a - (double)h)};
}
SURE_FN double wide(ff a) { return (double)a.h + (double)a.l; }
SURE_FN ff neg(ff a) { return {-a.h, -a.l}; }
SURE_FN ff shift(ff a, float s) { return {a.h * s, a.l * s}; }
SURE_FN float pow2(int n) { return __uint_as_float((unsigned)(127 + n) << 23); }
SURE_FN int exponent(float x) { return (int)(__float_as_uint(x) >> 23) - 127; }

// Exact when |a| >= |b|. Explicit rounding protects the residuals from contraction.
SURE_FN ff quick(float a, float b) {
  float s = __fadd_rn(a, b);
  return {s, __fsub_rn(b, __fsub_rn(s, a))};
}
// Exact for either order.
SURE_FN ff two(float a, float b) {
  float s = __fadd_rn(a, b), v = __fsub_rn(s, a);
  return {s, __fadd_rn(__fsub_rn(a, __fsub_rn(s, v)), __fsub_rn(b, v))};
}
// Equal signs only, 3u^2.
SURE_FN ff plus(ff a, ff b) {
  ff s = two(a.h, b.h);
  return quick(s.h, __fadd_rn(s.l, __fadd_rn(a.l, b.l)));
}
// Algorithm 6, 3u^2 even with cancellation.
SURE_FN ff add(ff a, ff b) {
  ff s = two(a.h, b.h), t = two(a.l, b.l);
  ff v = quick(s.h, __fadd_rn(s.l, t.h));
  return quick(v.h, __fadd_rn(v.l, t.l));
}
// For |a| >= |b| (or a = 0 = b), either sign: the high words add exactly, the two low sums cost u^2(|sum| + 2|a| + 2|b|) at most.
SURE_FN ff ordered(ff a, ff b) {
  ff s = quick(a.h, b.h);
  return quick(s.h, __fadd_rn(s.l, __fadd_rn(a.l, b.l)));
}
// Algorithm 9, 2u^2 plus tiny.
SURE_FN ff mul(ff a, float b) {
  float p = __fmul_rn(a.h, b);
  return quick(p, __fmaf_rn(a.l, b, __fmaf_rn(a.h, b, -p)));
}
// Algorithm 12, 5u^2 plus tiny.
SURE_FN ff mul(ff a, ff b) {
  float p = __fmul_rn(a.h, b.h), r = __fmaf_rn(a.h, b.h, -p);
  float t = __fmaf_rn(a.h, b.l, __fmul_rn(a.l, b.h));
  return quick(p, __fadd_rn(r, t));
}
SURE_FN float rcp(float x) { return __fdividef(1.f, x); }
// For a normal reciprocal one Newton correction takes <= 4u to <= 1.01u, including the last rounding.
SURE_FN float inverse(float x) {
  float r = rcp(x);
  return __fmaf_rn(r, __fmaf_rn(-x, r, 1.f), r);
}
// q misses by <= 4.02u. Residual rounding costs < 10u^2. Reusing r costs <= 4.02*3.02u^2
// including b.l and the rounded multiply. Total < 6U, plus absolute underflow for a tiny numerator.
SURE_FN ff quot(ff a, ff b, float r) {
  float q = __fmul_rn(a.h, r);
  float d = __fadd_rn(__fmaf_rn(-q, b.h, a.h), __fmaf_rn(-q, b.l, a.l));
  return quick(q, __fmul_rn(d, r));
}
// One correction, < 3U including the division and the quadratic remainder.
SURE_FN ff root(ff a) {
  float s = __fsqrt_rn(a.h);
  float r = __fadd_rn(__fmaf_rn(-s, s, a.h), a.l);
  return quick(s, __fdividef(r, 2.f * s));
}
typedef FsbmBin Bin;
enum Use { LL, LS, SL, LH, HL, SS };
SURE_FN FsbmWeight weight(double d) {
  int n = (__double2hiint(d) >> 20) - 1023;
  return {split(d / __hiloint2double((n + 1023) << 20, 0)), n};
}
} // namespace fsbm_sure

__device__ void fsbm_sure_fill(FsbmSure& Y, const FsbmFixed& X, const FsbmTab<float>& T) {
  using namespace fsbm_sure;
  Y.grid_ok = true;
  for (int s = 0; s < 3; ++s) {
    Y.grid[s][0] = {};
    Y.rden[s][0] = zero;
    for (int k = 1; k <= 33; ++k) {
      ff x = split(X.x[s][k] * 0x1p12), rx = split(X.rx[s][k] * 0x1p-12);
      Y.grid[s][k] = {x.h, x.l, rx.h, rx.l};
      Y.rden[s][k] = split(X.rden[s][k] * 0x1p-40);
      if (!(X.x[s][k] >= 0x1p-25 && X.x[s][k] <= 256. && X.rx[s][k] == 1. / X.x[s][k] &&
            X.den[s][k] > 0. && X.rden[s][k] == 1. / X.den[s][k] &&
            Y.rden[s][k].h >= 0x1p-55f && Y.rden[s][k].h < 0x1p60f)) Y.grid_ok = false;
    }
  }
  const float* tabs[] = {T.ywll, T.ywls, T.ywls, T.ywlh, T.ywlh, T.ywss};
  for (int u = LL; u <= SS; ++u) {
    const float* tab = tabs[u];
    const bool turn = u == LS || u == LH;  // ck(j,i), except that SL and HL turn it back
    for (int i = 1; i <= 32; ++i) {
      for (int j = 1; j <= 32; ++j) {
        int l = turn ? j : i, r = turn ? i : j;
        int k = T2(T.ima, i, j, 33);
        double c = T2(T.chucm, i, j, 33), e = T2(T.ecoalmassm, i, j, 33);
        ff h = split(c == 0. || (c >= 0x1p-80 && c <= .6) ? c : -1.);
        ff eco = u == LL ? split(e == 0. || (e >= 0x1p-112 && e < 0x1p50) ? e * 0x1p12 : -1.) : zero;
        if (k < 1 || k > 32) { k = 1; h = {-2.f, 0.f}; }
        Y.table[u][(i-1)*32 + j-1] = {{h.h, h.l, __int_as_float(k), eco.h},
                                       {TK(tab,l,r,0), TK(tab,l,r,1), TK(tab,l,r,2), eco.l}};
      }
    }
  }
  Y.floor[0].v = split(1.e-60 * 0x1p100);
  Y.floor[1].v = split((1.e-16 * 1.e3) * 0x1p100);
  for (int j = 0; j < 2; ++j) Y.floor[j].e = Y.floor[j].v.h * (.25f * U) + tiny;
  Y.eps = split(1.e-15);
  Y.log_eps = split(fx_log(1.e-15));
  Y.sqrt_eps = split(fx_sqrt(1.e-15));
  Y.sixth = split(1. / 6.);
  Y.third = split(1. / 3.);
  const double ln = 0x1.62e42fefa39efp-1;
  Y.ln2 = split(ln);
  for (int j = 0; j < 256; ++j) Y.logs[j] = split(-fx_log((j + 128) * 0x1p-8));
  for (int j = 0; j < 64; ++j) Y.powers[j] = split(fx_exp(ln * (j * 0x1p-6)));
  for (int j = -64; j <= 192; ++j) Y.shifts[j + 64] = split(j * ln);
  Y.positive_breakup = T.pkij && T.qkj;
  for (int k = 0; k < 18; ++k) {
    double b = X.xb[k+16], r = X.rxb[k+16], a = X.amw[k+1];
    if (!(b >= 0x1p-36 && b < 1. && r == 1. / b && a >= 0x1p-100 && a < 0x1p100)) {
      Y.positive_breakup = false;
      continue;
    }
    Y.fa[k] = weight(1.e-3 * r * r);
    Y.step[k] = weight(a * b * b * 1.e3);
  }
  for (int j = 0; j < 324 && Y.positive_breakup; ++j)
    if (!(T.qkj[j] >= 0.f && T.qkj[j] < .007f)) Y.positive_breakup = false;
  for (int i = 0; i < 18 && Y.positive_breakup; ++i)
    for (int j = 0; j <= i; ++j)
      for (int k = 0; k <= i + 1 && k < 18; ++k) {
        float p = T.pkij[k + 18 * i + 324 * j];
        if (!(p >= 0.f && p < .007f)) Y.positive_breakup = false;
      }
}

namespace fsbm_sure {
// Extra compensation for the last log sum. Only the final low word costs up to u^2.
SURE_FN ff finish_log(ff a, ff b) {
  ff s = two(a.h, b.h), t = two(a.l, b.l), v = two(s.l, t.h);
  ff r = quick(s.h, v.h);
  return quick(r.h, __fadd_rn(r.l, __fadd_rn(v.l, t.l)));
}
// Absolute error < (1+|log|)*.6U. Table and mantissa sum cost < .56U, shift costs .15U*|n ln2|.
SURE_FN ff logarithm(const FsbmSure& Y, ff q, int extra) {
  int n = exponent(q.h);
  ff m = shift(q, pow2(-n));
  if (m.h > 1.41421356f) { m = shift(m, .5f); ++n; }
  int j = __float2int_rn(__fdividef(256.f, m.h));
  float t = (float)j * 0x1p-8f;
  // Cancellation leaves at most 24 bits in the fma. |r| < .00277, terms past degree six cost < 2e-19.
  float low = __fmul_rn(m.l, t);
  ff r = two(__fmaf_rn(m.h, t, -1.f), low);
  r = quick(r.h, __fadd_rn(r.l, __fmaf_rn(m.l, t, -low)));
  // log(1+r) = r - r^2/2 + r^3(1/3 - r/4 + r^2/5 - r^3/6). The cube is below 7.1e-9 and costs seven roundings, < .2U.
  ff q2 = mul(r, r);
  float cube = q2.h * r.h * fmaf(r.h, fmaf(r.h, fmaf(r.h, -1.f / 6.f, .2f), -.25f), 1.f / 3.f);
  ff l = ordered(r, quick(-.5f * q2.h, fmaf(-.5f, q2.l, cube)));
  return finish_log(Y.shifts[n + extra + 64], add(Y.logs[j - 128], l));
}

// For E=exp(-a), absolute error below E*(3U*|a| + 2U) + 2U*|1-E|.
SURE_FN ff complement(const FsbmSure& Y, ff a, float& upper) {
  int j = __float2int_rn(-a.h * 92.3324826f);
  int n = j >> 6;
  ff t = shift(Y.powers[j & 63], pow2(n));
  // With |a| > .0199 the multiple lies within a factor of two of a: the high words subtract exactly, the low ones round by .5U*|a|.
  ff m = mul(Y.ln2, -(float)j * 0x1p-6f);
  ff r = two(__fsub_rn(m.h, a.h), __fsub_rn(m.l, a.l));
  // |r| < .00542, the omitted tail is below 3e-20. Keep the leading r separate.
  // exp(r) - 1 = r + r^2/2 + r^3(1/6 + r/24 + ..). The cube is below 2.7e-8 and costs seven roundings, < .75U.
  ff q2 = mul(r, r);
  float cube = q2.h * r.h * fmaf(r.h, fmaf(r.h, fmaf(r.h, 1.f / 720.f, 1.f / 120.f), 1.f / 24.f), 1.f / 6.f);
  ff p = mul(t, ordered(r, quick(.5f * q2.h, fmaf(.5f, q2.l, cube))));
  upper = t.h * 1.006f;
  // t - 1 + p with both high words added exactly. The three low words round by at most .8U*(t + |1-t|).
  ff a1 = two(t.h, -1.f), a2 = two(a1.h, p.h);
  return neg(quick(a2.h, __fadd_rn(a2.l, __fadd_rn(a1.l, __fadd_rn(t.l, p.l)))));
}


// The two floors are doubles. Their radius is the error of the conversion, and a bin with that value and that radius stands exactly on its floor:
// everything else that is added to a radius makes it larger.
SURE_FN bool valid(Bin b) {
  return (b.v.h >= 0.f) & (b.v.h < 0x1p112f) & (fabsf(b.v.l) <= 0x1p89f) & (b.e >= 0.f) & (b.e < 0x1p112f);
}
SURE_FN float rel(float e, float x) { return e * rcp(x); }
SURE_FN float up(Bin b) { return __fadd_ru(b.v.h, b.e) * 1.000001f; }
// Only close comparisons need the low words. Near equality the high subtraction is exact.
SURE_FN int compare(Bin b, const Bin& m) {
  float d = __fadd_rn(__fsub_rn(b.v.h, m.v.h), __fsub_rn(b.v.l, m.v.l));
  float e = (b.e + 4.1f * m.e) * 1.000002f;
  bool on = b.e == m.e & b.v.h == m.v.h & b.v.l == m.v.l;
  return d > e ? 1 : (d < -e) | on ? -1 : 0;
}
SURE_FN Bin clamp(Bin b, const Bin& m) {
  int side = compare(b, m);
  bool below = (b.v.h < m.v.h) | ((b.v.h == m.v.h) & (b.v.l < m.v.l));
  float e = __fadd_ru(b.e, 2.f * m.e);
  return {below ? m.v : b.v, side > 0 ? b.e : (side < 0 ? m.e : e)};      // side < 0: below, or on the floor
}
// The existing radius is added upwards so it does not grow geometrically over a long row.
template<bool SUB> SURE_FN Bin change(Bin b, Bin t) {
  // Too little to move the 64 bit number at all, or nothing: b stays as it is.
  bool same = (t.v.h + t.e) * 1.01f <= (SUB ? 2.7e-17f : 5.4e-17f) * (.999999f * b.v.h - b.e);
  ff v = SUB ? add(b.v, neg(t.v)) : plus(b.v, t.v);
  float r = __fadd_ru(b.e, __fadd_ru(t.e, fabsf(v.h) * U + tiny));
  bool under = SUB && v.h < 0.f;
  r = under & (-v.h > 1.000001f * r) ? 0.f : r;
  v = under ? zero : v;
  return {same ? b.v : v, same ? b.e : r};
}
// b(1 - g) with g = t/b < 1, where g is known to 1.01(other + 6U) of itself. What is not known of b shrinks with it: e(1 - g), not e(1 + g).
SURE_FN Bin lose(Bin b, Bin t, float own, float other) {
  float e = b.e;
  bool same = (t.v.h + t.e) * 1.01f <= 2.7e-17f * (.999999f * b.v.h - e);
  ff v = add(b.v, neg(t.v));
  float left = fmaxf(e * 1.0000004f - t.v.h * (own * .999998f), 0.f);      // e - t.v.h * own, rounded up
  float r = __fadd_ru(left, __fadd_ru(1.01f * t.v.h * (other * 1.02f + 8.f * U), fabsf(v.h) * U + 3.f * tiny));
  bool under = v.h < 0.f;
  r = under & (-v.h > 1.000001f * r) ? 0.f : r;
  v = under ? zero : v;
  return {same ? b.v : v, same ? b.e : r};
}
SURE_FN ff smaller(ff a, ff b) {
  return a.h < b.h || (a.h == b.h && a.l < b.l) ? a : b;
}
// min is nonexpansive in the maximum norm. Discard a radius only for disjoint intervals.
SURE_FN Bin minimum(Bin a, Bin b, bool& took_b) {
  float ea = a.e, eb = b.e;
  float d = a.v.h - b.v.h, gap = 1.000001f * (ea + eb) + 1.e-6f * fminf(a.v.h, b.v.h);
  took_b = d > gap;
  return {smaller(a.v, b.v), took_b ? eb : (-d > gap ? ea : fmaxf(ea, eb))};
}

// The ideal flux divided by gsk has logarithmic slope in [-.5,.5] in both branches.
SURE_FN bool transfer(const FsbmSure& Y, ff c, Bin sk, Bin base, Bin z, Bin& flux, bool& whole, bool& ok) {
  if (c.h == 0.f) { flux = {zero, 0.f}; return true; }
  ok &= c.h > 0.f;
  ff x, sq;
  float rq = 0.f;
  bool large = false;
  if (z.v.h == 0.f && z.e == 0.f) {
    x = Y.log_eps;
    sq = Y.sqrt_eps;
  } else {
    // Normalize the divisor too. Otherwise a subnormal numerator could lose digits before the 1e-15 is added.
    large = z.v.h * 1.e-9f > base.v.h;
    int n = exponent(base.v.h);
    float s = pow2(-n);
    ff num = large ? (n > 40 ? shift(shift(z.v, 0x1p-80f), s) : shift(z.v, pow2(-n - 80))) : shift(z.v, s);
    ff den = shift(base.v, s);
    float inv = inverse(den.h);
    ff q = quot(num, den, inv);
    if (!large) q = plus(q, Y.eps);
    // Restrict the table index even on a hand-back. A finite but very wide interval can still use [0,sk].
    ok &= isfinite(q.h) & isfinite(q.l);
    if (!(q.h >= 0x1p-51f && q.h < 0x1p111f)) { q = one; rq = 1.f; }
    float rz = large ? rel(z.e, z.v.h) : rel(z.e * s, q.h);
    rq = fmaxf(rq, 1.01f * (rz + base.e * s * inv + 8.f * U));
    ok &= isfinite(rq);
    x = logarithm(Y, q, large ? 80 : 0);
    sq = root(q);
  }
  if (!(rq <= .001f)) return false;
  ff a = mul(c, x);
  float ax = fabsf(x.h), aa = fabsf(a.h);
  // Includes both log errors, conversion of c and the product. The guard also covers the float 0.02.
  float ex = U * (1.f + ax), ea = c.h * ex + 2.f * U * aa + tiny;
  if (!(fabsf(aa - .02f) > 4.e-9f + 1.01f * (ea + c.h * rq))) return false;
  ff share;
  float rs;
  if (aa < .02f) {
    ff p = ordered({.5f, 0.f}, neg(mul(a, Y.sixth)));
    share = mul(c, ordered(one, neg(mul(a, p))));
    rs = ea + 5.f * U;
  } else {
    ok &= (a.h > -69.f) & (a.h < 81.f);
    float e;
    ff v = complement(Y, a, e);
    float inv = inverse(x.h);
    share = quot(v, x, inv);
    // Numerator, including the double exponential and subtraction, then log divisor and division.
    rs = rel(e * (ea + (3.f * aa + 2.f) * U) + (1.f + e) * (2.f * D), fabsf(v.h))
       + ex * fabsf(inv) + 9.f * U;
  }
  ff w = mul(sq, share);
  // For w >= 2^-96 the absolute underflow term costs <= U/64. Otherwise c >= 2^-80 and sqrt(q) > 2^-26.
  float rw = 1.01f * (.5f * rq + rs + 3.f * U + (ax + 3.f) * D + 2.f * U + (w.h >= 0x1p-96f ? U/64 : 0x1p-41f));
  if (large) w = shift(w, 0x1p40f);
  ok &= (w.h > 0.f) & isfinite(w.h) & isfinite(w.l) & (rw < .002f);
  if (w.h > 1.000001f + 1.01f * rw) { flux = sk; whole = true; return true; }
  ff v = mul(sk.v, w);
  float r = 1.01f * (rel(sk.e, sk.v.h) + rw + 2.f * U);
  Bin raw = {v, v.h * r + 2.f * tiny};
  ok &= valid(raw);
  flux = minimum(raw, sk, whole);
  return true;
}

struct Liquid {
  float pressure, dt;
  SURE_FN ff operator()(FsbmLine line, bool& ok) const {
    float4 t = line.b;
    float v = ckern_z<float>(pressure, 1.e6f, .75e6f, .50e6f, t.x, t.y, t.z);
    float f = v * dt * fsbm_dlnr<float>();
    ff eco = {line.a.w, t.w};
    ff c = mul(eco, f);
    ok &= (eco.h >= 0.f) & (f >= 0.f) & isfinite(f) & isfinite(c.h) & isfinite(c.l);
    // Even at the bin ceiling the smaller products cannot reach the liquid floor.
    return c.h < 0x1p-90f ? zero : c;
  }
};
struct Ice {
  FsbmBand b;
  SURE_FN float band(float4 t, int n) const { return n == 0 ? t.x : n == 1 ? t.y : t.z; }
  SURE_FN ff operator()(FsbmLine line, bool& ok) const {
    float lo = band(line.b, b.lo), hi = band(line.b, b.hi);
    float v = b.hi == b.lo ? lo : lo + (hi - lo) * b.w;
    float f = (v * b.dtc) * 0x1p12f;
    ok &= (f >= 0.f) & isfinite(f);
    return {f, 0.f};
  }
};

// Put the 2^-100 in the exponents. A direct downscale can lose even the high word on two tiny bins.
SURE_FN ff product(ff a, ff b, ff c, int n) {
  ff u = shift(a, pow2(-exponent(a.h))), v = shift(b, pow2(-exponent(b.h)));
  ff w = shift(c, pow2(-exponent(c.h)));
  return shift(mul(mul(u, w), v), pow2(n));
}

// A range is fixed on entry. In particular new mass above its last index cannot extend a later row, so a bin that may or may not be filled
// at an edge is only allowed where the array gains nothing (GAINS false): there the pairs it takes part in move no more than it holds.
template<bool GAINS> SURE_FN bool range(const Bin* g, const Bin& m, int& lo, int& hi) {
  int first = 0, last = 0, at_first = 1, at_last = 1;
  bool filled = false;      // a bin below the last one that is filled for certain
  for (int k = 1; k <= 32; ++k) {
    int t = compare(g[k], m);
    if (t >= 0) {
      if (!first) { first = k; at_first = t; }
      last = k;
      at_last = t;
      filled |= t > 0 && k < 32;
    }
  }
  lo = first ? first : 32;
  hi = last;
  if (lo == 32) return true;
  if (GAINS) return at_first && at_last;
  return !(last == 32 && at_last > 0 && !filled);      // the original leaves at once when only the last bin is filled
}
SURE_FN void widen(Bin& b, float e) { b.e = __fadd_ru(b.e, e); }
// A bin of the original that went down by at most `down` or up by at most `gain`.  Once the bound reaches half of the value the pair becomes the
// interval from nothing to the upper end: a bin that only loses can never pass where it was, however many pairs of its row are left out.
SURE_FN void loosen(Bin& b, float down, float gain) {
  float e = __fadd_ru(b.e, fmaxf(down, gain));
  if (e < .5f * b.v.h) { b.e = e; return; }
  float h = __fadd_ru(up(b), gain);
  b = {{.5f * h, 0.f}, .5000002f * h + tiny};
}
// What a stored sum moves when s is added n times at most: s, and n roundings, each no larger than s and than half an ulp of the sum.
SURE_FN float moved(Bin b, float s, float n) { return 1.01f * (s + n * fminf(s, 1.2e-16f * (up(b) + s))) + tiny; }
// The upper end of a bin that held at most `before` when a pair was left out.  Either the original takes at least the share g of it, or it skips
// the pair, and then what it would have taken is below the floor m.  So the residue of a bin used up dies out here as it does there.
SURE_FN void spent(Bin& b, float before, float g, float m) {
  if (!(g > 1.e-20f && b.e > .001f * b.v.h)) return;
  float lo = fmaxf(0.f, __fsub_rd(b.v.h, b.e));
  float hi = __fadd_ru(__fmul_ru(before, __fsub_ru(1.f, g * .9999f)), __fadd_ru(before * 2.4e-16f, tiny));
  hi = fminf(up(b), fmaxf(hi, 1.001f * __fdividef(m, g)));
  if (hi < lo) return;
  float v = .5f * lo + .5f * hi;
  b = {{v, 0.f}, __fadd_ru(fmaxf(__fsub_ru(hi, v), __fsub_ru(v, lo)), tiny)};
}
// A pair that is left out.  Bound the two withdrawals first. Charge the deposits after merging aliases, including the diagonal.
// row, col: 0 where the bin itself may be below the floor, so that the original may never look at the pair.
SURE_FN float leave_out(Bin& a, Bin& b, int row, int col, float m, bool diag, bool stay, float c, float4 x, float4 y, bool& ok) {
  float h = up(a), t = up(b);
  float al = fmaxf(0.f, a.v.h - a.e), bl = fmaxf(0.f, b.v.h - b.e);
  float ga = diag || !col ? 0.f : fminf(1.f, bl * 0x1p-100f * c * x.z), gb = diag || stay || !row ? 0.f : fminf(1.f, al * 0x1p-100f * c * y.z);
  if (!stay) { ga = fminf(ga, bl * y.x * x.z * rcp(h)); gb = fminf(gb, al * x.x * y.z * rcp(t)); }
  float q = __fmul_ru(__fmul_ru(h, 0x1p-100f), c) * 1.000001f;
  float si = __fmul_ru(t, __fmul_ru(q, x.z)), sj = __fmul_ru(t, __fmul_ru(q, y.z));
  si = fminf(si, h);
  sj = fminf(sj, __fmul_ru(h, x.x * y.z));
  if (!stay) { si = fminf(si, __fmul_ru(t, y.x * x.z)); sj = fminf(sj, t); }
  ok &= isfinite(si) & isfinite(sj);
  loosen(a, moved(a, si, 1.f), 0.f);
  if (diag) b = a;
  if (!stay) loosen(b, moved(b, sj, 1.f), 0.f);
  spent(a, h, ga, m);
  if (!stay && !diag) spent(b, t, gb, m);
  return 1.00001f * (si + sj) + tiny;
}

// False means that the original skip is certain. Otherwise update the two sources before reading either destination.
template<int KIND, bool PRD>
SURE_FN bool collide(Bin& a, Bin& b, Bin& w0, Bin& w1, int i, int j, int k, int row, int col, const Bin& m, float4 x, float4 y,
                     ff c, FsbmLine line, const FsbmSure& Y, ff prd, bool& ok) {
  constexpr bool self = KIND == 1, xz = self || KIND == 2, yz = self || KIND == 0;
  bool diag = self && i == j, stay = xz && j == k;
  ok &= line.a.x != -2.f;
  if (PRD) c = mul(c, prd);
  ok &= (c.h >= 0x1p-90f) & (c.h < 0x1p110f) & isfinite(c.l);
  Bin sk, si;
  float missed = 0.f;
  float ea = a.e, eb = b.e;
  float ra = rel(ea, fmaxf(a.v.h, 0x1p-125f)), rb = rel(eb, fmaxf(b.v.h, 0x1p-125f));
  if (!row || !col || !(ra + rb <= .001f && a.v.h >= 0x1p-125f && b.v.h >= 0x1p-125f)) {
    missed = leave_out(a, b, row, col, m.v.h, diag, stay, c.h, x, y, ok);
  } else {
    int n = exponent(a.v.h) + exponent(b.v.h) + exponent(c.h) - 100;
    if (n <= -118) return false; // Even the smaller floor exceeds 8 * 2^-118 times both reciprocals.
    ok &= n <= 124;
    ff p = product(a.v, b.v, c, n);
    float r = 1.01f * (ra + rb + 6.f * U);
    float gap = 1.000002f + 2.01f * r;
    // The kernel's product for certain, and two bins: each loses g = c * other / x of itself, 0 <= g < 1. The caps in single words miss by < 1.8e-7.
    bool share = !diag && p.h * gap < a.v.h * x.x && (stay || p.h * gap < b.v.h * y.x), all_a = false, all_b = false;
    ff v = p;
    if (!share) {
      ff ax = mul(a.v, ff{x.x, x.y}), by = stay ? ax : mul(b.v, ff{y.x, y.y});
      ok &= isfinite(ax.h) & isfinite(by.h) & isfinite(p.h) & isfinite(ax.l) & isfinite(by.l) & isfinite(p.l);
      all_a = ax.h * gap < p.h && (stay || ax.h * gap < by.h);
      all_b = !stay && by.h * gap < p.h && by.h * gap < ax.h;
      v = smaller(p, ax);
      if (!stay) v = smaller(v, by);
      ok &= v.h >= 0x1p-118f;
      if (all_a || all_b) r = 1.01f * ((all_a ? ra : rb) + 2.f * U);
    }
    // 2*tiny/v is at most U/32 above 2^-96, otherwise at most 2^-29.
    r = 1.01f * (r + 2.f * U + (v.h >= 0x1p-96f ? U/32 : 0x1p-29f));
    ff vi = all_a ? a.v : mul(v, ff{x.z, x.w}), vj = all_b ? b.v : mul(v, ff{y.z, y.w});
    si = {vi, vi.h * r + tiny};
    ff sum = plus(vi, vj);
    sk = {sum, sum.h * (r + U) + 3.f * tiny};
    ok &= valid(sk);
    int active = compare(sk, m);
    if (active < 0) return false;
    if (!active) missed = leave_out(a, b, row, col, m.v.h, diag, stay, c.h, x, y, ok);
    else {
      if (share) {
        a = lose(a, si, ra, rb);
        if (!stay) b = lose(b, {vj, vj.h * r + tiny}, rb, ra);
      } else {
        a = all_a ? Bin{zero, 4.5e-16f * a.v.h + tiny} : change<true>(a, si);
        if (diag) b = a;  // held follows the first subtraction
        if (!stay) b = all_b ? Bin{zero, 4.5e-16f * b.v.h + tiny} : change<true>(b, {vj, vj.h * r + tiny});
        else if (diag) ok &= compare(b, m) == 1;
      }
    }
  }
  if (diag) a = b;
  if (yz && i == k) w0 = a;
  if (yz && i == k+1) w1 = a;
  if (xz && j == k+1) w1 = b;
  if (missed != 0.f) {
    if (stay) w0 = b;
    float up0 = moved(w0, missed, 2.f) + 1.01f * m.v.h, up1 = moved(w1, missed, 1.f) + 1.01f * m.v.h;
    loosen(w0, up0, up0);
    loosen(w1, up1, up1);
  } else {
    // With stay the temporary left is dead. held + si must pass the gk test, including on the diagonal.
    Bin base = stay ? change<false>(b, si) : change<false>(w0, sk);
    ok &= valid(base);      // above the floor for certain: it holds sk or, where the pair stays, the b just tested
    Bin f;
    bool whole = false;
    if (!transfer(Y, {line.a.x, line.a.y}, sk, base, w1, f, whole, ok))
      f = {{.5f * sk.v.h, 0.f}, .5000001f * up(sk)};
    // Where a third bin takes the pair the flux is at most sk and base = w0 + sk is at least sk, in the original's 64 bits too.
    bool all = false;
    if (xz) f = minimum(f, base, all);
    if (whole && !stay) {
      // All of sk goes on: the original has (w0 + sk) - sk, where whatever is not known of sk drops out. Two roundings remain, none on nothing.
      if (w0.v.h == 0.f && w0.e == 0.f) w0 = m;
      else w0 = clamp(Bin{w0.v, __fadd_ru(w0.e, up(base) * (2.1f * D) + tiny)}, m);
    } else w0 = all ? m : clamp(change<true>(base, f), m);
    w1 = clamp(change<false>(w1, f), m);
  }
  // Keep invalidity sticky even if the next pair absorbs a term or replaces a bin by an exact clamp.
  // The four are not negative, and a high word below 2^112 has its low word below 2^89: the sums show what is too large or no number.
  ok &= (a.v.h + b.v.h + w0.v.h + w1.v.h < 0x1p112f) & (a.e + b.e + w0.e + w1.e < 0x1p112f);
  if (yz && i == k) a = w0;
  if (yz && i == k+1) a = w1;
  return true;
}

template<int KIND, bool PRD, class K>
SURE_FN bool pairs(Bin* gx, Bin* gy, Bin* gz, const K& ck, const FsbmSure& Y, int sx, int sy,
                   Use use, ff prd, int indc, bool go = true, int j0 = 0, int j1 = 0) {
  constexpr bool self = KIND == 1, xz = self || KIND == 2, yz = self || KIND == 0;
  const Bin m = Y.floor[xz];
  int i0, i1;
  bool ok = true;
  // A nonzero j0 comes from the mass pass just before the snow self-collisions.
  if (!go) j0 = 32;
  if (!j0) ok = range<xz>(gx, m, j0, j1);
  if (self) { i0 = j0; i1 = j1; }
  else if (go) ok &= range<yz>(gy, m, i0, i1);
  else i0 = 32;
  if (j0 == 32 || i0 == 32 || (PRD && prd.h == 0.f)) i1 = 0;
  ok |= j0 == 32;
  // The threads of a group walk row by row and column by column in step.  A place of its own for each thread filled the groups no better and
  // made the launch slower (45 against 34 ms on an RTX 5090).
  // w0 and w1 stand for the bins wk and wk+1 of gz, a for the bin i of gy.
  for (int i = i0; i <= i1; ++i) {
    if (i > i1 || (!self && i == 32)) continue;
    Bin a = gy[i];
    int row = compare(a, m), wk = 0;
    if (row < 0) continue;
    float4 y = Y.grid[sy][i];
    const FsbmLine* lines = Y.table[use] + (i-1)*32;
    Bin w0 = {zero, 0.f}, w1 = w0;
    for (int j = self ? i : (i < j0 ? j0 : i + indc); j <= j1; ++j) {
      FsbmLine line = lines[j-1];
      ff c = ck(line, ok);
      Bin b = xz && wk && j == wk ? w0 : xz && wk && j == wk+1 ? w1 : gx[j];
      int col = compare(b, m);
      float4 x = Y.grid[sx][j];
      // With both reciprocals <= 2^13, even 8 * 2^39 times their sum is below the stay floor.
      if (c.h == 0.f || (xz && exponent(up(a)) + exponent(up(b)) + exponent(c.h) - 100 <= 39) || col < 0 ||
          // The row test is not repeated in the original. A nearly exhausted row can still pass the gsk test.
          (a.v.h < m.v.h && a.e < m.v.h && up(a) * (1.f + x.x * y.z) < .99f * m.v.h)) continue;
      int k = __float_as_int(line.a.z);
      if (wk && k == wk+1) {
        gz[wk] = w0;
        w0 = w1;
        w1 = yz && i == k+1 ? a : gz[k+1];
      } else if (wk != k) {
        if (wk) { gz[wk] = w0; gz[wk+1] = w1; }
        w0 = yz && i == k ? a : gz[k];
        w1 = yz && i == k+1 ? a : gz[k+1];
      }
      wk = k;
      bool changed = collide<KIND,PRD>(a, b, w0, w1, i, j, k, row, col, m, x, y, c, line, Y, prd, ok);
      if (self && i == j) {
        // The diagonal is always first. Commit the shared source and both destinations before starting the window.
        gy[i] = a;
        gz[k] = w0;
        gz[k+1] = w1;
        wk = 0;
        a = gy[i];
      } else if (changed && !(xz && (j == k || j == k+1))) gx[j] = b;
    }
    if (wk) { gz[wk] = w0; gz[wk+1] = w1; }
    gy[i] = a;
  }
  return ok;
}

// A 33-term nonnegative sum costs at most 32*(.75U + D) and one tiny per addition.
template<bool RANGE = false>
SURE_FN Bin mass(const Bin* g, const Bin& m = {}, int* lo = nullptr, int* hi = nullptr) {
  ff s = zero;
  float e = 0.f;
  for (int k = 1; k <= 33; ++k) {
    if (RANGE && k < 33 && compare(g[k], m) >= 0) {
      if (!*lo) *lo = k;
      *hi = k;
    }
    s = plus(s, g[k].v);
    e = __fadd_ru(e, g[k].e);
  }
  return {s, __fadd_ru(e, 26.f * U * s.h + 34.f * tiny)};
}
SURE_FN Bin from_double(double d) {
  if (d == 0.) return {zero, 0.f};
  ff v = split(d * 0x1p100);
  return {v, v.h * (.26f * U) + tiny};      // never the radius of a floor
}

// Omit the remainder in the center. Both the sum forming the denominator and the resummed products round.
__device__ __noinline__ bool keep(Bin* g, Bin target) {
  float largest = 0.f, se = 0.f;
  ff sum = zero;
  for (int k = 1; k <= 33; ++k) {
    Bin b = g[k];
    float e = b.e;
    sum = plus(sum, b.v);
    se = __fadd_ru(se, e);
    largest = fmaxf(largest, b.v.h - e);
  }
  Bin s = {sum, se + 26.f * U * sum.h + 34.f * tiny};
  bool nothing = target.v.h == 0.f && target.e == 0.f;
  if (!(valid(s) && s.v.h > 0x1p-96f && s.e < .001f * s.v.h && valid(target) &&
        (nothing || (target.v.h > 0x1p-96f && target.e < .001f * target.v.h)))) return false;
  float inv = inverse(s.v.h);
  ff factor = quot(target.v, s.v, inv);
  if (!nothing && !(factor.h > 0x1p-60f && factor.h < 0x1p60f)) return false;
  float r = 1.01f * (s.e * inv + rel(target.e, target.v.h) + 9.f * U);
  bool ok = true;
  for (int k = 1; k <= 33; ++k) {
    Bin b = g[k];
    if (b.v.h != 0.f || b.e != 0.f) {
      ff v = mul(b.v, factor);
      float e = 1.01f * (b.e * factor.h + v.h * r) + 2.f * tiny;
      if (up(b) >= largest * .999998f) e += target.v.h * (70.f * D);
      b = nothing ? Bin{zero, 0.f} : Bin{v, e};
      g[k] = b;
      ok &= valid(b);
    }
  }
  return ok;
}

// Only the last nonzero downshift can matter at subnormal precision. Two extra shifts cover the full float exponent range.
SURE_FN float rescale(float a, int n) {
  if (n < -126) { a *= 0x1p-126f; n += 126; }
  if (n < -126) { a *= 0x1p-126f; n += 126; }
  if (n > 127) { a *= 0x1p127f; n -= 127; }
  if (n > 127) { a *= 0x1p127f; n -= 127; }
  return a * pow2(n);
}

// f[0] p[0] + f[1] p[step] + .., n <= 18 terms, none negative. The high words add exactly and the low ones pile up beside them: below 20u of the
// sum, so that their 3n roundings cost < 230u^2 = 58U.
SURE_FN ff row(const ff* f, const float* p, int step, int n) {
  float h = 0.f, l = 0.f;
  for (int j = 0; j < n; ++j) {
    ff a = f[j];
    float w = p[j * step], q = __fmul_rn(a.h, w);
    ff t = two(h, q);
    h = t.h;
    l = __fadd_rn(l, __fadd_rn(t.l, __fmaf_rn(a.l, w, __fmaf_rn(a.h, w, -q))));
  }
  return quick(h, l);
}

__device__ __noinline__ bool breakup(Bin* g, const FsbmTab<float>& T, const FsbmSure& Y, float dt) {
  if (!Y.positive_breakup) return false;
  ff fa[18], gain[18];
  bool ok = true;
  int peak = -512;
  float rm = 0.f, et = 0.f;
  ff total = zero;
  for (int k = 1; k <= 33; ++k) {
    Bin b = g[k];
    // Work in scaled mg throughout. Include the initial conversion to grams in both the target and each bin.
    if (b.v.h != 0.f) {
      widen(b, b.v.h * (4.f * D) + tiny);
      g[k] = b;
    }
    total = plus(total, b.v);
    et = __fadd_ru(et, b.e);
    if (k >= 16) {
      ok &= b.e <= 1.e-4f * b.v.h;
      if (b.v.h != 0.f) {
        ok &= b.v.h >= 0x1p-125f;
        rm = fmaxf(rm, rel(b.e, b.v.h));
        int n = exponent(b.v.h) + Y.fa[k-16].n;
        if (n > peak) peak = n;
      }
    }
  }
  if (!ok) return false;
  Bin target = {total, __fadd_ru(et, 26.f * U * total.h + 34.f * tiny)};
  // fa = g_scaled * (.001/b^2) * 2^shift_n. The largest lies in [2^59,2^61], so even 171 products fit.
  int shift_n = peak == -512 ? 0 : 59 - peak;
  // What is lost below the smallest float, at most 2^-148 in each of 171 products, is multiplied by fa <= 2^61 afterwards.
  const float absolute = 0x1p-78f;
  for (int k = 0; k < 18; ++k) {
    fa[k] = zero;
    ff v = g[k+16].v;
    if (v.h == 0.f) continue;
    FsbmWeight w = Y.fa[k];
    int n = exponent(v.h);
    ff f = mul(shift(v, pow2(-n)), w.v);
    int e = n + w.n + shift_n;
    fa[k] = {rescale(f.h, e), rescale(f.l, e)};
  }
  for (int k = 0; k < 18; ++k) {      // bin k gets from the pairs (i, j <= i) with k < i + 2
    ff sum = zero;
    for (int i = k ? k - 1 : 0; i < 18; ++i)
      if (fa[i].h != 0.f) sum = plus(sum, mul(fa[i], row(fa, T.pkij + k + i*18, 324, i + 1)));
    gain[k] = sum;
  }
  // Each fa costs < 2U plus its input radius, twice. A row costs < 58U, its product 1.3U and the 18 positive adds 13.5U, plus D's roundings.
  // The final difference, the normalized weight and dt cost < 4U on the sum of magnitudes.
  float r = 1.01f * (2.01f * rm + 90.f * U + 190.f * D);
  // Normalize subnormal time steps too, so the absolute error cannot vanish before the final rescaling.
  bool small_dt = dt < 0x1p-126f;
  float d = small_dt ? dt * 0x1p24f : dt;
  int nd = exponent(d);
  d *= pow2(-nd);
  if (small_dt) nd -= 24;
  for (int k = 0; k < 18; ++k) {
    ff loss = zero;
    if (fa[k].h != 0.f) loss = mul(fa[k], row(fa, T.qkj + k, 18, 18));
    FsbmWeight w = Y.step[k];
    ff delta = mul(mul(add(gain[k], neg(loss)), w.v), d);
    float err = ((gain[k].h + loss.h) * r + absolute + fa[k].h * (64.f * tiny)) * w.v.h * d;
    int n = w.n + nd - 100 - 2*shift_n;
    ok &= n >= -378 && n <= 381;
    delta = {rescale(delta.h, n), rescale(delta.l, n)};
    Bin b = g[k+16];
    ff v = add(b.v, delta);
    float e = __fadd_ru(b.e, 1.01f * rescale(err, n) + fabsf(v.h) * U + 8.f * tiny);
    // An exactly empty source has no loss. Otherwise certify the sign before attempting the mass correction.
    ok &= b.v.h == 0.f || v.h * .999999f >= e;
    b = {v, e};
    g[k+16] = b;
    ok &= valid(b);
  }
  if (!ok) return false;
  // The 3U beyond the quotient in keep also covers the final multiply by 1000.
  return keep(g, target);
}

// Outward rounding of the low endpoints matters when the high word sits beside a tie.
SURE_FN bool rounded(ff v, float e, float& out) {
  out = v.h;
  return v.h >= 0.f && isfinite(v.h) && e >= 0.f &&
         __fadd_rn(v.h, __fadd_ru(v.l, e)) == v.h && __fadd_rn(v.h, __fsub_rd(v.l, e)) == v.h;
}
SURE_FN bool small_word(Bin b, double multiplier, float acc, float& out) {
  double v = wide(b.v) * 0x1p-100 * multiplier + (double)acc;
  double e = (double)b.e * 0x1p-100 * multiplier * 1.01 + v * (12. * D);
  float lo = (float)fmax(0., v - e), hi = (float)(v + e);
  out = hi;
  return v >= 0. && e >= 0. && isfinite(hi) && lo == hi;
}
SURE_FN bool word(Bin b, ff rd, double rden, float& out) {
  ff v = mul(b.v, rd);      // the result times 2^60
  float e = 1.01f * (b.e * rd.h + v.h * (2.f * U) + b.v.h * tiny) + 2.f * tiny;
  if (v.h < 0x1p-60f) {
    out = 0.f;
    if (v.h + e < 0x1p-91f) return b.v.h >= 0.f;      // below half of the smallest float
    if (v.h < 0x1p-65f) return small_word(b, rden, 0.f, out);
  }
  bool sure = rounded(v, e, out);
  out *= 0x1p-60f;
  return sure;
}

__device__ __noinline__ bool concentration(const Bin* g, const FsbmSure& Y, const FsbmFixed& X, float col, float& sum) {
  sum = 0.f;
  bool ok = true;
  for (int k = FSBM_KR_ICEMPL; k <= 33; ++k) {
    Bin b = g[k];
    if (b.v.h != 0.f || b.e != 0.f) {
      float4 x = Y.grid[0][k];
      ff rx = {x.z, x.w};
      ff v = mul(mul(b.v, rx), col * 0x1p-88f);
      if (v.h < 1.e-30f) ok &= small_word(b, (double)col * X.rx[0][k], sum, sum);
      else {
        ff s = plus({sum, 0.f}, v);
        float e = 1.01f * (b.e * rx.h * (col * 0x1p-88f) + s.h * (4.f * U)) + 3.f * tiny;
        ok &= rounded(s, e, sum);
      }
    }
  }
  return ok;
}

SURE_FN bool splinter(Bin* snow, Bin* hail, const FsbmFixed& X, double tt, float col, float old, float now) {
  float dc = old - now;
  float ic = tt <= (double)268.15f ?
    (float)((double)(dc * 4.e-3f) * ((double)265.15f - tt) / (double)(265.15f - 268.15f)) :
    (float)((double)(dc * 4.e-3f) * ((double)270.15f - tt) / (double)(270.15f - 268.15f));
  double amount = (double)ic * X.x[1][1] / (double)col;
  if (!(amount >= 0. && isfinite(amount))) return false;
  if (amount == 0.) return true;
  Bin take = from_double(amount), avail = mass(hail);
  if (!(valid(take) && valid(avail))) return false;
  Bin left;
  if (up(take) < .999999f * (avail.v.h - avail.e)) left = change<true>(avail, take);
  else if (up(avail) < .999999f * (take.v.h - take.e)) { take = avail; left = {zero, 0.f}; }
  else return false;
  if (!keep(hail, left)) return false;
  snow[1] = change<false>(snow[1], take);
  return valid(snow[1]);
}

// The center is summed in pairs. Reserve 2.4 ppm for 33 float roundings and include the input intervals separately.
SURE_FN bool temperature(Bin s, float start, float col, float rho, float& t) {
  if (!valid(s)) return false;
  double v = wide(s.v) * 0x1p-100;
  double slack = v * 2.4e-6 + (double)s.e * 0x1p-100 * 1.01 + 34. * (double)tiny;
  float a = (float)fmax(0., v - slack), b = (float)(v + slack);
  if (start == 0.f && __fmul_rn(col * b, 1.e-3f) == 0.f) return true;
  // Enclose either choice of contraction at the final subtraction.
  float init_lo = __fmul_rd(start, 1.e-3f), init_hi = __fmul_ru(start, 1.e-3f);
  float low = __fsub_rd(init_lo, __fmul_ru(col * b, 1.e-3f));
  float high = __fsub_ru(init_hi, __fmul_rd(col * a, 1.e-3f));
  if (!(isfinite(low) && isfinite(high))) return false;
  if (low <= 0.f && fmaxf(-low, high) > init_lo * .04f) return false;
  float lo = low > 0.f ? t + 334.f * low / rho : t;
  float hi = high > 0.f ? t + 334.f * high / rho : t;
  t = lo;
  return isfinite(lo) && lo == hi;
}

// Until a family is needed, stage the original division directly. Only a nonzero prefix below the flag threshold
// needs recovery if a later bin turns the family on. Zeros are already in both representations.
template<int S>
SURE_FN bool read_family(Bin* g, const float* bins, long sn, const float* x, const FsbmFixed& X, bool possible,
                         bool needed, bool& flag, bool& brk, double* sum) {
  int prefix = 0;
  bool ok = true;
  for (int k = 1; k <= 33; ++k) {
    float a = bins[(k-1)*sn] * 3.f * x[k-1] * x[k-1] * 1.e3f;
    ok &= __float_as_uint(a) < 0x45800000u;
    double v = fsbm_wide(a);
    bool live = !fsbm_le(v, 1.e-19 * 1.e3);
    flag |= live;
    if (S == 0) brk |= live && k > FSBM_KRMIN_BREAKUP;
    if (sum) *sum += v;
    if (possible && (needed || flag)) {
      g[k] = {{a * scale, 0.f}, 0.f};
    } else if (a == 0.f) {
      g[k] = {zero, 0.f};
    } else {
      float f = (float)fsbm_div(v, X.den[S][k], X.rden[S][k]);
      ok &= f >= 0.f && isfinite(f);
      g[k] = {{f, a * scale}, 0.f};
      prefix = k;
    }
  }
  if (possible && flag)
    for (int k = 1; k <= prefix; ++k) g[k].v = {g[k].v.l, 0.f};
  return ok;
}

template<int S>
SURE_FN bool words(Bin* g, const FsbmSure& Y, const FsbmFixed& X, Bin& total, bool sum) {
  ff v = zero;
  float e = 0.f;
  bool ok = true;
  for (int k = 1; k <= 33; ++k) {
    Bin b = g[k];
    if (S == 0 && sum) {
      v = plus(v, b.v);
      e = __fadd_ru(e, b.e);
    }
    ok &= word(b, Y.rden[S][k], X.rden[S][k], g[k].v.h);
  }
  if (S == 0 && sum) total = {v, __fadd_ru(e, 26.f * U * v.h + 34.f * tiny)};
  return ok;
}

SURE_FN void give(float& to, float v) {
  if (__float_as_uint(to) != __float_as_uint(v)) to = v;
}
} // namespace fsbm_sure
#undef SURE_FN

__device__ __noinline__ bool fsbm_sure_cell(const FsbmTab<float>& T, const FsbmFixed& X, const FsbmSure& Y,
                                            float* bins, long sn, double& tt, float pp_r, float rho, float dt_coll) {
  using namespace fsbm_sure;
  typedef float R;
  const float col = FSBM_COL;
  float t = (float)tt;
  if (!(Y.grid_ok && t > 0.f && isfinite(t) && isfinite(pp_r) && rho > 0.f && isfinite(rho) &&
        dt_coll >= 0.f && isfinite(dt_coll)))
    return false;
  Bin g1[34], g3[34], g5[34];
  bool drop = false, snow = false, hail = false, brk = false;
  double s1 = 0., s3 = 0.;
  bool cold = tt <= (double)273.15f, splinters = tt >= (double)265.15f && tt <= (double)270.15f;
  // One way through for all threads of a group; what is not certain is only counted (ok) and asked for at the end.
  bool ok = read_family<0>(g1, bins + FSBM_OFF_DROP*sn, sn, T.xl, X, true, false, drop, brk, &s1);
  ok &= read_family<1>(g3, bins + FSBM_OFF_SNOW*sn, sn, T.xs, X, cold, false, snow, brk, cold && !drop ? &s3 : nullptr);
  ok &= read_family<2>(g5, bins + FSBM_OFF_DENSE*sn, sn, T.xh, X, cold && drop, snow, hail, brk, nullptr);
  float start = col * (float)s1, alwc = start * 1.e-3f * 1.e6f;
  Liquid ll = {pp_r, dt_coll};
  bool go = ok && drop;
  ok &= pairs<1,false>(g1, g1, g1, ll, Y, 0, 0, LL, one, 0, go);
  if (go) {
    ok &= keep(g1, from_double(s1));
    if (brk) ok &= breakup(g1, T, Y, dt_coll);
  }
  Ice ice = {fsbm_ice_band(pp_r, dt_coll)};
  go = ok && cold && drop && snow;
  ok &= pairs<3,false>(g1, g3, g5, ice, Y, 0, 1, LS, one, 0, go);
  ok &= pairs<2,false>(g3, g1, g3, ice, Y, 1, 0, SL, one, 1, go && alwc < .5f);
  ok &= pairs<3,false>(g3, g1, g5, ice, Y, 1, 0, SL, one, 1, go && !(alwc < .5f));
  go = ok && cold && drop && hail;
  ok &= pairs<0,false>(g1, g5, g5, ice, Y, 0, 2, LH, one, 0, go);
  float old = 0.f, now = 0.f;
  if (go && splinters) ok &= concentration(g1, Y, X, col, old);
  ok &= pairs<2,false>(g5, g1, g5, ice, Y, 2, 0, HL, one, 1, go);
  if (go && splinters) {
    // Without snow only bin 1 can change. Restore its scaled input from the staged low word.
    if (!snow) g3[1].v = {g3[1].v.l, 0.f};
    ok &= concentration(g1, Y, X, col, now);
    if (ok) ok = splinter(g3, g5, X, tt, col, old, now);
    if (!snow) ok &= word(g3[1], Y.rden[1][1], X.rden[1][1], g3[1].v.h);
  }
  go = ok && cold && snow;
  int lo = 0, hi = 0;
  Bin before = {zero, 0.f};
  if (go) {
    before = drop ? mass<true>(g3, Y.floor[1], &lo, &hi) : from_double(s3);
    if (lo && lo < 32) ok &= compare(g3[lo], Y.floor[1]) && compare(g3[hi], Y.floor[1]);
    if (drop && !lo) lo = 32;
  }
  ok &= pairs<1,true>(g3, g3, g3, ice, Y, 1, 1, SS, split(modkrn_case11<float>(tt)), 0, go, lo, hi);
  if (go) ok &= keep(g3, before);
  Bin total = drop ? Bin{zero, 0.f} : from_double(s1);
  if (ok && drop) ok = words<0>(g1, Y, X, total, t <= 273.15f);
  if (ok && cold && snow) ok = words<1>(g3, Y, X, total, false);
  if (ok && cold && drop && (snow || hail)) ok = words<2>(g5, Y, X, total, false);
  if (ok && t <= 273.15f) ok = temperature(total, start, col, rho, t);
  if (!(ok && fabs(tt - (double)t) <= 4.9)) return false;
  // Every high word is staged privately until all tests pass. Only the bins with a new word are written: cells beside each other in the list lie
  // apart in memory, and there a write costs far more than a read (36 against 29 ms for all cells on a 16 GB card).
  float* const at[3] = {bins + FSBM_OFF_DROP * sn, bins + FSBM_OFF_SNOW * sn, bins + FSBM_OFF_DENSE * sn};
  for (int k = 1; k <= 33; ++k) {
    give(at[0][(k - 1) * sn], g1[k].v.h);
    give(at[1][(k - 1) * sn], g3[k].v.h);
    give(at[2][(k - 1) * sn], g5[k].v.h);
  }
  tt = (double)t;
  return true;
}
#endif
