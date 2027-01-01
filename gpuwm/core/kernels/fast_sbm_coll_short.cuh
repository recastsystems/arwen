// The collisions of a cell in 32 bit: the statements of fsbm_collide_cell (fast_sbm_cells.cuh) with the last digits given up.
//
// In a default run (fast_sbm_cuda.in_32_bits).  A bin's mass is taken times 2^40 with the scheme's own
// factor of its bin, so no product leaves the range of 32 bit; the kernels are folded with everything that depends on a pair of bins
// only.  All 32 threads of a warp walk the same pairs, and a pair nobody has is skipped.  What the roundings of a cell lose or make goes
// to its largest bin, and a bin no collision changed keeps its word.  A cell this form cannot finish is left to the 64 bit routine.
#ifndef WOOF_FAST_SBM_COLL_SHORT_CUH
#define WOOF_FAST_SBM_COLL_SHORT_CUH
#define SF __device__ __forceinline__
#define SHORT_SCALE 0x1p40f

// Numbers of a bin or a pair of bins, made once on the card.  Row i, column j >= i, both from 1.
enum { SHORT_LL, SHORT_LS, SHORT_SL, SHORT_LH, SHORT_HL, SHORT_SS, SHORT_USES };
struct FsbmShort {
  float4 rate[SHORT_USES][33 * 33];      // kernel over the partner's mass at the three pressures, and Bott's shift
  float den[3][34], rden[3][34], rest[3][34], off[3][34];      // a bin's factor, its inverse in two parts, what the factor lacks
  float rx[34], x[34];
  float fb[19], bb[19];                  // breakup: 1/x^2 of its own unit, and weight times x^2
  alignas(16) float gain[171][20], loss[18][20];     // breakup: the scheme's tables by pairs i, j <= i and by j, each row the 18 bins it feeds
};

namespace fsbm_short {
SF float at_least(float a, float floor) { return a > floor ? a : floor; }

SF float rcp(float x) { return 1.f / x; }
SF unsigned any_bits(unsigned m) { for (int s = 16; s; s >>= 1) m |= __shfl_xor_sync(0xffffffffu, m, s); return m; }

// sqrt(q) (1 - q^-c) / ln q: the share of a pair's mass that goes one bin further.
SF float share(float q, float c) {
  const float a = c * logf(q);
  float p = -2.48015873e-5f;
  p = fmaf(p, a, 1.98412698e-4f); p = fmaf(p, a, -1.38888889e-3f); p = fmaf(p, a, 8.33333333e-3f);
  p = fmaf(p, a, -4.16666667e-2f); p = fmaf(p, a, 1.66666667e-1f); p = fmaf(p, a, -0.5f); p = fmaf(p, a, 1.f);
  if (fabsf(a) > 0.5f) p = (1.f - expf(-a)) / a;
  return sqrtf(q) * c * p;
}

struct Sum {      // compensated
  float h = 0.f, l = 0.f;
  SF void add(float x) { const float s = h + x, t = s - h; l += (h - (s - t)) + (x - t); h = s; }
  SF float value() const { return h + l; }
  SF float minus(const Sum& o) const { return (h - o.h) + (l - o.l); }
};

// One pair: a of row i, b of column j, up and down the mass of j over that of i and back, w0 and w1 the bins k and k+1 it goes to.  STAY: k is the column itself.
template <bool STAY>
SF bool collide(float& a, float& b, float& w0, float& w1, float rate, float up, float down, float shift, float gmin) {
  float gsi = rate * a * b, gsj;
  if (gsi > a) gsi = a;
  gsj = gsi * up;
  if (!STAY && gsj > b) { gsj = b; gsi = gsj * down; }
  const float gsk = gsi + gsj;
  if (!(gsk > gmin)) return false;
  a = at_least(a - gsi, 0.f);
  float gk;
  if (STAY) gk = b + gsi;
  else { b = at_least(b - gsj, 0.f); gk = w0 + gsi + gsj; }
  if (!(gk > gmin)) { w0 = gk; return true; }
  const float q = fminf(fmaf(w1, rcp(gk), 1.0e-15f), 1.0e30f);
  const float flux = fminf(fminf(gsk * share(q, shift), gsk), gk);
  w0 = at_least(gk - flux, gmin);
  w1 = at_least(w1 + flux, gmin);
  return true;
}

template <bool Y> SF unsigned filled(const float* g, float gmin) {
  unsigned m = 0;
#pragma unroll
  for (int k = 1; k <= 32; ++k) m |= (g[k] > gmin ? 1u : 0u) << (k - 1);
  return m;
}

// KIND as in fsbm_pairs: 0 to y, 1 one spectrum with itself, 2 to x, 3 to a third.  All 32 threads of a warp walk the same pairs.
template <int KIND, bool DIAG>
__device__ __noinline__ void pairs(const FsbmShort& Y, int use, float* gx, float* gy, float* gz, float3 w, bool go) {
  const float gmin = (KIND == 0 || KIND == 3) ? 1.0e-37f : 1.0e-13f * SHORT_SCALE;
  const bool SELF = KIND == 1, XZ = KIND == 1 || KIND == 2;
  unsigned mx = go ? filled<false>(gx, gmin) : 0u, my = SELF ? mx : go ? filled<true>(gy, gmin) : 0u;
  if (!(mx & 0x7fffffffu) || !(my & 0x7fffffffu)) mx = my = 0u;      // WRF: nothing where the first filled bin is the last but one
  const unsigned wx = any_bits(mx), wy = any_bits(my);
  if (!wx) return;
  const int j0 = __ffs(wx), j1 = 32 - __clz(wx), i0 = __ffs(wy);
  int i1 = 32 - __clz(wy);
  if (i1 > 31) i1 = 31;
  const int own_j1 = 32 - __clz(mx), own_i1 = 32 - __clz(my);      // 0 where a thread has nothing to do
  for (int i = i0; i <= i1; ++i) {
    float a = gy[i];
    const bool row = i <= own_i1 && a > gmin;
    if (!__any_sync(0xffffffffu, row)) continue;
    const int at = (i - 1) * 33 - 1;
    const float4* rates = Y.rate[use] + at;
    const float xi = Y.x[i], ri = Y.rx[i];
    if (DIAG && i >= j0 && i <= j1) {      // two of one mass: both leave for the next bin
      float b = SELF ? a : gx[i];
      if (row && i <= own_j1 && b > gmin) {
        const float4 r = rates[i];
        const float rate = fmaf(r.x, w.x, fmaf(r.y, w.y, r.z * w.z));
        float z0 = gz[i + 1], z1 = gz[i + 2];
        if (SELF) {
          float gsi = fminf(rate * a * b, a);
          const float gsk = gsi + gsi;
          if (gsk > gmin) {
            a = at_least(a - gsi, 0.f);
            a = at_least(a - gsi, 0.f);
            const float gk = z0 + gsk;
            if (gk > gmin) {
              const float q = fminf(fmaf(z1, rcp(gk), 1.0e-15f), 1.0e30f);
              const float flux = fminf(fminf(gsk * share(q, r.w), gsk), gk);
              z0 = at_least(gk - flux, gmin);
              z1 = at_least(z1 + flux, gmin);
            } else z0 = gk;
            gz[i + 1] = z0; gz[i + 2] = z1;
          }
        } else if (collide<false>(a, b, z0, z1, rate, 1.f, 1.f, r.w, gmin)) { gx[i] = b; gz[i + 1] = z0; gz[i + 2] = z1; }
      }
    }
    int j = i + 1 > j0 ? i + 1 : j0;
    if (j <= j1) {
      float w0 = gz[j];
      for (; j <= j1; ++j) {
        float w1 = gz[j + 1], b = XZ ? w0 : gx[j];
        const bool here = row && j <= own_j1 && b > gmin && a > 0.f;
        if (__any_sync(0xffffffffu, here)) {
          const float4 r = rates[j];
          const float up = Y.x[j] * ri, down = Y.rx[j] * xi;
          if (here) {
            const float rate = fmaf(r.x, w.x, fmaf(r.y, w.y, r.z * w.z));
            if (collide<XZ>(a, b, w0, w1, rate, up, down, r.w, gmin) && !XZ) gx[j] = b;
          }
        }
        gz[j] = w0;
        w0 = w1;
      }
      gz[j] = w0;
    }
    gy[i] = a;
  }
}

SF Sum total(const float* g) { Sum s;
#pragma unroll
  for (int k = 1; k <= 33; ++k) s.add(g[k]);
  return s; }
SF int largest(const float* g) { int m = 1; for (int k = 2; k <= 33; ++k) if (g[k] > g[m]) m = k; return m; }
// fsbm_gconserve: the spectrum's mass is again what it was.
SF void keep(float* g, const Sum& before, bool go) {
  if (!go) return;
  const Sum after = total(g);
  if (!(after.h > 0.f)) return;
  const float grow = before.minus(after) * rcp(after.h);
#pragma unroll
  for (int k = 1; k <= 33; ++k) g[k] = g[k] + g[k] * grow;
  const float rest = before.minus(total(g));
  const int m = largest(g);
  if (g[m] + rest >= 0.f) g[m] = g[m] + rest;
}

// fsbm_breakup_steps.  false: left to the 64 bit form.
SF bool breakup(float* g, const FsbmShort& Y, float dt, bool go) {
  float fa[19], gain[20], loss[20];
  const int low = FSBM_JMAX - FSBM_JBREAK;
#pragma unroll
  for (int k = 0; k < 20; ++k) gain[k] = loss[k] = 0.f;
#pragma unroll
  for (int k = 1; k <= 18; ++k) fa[k] = go ? g[k + low] * Y.fb[k] : 0.f;
  for (int i = 1; i <= 18; ++i) {
    const float fi = fa[i];
    if (!__any_sync(0xffffffffu, fi != 0.f)) continue;
    const float f = fi * (1.f / SHORT_SCALE);
    const float4* p = reinterpret_cast<const float4*>(Y.gain[i * (i - 1) / 2]);
    for (int j = 1; j <= i; ++j, p += 5) {
      const float two = f * fa[j];
#pragma unroll
      for (int q = 0; q < 5; ++q)
        if (4 * q <= i) { const float4 v = p[q];      // a pair fills no bin above i + 1
          gain[4 * q] = fmaf(two, v.x, gain[4 * q]); gain[4 * q + 1] = fmaf(two, v.y, gain[4 * q + 1]);
          gain[4 * q + 2] = fmaf(two, v.z, gain[4 * q + 2]); gain[4 * q + 3] = fmaf(two, v.w, gain[4 * q + 3]); }
    }
    p = reinterpret_cast<const float4*>(Y.loss[i - 1]);
#pragma unroll
    for (int q = 0; q < 5; ++q) { const float4 v = p[q];
      loss[4 * q] = fmaf(fi, v.x, loss[4 * q]); loss[4 * q + 1] = fmaf(fi, v.y, loss[4 * q + 1]);
      loss[4 * q + 2] = fmaf(fi, v.z, loss[4 * q + 2]); loss[4 * q + 3] = fmaf(fi, v.w, loss[4 * q + 3]); }
  }
  bool ok = true;
  const Sum before = total(g);
#pragma unroll
  for (int k = 1; k <= 18; ++k) {
    const float d = Y.bb[k] * fmaf(-fa[k] * (1.f / SHORT_SCALE), loss[k - 1], gain[k - 1]) * dt;
    if (go) { const float n = g[k + low] + d; ok &= n >= 0.f; g[k + low] = n; }
  }
  keep(g, before, go);
  return ok;
}
}  // namespace fsbm_short

// The scheme's own numbers, once.
__device__ void fsbm_short_fill(FsbmShort& Y, const FsbmFixed& X, const FsbmTab<float>& T) {
  static_assert(sizeof(FsbmShort) <= 32768 * sizeof(float), "the numbers of a pair of bins need more room");
  const double dln = (double)fsbm_dlnr<float>(), s = 1.0 / (double)SHORT_SCALE;
  for (int i = 1; i <= 33; ++i)
    for (int j = 1; j <= 33; ++j) {
      const int at = (i - 1) * 33 + j - 1;
      const double r = X.rx[0][j] * dln * s, e = T2(T.ecoalmassm, i, j, 33);
      auto put = [&](int use, double a, double b, double c) { Y.rate[use][at] = make_float4((float)a, (float)b, (float)c, (float)T2(T.chucm, i, j, 33)); };
      put(SHORT_LL, r * e * TK(T.ywll, i, j, 0), r * e * TK(T.ywll, i, j, 1), r * e * TK(T.ywll, i, j, 2));
      put(SHORT_LS, r * TK(T.ywls, j, i, 0), r * TK(T.ywls, j, i, 1), r * TK(T.ywls, j, i, 2));
      put(SHORT_SL, r * TK(T.ywls, i, j, 0), r * TK(T.ywls, i, j, 1), r * TK(T.ywls, i, j, 2));
      put(SHORT_LH, r * TK(T.ywlh, j, i, 0), r * TK(T.ywlh, j, i, 1), r * TK(T.ywlh, j, i, 2));
      put(SHORT_HL, r * TK(T.ywlh, i, j, 0), r * TK(T.ywlh, i, j, 1), r * TK(T.ywlh, i, j, 2));
      put(SHORT_SS, r * TK(T.ywss, i, j, 0), r * TK(T.ywss, i, j, 1), r * TK(T.ywss, i, j, 2));
    }
  for (int k = 1; k <= 33; ++k) {
    for (int q = 0; q < 3; ++q) {
      const double full = X.den[q][k] * (double)SHORT_SCALE, back = 1.0 / (double)(float)full;
      Y.den[q][k] = (float)full; Y.rden[q][k] = (float)back; Y.rest[q][k] = (float)(back - (double)Y.rden[q][k]);
      Y.off[q][k] = (float)(full / (double)Y.den[q][k] - 1.0);
    }
    Y.x[k] = (float)X.x[0][k]; Y.rx[k] = (float)X.rx[0][k];
  }
  for (int i = 1; i <= 18; ++i)
    for (int k = 1; k <= 20; ++k) {
      Y.loss[i - 1][k - 1] = k <= 18 ? T.qkj[(k - 1) + (i - 1) * 18] : 0.f;
      for (int j = 1; j <= i; ++j) Y.gain[i * (i - 1) / 2 + j - 1][k - 1] = k <= 18 && k <= i + 1 ? T.pkij[(k - 1) + (i - 1) * 18 + (j - 1) * 324] : 0.f;
    }
  for (int k = 1; k <= 18; ++k) {
    const double b = X.xb[k + 15];
    Y.fb[k] = (float)(1.0e-3 / (b * b)); Y.bb[k] = (float)(X.amw[k] * b * b * 1.0e3);
  }
}

// One cell; false: nothing written, the 64 bit form takes it.
__device__ __noinline__ bool fsbm_short_cell(const FsbmTab<float>& T, const FsbmShort& Y, float* bins, long sn, double& tt, float pp_r, float rho,
                                             float dt_coll, bool here) {
  using namespace fsbm_short;
  typedef float R;
  float g1[35], g3[35], g5[35];
  const float lim = 1.0e-16f * SHORT_SCALE, col = FSBM_COL;
  bool brk = false, drop = false, snow = false, hail = false;
  Sum s1, s3, s5;
#pragma unroll 1
  for (int k = 1; k <= 33; ++k) {
    g1[k] = (here ? bins[(FSBM_OFF_DROP + k - 1) * sn] * Y.den[0][k] : 0.f);
    g3[k] = (here ? bins[(FSBM_OFF_SNOW + k - 1) * sn] * Y.den[1][k] : 0.f);
    g5[k] = (here ? bins[(FSBM_OFF_DENSE + k - 1) * sn] * Y.den[2][k] : 0.f);
    drop |= g1[k] > lim; brk = k > FSBM_KRMIN_BREAKUP ? brk || g1[k] > lim : false;
    snow |= g3[k] > lim; hail |= g5[k] > lim;
    s1.add(g1[k]); s3.add(g3[k]); s5.add(g5[k]);
  }
  g1[34] = g3[34] = g5[34] = (0.f);
  const float per = col * 1.e-3f / SHORT_SCALE, init = s1.value() * per;
  const float t = (float)tt;
  const bool cold = here && tt <= (double)273.15f;
  bool ok = true;
  // pressure weights of the three table levels
  float3 wl, wi;
  { const float h = fminf(fmaxf((pp_r - 0.75e6f) * 4.0e-6f, 0.f), 1.f), l = fminf(fmaxf((pp_r - 0.50e6f) * 4.0e-6f, 0.f), 1.f);
    wl = pp_r >= 0.75e6f ? make_float3(h, 1.f - h, 0.f) : make_float3(0.f, l, 1.f - l);
    const float m = fminf(fmaxf((pp_r - 0.3e6f) * 5.0e-6f, 0.f), 1.f);
    wi = pp_r >= 0.50e6f ? make_float3(0.f, 1.f - l, l) : make_float3(1.f - m, m, 0.f);
    wl.x *= dt_coll; wl.y *= dt_coll; wl.z *= dt_coll; wi.x *= dt_coll; wi.y *= dt_coll; wi.z *= dt_coll; }
  pairs<1, true>(Y, SHORT_LL, g1, g1, g1, wl, drop);
  keep(g1, s1, drop);
  if (__any_sync(0xffffffffu, brk)) ok &= breakup(g1, Y, dt_coll, brk);
  bool go = cold && drop && snow;
  const bool light = init * 1.e6f < 0.5f;
  if (__any_sync(0xffffffffu, go)) {
    pairs<3, true>(Y, SHORT_LS, g1, g3, g5, wi, go);
    pairs<2, false>(Y, SHORT_SL, g3, g1, g3, wi, go && light);
    pairs<3, false>(Y, SHORT_SL, g3, g1, g5, wi, go && !light);
  }
  go = cold && drop && hail;
  if (__any_sync(0xffffffffu, go)) {
    pairs<0, true>(Y, SHORT_LH, g1, g5, g5, wi, go);
    const bool splinters = go && tt >= (double)265.15f && tt <= (double)270.15f;
    float before = 0.f, after = 0.f;
#pragma unroll 1
    for (int k = FSBM_KR_ICEMPL; k <= 33; ++k) before = fmaf(g1[k], Y.rx[k], before);
    pairs<2, false>(Y, SHORT_HL, g5, g1, g5, wi, go);
#pragma unroll 1
    for (int k = FSBM_KR_ICEMPL; k <= 33; ++k) after = fmaf(g1[k], Y.rx[k], after);
    if (splinters) {
      const float d = (before - after) * 4.e-3f, tc = (float)(tt - (double)268.15f);
      const float made = tc <= 0.f ? d * (float)((double)265.15f - tt) * (-1.f / 3.f) : d * (float)((double)270.15f - tt) * 0.5f;
      float mass = made * Y.x[1];
      if (mass > 0.f) {
        const Sum there = total(g5);
        mass = fminf(mass, there.value());
        Sum less = there; less.add(-mass);
        keep(g5, less, true);
      }
      g3[1] = g3[1] + mass;
    }
  }
  go = cold && snow;
  if (__any_sync(0xffffffffu, go)) {
    const float prd = go ? (float)modkrn_case11<float>(tt) : 0.f;
    const Sum before = total(g3);
    pairs<1, true>(Y, SHORT_SS, g3, g3, g3, make_float3(wi.x * prd, wi.y * prd, wi.z * prd), go);
    keep(g3, before, go);
  }
  if (!here) return true;
  float* const g[3] = {g1, g3, g5};
  unsigned long long kept[3] = {0, 0, 0};
  { // What the roundings lost or made goes to the largest bin: the water after is the water before, by the unrounded factors too.
    Sum was = s1, now = total(g1);
    const Sum n3 = total(g3), n5 = total(g5);
    was.add(s3.h); was.add(s5.h); was.l += s3.l + s5.l;
    now.add(n3.h); now.add(n5.h); now.l += n3.l + n5.l;
    float rest = was.minus(now);
    float* most = g1 + 1;
    for (int q = 0; q < 3; ++q)
#pragma unroll 1
      for (int k = 1; k <= 33; ++k) {
        const float old = bins[(q * FSBM_NKR + k - 1) * sn] * Y.den[q][k];
        if (g[q][k] == old) kept[q] |= 1ull << k;
        else rest = fmaf(old - g[q][k], Y.off[q][k], rest);
        if (g[q][k] > *most) most = g[q] + k;
      }
    if (*most + rest >= 0.f) {
      const float old = *most;
      *most = *most + rest;
      if (*most != old) for (int q = 0; q < 3; ++q) if (most > g[q] && most < g[q] + 34) kept[q] &= ~(1ull << (most - g[q]));
    }
  }
  const float gone = s1.minus(total(g1)) * per;
  double t_new = tt;
  { float tn = t;
    if (tn <= 273.15f) {
      if (gone > 0.f) tn = tn + 334.f * gone / rho;
      else if (fabsf(gone) > init * 0.05f) return false;
    }
    t_new = (double)tn;
    if (fabs(tt - t_new) > 5.0) return false; }
  bool fine = ok;
#pragma unroll 1
  for (int k = 1; k <= 33; ++k) fine &= g1[k] >= 0.f && g3[k] >= 0.f && g5[k] >= 0.f;
  if (!fine) return false;
  for (int q = 0; q < 3; ++q)
#pragma unroll 1
    for (int k = 1; k <= 33; ++k)
      if (!(kept[q] >> k & 1)) bins[(q * FSBM_NKR + k - 1) * sn] = fmaf(g[q][k], Y.rden[q][k], g[q][k] * Y.rest[q][k]);
  tt = t_new;
  return true;
}

extern "C" __global__ void fsbm_short_fill_f32(FSBM_CELL_ARGS, FsbmShort* tables_out) {
  if (threadIdx.x) return;
  const FsbmCells C(dims, tp, ikr, ap, work);
  fsbm_short_fill(*tables_out, *fixed, C.T);
}
// Every thread of a warp stays to the end: they walk the pairs together.  A cell that was not written keeps its stage.
extern "C" __global__ void fsbm_collide_short_f32(FSBM_CELL_ARGS, const FsbmShort* own) {
  FSBM_THREAD;
  const bool here = gid < count;
  const FsbmCells C(dims, tp, ikr, ap, work);
  const int c = here ? (int)(list[gid] & ((1ull << FSBM_LIST_CELL_BITS) - 1)) : 0;
  const long o = C.cell(c);
  double tt = here ? hold[2 * (long)c] : 300.0;
  if (!fsbm_short_cell(C.T, *own, C.bins(o), C.n, tt, C.pcgs[o], C.rhocgs[o], dt, here) || !here) return;
  stage[c] |= FSBM_DID_COLLIDE;
  C.t_new[o] = (float)tt;
  C.S.qv[o] = (float)hold[2 * (long)c + 1];
}
// The cells the launch before left, by the 64 bit routine.
extern "C" __global__ void fsbm_collide_left_f32(FSBM_CELL_ARGS) {
  FSBM_THREAD;
  if (gid >= count) return;
  const int c = (int)(list[gid] & ((1ull << FSBM_LIST_CELL_BITS) - 1));
  if (stage[c] & FSBM_DID_COLLIDE) return;
  const FsbmCells C(dims, tp, ikr, ap, work);
  const long o = C.cell(c);
  double tt = hold[2 * (long)c], rime = 0.0;
  const int e = fsbm_collide_cell(C.T, *fixed, C.bins(o), C.n, tt, C.pcgs[o], C.rhocgs[o], dt, &rime);
  if (e) { stage[c] = FSBM_FAILED(e); return; }
  stage[c] |= FSBM_DID_COLLIDE;
  C.t_new[o] = (float)tt;
  C.S.qv[o] = (float)hold[2 * (long)c + 1];
}

#undef SF
#endif  // WOOF_FAST_SBM_COLL_SHORT_CUH
