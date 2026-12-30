// mp_physics = 30 on the card, cut into parts: one thread for one cell, and each part only on the cells that need it.
//
// The statements are those of fsbm_point (fast_sbm_core.cuh) and fsbm_tile (fast_sbm_driver.cuh) with FAST_SBM's corrected
// switches; every word of the fields is theirs. What is written differently gives the same number by proof, not by trial:
//  - a division by a number the scheme knows beforehand takes that number's reciprocal and one correction (fsbm_div);
//  - minimum, maximum, comparison and the step from 32 to 64 bit act on the bits as integers;
//  - what nobody reads is left out: the liquid fractions of the collision routines (their check cannot fail: each is a
//    minimum with its own divisor over that divisor), the rimed mass per bin, the supersaturations after the collisions;
//  - sums over a family that is zero throughout (crystals, graupel: the scheme runs with hail) are left out.
// Strict numerics compiles none of this file: it runs fsbm_columns_f32.
//
// Between the parts a cell keeps its unfinished temperature and vapour (tt, qq: 64 bit) in hold, and in stage what follows for it.

#ifndef WOOF_FAST_SBM_CELLS_CUH
#define WOOF_FAST_SBM_CELLS_CUH

#ifndef FSBM_FIXED_FLAGS
#error "FSBM_FIXED_FLAGS: the scheme's switches in the order of FsbmFlags (fast_sbm_cuda.module_source writes them)"
#endif
__device__ __forceinline__ FsbmFlags fsbm_fixed_flags() { return FsbmFlags{FSBM_FIXED_FLAGS}; }

// ---------------------------------------------------------------------------
// Numbers that depend on the bin only, made once on the card with the scheme's own functions.  1-based.
// ---------------------------------------------------------------------------
struct FsbmFixed {
  double x[3][34], rx[3][34];      // bin masses in mg and their reciprocals: drops, snow, hail
  double den[3][34], rden[3][34];  // 3 x x 1000 of the distribution, and its reciprocal
  double xb[35], rxb[34];          // drop masses in g as the breakup uses them, xb[34] = 2 xb[33]
  double amw[19];                  // its weights
};

// ---------------------------------------------------------------------------
// Bits
// ---------------------------------------------------------------------------
__device__ __forceinline__ long long fsbm_bits(double a) { return __double_as_longlong(a); }
// Right for numbers that are not negative, and for any sign against a positive bound.
__device__ __forceinline__ double fsbm_min(double a, double b) { return fsbm_bits(a) < fsbm_bits(b) ? a : b; }
__device__ __forceinline__ double fsbm_max(double a, double g) { return fsbm_bits(a) > fsbm_bits(g) ? a : g; }
__device__ __forceinline__ double fsbm_max0(double a) { return __double2hiint(a) < 0 ? 0.0 : a; }
__device__ __forceinline__ bool fsbm_le(double a, double g) { return fsbm_bits(a) <= fsbm_bits(g); }
// (double)f
__device__ __forceinline__ double fsbm_wide(float f) {
  const unsigned u = __float_as_uint(f), m = u & 0x7fffffffu;
  if (m - 0x00800000u >= 0x7f000000u) return m ? (double)f : __hiloint2double((int)u, 0);
  return __hiloint2double((int)((u & 0x80000000u) | ((m >> 3) + 0x38000000u)), (int)(u << 29));
}
// a / b with r = 1/b rounded: the quotient's remainder is exact and one correction rounds it as the division does.
__device__ __forceinline__ double fsbm_div(double a, double b, double r) {
  const double q = a * r;
  return fma(fma(-b, q, a), r, q);
}

// ---------------------------------------------------------------------------
// The collision of two spectra (coll_xyy, coll_xxx, coll_xyx, coll_xyz of fast_sbm_coll.cuh).
// KIND: where the pair goes. 0 to the second partner's spectrum, 1 one spectrum with itself, 2 to the first partner's, 3 to a third.
// ---------------------------------------------------------------------------
__device__ __forceinline__ double fsbm_flux(double gsk, double x1, double c) {
#ifndef FSBM_COLLISIONS_KEEP_DIGITS
#error "the collisions by cell are written for FSBM_COLLISIONS_KEEP_DIGITS"
#endif
  const double a = c * x1;
  const bool small = fsbm_bits(fabs(a)) < 0x3f947ae147ae147bll;  // |a| < 0.02
  const double share = small ? c * (1.0 - a * (0.5 - fsbm_div(a, 6.0, 0x1.5555555555555p-3))) : (1.0 - fx_exp(-a)) / x1;
  return gsk * fx_exp(0.5 * x1) * share;
}

template <int KIND, bool PRD, class K>
__device__ __noinline__ void fsbm_pairs(double* gx, double* gy, double* gz, const K& ck, const double* x, const double* y,
                                        const double* rx, const double* ry, const double* c, const int* ima, double prdkrn,
                                        int indc) {
  const int nkr = FSBM_NKR;
  const double gmin = (KIND == 0 || KIND == 3) ? 1.0e-60 : 1.0e-16 * 1.0e3;
  int jx0 = 1, jx1 = 1, iy0 = 1, iy1 = 1;
  for (int j = 1; j <= nkr - 1; ++j) { jx0 = j; if (!fsbm_le(gx[j], gmin)) break; }
  if (jx0 == nkr - 1) return;
  for (int j = nkr - 1; j >= (KIND == 1 ? 1 : jx0); --j) { jx1 = j; if (!fsbm_le(gx[j], gmin)) break; }
  if (KIND == 1) { iy0 = jx0; iy1 = jx1; }
  else {
    for (int i = 1; i <= nkr - 1; ++i) { iy0 = i; if (!fsbm_le(gy[i], gmin)) break; }
    if (iy0 == nkr - 1) return;
    for (int i = nkr - 1; i >= iy0; --i) { iy1 = i; if (!fsbm_le(gy[i], gmin)) break; }
  }
  for (int i = iy0; i <= iy1; ++i) {
    if (fsbm_le(gy[i], gmin)) continue;
    int jmin = i;
    if (KIND != 1) {
      if (jmin == nkr - 1) return;
      if (i < jx0) jmin = jx0 - indc;
      jmin += indc;
    }
    for (int j = jmin; j <= jx1; ++j) {
      if (fsbm_le(gx[j], gmin)) continue;
      const int k = T2(ima, i, j, nkr), kp = k + 1;
      const bool stay = (KIND == 1 || KIND == 2) && j == k;
      double x01 = (KIND == 1 ? ck(i, j) : ck(j, i)) * gy[i] * gx[j];
      if (PRD) x01 = x01 * prdkrn;
      const double x02 = fsbm_min(x01, gy[i] * x[j]);
      const double x03 = stay ? x02 : fsbm_min(x02, gx[j] * y[i]);
      const double gsi = fsbm_div(x03, x[j], rx[j]), gsj = fsbm_div(x03, y[i], ry[i]);
      const double gsk = gsi + gsj;
      if (fsbm_le(gsk, gmin)) continue;
      gy[i] = fsbm_max0(gy[i] - gsi);
      const double held = gx[j], left = held - gsj;
      gx[j] = stay ? left : fsbm_max0(left);
      const double gk = stay ? held + gsi : gz[k] + gsk;
      if (KIND == 1 && __double2hiint(gx[j]) < 0 && gx[j] < 0.0 && fsbm_le(gk, gmin)) {
        gx[j] = 0.0;
        gz[k] = gz[k] + gsi;
        continue;
      }
      if (fsbm_le(gk, gmin)) continue;
      const double x1 = fx_log(gz[kp] / gk + 1.0e-15);
      double flux = fsbm_flux(gsk, x1, T2(c, i, j, nkr));
      if ((__double2hiint(flux) & 0x7ff00000) == 0x7ff00000) flux = gsk;  // no number: a comparison takes gsk
      flux = fsbm_min(flux, gsk);
      flux = fsbm_min(flux, gk);
      gz[k] = fsbm_max(gk - flux, gmin);
      gz[kp] = fsbm_max(gz[kp] + flux, gmin);
    }
  }
}

// The pressure's share of the collision kernels (CkLL, CkIce of fast_sbm_coll.cuh), worked out once for a cell.
struct FsbmBand {
  int hi, lo;       // table slices; equal: no interpolation
  float w, dtc;     // ice: weight of hi. dtc: time step times dlnr
};
struct FsbmCkLL {
  const float* tab; const double* ecoal;
  float p_z, dtc;
  __device__ __forceinline__ double operator()(int i, int j) const {
    const float c1 = TK(tab, i, j, 0), c2 = TK(tab, i, j, 1), c3 = TK(tab, i, j, 2);
    const float z = ckern_z<float>(p_z, 1.0e6f, 0.75e6f, 0.50e6f, c1, c2, c3);
    return T2(ecoal, i, j, FSBM_NKR) * fsbm_wide(z * dtc * fsbm_dlnr<float>());
  }
};
__device__ __forceinline__ FsbmBand fsbm_ice_band(float p_z, float dtc) {
  const float p_1 = 0.75e6f, p_2 = 0.50e6f, p_3 = 0.3e6f;
  FsbmBand b = {0, 0, 0.f, dtc * fsbm_dlnr<float>()};
  if (p_z >= p_1) b.hi = b.lo = 2;
  if (p_z < p_1 && p_z >= p_2) { b.hi = 2; b.lo = 1; b.w = (p_z - p_2) / (p_1 - p_2); }
  if (p_z < p_2 && p_z > p_3) { b.hi = 1; b.lo = 0; b.w = (p_z - p_3) / (p_2 - p_3); }
  return b;
}
template <bool TURN> struct FsbmCkIce {
  const float* tab; FsbmBand b;
  __device__ __forceinline__ double operator()(int i0, int j0) const {
    const int i = TURN ? j0 : i0, j = TURN ? i0 : j0;
    const float lo = TK(tab, i, j, b.lo);
    float v = lo;
    if (b.hi != b.lo) v = lo + (TK(tab, i, j, b.hi) - lo) * b.w;
    return fsbm_wide(v * b.dtc);
  }
};

// fsbm_gconserve; false where it leaves the spectrum as it is.
__device__ __forceinline__ bool fsbm_keep_mass(double* g, double target) {
  double after = 0;
  int largest = 1;
  for (int k = 1; k <= FSBM_NKR; ++k) {
    if (__double2hiint(g[k]) < 0 && g[k] < 0) return false;
    after += g[k];
    if (fsbm_bits(g[k]) > fsbm_bits(g[largest])) largest = k;
  }
  if (after <= 0 || target < 0) return false;
  const double factor = target / after;
  double total = 0;
  for (int k = 1; k <= FSBM_NKR; ++k) { g[k] *= factor; total += g[k]; }
  const double remainder = target - total;
  if (g[largest] + remainder >= 0) g[largest] += remainder;
  return true;
}

// coll_breakup_KS on the 18 largest drop bins; g in grams.  pkij(k, i, j) is zero for k > i + 1 (tests/test_fast_sbm_cells.py),
// and an empty bin adds nothing, so only filled pairs and k <= i + 1 are summed: the same sums in the same order.
__device__ __noinline__ int fsbm_breakup(double* g, const FsbmFixed& X, double dt, const float* pkij, const float* qkj) {
  double fa[FSBM_JBREAK + 1], gain[FSBM_JBREAK + 1];
  const int low = FSBM_JMAX - FSBM_JBREAK;
  for (int k = 1; k <= FSBM_JBREAK; ++k) {
    const double b = X.xb[k + low], r = X.rxb[k + low];
    fa[k] = fsbm_div(fsbm_div(g[k + low], b, r), b, r);
    gain[k] = 0.0;
  }
  for (int i = 1; i <= FSBM_JBREAK; ++i) {
    if ((fsbm_bits(fa[i]) << 1) == 0) continue;
    const int top = i < FSBM_JBREAK ? i + 1 : i;
    for (int j = 1; j <= i; ++j) {
      if ((fsbm_bits(fa[j]) << 1) == 0) continue;
      const double two = fa[i] * fa[j];
      const float* p = pkij + (i - 1) * FSBM_JBREAK + (j - 1) * FSBM_JBREAK * FSBM_JBREAK;
      for (int k = 1; k <= top; ++k) gain[k] = fma(two, fsbm_wide(p[k - 1]), gain[k]);
    }
  }
  bool failed = false;      // one way out of the loop: cells that left it early could part from their group (tools/kernel_lane_exits.py)
  for (int k = 1; k <= FSBM_JBREAK; ++k) {
    double aloss = 0.0;
    for (int j = 1; j <= FSBM_JBREAK; ++j)
      aloss = fma(fa[j], fsbm_wide(qkj[(k - 1) + (j - 1) * FSBM_JBREAK]), aloss);
    const double dbreak = X.amw[k] * fma(-fa[k], aloss, gain[k]);
    failed |= fisnan(dbreak);
    gain[k] = dbreak;
  }
  if (failed) return 1592;
  for (int k = 1; k <= FSBM_JBREAK; ++k) {
    const double b = X.xb[k + low];
    g[k + low] = fma(gain[k] * b * b, dt, g[k + low]);
  }
  for (int j = 1; j <= low; ++j)
    if ((fsbm_bits(g[j]) << 1) == 0) g[j] = 0.0;  // the sum with nothing makes +0 of -0
  return FSBM_OK;
}

// The breakup of large drops after their collisions, with the smaller steps WRF falls back to (:8370-8430).
__device__ __noinline__ int fsbm_breakup_steps(double* g1, const FsbmTab<float>& T, const FsbmFixed& X, float dt_coll, int retry_cap) {
  int ndiv = 1;
  double g[FSBM_JMAX + 1];
  for (;;) {  // label 10
    bool closed = true;
    for (int it = 1; it <= ndiv; ++it) {
      const double dtbreakup = (double)(dt_coll / (float)ndiv);
      if (it == 1) for (int kr = 1; kr <= FSBM_JMAX; ++kr) g[kr] = g1[kr] * 1.0e-3;
      const double before = fsbm_gmass(g, FSBM_JMAX);
      const int e = fsbm_breakup(g, X, dtbreakup, T.pkij, T.qkj);
      if (e) return e;
      closed = fsbm_keep_mass(g, before);
    }
    bool restart = false, skip = false;
    for (int kr = 1; kr <= FSBM_NKR; ++kr) {
      const int hi = __double2hiint(g[kr]);
      if (hi >= 0 && hi < 0x7ff00000) continue;     // a number that is not negative gives no failure
      const float f = (float)((1.0e3 * g[kr]) / X.den[0][kr]);
      if (f < 0.0f) {
        if (ndiv < 8) { ndiv = 2 * ndiv; restart = true; }
        else skip = true;  // GO TO 11
        break;
      }
      if (f != f) return 8414;
    }
    if (skip) return FSBM_OK;
    if (restart) continue;
    if (!closed) {        // where the mass was put right, it is right to 1e-13 and the test below cannot fire
      double aft = 0.0, bef = 0.0;
      for (int kr = 1; kr <= FSBM_JMAX; ++kr) { bef = fma(g1[kr], 1.0e-3, bef); aft = aft + g[kr]; }
      if (aft / bef > 1.001) {
        ndiv = ndiv * 2;
        if (ndiv > retry_cap) return 8423;  // D7
        continue;
      }
    }
    for (int kr = 1; kr <= FSBM_JMAX; ++kr) g1[kr] = g[kr] * 1.0e3;
    return FSBM_OK;
  }
}

// COAL_BOTT_NEW of one cell with hail (coal_bott_new, fast_sbm_core.cuh).  Reads and writes the bins in place.
__device__ __noinline__ int fsbm_collide_cell(const FsbmTab<float>& T, const FsbmFixed& X, float* bins, long sn, double& tt,
                                              float pp_r, float rho, float dt_coll, double* rime_mass) {
  typedef float R;
  const FsbmFlags F = fsbm_fixed_flags();
  const R col = FSBM_COL, alcr = RL(0.5), tcrit = RL(2.7015E02);
  const double g_lim = 1.0e-19 * 1.0e3;
  double g1[FSBM_NKR + 1], g3[FSBM_NKR + 1], g5[FSBM_NKR + 1];
  bool brk = false, drop = false, snow = false, hail = false;
  double s1 = 0.0, s3 = 0.0, s5 = 0.0;
  for (int kr = 1; kr <= FSBM_NKR; ++kr) {
    const R xl = T.xl[kr - 1], xs = T.xs[kr - 1], xh = T.xh[kr - 1];
    g1[kr] = fsbm_wide(bins[(FSBM_OFF_DROP + kr - 1) * sn] * RL(3.) * xl * xl * RL(1.E3));
    g3[kr] = fsbm_wide(bins[(FSBM_OFF_SNOW + kr - 1) * sn] * RL(3.) * xs * xs * RL(1.e3));
    g5[kr] = fsbm_wide(bins[(FSBM_OFF_DENSE + kr - 1) * sn] * RL(3.) * xh * xh * RL(1.e3));
    const bool d = !fsbm_le(g1[kr], g_lim);
    drop |= d; brk |= d && kr > FSBM_KRMIN_BREAKUP;
    snow |= !fsbm_le(g3[kr], g_lim); hail |= !fsbm_le(g5[kr], g_lim);
    s1 = s1 + g1[kr]; s3 = s3 + g3[kr]; s5 = s5 + g5[kr];
  }
  R cont_init_drop = (R)s1;
  cont_init_drop = col * cont_init_drop * RL(1.e-3);
  const R alwc = cont_init_drop * RL(1.e6);
  const R t_old = (R)tt;
  R t_new = t_old;
  int e;
  if (drop) {
    const FsbmCkLL ck = {T.ywll, T.ecoalmassm, pp_r, dt_coll};
    fsbm_pairs<1, false>(g1, g1, g1, ck, X.x[0], X.x[0], X.rx[0], X.rx[0], T.chucm, T.ima, 1.0, 0);
    fsbm_keep_mass(g1, s1);
    if (brk) {
      e = fsbm_breakup_steps(g1, T, X, dt_coll, F.breakup_retry_cap);
      if (e) return e;
    }
  }
  if (tt <= (double)RL(273.15)) {
    const FsbmBand band = fsbm_ice_band(pp_r, dt_coll);
    if (drop) {
      if (snow) {
        const FsbmCkIce<false> ls = {T.ywls, band};
        const FsbmCkIce<true> sl = {T.ywls, band};
        fsbm_pairs<3, false>(g1, g3, g5, ls, X.x[0], X.x[1], X.rx[0], X.rx[1], T.chucm, T.ima, 1.0, 0);
        if (alwc < alcr) fsbm_pairs<2, false>(g3, g1, g3, sl, X.x[1], X.x[0], X.rx[1], X.rx[0], T.chucm, T.ima, 1.0, 1);
        else fsbm_pairs<3, false>(g3, g1, g5, sl, X.x[1], X.x[0], X.rx[1], X.rx[0], T.chucm, T.ima, 1.0, 1);
      }
      if (hail) {
        const FsbmCkIce<false> lh = {T.ywlh, band};
        const FsbmCkIce<true> hl = {T.ywlh, band};
        fsbm_pairs<0, false>(g1, g5, g5, lh, X.x[0], X.x[2], X.rx[0], X.rx[2], T.chucm, T.ima, 1.0, 0);
        const bool splinters = tt >= (double)RL(265.15) && tt <= (double)tcrit;
        R conc_old = RL(0.0), conc_new = RL(0.0);
        if (splinters)
          for (int kr = FSBM_KR_ICEMPL; kr <= FSBM_NKR; ++kr)
            conc_old = (R)(fsbm_wide(conc_old) + fsbm_div((double)col * g1[kr], X.x[0][kr], X.rx[0][kr]));
        fsbm_pairs<2, false>(g5, g1, g5, hl, X.x[2], X.x[0], X.rx[2], X.rx[0], T.chucm, T.ima, 1.0, 1);
        if (splinters) {
          for (int kr = FSBM_KR_ICEMPL; kr <= FSBM_NKR; ++kr)
            conc_new = (R)(fsbm_wide(conc_new) + fsbm_div((double)col * g1[kr], X.x[0][kr], X.rx[0][kr]));
          R dconc = conc_old - conc_new;
          R conc_icempl = RL(0.0);
          if (tt <= (double)RL(268.15))
            conc_icempl = (R)((double)(dconc * RL(4.e-3)) * ((double)RL(265.15) - tt) / (double)(RL(265.15) - RL(268.15)));
          if (tt > (double)RL(268.15))
            conc_icempl = (R)((double)(dconc * RL(4.e-3)) * ((double)tcrit - tt) / (double)(tcrit - RL(268.15)));
          double splinter_mass = (double)conc_icempl * X.x[1][1] / (double)col;
          if (splinter_mass > 0) {
            const double available = fsbm_gmass(g5, FSBM_NKR);
            splinter_mass = fmin2(splinter_mass, available);
            fsbm_keep_mass(g5, available - splinter_mass);
          }
          g3[1] = g3[1] + splinter_mass;
        }
      }
    }
    if (snow) {
      const FsbmCkIce<false> ss = {T.ywss, band};
      const double before = fsbm_gmass(g3, FSBM_NKR);
      fsbm_pairs<1, true>(g3, g3, g3, ss, X.x[1], X.x[1], X.rx[1], X.rx[1], T.chucm, T.ima, modkrn_case11<R>(tt), 0);
      fsbm_keep_mass(g3, before);
    }
  }
  R cont_fin_drop = RL(0.);
  for (int kr = 1; kr <= FSBM_NKR; ++kr) cont_fin_drop = (R)(fsbm_wide(cont_fin_drop) + g1[kr]);
  cont_fin_drop = col * cont_fin_drop * RL(1.e-3);
  const R deldrop = cont_init_drop - cont_fin_drop;
  if (t_new <= RL(273.15)) {
    if (deldrop > RL(0.0)) {
      t_new = t_new + RL(334.) * deldrop / rho;
      *rime_mass = (double)(deldrop / rho);
    } else {
      if (fabs_(deldrop) > cont_init_drop * RL(0.05)) return 8599;
    }
  }
  for (int kr = 1; kr <= FSBM_NKR; ++kr) {
    const R a = (R)fsbm_div(g1[kr], X.den[0][kr], X.rden[0][kr]);
    if (!(a >= (R)0.0)) return 8610;
    const R b = (R)fsbm_div(g3[kr], X.den[1][kr], X.rden[1][kr]);
    if (!(b >= (R)0.0)) return 8614;
    const R h = (R)fsbm_div(g5[kr], X.den[2][kr], X.rden[2][kr]);
    if (!(h >= (R)0.0)) return 8624;
    bins[(FSBM_OFF_DROP + kr - 1) * sn] = a;
    bins[(FSBM_OFF_SNOW + kr - 1) * sn] = b;
    bins[(FSBM_OFF_DENSE + kr - 1) * sn] = h;
  }
  if (fabs_(tt - (double)t_new) > (double)RL(5.0)) return 8636;
  tt = (double)t_new;
  return FSBM_OK;
}

// ---------------------------------------------------------------------------
// The launches.  A cell is c = i + nx (k + nz j) of the active block, the order of the fields.
// ---------------------------------------------------------------------------
struct FsbmCells {
  FsbmTab<float> T; State<float> S;
  float *pcgs, *rhocgs, *zcgs, *t_new, *t_old, *qvo, *dsupice, *tail, *chem;
  int nx, ny, nz, i0, j0, k0;
  long ni, sk, sj, n;      // cells in memory: of a row; from a level to the next, from a row to the next; of a bin
  __device__ __forceinline__ FsbmCells(const int* d, const unsigned long long* tp, int ikr, const unsigned long long* ap, float* work) {
    static_assert(sizeof(State<float>) == 30 * 8 && sizeof(FsbmTab<float>) == 41 * 8, "the pointer lists follow the structs");
    for (int q = 0; q < 40; ++q) reinterpret_cast<unsigned long long*>(&T)[q] = tp[q];
    T.ikr_spon_break = ikr;
    for (int q = 0; q < 30; ++q) reinterpret_cast<unsigned long long*>(&S)[q] = ap[q];
    // As WRF passes them the fields lie (i, k, j) and hold the staggered point behind the last cell; bin number one is not used.
    // Fields that end with the last cell are the model's own (k, j, i) arrays: nothing is copied for a call, and the bins follow
    // one another from the first. A neighbour outside the domain is read in neither (fsbm_dsupice_point's edges).
    const long nk = d[11] - d[10] + 1, nj = d[9] - d[8] + 1;
    const bool own = d[7] < d[1];
    ni = d[7] - d[6] + 1; n = ni * nk * nj; sk = own ? ni * nj : ni; sj = own ? ni : ni * nk;
    chem = own ? S.chem : S.chem + n;
    nx = d[13] - d[12] + 1; ny = d[15] - d[14] + 1; nz = d[17] - d[16] + 1;
    i0 = d[12] - d[6]; j0 = d[14] - d[8]; k0 = d[16] - d[10];
    pcgs = work; rhocgs = work + n; zcgs = work + 2 * n; t_new = work + 3 * n; t_old = work + 4 * n; qvo = work + 5 * n;
    dsupice = work + 6 * n; tail = work + 7 * n;
  }
  __device__ __forceinline__ long at(int i, int k, int j) const { return (long)(i + i0) + (long)(k + k0) * sk + (long)(j + j0) * sj; }
  __device__ __forceinline__ long cell(int c) const { const int r = c / nx; return at(c % nx, r % nz, r / nz); }
  __device__ __forceinline__ float* bins(long o) const { return chem + o; }
};
// stage[c]: bits 0-1 what follows the growth part (0 no cloud work, 1 cloud work but no collisions, 2 collisions), bits 4-5, 8-9
// and 12-13 its condensation passes (drops only, ice only, both), the bits below for the parts behind it, and from bit 16 the WRF
// line of a check that failed in the cell: the parts behind leave such a cell alone, and its column ends with that line.
#define FSBM_FAILED(e) ((e) << 16)
#define FSBM_DID_COLLIDE 4
#define FSBM_DID_FREEZE 8
#define FSBM_DID_MELT 64
#define FSBM_DID_BREAK 128
#define FSBM_DID_FREEZE_ALL 1024
#define FSBM_OPEN (1 << 15)      // the collisions in pairs left this cell to fsbm_collide_f32; fsbm_finish_open_f32 finishes it
// masses[14 c]: what a cell adds to the mass tallies, in the order of the walk: for each of the 3 passes activated drops, drops
// frozen at -38 C and new ice, then rimed, frozen at -38 C at the end (per volume), frozen, melted, clipped. Null in a forecast: nobody reads them.
#define FSBM_CELL_MASSES 14

#include "fast_sbm_sure.cuh"

#define FSBM_CELL_ARGS int step, float dt, float dx, float dy, const int* dims, const unsigned long long* tp, int ikr, const int* flags, \
  const unsigned long long* ap, float* work, int* kz, double* tally, int* status, FsbmFixed* fixed, double* hold, int* stage, double* masses, \
  unsigned long long* list, int count
#define FSBM_THREAD const int gid = blockIdx.x * blockDim.x + threadIdx.x

extern "C" __global__ void fsbm_fixed_f32(FSBM_CELL_ARGS) {
  if (threadIdx.x != 0) return;
  typedef float R;
  const FsbmCells C(dims, tp, ikr, ap, work);
  const float* grid[3] = {C.T.xl, C.T.xs, C.T.xh};
  const double* mass[3] = {C.T.xl_mg, C.T.xs_mg, C.T.xh_mg};
  FsbmFixed& X = *fixed;
  for (int q = 0; q < 3; ++q) {
    X.x[q][0] = X.rx[q][0] = X.den[q][0] = X.rden[q][0] = 0.0;
    for (int kr = 1; kr <= FSBM_NKR; ++kr) {
      const R x = grid[q][kr - 1];
      X.x[q][kr] = mass[q][kr - 1];
      X.rx[q][kr] = 1.0 / X.x[q][kr];
      X.den[q][kr] = (double)(RL(3.0) * x * x * RL(1.E3));
      X.rden[q][kr] = 1.0 / X.den[q][kr];
    }
  }
  X.xb[0] = X.rxb[0] = 0.0;
  for (int kr = 1; kr <= FSBM_NKR; ++kr) { X.xb[kr] = X.x[0][kr] * 1.0e-3; X.rxb[kr] = 1.0 / X.xb[kr]; }
  X.xb[34] = X.xb[33] * 2.0;
  X.amw[0] = 0.0;
  for (int k = 1; k <= FSBM_JBREAK; ++k) {
    const int j = FSBM_JMAX - FSBM_JBREAK + k;
    X.amw[k] = (double)RL(2.0) / (fx_pow(X.xb[j + 1], (double)RL(2.0)) - fx_pow(X.xb[j], (double)RL(2.0)));
  }
  static_assert(sizeof(FsbmSure) <= 25600 * 8, "SURE_DOUBLES in fast_sbm_cuda.py");
  fsbm_sure_fill(*(FsbmSure*)hold, X, C.T);
}

// Pressure, density, height and temperatures of the active columns and one more on every side, in the scheme's units: mode 3 of
// fsbm_launch (fast_sbm.cu) for either lie of the fields.
extern "C" __global__ void fsbm_fields_f32(FSBM_CELL_ARGS) {
  FSBM_THREAD;
  typedef float R;
  const FsbmCells C(dims, tp, ikr, ap, work);
  const int lo_i = max(dims[12] - 1, 1), lo_j = max(dims[14] - 1, 1), width = min(dims[1] - 1, dims[13] + 1) - lo_i + 1;
  if (gid >= width * (min(dims[3] - 1, dims[15] + 1) - lo_j + 1)) return;
  const State<R>& S = C.S;
  const long o1 = C.at(lo_i + gid % width - dims[12], 0, lo_j + gid / width - dims[14]);
  R z_full = (R)0.;
  for (int k = 0; k < C.nz; ++k) {
    const long o = o1 + k * C.sk;
    C.pcgs[o] = S.p[o] * (R)10.;
    C.rhocgs[o] = S.rho[o] * (R)0.001;
    C.zcgs[o] = z_full + (R)0.5 * S.dz8w[o] * (R)100;
    z_full = z_full + S.dz8w[o] * (R)100.;
    const R tho = step == 1 ? S.th[o] : S.th_old[o];
    C.qvo[o] = step == 1 ? S.qv[o] : S.qv_old[o];
    C.t_new[o] = S.th[o] * S.pii[o];
    C.t_old[o] = tho * S.pii[o];
  }
}

// The bins of a cell from mixing ratios to the scheme's distributions (:4214-4257), and the first call's aerosol (:4283-4311).
extern "C" __global__ void fsbm_entry_f32(FSBM_CELL_ARGS) {
  FSBM_THREAD;
  const FsbmCells C(dims, tp, ikr, ap, work);
  if (gid >= C.nx * C.ny * C.nz) return;
  const long o = C.cell(gid);
  typedef float R;
  const R col = FSBM_COL, rhocgs = C.S.rho[o] * RL(0.001);
  R* chem = C.bins(o);
  for (int q = 0; q < 3; ++q) {      // fsbm_entry_point; an empty bin stays as it is and is not written
    const R* x_of = q == 0 ? C.T.xl : (q == 1 ? C.T.xs : C.T.xh);
    for (int krr = 0; krr < FSBM_NKR; ++krr) {
      R& c = chem[(q * FSBM_NKR + krr) * C.n];
      const R v = c, x = x_of[krr];
      if (v != RL(0.)) c = v * rhocgs / col / x / x / RL(3.0);
    }
  }
  for (int krr = 0; krr < FSBM_NKR_AERO; ++krr) {
    R& c = chem[(FSBM_OFF_AERO + krr) * C.n];
    c = c * rhocgs / RL(1000.0);
  }
  if (step == 1) {
    const int ic = gid % C.nx, jc = gid / C.nx / C.nz;
    fsbm_aerosol_init_point<float>(C.T, C.bins(o), C.n, C.rhocgs[o], C.rhocgs[C.at(ic, 0, jc)],
                                   C.S.xland[(long)(ic + C.i0) + (long)(jc + C.j0) * C.ni]);
  }
}

// Cloud base and ice forcing (:4372-4512), one column for a thread.
extern "C" __global__ void fsbm_forcing_f32(FSBM_CELL_ARGS) {
  FSBM_THREAD;
  typedef float R;
  const FsbmCells C(dims, tp, ikr, ap, work);
  if (gid >= C.nx * C.ny) return;
  const FsbmFlags F = fsbm_fixed_flags();
  const State<R>& S = C.S;
  const int ic = gid % C.nx, jc = gid / C.nx, i = dims[12] + ic, j = dims[14] + jc, nz = C.nz;
  const long sk = C.sk, o1 = C.at(ic, 0, jc);
  R *supice = C.tail + 2 * (long)gid * (nz + 2), *dzz = supice + nz + 2;
  const R dxhucm = RL(100.) * dx, dyhucm = RL(100.) * dy, dtcond = dt / (R)3;
  kz[gid] = fsbm_cloud_base<R>(&C.t_new[o1], &S.qv[o1], &C.pcgs[o1], &C.zcgs[o1], &S.w[o1], sk, nz, F.cloud_base_first_level);
  fsbm_supice_column<R>(&C.t_old[o1], &C.qvo[o1], &C.pcgs[o1], &C.zcgs[o1], sk, nz, supice, dzz);
  for (int k = 1; k <= nz; ++k) {
    const long o = o1 + (k - 1) * sk;
    const R w_own = (k < nz) ? RL(50.) * (S.w[o] + S.w[o + sk]) : (R)100 * S.w[o];
    auto nb = [&](int di, int dj) {
      const long q = o + di + dj * C.sj;
      FsbmNbr<R> r = {C.t_old[q], C.qvo[q], C.pcgs[q], S.u[q], S.v[q]};
      return r;
    };
    C.dsupice[o] = fsbm_dsupice_point<R>(nb, k, nz, i == 1, i == dims[1] - 1, j == 1, j == dims[3] - 1, supice, dzz, w_own,
                                         dxhucm, dyhucm, dtcond, F.dsupice_wind_own_point);
  }
  tally[17 * (long)gid + 16] = kz[gid];
}

// The cells that collide, each as one word: which spectra it has and their first and last filled bins above, its number below.
// In the order of these words cells that walk the same pairs stand beside each other.  The launches take the list from its end, the cells
// with the most bins first: started last, a few of them would run on while the rest of the card stands idle.
#define FSBM_LIST_CELL_BITS 27
// The first bit of a word: a cell that needed the 64-bit collisions a short while ago (doubt, a byte for each cell that outlives the call).
// Its words depend on the last digits of a drop bin the collisions use up, and mostly do so again. A guess: it moves the work, no result.
#define FSBM_DOUBT_CALLS 4
extern "C" __global__ void fsbm_collide_key_f32(FSBM_CELL_ARGS, int* listed, const signed char* doubt) {
  FSBM_THREAD;
  typedef float R;
  const FsbmCells C(dims, tp, ikr, ap, work);
  if (gid >= C.nx * C.ny * C.nz || (stage[gid] & 3) != 2) return;      // a cell that failed has no such bits
  const long o = C.cell(gid);
  const float* b = C.bins(o);
  const float* grid[3] = {C.T.xl, C.T.xs, C.T.xh};
  int lo[3], hi[3];
  for (int q = 0; q < 3; ++q) {
    lo[q] = 34; hi[q] = 0;
    for (int kr = 1; kr <= FSBM_NKR; ++kr) {
      const R x = grid[q][kr - 1];
      if (b[(q * FSBM_NKR + kr - 1) * C.n] * RL(3.) * x * x * RL(1.e3) > 1.0e-13f) { hi[q] = kr; if (lo[q] == 34) lo[q] = kr; }
    }
  }
  const bool cold = hold[2 * (long)gid] <= (double)RL(273.15);
  unsigned long long w = (cold ? 1 : 0) | (hi[0] ? 2 : 0) | (hi[1] ? 4 : 0) | (hi[2] ? 8 : 0) | (hi[0] > FSBM_KRMIN_BREAKUP ? 16 : 0);
  const bool wide = doubt[gid] > 0;
  if (wide) w |= 32;
  w = w << 5 | lo[0] >> 1; w = w << 6 | hi[0]; w = w << 6 | hi[1]; w = w << 6 | hi[2]; w = w << 4 | lo[1] >> 2; w = w << 4 | lo[2] >> 2;
  if (wide) atomicAdd(listed + 1, 1);
  list[atomicAdd(listed, 1)] = w << FSBM_LIST_CELL_BITS | (unsigned)gid;
}

// The collisions in pairs of 32-bit numbers with a bound on their error (fast_sbm_sure.cuh).  A cell whose 32-bit words the bound settles is
// done and its word in the list becomes all ones; the others keep theirs for fsbm_collide_f32, and listed counts them.
// 96 registers a thread: with all it asks for, too few groups fit on the card at once.
extern "C" __global__ __maxnreg__(96) void fsbm_collide_sure_f32(FSBM_CELL_ARGS, const FsbmSure* sure, int* listed, signed char* doubt) {
  FSBM_THREAD;
  if (gid >= count) return;
  const FsbmCells C(dims, tp, ikr, ap, work);
  const int at = count - 1 - gid, c = (int)(list[at] & ((1ull << FSBM_LIST_CELL_BITS) - 1));
  const long o = C.cell(c);
  double tt = hold[2 * (long)c];
  if (fsbm_sure_cell(C.T, *fixed, *sure, C.bins(o), C.n, tt, C.pcgs[o], C.rhocgs[o], dt)) {
    stage[c] |= FSBM_DID_COLLIDE;
    C.t_new[o] = (float)tt;
    C.S.qv[o] = (float)hold[2 * (long)c + 1];
    list[at] = ~0ull;
  } else {
    atomicAdd(listed, 1);
    doubt[c] = FSBM_DOUBT_CALLS + 1;
    stage[c] |= FSBM_OPEN;
  }
}

// 96 registers: the cells known beforehand run beside the 32-bit pairs and must leave them room on the card.
extern "C" __global__ __maxnreg__(96) void fsbm_collide_f32(FSBM_CELL_ARGS, signed char* doubt) {
  FSBM_THREAD;
  if (gid >= count) return;
  const FsbmCells C(dims, tp, ikr, ap, work);
  const int at = count - 1 - gid, c = (int)(list[at] & ((1ull << FSBM_LIST_CELL_BITS) - 1));
  const long o = C.cell(c);
  double tt = hold[2 * (long)c], rime = 0.0;
  if (doubt[c] > 0) --doubt[c];
  const int e = fsbm_collide_cell(C.T, *fixed, C.bins(o), C.n, tt, C.pcgs[o], C.rhocgs[o], dt, &rime);
  if (e) { stage[c] = FSBM_FAILED(e); return; }
  stage[c] |= FSBM_DID_COLLIDE;
  C.t_new[o] = (float)tt;
  C.S.qv[o] = (float)hold[2 * (long)c + 1];
  if (masses) masses[FSBM_CELL_MASSES * (long)c + 9] = rime;
}

// Freezing, melting and the breakup of single drops: fsbm_point behind its collisions, with freez, j_w_melt and spont_rain_breakup
// written for hail.  An empty bin freezes nothing and only the largest drops break by themselves (ikr_spon_break); the exponent of
// freezing does not depend on the bin (bfreezmy = bfreezmax) and melting has two rates.  A cell reads its drops, and of snow and hail only
// the bins that gain or lose; the negative zero of an untouched one, which the scheme turns into zero here, is turned by the fall.
__device__ __noinline__ void fsbm_finish_cell(const FsbmTab<float>& T, float* bins, long sn, float& t_new, float rhocgs, float dt,
                                              int& stage, double* mass) {
  typedef float R;
  const R col = FSBM_COL;
  const R afreezmy = RL(0.3333E-04), bfreezmy = RL(0.6600E00), fusion = RL(334.);
  R *snow = bins + (FSBM_OFF_SNOW - 1) * sn, *hail = bins + (FSBM_OFF_DENSE - 1) * sn;
  R ff1[FSBM_NKR + 1], ice[FSBM_NKR + 1];      // the drops, and what of each bin freezes: to snow's bin (as a plate) or hail's
  R f1_max = RL(0.);
  int plates = 0, frozen = 0;                  // the bins up to this one freeze to plates, up to that one anything froze
  for (int kr = 1; kr <= FSBM_NKR; ++kr) { ff1[kr] = bins[(FSBM_OFF_DROP + kr - 1) * sn]; ice[kr] = RL(0.0); }
  // D14 corrected: every drop at or below -38 C freezes, in any saturation
  if ((double)t_new - 273.15 <= -38.0) {
    double sum_ice = 0.0, col3 = 3.0 * (double)col, rori = 1.0 / (double)rhocgs;
    for (int kr = 1; kr <= FSBM_NKR; ++kr) {
      if (!(ff1[kr] > (R)0)) continue;
      double xl = (double)T.xl[kr - 1];
      ice[kr] = ff1[kr];
      sum_ice = sum_ice + col3 * xl * xl * (double)ff1[kr];
      ff1[kr] = RL(0.0);
      frozen = kr;
    }
    plates = FSBM_NKR;
    if (sum_ice > 0.0) {
      t_new = (R)((double)t_new + 334.0 * sum_ice * rori);
      stage |= FSBM_DID_FREEZE_ALL;
      mass[0] = sum_ice;
    }
  }
  if (t_new < RL(273.15)) {      // freez
    stage |= FSBM_DID_FREEZE;
    const R del_t = t_new - RL(273.15);
    for (int kr = 1; kr <= FSBM_NKR; ++kr) f1_max = fmax2(f1_max, ff1[kr]);
    if (f1_max != (R)0) {      // then nothing froze above: that takes every drop
      R sum_ice = RL(0.);
      const R pf_1 = afreezmy * fx_exp(-bfreezmy * del_t);
      for (int kr = 1; kr <= FSBM_NKR; ++kr) {
        if (ff1[kr] == (R)0) continue;
        const R xl = T.xl[kr - 1], pf = xl * pf_1, ykk = fx_exp(-pf * dt), yk2 = ff1[kr] * (RL(1.) - ykk);
        ff1[kr] = ff1[kr] * ykk;
        ice[kr] = yk2;
        frozen = kr;
        sum_ice = sum_ice + yk2 * RL(3.) * xl * xl * col;
      }
      plates = FSBM_KRFREEZ;
      t_new = t_new + fusion * sum_ice / rhocgs;
      mass[1] = (double)(sum_ice / rhocgs);
    }
  }
  if (t_new > RL(273.15)) {      // j_w_melt
    stage |= FSBM_DID_MELT;
    const R mid = fx_exp(-(RL(0.5) / RL(50.) * dt)), big = fx_exp(-(RL(0.683) / RL(120.) * dt));
    R sum_ice = RL(0.);
    bool any = false;
    for (int kr = 1; kr <= FSBM_NKR; ++kr) {
      // what of a bin stays ice: nothing of the small ones, more of the larger, by family
      const R stay2 = kr <= 12 ? RL(0.) : (kr < 20 ? mid : big), stay3 = kr <= 14 ? RL(0.) : (kr < 22 ? mid : big),
              stay5 = kr <= 13 ? RL(0.) : (kr < 23 ? mid : big);
      const R f2 = kr <= plates ? ice[kr] : RL(0.0), f3 = snow[kr * sn], f5 = hail[kr * sn] + (kr <= plates ? RL(0.0) : ice[kr]);
      if (f2 == (R)0 && f3 == (R)0 && f5 == (R)0) continue;
      any = true;
      // rounded as in j_w_melt: plates and snow one by one, the hail's product with the sum
      R arg_m = __fmul_rn(f2, RL(1.) - stay2);
      arg_m = __fadd_rn(arg_m, __fmul_rn(f3, RL(1.) - stay3));
      arg_m = fmaf(f5, RL(1.) - stay5, arg_m);
      snow[kr * sn] = __fadd_rn(__fmul_rn(f3, stay3), __fmul_rn(f2, stay2));
      hail[kr * sn] = f5 * stay5 + RL(0.);
      ff1[kr] = ff1[kr] + arg_m;
      const R xl = T.xl[kr - 1];
      sum_ice = sum_ice + arg_m * RL(3.) * xl * xl * col;
    }
    frozen = 0;
    if (any) {
      for (int kr = 1; kr <= FSBM_NKR; ++kr) ff1[kr] = ff1[kr] + RL(0.);
      t_new = t_new - fusion * sum_ice / rhocgs;
      mass[2] = (double)(sum_ice / rhocgs);
    }
  }
  for (int kr = 1; kr <= frozen; ++kr) {
    if (ice[kr] == (R)0) continue;
    R& c = (kr <= plates ? snow : hail)[kr * sn];
    c = c + ice[kr];
  }
  R s = RL(0.);
  for (int kr = 1; kr <= FSBM_NKR; ++kr) s = s + ff1[kr];
  if ((double)s > 43.0 * 1.0e-30) {
    stage |= FSBM_DID_BREAK;
    bool large = false;
    for (int kr = T.ikr_spon_break; kr <= FSBM_NKR; ++kr) large |= ff1[kr] > (R)0;
    if (large) {      // else spont_rain_breakup returns, or gives back what it got
      // Bin by bin instead of five arrays of 64 bits: each bin takes what the large ones above it shed, in the same order.
      const double c3 = 3.0 * (double)RL(0.23105);      // COL of spont_rain_breakup
      const int first = T.ikr_spon_break;
      double shed[FSBM_NKR + 1], kept[FSBM_NKR + 1];     // filled from `first` on: the last bin alone, with these tables
      int last = FSBM_NKR;
      while (!(ff1[last] > (R)0)) --last;
      for (int kr = first; kr <= last; ++kr) {
        const double before = c3 * (double)T.xl[kr - 1] * (double)ff1[kr];
        kept[kr] = fx_exp(-(T.prob[kr - 1] * (double)dt)) * before;
        shed[kr] = before - kept[kr];
      }
      for (int i = 1; i <= last; ++i) {
        const double x = (double)T.xl[i - 1], dm = c3 * x;
        double a = i < first ? dm * (double)ff1[i] : kept[i];
        for (int j = max(first, i + 1); j <= last; ++j) a = a + shed[j] * T2(T.gain_var_new, j, i, FSBM_NKR) * x;
        ff1[i] = (R)(a / dm);
      }
    }
  }
  // Snow breakup (:4836-4845) never runs on the 33-bin grid: KR_SNOW_MAX = 35.
  for (int kr = 1; kr <= FSBM_NKR; ++kr) bins[(FSBM_OFF_DROP + kr - 1) * sn] = ff1[kr];
}

__device__ __forceinline__ void fsbm_finish_at(const FsbmCells& C, int gid, int st, float dt, int* stage, double* masses) {
  const long o = C.cell(gid);
  double mass[3] = {0.0, 0.0, 0.0};
  fsbm_finish_cell(C.T, C.bins(o), C.n, C.t_new[o], C.rhocgs[o], dt, st, mass);
  stage[gid] = st;
  C.S.th[o] = C.t_new[o] / C.S.pii[o];
  C.pcgs[o] = (float)fx_sqrt(1.0e6 / (double)C.pcgs[o]);      // from here on the fall speeds' factor of the level (falflux_column)
  if (masses) for (int q = 0; q < 3; ++q) masses[FSBM_CELL_MASSES * (long)gid + 10 + q] = mass[q];
}

extern "C" __global__ void fsbm_finish_f32(FSBM_CELL_ARGS) {
  FSBM_THREAD;
  const FsbmCells C(dims, tp, ikr, ap, work);
  if (gid >= C.nx * C.ny * C.nz) return;
  const int st = stage[gid];
  if (!(st >> 15)) fsbm_finish_at(C, gid, st, dt, stage, masses);      // neither failed nor FSBM_OPEN
}

// The cells whose collisions ran in 64 bits beside fsbm_finish_f32: the first of the list.
extern "C" __global__ void fsbm_finish_open_f32(FSBM_CELL_ARGS) {
  FSBM_THREAD;
  if (gid >= count) return;
  const FsbmCells C(dims, tp, ikr, ap, work);
  const int c = (int)(list[gid] & ((1ull << FSBM_LIST_CELL_BITS) - 1)), st = stage[c];
  if (!(st >> 16)) fsbm_finish_at(C, c, st & ~FSBM_OPEN, dt, stage, masses);
}

// What a bin of a column lost through the ground, in the unit of the surface sums (:5056-5121): 99 floats for a column, in hold,
// which nobody reads after the finishing part.
#define FSBM_GROUND(column, bin) (reinterpret_cast<float*>(hold) + (long)(column) + (long)C.nx * C.ny * (bin))

// The fall (falflux_column, fast_sbm_column.cuh, with the corrected switches): one bin of one column for a thread, in place.
// Above the highest and below the lowest level with anything in it nothing moves; the lowest sinks by one level a small step.
extern "C" __global__ void fsbm_fall_f32(FSBM_CELL_ARGS) {
  FSBM_THREAD;
  typedef float R;
  const FsbmCells C(dims, tp, ikr, ap, work);
  const int nc = C.nx * C.ny, nz = C.nz;
  if (gid >= 99 * nc) return;
  const int column = gid % nc, bin = gid / nc, kr = bin % FSBM_NKR;
  const long o1 = C.at(column % C.nx, 0, column / C.nx), sk = C.sk;
  R* f = C.bins(o1) + bin * C.n;
  const R *rho_phy = C.S.rho + o1, *rho = C.rhocgs + o1, *factor = C.pcgs + o1, *zcgs = C.zcgs + o1, *dz8w = C.S.dz8w + o1;
  int low = nz, top = -1;
  bool falls = false;
  for (int k = 0; k < nz; ++k) {      // over air density (:4904)
    R v = f[k * sk];
    if (__float_as_uint(v) == 0) continue;
    if (v == RL(0.) && bin >= FSBM_NKR) { f[k * sk] = RL(0.); continue; }      // snow and hail: the finishing part leaves it to this one
    v = v / (rho_phy[k * sk] * RL(0.001));
    f[k * sk] = v;
    if (__float_as_uint(v) == 0) continue;
    if (low == nz) low = k;
    top = k;
    falls |= v >= RL(1.E-20);
  }
  double outflow = 0.0;
  if (falls) {
    const R vr = (bin < FSBM_NKR ? C.T.vr1 : (bin < 2 * FSBM_NKR ? C.T.vr3 : C.T.vr5))[kr];
    R tfall = RL(1.E10);
    for (int k = 0; k < nz; ++k) {
      const R vfall = vr * factor[k * sk];
      tfall = fmin2(tfall, zcgs[k * sk] / (vfall + RL(1.E-20)));
    }
    if (tfall >= RL(1.E10)) { status[column] = 5360; return; }      // WRF: bare STOP
    const int nsub = min(20000, (int)(RL(2.0) * dt / tfall)) + 1;      // the bound of gpuwm.core.pass_bound
    const R dtfall = dt / (R)nsub;
    for (int n = 1; n <= nsub; ++n) {
      if (low == 0) outflow += (double)(rho[0] * (vr * factor[0]) * f[0]) * (double)dtfall;
      if (low > 0) --low;
      R f_k = f[low * sk], v_k = vr * factor[low * sk], rho_k = rho[low * sk];
      for (int k = low; k <= top; ++k) {
        R dwflux;
        if (k < nz - 1) {
          const R f_kp = f[(k + 1) * sk], v_kp = vr * factor[(k + 1) * sk], rho_kp = rho[(k + 1) * sk];
          dwflux = -(rho_k * v_k * f_k - rho_kp * v_kp * f_kp) / (rho_k * (dz8w[k * sk] * RL(100.)));
          f[k * sk] = f_k + dwflux * dtfall;
          f_k = f_kp;
          v_k = v_kp;
          rho_k = rho_kp;
        } else {
          dwflux = -(rho_k * v_k * f_k) / (rho_k * (dz8w[k * sk] * RL(100.)));
          f[k * sk] = f_k + dwflux * dtfall;
        }
      }
    }
  }
  for (int k = low; k <= top; ++k) f[k * sk] = f[k * sk] * rho[k * sk];
  const R x = (bin < FSBM_NKR ? C.T.xl : (bin < 2 * FSBM_NKR ? C.T.xs : C.T.xh))[kr], ro = C.T.ro1bl[kr], col = FSBM_COL;
  *FSBM_GROUND(column, bin) = (R)((double)(RL(10.0) * (RL(3.) / ro) * col) * outflow * (double)x * (double)x);
}

// x / d for many x and one d, rounded to nearest as the division is: the product with the reciprocal, corrected once by the remainder
// (true for all 2^46 pairs of fractions, tried one by one on the card).  Where the remainder may not be exact (d beyond 2^-40 to 2^40, x
// beyond 2^-67 to 2^73), and for nothing at all, the division itself.
struct FsbmOver {
  float d, r;
  unsigned odd;
  __device__ __forceinline__ explicit FsbmOver(float v)
      : d(v), r(1.f / v), odd(((__float_as_uint(v) >> 23) & 255) - 87u > 79u ? ~0u : 0u) {}
  __device__ __forceinline__ float operator()(float x) const {
    if (((((__float_as_uint(x) >> 23) & 255) - 60u) | odd) > 140u) return x / d;
    const float q = x * r;
    return fmaf(fmaf(-q, d, x), r, q);
  }
};

// One family of bins: its sums below and from the bin `split` on, and its bins back to mixing ratios, all in one walk; what the D4 and
// D11 clips take is taken back in a second one, for the few cells that have too little of it.
struct FsbmFamily { float q[2], n[2]; bool any; };
__device__ __forceinline__ FsbmFamily fsbm_family(float* bins, long sn, const float* x_of, int split, const FsbmOver& by_rhocgs,
                                                  const FsbmOver& by_rho) {
  typedef float R;
  const R col = FSBM_COL;
  FsbmFamily f = {{RL(0.0), RL(0.0)}, {RL(0.0), RL(0.0)}, false};
  for (int krr = 1; krr <= FSBM_NKR; ++krr) {
    R& c = bins[(krr - 1) * sn];
    const R v = c;
    if (__float_as_uint(v) == 0) continue;      // nothing to add and nothing to turn back
    const R x = x_of[krr - 1], q = by_rhocgs.r * col * v * x * x, n = by_rhocgs(col * v * x * RL(3.0));
    const int side = krr >= split;
    f.q[side] = f.q[side] + q * RL(3.0);
    f.n[side] = f.n[side] + n * RL(1000.0);
    f.any = true;
    c = by_rho(v) * col * x * x * RL(3.0);
  }
  return f;
}
__device__ __forceinline__ void fsbm_clip(float* bins, long sn, double& clipped) {
  for (int krr = 1; krr <= FSBM_NKR; ++krr) { clipped += (double)bins[(krr - 1) * sn]; bins[(krr - 1) * sn] = 0.f; }
}

// The bulk sums of a cell (:4964-5052), its bins back to mixing ratios (:5276-5319), and the old temperature and vapour of the next call.
extern "C" __global__ __maxnreg__(96) void fsbm_sums_f32(FSBM_CELL_ARGS) {
  FSBM_THREAD;
  typedef float R;
  const FsbmCells C(dims, tp, ikr, ap, work);
  if (gid >= C.nx * C.ny * C.nz) return;
  const State<R>& S = C.S;
  const FsbmTab<R>& T = C.T;
  const long o = C.cell(gid), sn = C.n;
  R *chem = C.bins(o), *drops = chem + FSBM_OFF_DROP * sn, *snow = chem + FSBM_OFF_SNOW * sn, *hail = chem + FSBM_OFF_DENSE * sn;
  const R col = FSBM_COL, rhocgs = C.rhocgs[o], rho = S.rho[o] * RL(0.001);
  const FsbmOver by_rhocgs(rhocgs), by_rho(rho);
  const FsbmFamily d = fsbm_family(drops, sn, T.xl, FSBM_KRDROP, by_rhocgs, by_rho), s = fsbm_family(snow, sn, T.xs, FSBM_KRICE + 1, by_rhocgs, by_rho),
                   h = fsbm_family(hail, sn, T.xh, FSBM_NKR + 1, by_rhocgs, by_rho);
  R qna = RL(0.0);
  for (int krr = 1; krr <= FSBM_NKR_AERO; ++krr) {
    R& c = chem[(FSBM_OFF_AERO + krr - 1) * sn];
    const R v = c;
    qna = qna + by_rhocgs(col * v) * RL(1000.0);
    c = by_rho(v) * RL(1000.0);
  }
  const R qc = d.q[0], qr = d.q[1], qi = s.q[0], qs = s.q[1], qg = h.q[0];
  S.qc[o] = qc; S.qr[o] = qr; S.qi[o] = qi; S.qs[o] = qs; S.qg[o] = qg;
  S.qnc[o] = d.n[0]; S.qnr[o] = d.n[1]; S.qni[o] = s.n[0]; S.qns[o] = s.n[1]; S.qng[o] = h.n[0]; S.qna[o] = qna;
  double clipped = 0.0;
  if (d.any && qc + qr < RL(1.e-13)) fsbm_clip(drops, sn, clipped);
  if (s.any && qi + qs < RL(1.e-13)) fsbm_clip(snow, sn, clipped);
  if (h.any && qg < RL(1.e-13)) fsbm_clip(hail, sn, clipped);
  S.th_old[o] = S.th[o];
  S.qv_old[o] = S.qv[o];
  if (masses) masses[FSBM_CELL_MASSES * (long)gid + 13] = clipped;
}

// Rain, snow and hail at the ground (:5056-5121), the column's failure line and its tallies.
extern "C" __global__ void fsbm_ground_f32(FSBM_CELL_ARGS) {
  FSBM_THREAD;
  typedef float R;
  const FsbmCells C(dims, tp, ikr, ap, work);
  if (gid >= C.nx * C.ny) return;
  const State<R>& S = C.S;
  const int ic = gid % C.nx, jc = gid / C.nx, nz = C.nz;
  const long o1 = C.at(ic, 0, jc), o2 = (long)(ic + C.i0) + (long)(jc + C.j0) * C.ni;
  double* out = tally + 17 * (long)gid;
  int seen[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  double clip = 0.0;
  for (int k = 0; k < nz; ++k) {
    const int c = ic + C.nx * (k + nz * jc), st = stage[c];
    if (st >> 16) { status[gid] = st >> 16; return; }      // the lowest cell that failed is the one the column's walk stopped at
    for (int q = 0; q < 3; ++q) seen[q] += (st >> (4 + 4 * q)) & 3;
    seen[3] += (st & FSBM_DID_COLLIDE) != 0; seen[4] += (st & FSBM_DID_FREEZE) != 0; seen[5] += (st & FSBM_DID_MELT) != 0;
    seen[6] += (st & FSBM_DID_BREAK) != 0; seen[7] += (st & FSBM_DID_FREEZE_ALL) != 0;
    if (masses) {      // in the order of the column's walk
      const double* m = masses + FSBM_CELL_MASSES * (long)c;
      for (int q = 0; q < 3; ++q) { out[1] += m[3 * q]; out[2] += m[3 * q + 1]; out[3] += m[3 * q + 2]; }
      out[6] += m[9]; out[7] = fma(m[10], 1.0 / (double)C.rhocgs[o1 + k * C.sk], out[7]); out[4] += m[11]; out[5] += m[12];
      clip += m[13];
    }
  }
  out[0] += clip;
  for (int q = 0; q < 8; ++q) out[8 + q] = seen[q];
  R rain = S.rainnc[o2], rainncv = RL(0.0), total[3] = {RL(0.0), S.snownc[o2], S.graupelnc[o2]}, part[3] = {RL(0.0), RL(0.0), RL(0.0)};
  for (int bin = 0; bin < 99; ++bin) {
    const R term = *FSBM_GROUND(gid, bin);
    const int q = bin / FSBM_NKR;
    rain = rain + term; rainncv = rainncv + term;
    total[q] = total[q] + term; part[q] = part[q] + term;
  }
  S.rainnc[o2] = rain; S.rainncv[o2] = rainncv;
  S.snownc[o2] = total[1]; S.snowncv[o2] = part[1];
  S.graupelnc[o2] = total[2]; S.graupelncv[o2] = part[2];
}

#endif  // WOOF_FAST_SBM_CELLS_CUH
