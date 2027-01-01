#ifndef WOOF_FAST_SBM_NUCL_FAST_CUH
#define WOOF_FAST_SBM_NUCL_FAST_CUH

struct NuclTab {
  double col, col3, four_b, radius[44], log_r[44], log_min;
  double x2[34], freeze_weight[34], xl[9], dx[9], rx[9], xi[4], ice_dx[4], sup_den[44];
  float sup_rden[44];
  int ok;
};

__device__ void nucl_tables_build(const FsbmTab<float>& T, NuclTab& N) {
  N.ok = 0;
#ifdef FSBM_COL
  using R = float;
  const float col = (float)FSBM_COL;
#else
  const float col = 0.23105f;
#endif
  if (!(col > 0) || !isfinite(col)) return;
  N.col = cond_f2d(col);
  N.col3 = 3.0 * N.col;
  double bkoe = (double)(3.0f * 4.3f / 115.0f);
  bkoe = bkoe * (4.0 / 3.0) * 3.141593 * (double)1.79f;
  N.four_b = 4.0 / bkoe;
  N.sup_den[1] = 0; N.sup_rden[1] = 0;
#pragma unroll 1
  for (int k = 1; k <= 43; ++k) {
    float r = T.rccn[k-1];
    if (!(r > 0) || !isfinite(r) || (k > 1 && r <= T.rccn[k-2])) return;
    N.radius[k] = cond_f2d(r);
    N.log_r[k] = grow_log(N.radius[k]);
    N.sup_den[k] = 27.0 * grow_pow(N.radius[k], 3.0) * bkoe;
    N.sup_rden[k] = (float)(1.0 / N.sup_den[k]);
    if (!(N.sup_rden[k] > 0) || !isfinite(N.sup_rden[k])) return;
  }
  N.log_min = grow_log(N.radius[1] / 10000.0);
#pragma unroll 1
  for (int k = 1; k <= 33; ++k) {
    if (!(T.xl[k-1] > 0) || !isfinite(T.xl[k-1])) return;
    double x = cond_f2d(T.xl[k-1]);
    N.x2[k] = x * x;
    N.freeze_weight[k] = N.col3 * x * x;
    if (k <= 8) {
      N.xl[k] = x;
      N.dx[k] = N.col3 * x;
      N.rx[k] = __ddiv_rn(1.0, N.dx[k]);
      if ((__double_as_longlong(N.rx[k]) & 0xfffffffffffffLL) == 0xfffffffffffffLL) return;
    }
    for (int h = 1; h <= 3; ++h) {
      float xi = T2(T.xi, k, h, 33);
      if (!isfinite(xi)) return;
      if (k == 1) {
        if (!(xi > 0)) return;
        N.xi[h] = cond_f2d(xi);
        N.ice_dx[h] = 3.0 * N.xi[h] * N.col;
      }
    }
  }
  N.ok = 1;
}

#ifdef NUCL_SUM_FMA
#define NUCL_SUM(s, a, b) __fma_rn((a), (b), (s))
#else
#define NUCL_SUM(s, a, b) __dadd_rn((s), __dmul_rn((a), (b)))
#endif

// Save the temperature and vapour pressure for the last water saturation update.
__device__ __forceinline__ bool nucl_saturation(double t, double q, float pp, float& ts,
                                               double& ew, double& s2) {
  ts = (float)t;
  if (!(ts > 0) || !isfinite(ts)) return false;
  double es2n = grow_svp(ts, 1);
  ew = q * cond_f2d(pp) / (0.622 + 0.378 * q);
  s2 = ew / es2n - 1.0;
  return isfinite(s2);
}

// Activation at a cloud base: water_nucleation with cloud_base_super, whose critical radius follows the spectrum and so is found again
// for every bin. What does not follow it (the coefficients of the ascent) is worked out once, and the first bin whose peak supersaturation
// pl is below pr is looked for in float32; only the two values that enter the radius, and any too close to call, are summed in float64.
// g: the aerosol, float64 and changed in place. 1: not handled.
__device__ __noinline__ int nucl_at_base(const NuclTab& N, double* g, int top, double tt, double pp, double win, double* drop, int& bottom) {
  double akoe, bkoe, c3;
  supmax_coeff<float>(akoe, bkoe, c3, pp, tt, 1.79f, 3, 115.0f);
  const double pr = c3 * grow_pow(win, 0.75), num = 4.0 * grow_pow(akoe, 3.0);
  const float p2 = (float)(pr * pr), numf = (float)num;
  if (!(p2 > 1e-30f) || !isfinite(p2) || !(numf > 1e-30f) || !isfinite(numf)) return 1;
  float above[45];
#pragma unroll 1
  for (int k = top; k >= 1; --k) {
    above[top + 1] = 0;      // a bin above k that was taken in part still counts
#pragma unroll 1
    for (int n = top; n >= 2; --n) above[n] = above[n + 1] + (float)N.col * (float)g[n];
    auto peak = [&](int n) {
      if (n < 2 || n > top) return 0.0;
      double sum = 0.0;
      for (int m = n; m <= top; ++m) sum = __fma_rn(N.col, g[m], sum);
      return __dmul_rn(fx_sqrt(num / N.sup_den[n]), fx_sqrt(sum));      // rounded before the difference from pr
    };
    int nn = 2;
    double at = -1.0;
    for (; nn <= top; ++nn) {
      const float q = numf * N.sup_rden[nn] * above[nn];
      if (q < p2 * 0.9999f) break;
      if (q <= p2 * 1.0001f && (at = peak(nn)) <= pr) break;
      at = -1.0;
    }
    if (nn > 43) return 1;
    if (at < 0.0) at = peak(nn);
    const double dl1 = fabs_(peak(nn - 1) - pr), dl2 = fabs_(at - pr);
    const double r = N.radius[nn - 1] * grow_exp(N.col * dl1 / (dl1 + dl2));
    if (!(r > 0.0) || !isfinite(r)) return 1;
    if (r >= N.radius[k]) break;
    bottom = k;
    double conc;
    if (k == 2 || (k > 2 && r > N.radius[k - 1])) {
      const double lr = grow_log(r);
      if (k > 2) {
        const double dln1 = lr - N.log_r[k - 1], dln2 = N.col - dln1;
        conc = dln2 * g[k];
        g[k] = g[k] * dln1 / N.col;
      } else {
        const double dln1 = lr - N.log_min, dln2 = N.log_r[1] - lr;
        conc = dln2 * g[k];
        g[k] = g[k] * dln1 / (dln1 + dln2);
      }
    } else { conc = N.col * g[k]; g[k] = 0.0; }
    const int j = k <= 36 ? 1 : k - 35;
    drop[j] = __dadd_rn(drop[j], conc);
  }
  return 0;
}

// stage[c] while the rounds run: bits 0-1 its pass, 2 drops, 3 snow, 6 dense ice in the cell; 4-5, 8-9, 12-13 passes done, as at the end.
#define GROW_DROP 4
#define GROW_SNOW 8
#define GROW_DENSE 64
#define GROW_DONE 0x3330
#define GROW_TOP 16               // bits 16-21: the highest aerosol bin above zero, 0: none; 63: a bin is not a number
#define GROW_SIGN (1 << 22)      // a bin of drops or snow may hold a negative zero

// Drops, snow and aerosol of one cell in the packed field.
struct NuclBins {
  float* b; long n;
  __device__ __forceinline__ float& drop(int k) const { return b[(FSBM_OFF_DROP + k - 1) * n]; }
  __device__ __forceinline__ float& snow(int k) const { return b[(FSBM_OFF_SNOW + k - 1) * n]; }
  __device__ __forceinline__ float& aero(int k) const { return b[(FSBM_OFF_AERO + k - 1) * n]; }
};

// 0: done. 1: not handled, nothing written. base: the cell is a cloud base, win its ascent. top: its highest aerosol bin above
// zero (above 43: not for this form). Only bins that change, and those a changed sum runs over, are read and written: the cells that nucleate lie scattered, and each
// bin of each of them is a piece of memory of its own. st: which species are there.
__device__ int nucl_fast(const NuclTab& N, const NuclBins& B, int& top, int& st, double& tt, double& qq, float ror, float pp,
                         double& sup1, double& sup2, float sup2_old, float dsupice, bool base, float win) {
  if (!N.ok || top > 43 || !(ror > 0) || !isfinite(ror) || !(pp > 0) || !isfinite(pp) ||
      !(tt > 0) || !isfinite(tt) || !isfinite(qq) || !isfinite(sup1) || !isfinite(sup2) ||
      !isfinite(sup2_old) || !isfinite(dsupice)) return 1;
  int lo = 34, hi = 0;
  float psi1[34];
  double t = tt, q = qq, s1 = sup1, s2 = sup2, tpc = t - 273.15;
  bool water = s1 > 0.0 && tpc > -80.0, freeze = water && tpc <= -38.0;
  double drop[9] = {}, g[44];
  bool odd = false;
  float out[9], rest = 0;
  int bottom = 44, part = 0;
  unsigned changed = 0;
  if (water && top && base) {
    for (int k = 1; k <= top; ++k) {
      const float f = B.aero(k);
      odd |= f < 0 || !isfinite(f);
      g[k] = f != 0 ? cond_f2d(f) : (double)f;      // cond_f2d drops the sign of a zero, the old text keeps it
    }
    if (odd || nucl_at_base(N, g, top, t, cond_f2d(pp), cond_f2d(win), drop, bottom)) return 1;
  } else if (water && top) {
    double akoe = 3.3e-05 / t, arg = N.four_b / s1 / s1;
    if (!(arg > 0.0) || !isfinite(arg)) return 1;
    double r = (akoe / 3.0) * grow_pow(arg, 1.0 / 3.0);
    if (!(r > 0.0) || !isfinite(r)) return 1;
    long long bits = __double_as_longlong(r);
    // Stop if r reaches the current radius. For k > 2, split only when
    // r exceeds the previous radius. Equality there takes all of k.
    // The search stops at 1, so bin 2 always splits if visited.
    // Below the first radius, bin 1 is then taken whole, even if top is 1.
    for (int k = top; (k >= 1) & (bits < __double_as_longlong(N.radius[k])); --k) {      // one condition: one way out
      bottom = k;
      const float f = B.aero(k);
      if (f < 0 || !isfinite(f)) return 1;
      double width = N.col;
      if (k == 2 || (k > 2 && bits > __double_as_longlong(N.radius[k-1]))) {
        part = k;
        if (f == 0) {
          // Only bin 2 can have a negative retained fraction.
          rest = k == 2 && grow_log(r) < N.log_min ? -f : f;
          continue;
        }
        double lr = grow_log(r);
        double dln1 = lr - (k == 2 ? N.log_min : N.log_r[k-1]);
        width = k == 2 ? N.log_r[1] - lr : N.col - dln1;
        rest = (float)(cond_f2d(f) * dln1 / (k == 2 ? dln1 + width : N.col));
        if (!isfinite(rest)) return 1;
      } else if (f == 0) continue;
      int j = k <= 36 ? 1 : k - 35;
      drop[j] = NUCL_SUM(drop[j], width, cond_f2d(f));
    }
  }
  if (water && top) {
    // A negative partial width can cancel other bins in the original sum.
    bool negative = false;
    for (int k = 1; k <= 8; ++k) {
      long long word = __double_as_longlong(drop[k]);
      if (!word) continue;
      negative |= word < 0;
      changed |= 1u << k;
    }
    if (negative) {
      double sum = 0.0;
      for (int k = 1; k <= 8; ++k) sum = sum + drop[k];
      if (!(sum > 0.0)) changed = 0;
    }
  }

  double rori = 1.0 / cond_f2d(ror), ew = 0.0, sum_ice = 0.0;
  float ts = 0;
  if (changed || freeze) {
#pragma unroll 1
    for (int k = 1; k <= 33; ++k) {
      psi1[k] = B.drop(k);
      odd |= psi1[k] < 0 || !isfinite(psi1[k]);
    }
    if (odd) return 1;
#pragma unroll 1
    for (int k = 1; k <= 33; ++k)
      if (psi1[k] > 0 || (k <= 8 && (changed & (1u << k)))) { if (!hi) lo = k; hi = k; }
    double before = 0.0, after = 0.0;
    for (int k = lo; k <= hi; ++k) {
      bool update = k <= 8 && (changed & (1u << k));
      if (!update && psi1[k] == 0) continue;
      double p = cond_f2d(psi1[k]);
      if (changed && psi1[k] != 0) before = __fma_rn(p, N.x2[k], before);
      if (update) {
        double a = drop[k], rx = N.rx[k], z = __dmul_rn(a, rx);
        double rem = __fma_rn(-z, N.dx[k], a);
        p = p + __fma_rn(rem, rx, z);
        out[k] = (float)p;
        if (!isfinite(out[k])) return 1;
        after = __fma_rn(__dmul_rn(p, N.xl[k]), N.xl[k], after);
      } else if (changed) after = __fma_rn(p, N.x2[k], after);
      if (freeze) sum_ice = __fma_rn(N.freeze_weight[k], p, sum_ice);
    }
    if (changed) {
      before = before * N.col3 * rori;
      if (before < 0.0) before = 0.0;
      after = after * N.col3 * rori;
      if (after < 0.0) after = 0.0;
      double dm = after - before;
      if (dm != 0.0) {
        q = q - dm;
        t = t + 2500.0 * dm;
        if (!nucl_saturation(t, q, pp, ts, ew, s2)) return 1;
      }
    }
    if (freeze) {
      double arg_1 = 334.0 * sum_ice * rori;
      t = t + arg_1;
      if (!isfinite(t) || t - 273.15 >= -37.0) return 1;
    }
  }

  int habit;
  float ice = 0;
  double del2n = 100.0 * s2;
  if (!isfinite(del2n)) return 1;
  tpc = t - 273.15;
  if (tpc < 0.0 && tpc >= -37.0 && del2n > 0.0) {
    double dm = 0.0;
    if (tpc < -5.0) {
      double ff1bn = 1.0e-3 * grow_exp(-0.639 + 0.1296 * (del2n > 59.0 ? 59.0 : del2n)) + 0.0;
      double ds = (s2 - cond_f2d(sup2_old) + cond_f2d(dsupice)) * 100.0;
      if (ds > 59.0) ds = 59.0;
      double delta = ff1bn * 0.1296 * ds;
      if (delta >= ff1bn) delta = ff1bn;
      if (delta > 0.0) {
        if ((tpc <= -8.1 && tpc > -12.7) || (tpc <= -17.8 && tpc > -22.4)) habit = 2;
        else if (tpc > -8.1 || tpc <= -22.4) habit = 1;
        else habit = 3;
        double x = N.xi[habit], addf = delta / N.ice_dx[habit];
        if (N.col3 * addf * x > 10.0) return 1;
        ice = (float)addf;
        if (!isfinite(ice)) return 1;
        double mass = addf * x * x;
        dm = mass * N.col3 * rori;
      }
    }
    q = q - dm;
    t = t + 2834.0 * dm;
    if (!nucl_saturation(t, q, pp, ts, ew, s2)) return 1;
  }
  if (ts != 0) {
    s1 = ew / grow_svp(ts, 0) - 1.0;
    if (!isfinite(s1)) return 1;
  }

  // Everything is checked: write.
  if (bottom <= top) {
#pragma unroll 1
    for (int k = bottom; k <= top; ++k)
      B.aero(k) = base ? (float)g[k] : k == part ? rest : 0.0f;
    // The highest bin that is left: of those taken only the one in part can be, or below them.
    while (top > 0 && !((top < bottom ? B.aero(top) : base ? (float)g[top] : top == part ? rest : 0.0f) > 0)) --top;
  }
  if (freeze) {
    float most = 0;
#pragma unroll 1
    for (int k = 1; k <= 33; ++k) {
      const float v = B.snow(k) + (k <= 8 && (changed & (1u << k)) ? out[k] : psi1[k]);      // the snow has no signed zero any more
      B.snow(k) = v;
      B.drop(k) = 0;
      most = fmaxf(v, most);
    }
    st &= ~(GROW_DROP | GROW_SNOW);
    if (most > 1.E-10f) st |= GROW_SNOW;
  } else if (changed) {
#pragma unroll 1
    for (int k = 1; k <= 8; ++k)
      if (changed & (1u << k)) { B.drop(k) = out[k]; psi1[k] = out[k]; }
    if (st & GROW_SIGN)      // the old text adds to each of these bins, which clears the sign of an empty one
#pragma unroll 1
      for (int k = 1; k <= 8; ++k) if (psi1[k] == 0) B.drop(k) = 0;
    st &= ~GROW_DROP;
#pragma unroll 1
    for (int k = lo; k <= hi; ++k) if (psi1[k] > 0) st |= GROW_DROP;
  }
  if (ice != 0) {
    const float v = B.snow(1) + ice;
    B.snow(1) = v;
    if (v > 1.E-10f) st |= GROW_SNOW;
  }
  tt = t; qq = q; sup1 = s1; sup2 = s2;
  return 0;
}

#undef NUCL_SUM
#endif
