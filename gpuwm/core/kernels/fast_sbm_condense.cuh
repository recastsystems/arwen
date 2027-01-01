// The growth part of the scheme in launches: nucleation and the three condensation passes, each launch only on its own cells.
//
// The statements are those of fsbm_point (fast_sbm_core.cuh) before the collisions. The kernels write the lists themselves: a cell
// stays in its thread as long as its next pass is of the same kind, and then goes into the list of what it needs, for this round where
// that launch is still to come, else for the next. Every round brings a cell one pass further at least, so there are three.
// A condensation launch takes the form in pairs of 32 bit numbers (fast_sbm_condense_fast.cuh). That form gives a result only where every
// rounding is certain to be the one of the 64 bit routine; the other cells (about 1 in 100) go through that routine, unchanged.
//
// Lists: two sets of three. Round r uses the set r & 1 and fills the other one, so a set is read out before it is written again:
//   place 0 (the columns' work words, free once the ice forcing is made) drops from the front, ice from the back; 1 both;
//   2 nucleation from the front, cloud base from the back.
// A cell stands in one of two lists that share a place. The cells left to the 64 bit routine use places that are read out by then: those
// with drops only 2 from the front, with ice only 2 from the back, with both 0 from the front.
#ifndef WOOF_FAST_SBM_CONDENSE_CUH
#define WOOF_FAST_SBM_CONDENSE_CUH

enum { GROW_NUCLEATE, GROW_BASE, GROW_DROPS, GROW_ICE, GROW_BOTH, GROW_LEFT, GROW_UNSURE, GROW_KINDS = GROW_UNSURE + 3 };

#define GROW_ARGS int step, float dt, float dx, float dy, const int* dims, const unsigned long long* tp, int ikr, const int* flags, \
  const unsigned long long* ap, float* work, int* kz, double* tally, int* status, double* hold, int* stage, double* masses, double* sup, \
  int* lists, int* counts, CondTab* pairs, NuclTab* seeds, int round
#define GROW_GIVEN step, dt, dx, dy, dims, tp, ikr, flags, ap, work, kz, tally, status, hold, stage, masses, sup, lists, counts, pairs, seeds, round

struct FsbmGrow : FsbmCells {
  typedef float R;
  double *hold, *sup, *masses; int *stage, *lists, *counts; const int* kz; long cells; float dt; int now;
  __device__ __forceinline__ FsbmGrow(GROW_ARGS) : FsbmCells(dims, tp, ikr, ap, work), hold(hold), sup(sup), masses(masses), stage(stage),
    lists(lists), counts(counts), kz(kz), cells((long)nx * ny * nz), dt(dt), now(round) {}
  __device__ __forceinline__ int* place(int round, int kind, int at) const {
    const int q = kind == GROW_DROPS || kind == GROW_ICE || kind == GROW_UNSURE + 2 ? 0 : kind == GROW_BOTH || kind == GROW_LEFT ? 1 : 2;
    int* p = q ? lists + ((round & 1) * 2 + q - 1) * cells : reinterpret_cast<int*>(tail) + (round & 1) * cells;
    return kind == GROW_ICE || kind == GROW_BASE || kind == GROW_LEFT || kind == GROW_UNSURE + 1 ? p + (cells - 1 - at) : p + at;
  }
  __device__ __forceinline__ void put(int round, int kind, int c) const { *place(round, kind, atomicAdd(counts + round * GROW_KINDS + kind, 1)) = c; }
  __device__ __forceinline__ bool at_base(int c) const { return kz[c % nx + c / nx / nz * nx] == (c / nx) % nz + 1; }

  // Which condensation routine takes the cell: 0 none.
  __device__ __forceinline__ static int kind(double tt, int st) {
    const bool drops = st & GROW_DROP, ice = st & (GROW_SNOW | GROW_DENSE);
    const double tc = tt - (double)RL(273.15);
    if (drops && (tc > (double)RL(-0.187) || !ice)) return GROW_DROPS;
    if (tc < (double)RL(-0.187) && ice) {
      if (!drops) return GROW_ICE;
      if (tt > (double)RL(233.15)) return GROW_BOTH;
    }
    return 0;
  }
  // The length of condensation pass p.
  __device__ __forceinline__ float length(int p) const {
    float dtcond = dt / (float)3, dtnew = RL(0.0);
    for (int q = 1; q <= p; ++q) { dtcond = fmin2(dt - dtnew, dtcond); dtnew = dtnew + dtcond; }
    return dtcond;
  }
  // The supersaturation over ice before the step.
  __device__ __forceinline__ float before(long o) const {
    const R aa2_my = FSBM_AA2_MY, bb2_my = FSBM_BB2_MY;
    double qq = (double)qvo[o];
    if (qq <= (double)RL(0.0)) qq = 1.0e-10;
    const double ew1n = qq * (double)pcgs[o] / ((double)RL(0.622) + (double)RL(0.378) * qq);
    return (float)(ew1n / ((double)aa2_my * grow_exp(-(double)bb2_my / (double)t_old[o])) - (double)RL(1.));
  }
  // The cell has done its passes.
  __device__ __forceinline__ void done(int c, long o, double tt, double qq, int st) const {
    hold[2 * (long)c] = tt; hold[2 * (long)c + 1] = qq;
    st &= GROW_DONE;
    if (tt >= (double)RL(233.15)) st |= 2;
    else { st |= 1; t_new[o] = (float)tt; S.qv[o] = (float)qq; }
    stage[c] = st;
  }
  // Goes on behind the pass st stands in: adds the flow's share of the change and tests the saturation, until a pass has work.
  // Gives what the cell needs there, or -1: it has done its passes.
  __device__ __forceinline__ int next(int c, long o, double& tt, double& qq, double& del1in, double& del2in, int& st) const {
    const R aa1_my = FSBM_AA1_MY, bb1_my = FSBM_BB1_MY, aa2_my = FSBM_AA2_MY, bb2_my = FSBM_BB2_MY;
    int p = st & 3;
    if (p == 3) return -1;
    st &= ~3;
    const double pp = (double)pcgs[o], tt0 = (double)t_old[o], tta = (double)t_new[o];
    double qq0 = (double)qvo[o], qqa = (double)S.qv[o];
    if (qq0 <= (double)RL(0.0)) qq0 = 1.0e-10;
    if (qqa <= 0) qqa = 1.0e-10;
    const int ncond = 3;
    const double del_t = (tta - tt0) / ncond, del_q = (qqa - qq0) / ncond;
    while (p < 3) {
      ++p;
      tt = tt + del_t; qq = qq + del_q;
      const double es1n = (double)aa1_my * grow_exp(-(double)bb1_my / tt);
      const double es2n = (double)aa2_my * grow_exp(-(double)bb2_my / tt);
      const double ew1n = qq * pp / ((double)RL(0.622) + (double)RL(0.378) * qq);
      const double div1 = ew1n / es1n, div2 = ew1n / es2n;
      del1in = div1 - (double)RL(1.0); del2in = div2 - (double)RL(1.0);
      if (div1 > div2 && tt <= 265) return -1;      // no growth by diffusion in this and the later passes
      const bool nucleates = del1in > (double)RL(0.0) || del2in > (double)RL(0.0);
      const int k = !nucleates ? kind(tt, st) : at_base(c) ? GROW_BASE : GROW_NUCLEATE;
      if (nucleates || k) { st |= p; return k; }
    }
    return -1;
  }
  // Leaves the cell in the list of kind k of a round, or done.
  __device__ __forceinline__ void leave(int round, int k, int c, long o, double tt, double qq, double del1in, double del2in, int st) const {
    if (k < 0) { done(c, o, tt, qq, st); return; }
    hold[2 * (long)c] = tt; hold[2 * (long)c + 1] = qq;
    sup[2 * (long)c] = del1in; sup[2 * (long)c + 1] = del2in;
    stage[c] = st;
    put(round, k, c);
  }
  __device__ void open(int c, long o, double tt, double qq, int st) const {
    double del1in = 0, del2in = 0;
    const int k = next(c, o, tt, qq, del1in, del2in, st);
    leave(now + 1, k, c, o, tt, qq, del1in, del2in, st);
  }
};

// A thread without a cell leaves before it reads anything else.
#define GROW_CELL(LISTED) typedef float R; const int gid = blockIdx.x * blockDim.x + threadIdx.x; if (gid >= (LISTED)) return; const FsbmGrow C(GROW_GIVEN)
#define GROW_COUNT(KIND) counts[round * GROW_KINDS + (KIND)]

// Numbers that depend on a bin only, made once on the card.
extern "C" __global__ void fsbm_growth_tables_f32(GROW_ARGS) {
  if (blockIdx.x || threadIdx.x) return;
  const FsbmCells C(dims, tp, ikr, ap, work);
#ifdef WOOF_FAST_SBM_COND_SHORT_CUH      // the numbers of the 32 bit form in the same place
  static_assert(sizeof(CondShort) <= sizeof(CondTab), "the 32 bit numbers need more room");
  static_assert(sizeof(NuclShort) <= 4096 && sizeof(NuclTab) <= 4096, "the 32 bit numbers need more room");
  cond_short_build(C.T, fsbm_fixed_flags().hail, *reinterpret_cast<CondShort*>(pairs));
  nucl_short_build(C.T, *reinterpret_cast<NuclShort*>(seeds));
#else
  cond_tables_build(C.T, fsbm_fixed_flags().hail, *pairs);
  nucl_tables_build(C.T, *seeds);
#endif
}

// Every cell: negative bins to zero, is there cloud work, then its first pass is opened.
extern "C" __global__ void fsbm_growth_open_f32(GROW_ARGS) {
  GROW_CELL((dims[13] - dims[12] + 1) * (dims[15] - dims[14] + 1) * (dims[17] - dims[16] + 1));
  const long o = C.cell(gid);
  R* b = C.bins(o);
  R s1 = RL(0.), s3 = RL(0.), s5 = RL(0.), most3 = RL(0.), most5 = RL(0.);
  int st = 0, top = 0;
#pragma unroll 1
  for (int q = 0; q < 3 * FSBM_NKR + FSBM_NKR_AERO; ++q) {
    R v = b[q * C.n];
    if (v < (R)0.0) { v = RL(0.0); b[q * C.n] = v; }
    if (q < 2 * FSBM_NKR && __float_as_uint(v) == 0x80000000u) st |= GROW_SIGN;
    if (q < FSBM_NKR) { s1 = s1 + v; if (v > (R)0) st |= GROW_DROP; }
    else if (q < 2 * FSBM_NKR) { s3 = s3 + v; most3 = fmax2(v, most3); }
    else if (q < 3 * FSBM_NKR) { s5 = s5 + v; most5 = fmax2(v, most5); }
    else if (v > (R)0) top = q - 3 * FSBM_NKR + 1;
  }
  if (most3 > RL(1.E-10)) st |= GROW_SNOW;
  if (most5 > RL(1.E-10)) st |= GROW_DENSE;
  st |= (isfinite(s1 + s3 + s5) ? top : 63) << GROW_TOP;
  stage[gid] = 0;
  if (masses) for (int q = 0; q < FSBM_CELL_MASSES; ++q) masses[FSBM_CELL_MASSES * (long)gid + q] = 0.0;
  if (!(C.t_old[o] > RL(193.15))) return;
  const R aa1_my = FSBM_AA1_MY, bb1_my = FSBM_BB1_MY, aa2_my = FSBM_AA2_MY, bb2_my = FSBM_BB2_MY;
  double tt = (double)C.t_old[o], qq = (double)C.qvo[o], qqa = (double)C.S.qv[o];
  if (qq <= (double)RL(0.0)) qq = 1.0e-10;
  if (qqa <= 0) qqa = 1.0e-10;
  const double pp = (double)C.pcgs[o], tta = (double)C.t_new[o];
  double es1n = (double)aa1_my * grow_exp(-(double)bb1_my / tt);
  double es2n = (double)aa2_my * grow_exp(-(double)bb2_my / tt);
  double ew1n = qq * pp / ((double)RL(0.622) + (double)RL(0.378) * qq);
  const double div1 = ew1n / es1n, div2 = ew1n / es2n;
  es1n = (double)aa1_my * grow_exp(-(double)bb1_my / tta);
  es2n = (double)aa2_my * grow_exp(-(double)bb2_my / tta);
  ew1n = qqa * pp / ((double)RL(0.622) + (double)RL(0.378) * qqa);
  const double div3 = ew1n / es1n, div4 = ew1n / es2n, del1ad = div3 - (double)RL(1.), del2ad = div4 - (double)RL(1.);
  if (!(del1ad > (double)RL(0.0) || del2ad > (double)RL(0.0) || (s1 + s3 + s5) > RL(1.0e-20))) return;
  if (div1 == div3 || div2 == div4) C.done(gid, o, tt, qq, st);
  else C.open(gid, o, tt, qq, st);
}

// Behind the nucleation: the cell goes to its condensation routine, or to its next pass.
__device__ __forceinline__ void fsbm_seeded(const FsbmGrow& C, int c, long o, double tt, double qq, double del1in, double del2in, int st) {
  const int k = C.kind(tt, st);
  if (k) C.leave(C.now, k, c, o, tt, qq, del1in, del2in, st);
  else C.open(c, o, tt, qq, st);
}

// The k-th cell that nucleates: those away from a cloud base first.
__device__ __forceinline__ int* fsbm_seed(const FsbmGrow& C, int at) {
  const int n = C.counts[C.now * GROW_KINDS + GROW_NUCLEATE];
  return at < n ? C.place(C.now, GROW_NUCLEATE, at) : C.place(C.now, GROW_BASE, at - n);
}

// Drop activation and new crystals. What the short form does not take goes into the list of the next launch, which takes every cell
// when the tallies are wanted.
extern "C" __global__ void fsbm_nucleate_f32(GROW_ARGS) {
  GROW_CELL(masses ? 0 : GROW_COUNT(GROW_NUCLEATE) + GROW_COUNT(GROW_BASE));
  const int c = *fsbm_seed(C, gid);
  const long o = C.cell(c), n = C.n;
  const int k = (c / C.nx) % C.nz + 1;
  int st = stage[c];
  double tt = hold[2 * (long)c], qq = hold[2 * (long)c + 1], del1in = sup[2 * (long)c], del2in = sup[2 * (long)c + 1];
  const NuclBins b = {C.bins(o), n};
  if (st & GROW_SIGN)      // zero is added to every bin of the snow
#pragma unroll 1
    for (int kr = 1; kr <= FSBM_NKR; ++kr) b.snow(kr) = b.snow(kr) + 0.0f;
  bool base = C.at_base(c);
  if (base) {
    R sx = RL(0.);
#pragma unroll 1
    for (int kr = 1; kr <= FSBM_NKR; ++kr) sx = sx + b.drop(kr) * C.T.xl[kr - 1];
    base = FSBM_COL * sx < RL(5.0);
  }
  const R w_stag = (k < C.nz) ? RL(50.) * (C.S.w[o] + C.S.w[o + C.sk]) : (R)100 * C.S.w[o];
  int top = st >> GROW_TOP & 63;
#ifdef WOOF_FAST_SBM_COND_SHORT_CUH
  if (nucl_short(*reinterpret_cast<const NuclShort*>(seeds), b, top,
                 st, tt, qq, C.rhocgs[o], C.pcgs[o], del1in, del2in, C.before(o), C.dsupice[o], base, w_stag)) {
#else
  if (nucl_fast(*seeds, b, top, st, tt, qq, C.rhocgs[o], C.pcgs[o], del1in, del2in, C.before(o), C.dsupice[o], base, w_stag)) {
#endif
    stage[c] = st;
    C.put(round, GROW_LEFT, c);
    return;
  }
  st = (st & ~(63 << GROW_TOP)) | top << GROW_TOP;
  fsbm_seeded(C, c, o, tt, qq, del1in, del2in, st);
}

// The 64 bit routines below keep their arrays in the room (gpuwm/core/fast_sbm_room.py), not on the stack: as many warps as it has
// places for go through a list, each from one group of 32 cells to its next.
#define GROW_THREAD (blockIdx.x * blockDim.x + threadIdx.x)
#define GROW_THREADS (gridDim.x * blockDim.x)

// The nucleation as it stands in fast_sbm_nucl.cuh, for the cells the launch before left.
__device__ __forceinline__ void fsbm_nucleate_slowly(GROW_ARGS, const FsbmGrow& C, int c, LaneRoom room) {
  typedef float R;
  const long o = C.cell(c), n = C.n;
  const int k = (c / C.nx) % C.nz + 1;
  int st = stage[c];
  double tt = hold[2 * (long)c], qq = hold[2 * (long)c + 1], del1in = sup[2 * (long)c], del2in = sup[2 * (long)c + 1];
  R* b = C.bins(o);
  const R col = FSBM_COL;
  Lane<R> ff1in = room.take<R>(FSBM_NKR + 1), fccn = room.take<R>(FSBM_NKR_AERO + 1), ff2in = room.take<R>(FSBM_NKR * FSBM_ICEMAX + 1);
#pragma unroll 1
  for (int kr = 1; kr <= FSBM_NKR; ++kr) {
    ff1in[kr] = b[(FSBM_OFF_DROP + kr - 1) * n];
    for (int ice = 1; ice <= FSBM_ICEMAX; ++ice) A2(ff2in, kr, ice) = RL(0.0);
  }
#pragma unroll 1
  for (int kr = 1; kr <= FSBM_NKR_AERO; ++kr) fccn[kr] = b[(FSBM_OFF_AERO + kr - 1) * n];
  R sx = RL(0.);
#pragma unroll 1
  for (int kr = 1; kr <= FSBM_NKR; ++kr) sx = sx + ff1in[kr] * C.T.xl[kr - 1];
  const int is_this_cloudbase = C.at_base(c) && col * sx < RL(5.0);
  const R w_stag = (k < C.nz) ? RL(50.) * (C.S.w[o] + C.S.w[o + C.sk]) : (R)100 * C.S.w[o];
  FsbmNuclTally nucl = {};
  const int e = lanes::jernucl01_ks<R>(room, ff1in, ff2in, fccn, C.T, tt, qq, C.rhocgs[o], C.pcgs[o], del1in, del2in, col, C.before(o), C.dsupice[o], w_stag,
                                is_this_cloudbase, fsbm_fixed_flags().nucleation_water_sink, masses ? &nucl : 0);
  if (e) { stage[c] = FSBM_FAILED(e); return; }
  if (masses) {
    double* m = masses + FSBM_CELL_MASSES * (long)c + 3 * ((st & 3) - 1);
    m[0] = nucl.drop_mass; m[1] = nucl.homfrz_mass; m[2] = nucl.ice_mass;
  }
  st &= ~(GROW_DROP | GROW_SNOW);
  R most3 = RL(0.);
  int top = 0;
#pragma unroll 1
  for (int kr = 1; kr <= FSBM_NKR; ++kr) {
    b[(FSBM_OFF_DROP + kr - 1) * n] = ff1in[kr];
    if (__float_as_uint(ff1in[kr]) == 0x80000000u) st |= GROW_SIGN;
    if (!isfinite(ff1in[kr])) top = 63;
    if (ff1in[kr] > (R)0) st |= GROW_DROP;
    R v = b[(FSBM_OFF_SNOW + kr - 1) * n];
    for (int ice = 1; ice <= FSBM_ICEMAX; ++ice) v = v + A2(ff2in, kr, ice);
    b[(FSBM_OFF_SNOW + kr - 1) * n] = v;
    most3 = fmax2(v, most3);
  }
#pragma unroll 1
  for (int kr = 1; kr <= FSBM_NKR_AERO; ++kr) {
    b[(FSBM_OFF_AERO + kr - 1) * n] = fccn[kr];
    if (top < 63 && fccn[kr] > (R)0) top = kr;
  }
  st = (st & ~(63 << GROW_TOP)) | top << GROW_TOP;
  if (most3 > RL(1.E-10)) st |= GROW_SNOW;
  fsbm_seeded(C, c, o, tt, qq, del1in, del2in, st);
}
extern "C" __global__ void fsbm_nucleate_left_f32(GROW_ARGS, char* room) {
  typedef float R;
  const FsbmGrow C(GROW_GIVEN);
  const int all = masses ? GROW_COUNT(GROW_NUCLEATE) + GROW_COUNT(GROW_BASE) : GROW_COUNT(GROW_LEFT);
  for (int at = GROW_THREAD; at < all; at += GROW_THREADS)
    fsbm_nucleate_slowly(GROW_GIVEN, C, masses ? *fsbm_seed(C, at) : *C.place(round, GROW_LEFT, at), LaneRoom(room, GROW_THREAD));
}

// Which species a condensation pass leaves, and that it ran.
template <class Bins> __device__ __forceinline__ int fsbm_grown(int st, int kind, const Bins g1, const Bins g3, const Bins g6) {
  typedef float R;
  float most3 = 0, most6 = 0;
  if (g1) st &= ~GROW_DROP;
  if (g3) st &= ~(GROW_SNOW | GROW_DENSE);
#pragma unroll 1
  for (int kr = 1; kr <= FSBM_NKR; ++kr) {
    if (g1 && g1[kr] > 0) st |= GROW_DROP;
    if ((g1 && __float_as_uint(g1[kr]) == 0x80000000u) || (g3 && __float_as_uint(g3[kr]) == 0x80000000u)) st |= GROW_SIGN;
    if (g3) { most3 = fmax2(g3[kr], most3); most6 = fmax2(g6[kr], most6); }
  }
  if (most3 > RL(1.E-10)) st |= GROW_SNOW;
  if (most6 > RL(1.E-10)) st |= GROW_DENSE;
  return st + (kind == GROW_DROPS ? 1 << 4 : kind == GROW_ICE ? 1 << 8 : 1 << 12);
}

// The condensation of the cells with drops only, ice only, or both: pass after pass while the cell stays of that kind.
template <bool WATER, bool ICE> __device__ __forceinline__ void fsbm_condense(GROW_ARGS) {
  const int kind = !ICE ? GROW_DROPS : !WATER ? GROW_ICE : GROW_BOTH;
  GROW_CELL(GROW_COUNT(kind));
  const int c = *C.place(round, kind, gid);
  const long o = C.cell(c), n = C.n;
  R* b = C.bins(o);
  double tt = hold[2 * (long)c], qq = hold[2 * (long)c + 1], del1in = sup[2 * (long)c], del2in = sup[2 * (long)c + 1];
  int st = stage[c], k;
  R f1[WATER ? 36 : 1], f3[ICE ? 36 : 1], f6[ICE ? 36 : 1];
#pragma unroll 1
  for (int kr = 1; kr <= FSBM_NKR; ++kr) {
    if (WATER) f1[kr] = b[(FSBM_OFF_DROP + kr - 1) * n];
    if (ICE) { f3[kr] = b[(FSBM_OFF_SNOW + kr - 1) * n]; f6[kr] = b[(FSBM_OFF_DENSE + kr - 1) * n]; }
  }
  R *g1 = WATER ? f1 : 0, *g3 = ICE ? f3 : 0, *g6 = ICE ? f6 : 0;
  const R factor_p = (R)fx_sqrt(1.0e6 / (double)C.pcgs[o]);
  bool changed = false;
#ifdef WOOF_FAST_SBM_COND_SHORT_CUH
  bool again = false;
#endif
  do {
    // The bins, tt and qq change only where the pass is certain.
#ifdef WOOF_FAST_SBM_COND_SHORT_CUH
    const int unsure = cond_short<WATER, ICE>(*reinterpret_cast<const CondShort*>(pairs), tt, qq, C.pcgs[o], C.rhocgs[o], factor_p, del1in, del2in,
                                              C.length(st & 3), (st & GROW_SNOW) != 0, (st & GROW_DENSE) != 0, g1, g3, g6);
    again = unsure;
#else
    const int unsure = cond_fast<WATER, ICE>(*pairs, tt, qq, (double)C.pcgs[o], C.rhocgs[o], factor_p, del1in, del2in, C.length(st & 3),
                                             (st & GROW_SNOW) != 0, (st & GROW_DENSE) != 0, g1, g3, g6, g1, g3, g6);
#endif
    if (unsure) k = GROW_UNSURE + kind - GROW_DROPS;
    else {
      changed = true;
      st = fsbm_grown(st, kind, g1, g3, g6);
      k = C.next(c, o, tt, qq, del1in, del2in, st);
    }
  } while (k == kind);
#ifdef WOOF_FAST_SBM_COND_SHORT_CUH
  if (again) { C.put(round, k, c); return; }      // nothing of this launch is kept: the 64 bit routine takes its passes again, one a round
#endif
  if (changed) {
#pragma unroll 1
    for (int kr = 1; kr <= FSBM_NKR; ++kr) {
      if (WATER) b[(FSBM_OFF_DROP + kr - 1) * n] = f1[kr];
      if (ICE) { b[(FSBM_OFF_SNOW + kr - 1) * n] = f3[kr]; b[(FSBM_OFF_DENSE + kr - 1) * n] = f6[kr]; }
    }
  }
  C.leave(k >= GROW_UNSURE ? round : round + 1, k, c, o, tt, qq, del1in, del2in, st);
}
extern "C" __global__ void fsbm_condense_drops_f32(GROW_ARGS) { fsbm_condense<true, false>(GROW_GIVEN); }
extern "C" __global__ void fsbm_condense_ice_f32(GROW_ARGS) { fsbm_condense<false, true>(GROW_GIVEN); }
extern "C" __global__ void fsbm_condense_both_f32(GROW_ARGS) { fsbm_condense<true, true>(GROW_GIVEN); }

// The cells whose rounding was not certain, by the 64 bit routines as they stand in fast_sbm_core.cuh.
__device__ __forceinline__ void fsbm_condense_slowly(GROW_ARGS, const FsbmGrow& C, int c, LaneRoom room) {
  typedef float R;
  const long o = C.cell(c), n = C.n;
  const FsbmFlags F = fsbm_fixed_flags();
  const FsbmTab<R>& T = C.T;
  const R col = FSBM_COL, bb1_my = FSBM_BB1_MY, bb2_my = FSBM_BB2_MY;
  R* b = C.bins(o);
  double tt = hold[2 * (long)c], qq = hold[2 * (long)c + 1], del1in = sup[2 * (long)c], del2in = sup[2 * (long)c + 1];
  const int st = stage[c], kind = C.kind(tt, st);
#define GROW_BINS(name) name = room.take<R>(FSBM_NKR + 1)
  Lane<R> GROW_BINS(ff1r), GROW_BINS(ff3r), GROW_BINS(ff4r), GROW_BINS(ff5r), GROW_BINS(ff1in), GROW_BINS(ff3in), GROW_BINS(ff4in), GROW_BINS(ff5in),
    GROW_BINS(vr1_z), GROW_BINS(vr3_z), GROW_BINS(vr4_z), GROW_BINS(vr5_z);
#undef GROW_BINS
  const Lane<R> crystals(0);      // there are none here, and the routines are built without them
  const R factor_p = (R)fx_sqrt(1.0e6 / (double)C.pcgs[o]);
#pragma unroll 1
  for (int kr = 1; kr <= FSBM_NKR; ++kr) {
    vr1_z[kr] = T.vr1[kr - 1] * factor_p; vr3_z[kr] = T.vr3[kr - 1] * factor_p;
    vr4_z[kr] = T.vr4[kr - 1] * factor_p; vr5_z[kr] = T.vr5[kr - 1] * factor_p;
    ff1r[kr] = ff1in[kr] = b[(FSBM_OFF_DROP + kr - 1) * n];
    ff3r[kr] = ff3in[kr] = b[(FSBM_OFF_SNOW + kr - 1) * n];
    const R v = b[(FSBM_OFF_DENSE + kr - 1) * n];
    ff4r[kr] = ff4in[kr] = F.hail ? RL(0.0) : v;
    ff5r[kr] = ff5in[kr] = F.hail ? v : RL(0.0);
  }
  const int dense = (st & GROW_DENSE) != 0;
  int isym4 = F.hail ? 0 : dense, isym5 = F.hail ? dense : 0;
  int isym1 = (st & GROW_DROP) != 0, isym3 = (st & GROW_SNOW) != 0, isym2[FSBM_ICEMAX + 1] = {0, 0, 0, 0}, e;
  const double pp = (double)C.pcgs[o];
  const R dtcond = C.length(st & 3), rhocgs = C.rhocgs[o];
  if (kind == GROW_DROPS)
    e = lanes::onecond1<R>(room, tt, qq, pp, rhocgs, vr1_z, del1in, del2in, ff1r, ff1in, T, bb1_my, bb2_my, col, dtcond, isym1, isym2, isym3, isym4, isym5);
  else if (kind == GROW_ICE)
    e = lanes::onecond2<R>(room, tt, qq, pp, rhocgs, crystals, vr3_z, vr4_z, vr5_z, del1in, del2in, crystals, crystals, ff3r, ff3in, ff4r, ff4in,
                    ff5r, ff5in, T, bb1_my, bb2_my, col, dtcond, isym1, isym2, isym3, isym4, isym5);
  else
    e = lanes::onecond3<R>(room, tt, qq, pp, rhocgs, vr1_z, crystals, vr3_z, vr4_z, vr5_z, del1in, del2in, ff1r, ff1in, crystals, crystals, ff3r,
                    ff3in, ff4r, ff4in, ff5r, ff5in, T, bb1_my, bb2_my, col, dtcond, isym1, isym2, isym3, isym4, isym5, F.supsat_rederived);
  if (e) { stage[c] = FSBM_FAILED(e); return; }
  const Lane<R> ffd = F.hail ? ff5r : ff4r;
#pragma unroll 1
  for (int kr = 1; kr <= FSBM_NKR; ++kr) {
    b[(FSBM_OFF_DROP + kr - 1) * n] = ff1r[kr];
    b[(FSBM_OFF_SNOW + kr - 1) * n] = ff3r[kr];
    b[(FSBM_OFF_DENSE + kr - 1) * n] = ffd[kr];
  }
  C.open(c, o, tt, qq, fsbm_grown(st, kind, ff1r, ff3r, ffd));
}
extern "C" __global__ void fsbm_condense_unsure_f32(GROW_ARGS, char* room) {
  typedef float R;
  const FsbmGrow C(GROW_GIVEN);
  // Whole warps of one kind: each list starts a new one.
  for (int gid = GROW_THREAD; ; gid += GROW_THREADS) {
    int at = gid, list = GROW_UNSURE;
    while (list < GROW_KINDS && at >= ((GROW_COUNT(list) + 31) & ~31)) at -= (GROW_COUNT(list++) + 31) & ~31;
    if (list == GROW_KINDS) return;
    if (at < GROW_COUNT(list)) fsbm_condense_slowly(GROW_GIVEN, C, *C.place(round, list, at), LaneRoom(room, GROW_THREAD));
  }
}
#undef GROW_THREAD
#undef GROW_THREADS

#undef GROW_CELL
#undef GROW_COUNT
#undef GROW_GIVEN
#undef GROW_ARGS
#endif  // WOOF_FAST_SBM_CONDENSE_CUH
