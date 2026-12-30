// WRF mp_physics = 30, sbm_diagnostics = 1: the polarimetric radar rows of
// every cell, run only when a history frame is due.  The operator is
// fast_sbm_radar.cuh, which the loader places in front of this file.
extern "C" __global__ void fast_sbm_radar(const float* __restrict__ bins, const float* __restrict__ theta,
                                          const float* __restrict__ exner, const float* __restrict__ rho,
                                          const double* __restrict__ mass, const double* __restrict__ amplitudes,
                                          float* const* __restrict__ rows, long long cells) {
  const long long cell = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= cells) return;
  float out[(FSBR_CLASSES + 1) * FSBR_ROWS];
  fsbr_cell(bins + cell, cells, rho[cell], theta[cell] * exner[cell], mass, amplitudes, out);
  for (int i = 0; i < (FSBR_CLASSES + 1) * FSBR_ROWS; ++i) rows[i][cell] = out[i];
}

// REFL_10CM of the spectral scheme (gpuwm/core/moment_refl.py), which a run with hourly maxima asks for on every step.
// Every operation and every sum has the order of the level loop in reflectivity(), so the words are the same.
extern "C" __global__ void fast_sbm_bins_any(const float* __restrict__ bins, long long count, int* any) {
  if (*(volatile int*)any) return;
  for (long long at = (long long)blockIdx.x * blockDim.x * 64 + threadIdx.x, n = 0; n < 64; ++n, at += blockDim.x) {
    if (n % 8 == 7 && *(volatile int*)any) return;      // found elsewhere meanwhile
    if (at < count && bins[at] != 0.0f) { *any = 1; return; }
  }
}

struct FsbmReflScale { float p0, rcp, t0, ice, floor, exponential, slope[3], density; };

static __device__ __forceinline__ float fsbm_refl_exponential(float water, float slope, const FsbmReflScale& c) {
  const float number = __fmul_rn(slope, powf(__fdiv_rn(water > 0.0f ? water : 0.0f, c.density), 0.25f));
  if (!(water > 1e-12f && number > 0.0f)) return 0.0f;
  return __fmul_rn(__fmul_rn(c.exponential, water), __fdiv_rn(water, number > 1e-6f ? number : 1e-6f));
}

extern "C" __global__ void fast_sbm_refl(const float* __restrict__ bins, const int* __restrict__ any,
                                         const float* __restrict__ weights, const float* __restrict__ base, int base_mode,
                                         const float* __restrict__ theta, const float* __restrict__ p,
                                         const float* __restrict__ alt, const float* __restrict__ qr,
                                         const float* __restrict__ qs, const float* __restrict__ qg,
                                         FsbmReflScale c, int columns, long long cells, float* __restrict__ refl) {
  const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (at >= cells) return;
  float warm = theta[at];
  if (base_mode) warm = __fadd_rn(base[base_mode == 3 ? at : at / columns], warm);
  const float celsius = __fsub_rn(__fmul_rn(warm, powf(__fdiv_rn(p[at], c.p0), c.rcp)), c.t0);
  const float rho = __fdiv_rn(1.0f, alt[at]);
  float part[3];
  if (*any) {
    for (int kind = 0; kind < 3; ++kind) {
      const float* own = bins + (33 * kind) * cells + at;
      // The array library's order for 33 values: sixteen sums of every sixteenth value, then those in pairs.
      float s[16];
#pragma unroll
      for (int n = 0; n < 16; ++n)
        s[n] = __fadd_rn(__fmul_rn(weights[n], own[n * cells]), __fmul_rn(weights[n + 16], own[(n + 16) * cells]));
      s[0] = __fadd_rn(s[0], __fmul_rn(weights[32], own[32 * cells]));
#pragma unroll
      for (int half = 8; half > 0; half >>= 1)
#pragma unroll
        for (int n = 0; n < half; ++n) s[n] = __fadd_rn(s[n], s[n + half]);
      part[kind] = __fmul_rn(s[0] > 0.0f ? s[0] : 0.0f, rho);
    }
  } else {
    const float bulk[3] = {qr[at], qs[at], qg[at]};
#pragma unroll
    for (int kind = 0; kind < 3; ++kind)
      part[kind] = fsbm_refl_exponential(__fmul_rn(bulk[kind] > 0.0f ? bulk[kind] : 0.0f, rho), c.slope[kind], c);
  }
  const float ice = __fadd_rn(part[1], part[2]);
  const float total = __fadd_rn(part[0], __fmul_rn(ice, celsius < 0.0f ? c.ice : 1.0f));
  refl[at] = __fmul_rn(10.0f, log10f(total < c.floor ? c.floor : total));
}
