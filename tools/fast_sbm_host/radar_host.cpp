// Host build of the Fast SBM radar operator (gpuwm/core/kernels/fast_sbm_radar.cuh), compared with WRF's own Fortran by
// tests/test_fast_sbm_radar.py.  Never part of a forecast.
#include "fast_sbm_radar.cuh"

extern "C" void fsbr_host(const float* bins, const float* rho, const float* temperature, const double* mass,
                          const double* amplitudes, float* out, long long cells) {
  float rows[(FSBR_CLASSES + 1) * FSBR_ROWS];
  for (long long n = 0; n < cells; ++n) {
    fsbr_cell(bins + n, cells, rho[n], temperature[n], mass, amplitudes, rows);
    for (int i = 0; i < (FSBR_CLASSES + 1) * FSBR_ROWS; ++i) out[i * cells + n] = rows[i];
  }
}
