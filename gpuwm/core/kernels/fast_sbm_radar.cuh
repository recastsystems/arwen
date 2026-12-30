// The polarimetric radar operator of WRF's fast spectral bin microphysics
// (mp_physics = 30 with sbm_diagnostics = 1): what a 11 cm radar with
// horizontal and vertical polarisation sees of one cell's drops, snow and
// hail.
//
// Transcribed from WRF phys/module_mp_SBM_polar_radar.F, LF SHA-256
// dffddfbbca15b575aa2948482f34ce996896657b2b0809d3e3746c1c5a1bdf40
// (identical in WRF 4.6.1 to 4.8.1), and from the lines of
// phys/module_mp_fast_sbm.F that call it (:5123-5257).  WRF is public
// domain; the notice travels in gpuwm/data/fast_sbm/LICENSE-WRF.txt.
//
// Compiles under NVRTC (fast_sbm_radar.cu) and under a host C++ compiler
// (tools/fast_sbm_host/radar_host.cpp, compared with WRF's own Fortran).
//
// The arithmetic is WRF's REAL*8.  Two of its roundings to REAL*4 are kept:
// the dielectric constant of water (cmplx without a kind) and the literals
// written without a D.  The classes WRF's call leaves empty (freezing drops,
// graupel, plates, dendrites, columns) are not computed: WRF writes the
// values of an empty cell there.  No liquid fraction reaches WRF's operator,
// so snow scatters dry and hail with the 0.01 WRF sets as its least.

#ifndef WOOF_FAST_SBM_RADAR_CUH
#define WOOF_FAST_SBM_RADAR_CUH

#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define FSBR_FN __device__
#else
#include <cmath>
#define FSBR_FN inline
#endif

#define FSBR_NKR 33          // mass bins of a class
#define FSBR_CLASSES 3       // drops, snow, hail: the order of the bins and of the amplitudes
#define FSBR_ROWS 6          // zh, zv, zdr, ldr, kdp, crs: the order WRF writes
#define FSBR_WAVELENGTH 11.0 // cm
#define FSBR_PI 3.14159265

// Table temperatures: -20 C upwards by 1 C.
FSBR_FN int fsbr_temperatures(int cls) { return cls == 1 ? 31 : 61; }
FSBR_FN int fsbr_first_row(int cls) { return cls == 0 ? 0 : cls == 1 ? 61 : 92; }

// minloc(abs(temps - t)): the nearest table temperature, the colder of two as near.
FSBR_FN int fsbr_nearest(double t, int n) {
  if (!(t > -20.0)) return 0;
  if (t >= (double)(n - 21)) return n - 1;
  int i = (int)(t + 20.0);
  if (i > n - 2) i = n - 2;
  return fabs((double)(i - 20) - t) <= fabs((double)(i - 19) - t) ? i : i + 1;
}

// calc_dc_water, then |(e - 1) / (e + 2)|^2.
FSBR_FN double fsbr_water_factor(double t) {
  double tt = t - 25.0;
  const double eps0 = 78.54 * (1.0 - 4.579e-3 * tt + 1.19e-5 * (tt * tt) - 2.8e-8 * (tt * tt * tt));
  const double epsinf = 5.27137 + (double)0.021647f * t - (double)0.00131198f * (t * t);
  tt = t + 273.0;
  const double alfa = -16.8129 / tt + 0.0609265;
  const double wl0 = 0.00033836 * exp(2513.98 / tt);
  const double rat = pow(wl0 / FSBR_WAVELENGTH, 1.0 - alfa);
  const double si = sin(0.5 * alfa * FSBR_PI), co = cos(0.5 * alfa * FSBR_PI);
  const double below = 1.0 + 2.0 * rat * si + rat * rat;
  const double re = (double)(float)(epsinf + (eps0 - epsinf) * (1.0 + rat * si) / below);
  const double im = (double)(float)((eps0 - epsinf) * rat * co / below + 12.5664e8 * FSBR_WAVELENGTH / 18.8496e10);
  return ((re - 1.0) * (re - 1.0) + im * im) / ((re + 2.0) * (re + 2.0) + im * im);
}

// calc_orient_water and calc_orient: the canting of a class whose angles spread by sigma.
struct FsbrCanting { double a1, a2, a3, a4, a5, a7; };
FSBR_FN FsbrCanting fsbr_canting(int cls) {
  const double sigma_r = 0.17453292, sigma_s = 0.69813176;
  const double water = cls == 2 ? 0.01 : 0.0;
  const double sigma = cls == 0 ? sigma_r : sigma_s + water * (sigma_r - sigma_s);
  const double r = exp(-2.0 * (sigma * sigma));
  const double r4 = (r * r) * (r * r);
  const double wide = 0.375 + 0.5 * r + 0.125 * r4;
  FsbrCanting c;
  c.a1 = 0.25 * ((1.0 + r) * (1.0 + r));
  c.a2 = 0.25 * (1.0 - r * r);
  c.a3 = wide * wide;
  c.a4 = (0.375 - 0.5 * r + 0.125 * r4) * wide;
  c.a5 = 0.125 * wide * (1.0 - r4);
  c.a7 = 0.5 * r * (1.0 + r);
  return c;
}

struct FsbrSums { double zh, zv, ldr, kdp, rhv_re, rhv_im; };

// output: the six rows of a class, or WRF's values of an empty one.
FSBR_FN void fsbr_rows(const FsbrSums& s, float* out) {
  if (s.zh > 1.0e-2) {
    out[0] = (float)(10.0 * log10(s.zh));
    out[1] = (float)(10.0 * log10(s.zv));
    out[2] = (float)(10.0 * log10(s.zh / s.zv));
    out[3] = (float)(s.zh < s.ldr * 1.0e11 ? 10.0 * log10(s.ldr / s.zh) : -99.9e9);
    out[4] = (float)s.kdp;
    out[5] = (float)(sqrt(s.rhv_re * s.rhv_re + s.rhv_im * s.rhv_im) / sqrt(s.zh * s.zv));
  } else {
    out[0] = -35.0f; out[1] = -10.0f; out[2] = -10.0f; out[3] = -100.0f; out[4] = 0.0f; out[5] = 0.0f;
  }
}

// One cell.  bins: 99 mass mixing ratios (drops, snow, hail), `stride` floats apart; rho in kg m-3; temperature in K;
// mass: the 33 particle masses in g; amplitudes: [153 temperatures][33 bins][8], the backward a and b and the forward a
// and b of a file's line; out: 24 rows, drops, snow, hail, then their total.
FSBR_FN void fsbr_cell(const float* bins, long long stride, float rho, float temperature, const double* mass,
                       const double* amplitudes, float* out) {
  const double rho_cgs = (double)(rho * 0.001f);
  const double t = (double)temperature - 273.15;
  // bin_conc = 0.23105d6 * FF * RORD / bin_mass, with FF = bin / COL (the units the bins are kept in).
  const double number = 0.23105e6 / (double)0.23105f * rho_cgs;
  const double wave = FSBR_WAVELENGTH / FSBR_PI;
  const double coef1 = 4.0e4 * ((wave * wave) * (wave * wave)) / fsbr_water_factor(t);
  const double coef2 = 1.8 * FSBR_WAVELENGTH / FSBR_PI;
  FsbrSums total = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int cls = 0; cls < FSBR_CLASSES; ++cls) {
    const FsbrCanting c = fsbr_canting(cls);
    const double* row = amplitudes + (long long)(fsbr_first_row(cls) + fsbr_nearest(t, fsbr_temperatures(cls))) * FSBR_NKR * 8;
    FsbrSums s = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int kb = 0; kb < FSBR_NKR; ++kb) {
      const double conc = number * (double)bins[(cls * FSBR_NKR + kb) * stride] / mass[kb];
      if (!(conc * mass[kb] > 1.0e-8)) continue;
      const double* f = row + kb * 8;
      const double b_re = f[2], b_im = f[3];
      const double d_re = b_re - f[0], d_im = b_im - f[1];
      const double bb = b_re * b_re + b_im * b_im, dd = d_re * d_re + d_im * d_im;
      const double bd_re = b_re * d_re + b_im * d_im, bd_im = b_re * d_im - b_im * d_re;
      s.zh += conc * (bb - 2.0 * c.a2 * bd_re + c.a4 * dd);
      s.zv += conc * (bb - 2.0 * c.a1 * bd_re + c.a3 * dd);
      s.ldr += conc * c.a5 * dd;
      s.kdp += conc * c.a7 * (f[6] - f[4]);
      s.rhv_re += conc * (bb + c.a5 * dd - c.a1 * bd_re - c.a2 * bd_re);
      s.rhv_im += conc * (c.a2 * bd_im - c.a1 * bd_im);
    }
    s.zh *= coef1; s.zv *= coef1; s.ldr *= coef1; s.kdp *= coef2; s.rhv_re *= coef1; s.rhv_im *= coef1;
    total.zh += s.zh; total.zv += s.zv; total.ldr += s.ldr; total.kdp += s.kdp;
    total.rhv_re += s.rhv_re; total.rhv_im += s.rhv_im;
    fsbr_rows(s, out + cls * FSBR_ROWS);
  }
  fsbr_rows(total, out + FSBR_CLASSES * FSBR_ROWS);
}

#endif
