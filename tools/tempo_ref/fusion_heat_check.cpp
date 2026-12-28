// SPDX-License-Identifier: Apache-2.0
// The heat ice takes when it melts above 0 C, in units of what the same water gives when it freezes at that temperature:
// sum_tendencies and freeze_cloud_melt_ice of kernels/tempo325 or kernels/tempo, compiled for the processor.
// tests/test_tempo_fusion_heat.py builds and runs it:
//
//   g++ -std=c++17 -O1 -w -DHDR_COMMON='"DIR/tempo_common.cuh"' -DHDR_COLUMN='"DIR/tempo_column.cuh"' [-DHAIL]
//       fusion_heat_check.cpp -o check             (DIR: gpuwm/core/kernels/tempo325 with HAIL, or .../tempo)
//   ./check FLAG                                   (FLAG: rain_snow_closed_flag, 0 upstream, 1 closed)
//
// Printed, one line a kind of ice and a temperature: kind, C, heat taken / (lsub - lvap(T)).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include HDR_COMMON
#include HDR_COLUMN

static TempoTend T;

int main(int argc, char** argv) {
  static TempoBlob* L = (TempoBlob*)calloc(1, sizeof(TempoBlob));
  TempoParams P{L};
  L->eps[0] = 1e-15; L->t0[0] = 273.15; L->hgfrz[0] = 235.16; L->lsub[0] = 2.834e6; L->lvap0[0] = 2.5e6;
  L->lfus[0] = 2.834e6 - 2.5e6; L->meters3_to_liters[0] = 1000.; L->nrhg[0] = 9; L->r1[0] = 1e-12;
  for (int i = 0; i < 9; ++i) L->rho_g[i] = 100. * (i + 1);
  TempoCtx C;
  memset(&C, 0, sizeof C);
  C.global_dt = 20.; C.global_inverse_dt = 1. / 20.; C.rain_snow_closed_flag = atoi(argv[1]);
  static double t[13][128];
  for (double c : {1., 5., 10.}) {
    const double temp[2] = {0, 273.15 + c}, rho[2] = {0, 0.8}, ocp[2] = {0, 1. / 1004.}, rate = 1e-7;
    const double lvap[2] = {0, 2.5e6 + (2106. - 4218.) * c}, fuse = 2.834e6 - lvap[1];
    const int idx[2] = {0, 5};
    for (int kind = 0; kind < 3; ++kind) {
      memset(&T, 0, sizeof T); memset(t, 0, sizeof t);
      double heat;
      if (kind < 2) {
        (kind ? T.prr_gml : T.prr_sml)[1] = rate;
#ifdef HAIL
        sum_tendencies(P, C, 1, rho, temp, idx, lvap, ocp, T, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8],
                       t[9], t[10], t[11], t[12]);
#else
        sum_tendencies(P, C, 1, rho, temp, idx, lvap, ocp, T, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8],
                       t[9], t[10], t[11]);
#endif
        heat = -t[0][1] * rho[1] / (ocp[1] * rate);
      } else {
        double qi[2] = {0, 1e-4}, qc[2] = {0, 0};   // the w30 form moves the ice itself
        const double ni[2] = {0, 1e4}, nc[2] = {0, 0};
        freeze_cloud_melt_ice(P, C, 1, temp, rho, ocp, lvap, qi, ni, t[4], t[5], qc, nc, t[2], t[3], t[0], nullptr);
        heat = -t[0][1] * 20. / (ocp[1] * 1e-4);
      }
      printf("%s %.0f %.10g\n", kind == 0 ? "snow" : kind == 1 ? "graupel" : "ice", c, heat / fuse);
    }
  }
  return 0;
}
