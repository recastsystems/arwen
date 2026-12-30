#!/usr/bin/env bash
# WRF's own FAST_SBM with its radar operator, one call on given columns (run_radar.F90): the reference of
# tests/test_fast_sbm_radar.py.
#
# usage: build_radar.sh <wrf-tree> <work-dir> <SBM_input_33.tgz's folder SBM_input_33> <SBM_scatter_amplit.tgz>
#
# <wrf-tree> holds phys/module_mp_fast_sbm.F and phys/module_mp_SBM_polar_radar.F, unchanged; both are checked against
# sources.sha256.  <work-dir>/run is made ready to run in: ./run_radar <in> <out>.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WRF="$1"; mkdir -p "$2/run"; WORK="$(cd "$2" && pwd)"; TABLES="$(cd "$3" && pwd)"; AMPLITUDES="$4"
for f in phys/module_mp_fast_sbm.F phys/module_mp_SBM_polar_radar.F; do
  tr -d '\r' < "$WRF/$f" > "$WORK/$(basename "$f")"
  want=$(awk -v p="$f" '$1=="source" && $4==p {print $2}' "$HERE/sources.sha256")
  echo "$want  $WORK/$(basename "$f")" | sha256sum -c -
done
echo "fb745aa23ec9fc3cdd815692b37cfc1e554051bd6cf69d9da01026e2bc8848ab  $AMPLITUDES" | sha256sum -c -
[ -d "$WORK/run/scattering_tables_2layer_high_quad_1dT_1%fw_110" ] || tar -xzf "$AMPLITUDES" -C "$WORK/run"
ln -sfn "$TABLES" "$WORK/run/SBM_input_33"
cd "$WORK"
# As WRF's configure builds it for one processor, but without the options that reorder arithmetic.
FLAGS="-cpp -DBUILD_SBM_FAST=1 -DIWORDSIZE=4 -ffree-form -ffree-line-length-none -O0 -ffp-contract=off"
for f in "$HERE/stubs_wrf.F90" module_mp_SBM_polar_radar.F module_mp_fast_sbm.F "$HERE/run_radar.F90"; do
  nice -n 19 gfortran $FLAGS -w -c "$f" -o "$(basename "${f%.*}").o"
done
nice -n 19 gfortran -o run/run_radar run_radar.o module_mp_fast_sbm.o module_mp_SBM_polar_radar.o stubs_wrf.o
