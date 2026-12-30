#!/usr/bin/env bash
# build_columns.sh WRF_PHYS_DIR BUILD_DIR: run_udm with that release's module_mp_udm.F, module_mp_radar.F and module_gfs_machine.F, unmodified.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); src=$(realpath "$1"); mkdir -p "$2"; cd "$2"
sha256sum "$src"/module_{gfs_machine,mp_radar,mp_udm}.F | tee sources.sha256
F="-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize -ffree-form -ffree-line-length-none -cpp -DRWORDSIZE=4 -DDWORDSIZE=8"
gfortran -c $F "$here/../ntu_wrf461_oracle/stub_wrf_error.F90"
for m in module_gfs_machine module_mp_radar module_mp_udm; do gfortran -c $F -o $m.o "$src/$m.F"; done
gfortran -c $F "$here/run_udm.F90"
gfortran -o run_udm ./*.o
if nm -u ./*.o | grep -q _ZGV; then echo "libmvec symbols in reference" >&2; exit 4; fi
