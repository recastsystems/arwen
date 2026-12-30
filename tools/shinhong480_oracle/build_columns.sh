#!/usr/bin/env bash
# build_columns.sh PHYS_DIR BL_SHINHONG_F90 BUILD_DIR [patched]
#
# run_shinhong480_columns with one WRF release's module_bl_shinhong.F and
# ccpp_kind_types.F (PHYS_DIR) and its physics_mmm bl_shinhong.F90, compiled
# from their own text with the referee's flags.  4.8.1 needs no patch: its
# wrapper copies TKE in and its cloud-top search leaves pblflg alone.  For
# 4.8.0, `patched` applies patch_tke_copyin.py and patch_scu_amf.py.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); phys=$(realpath "$1"); mmm=$(realpath "$2")
mkdir -p "$3"; patched=${4:-}; cd "$3"
sha256sum "$phys"/{ccpp_kind_types,module_bl_shinhong}.F "$mmm" | tee sources.sha256
F="-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize -w -ffree-form -ffree-line-length-none"
pre() { cpp -P -traditional-cpp -DRWORDSIZE=4 -DDWORDSIZE=8 "$1" "$2"; }
pre "$phys/ccpp_kind_types.F" kinds.f90
pre "$mmm" scheme.f90
pre "$phys/module_bl_shinhong.F" wrapper.f90
if [ "$patched" = patched ]; then
  python3 "$here/patch_tke_copyin.py" wrapper.f90 wrapper.p.f90 && mv wrapper.p.f90 wrapper.f90
  python3 "$here/patch_scu_amf.py" scheme.f90 scheme.p.f90 && mv scheme.p.f90 scheme.f90
fi
for m in kinds scheme wrapper; do gfortran -c $F -o $m.o $m.f90; done
gfortran -c -O0 -ffree-form -ffree-line-length-none "$here/run_shinhong480_columns.F90" -o run.o
gfortran -o run_shinhong480_columns run.o wrapper.o scheme.o kinds.o
