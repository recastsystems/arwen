#!/usr/bin/env bash
# build_columns.sh WRF_SRC_DIR BL_GWDO_F90 BUILD_DIR
#
# run_gwdo_kim480 with one WRF release's phys/module_bl_gwdo.F,
# phys/ccpp_kind_types.F and share/module_model_constants.F (WRF_SRC_DIR) and
# its physics_mmm bl_gwdo.F90, compiled unmodified from their own text with
# the strict referee's flags.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); src=$(realpath "$1"); mmm=$(realpath "$2")
mkdir -p "$3"; cd "$3"
sha256sum "$src"/phys/{ccpp_kind_types,module_bl_gwdo}.F "$src/share/module_model_constants.F" "$mmm" | tee sources.sha256
F="-O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize -w -ffree-form -ffree-line-length-none"
pre() { cpp -P -traditional-cpp -DRWORDSIZE=4 -DDWORDSIZE=8 -DEM_CORE=1 "$1" "$2"; }
pre "$src/phys/ccpp_kind_types.F" kinds.f90
pre "$src/share/module_model_constants.F" constants.f90
pre "$mmm" scheme.f90
pre "$src/phys/module_bl_gwdo.F" wrapper.f90
for m in kinds constants scheme wrapper; do gfortran -c $F -o $m.o $m.f90; done
gfortran -c -O0 -ffp-contract=off -cpp -ffree-form -ffree-line-length-none "$here/run_gwdo_kim480.F90" -o run.o
gfortran -o run_gwdo_kim480 run.o wrapper.o scheme.o constants.o kinds.o
if nm -u scheme.o | grep -q _ZGV; then echo "libmvec symbols in reference" >&2; exit 4; fi
