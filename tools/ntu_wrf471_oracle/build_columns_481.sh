#!/usr/bin/env bash
# build_columns_481.sh MODULE_MP_NTU.F MODULE_MODEL_CONSTANTS.F BUILD_DIR
# WRF v4.8.1's NTU with the column driver of tools/ntu_wrf461_oracle, unmodified source of both files.
# NTU_COLUMNS_VERSION=4.8.0 builds that release's.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); bd=$(realpath -m "$3")
case ${NTU_COLUMNS_VERSION:-4.8.1} in
  4.8.1) sum=34d0833287403aa03e7da4d5d5714e9f9ed7ea2ec8c27642538d6f39c04bab82; driver="-DWRF481 -DNTU_FILL_LOCALS" ;;
  4.8.0) sum=e94adbcb0a42c74c51674d47fa6b7d73697b5ec89dcd31c1f877ab00e29af7de; driver=-DNTU_FILL_LOCALS ;;
  *) echo "no such release" >&2; exit 2 ;;
esac
echo "$sum  $1" | sha256sum -c -
mkdir -p "$bd"
cp "$2" "$bd/module_model_constants.F90"
(cd "$bd" && gfortran -c -O2 -fno-fast-math -ffp-contract=off -ffree-form -ffree-line-length-none -cpp -DEM_CORE=1 module_model_constants.F90)
NTU_DRIVER="$driver" NTU_MODULES=module_model_constants.o bash "$here/../ntu_wrf461_oracle/build_oracle.sh" "$1" "$bd" -fno-tree-vectorize
