#!/bin/bash
# build.sh WRF : reference.bin from the unmodified lines of WRF 4.6.1's phys/module_ra_rrtmg_sw.F
set -e; cd "$(dirname "$0")"; F=$1/phys/module_ra_rrtmg_sw.F
echo "7f8af1da0ca1d25ce784a917bc68600300a7c569881c57e7de8501cd53496b59  $F" | sha256sum -c -
{ sed -n 11333,11350p $F; sed -n 11353,11432p $F; } > over.F
cpp -P -traditional -DWRF_CHEM=1 over.F > over.inc
gfortran -cpp -O2 -fno-fast-math -ffp-contract=off -fno-tree-vectorize -w -ffree-form -ffree-line-length-none -o run_over run_over.F90
./run_over; sha256sum -c SHA256SUMS
