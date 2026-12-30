# The chemistry's aerosol over that of aer_opt, from WRF 4.6.1

`build.sh WRF` takes lines 11333-11350 and 11353-11432 of WRF 4.6.1's `phys/module_ra_rrtmg_sw.F` unchanged (its sha256 is checked)
and runs them in `run_over.F90` on nine made-up columns of 12 layers. `reference.bin` holds, as little-endian float32 in Fortran
order: the chemistry's optical depth, single scattering albedo and asymmetry at 300, 400, 600 and 999 nm; the other aerosol's in the
14 bands; what WRF hands its shortwave. Built with GNU Fortran 15.2.0. Read by `tests/test_chem_over_aer_opt.py`.
