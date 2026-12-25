Prebuilt native programs for [gpuwm](https://pypi.org/project/gpuwm/) (ArWen): the GRIB and NetCDF readers, the download backbone, the map renderer, the output writers and the libraries some physics schemes call. They are built from the Rust sources in the gpuwm repository.

`pip install gpuwm` installs the matching version of this package by itself. It is not useful alone.

There is a wheel for Linux x86-64 (glibc 2.28 or newer) and one for Windows x86-64. On any other system pip installs a wheel that holds no program; gpuwm then names the command that builds each program from source.

Apache-2.0. The notices of the third-party code in the programs are in the wheel.
