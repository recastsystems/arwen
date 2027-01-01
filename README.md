# ArWen (gpuwm)

ArWen runs WRF regional forecasts on GPUs and supplies atmospheric physics to
the MPAS mesh model in gpuwm-hex. The `gpuwm` command runs a regional WRF grid and
`gpuwm-hex` runs an MPAS mesh. CUDA is the default forecast backend for both. Rust tools read
weather inputs and write forecast files and maps.

A regional forecast with nothing set runs in single precision with every fast part on ([what that means](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/regional-fast.md)). The setting `GPUWM_WRF_EXACT=1` requests WRF's arithmetic and physics choices. In the A071 and A195 one-hour
3 km tests of gpuwm 3.0.3 (40 × 40 columns, 50 levels, 15 s steps, single
precision, one GPU and one process), every compared value matched stock scalar WRF 4.8.0. The recorded engine revisions were `1a4028d1f74` for A071 and `e8e6f5588d6` for A195. The
verification guide gives the inputs, scheme versions, output fields and
exclusions. [WRF comparison](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/README-EVIDENCE.md#wrf-comparison)

## Install

ArWen needs an NVIDIA card with 8 GB of memory or more, Python 3.11 to 3.14, and x86-64 Linux or Windows. Pip downloads
1.76 GB for `gpuwm[all-cu13]` on Linux and 2.25 GB for `gpuwm[all-cu12]` on Windows, most of it NVIDIA's CUDA libraries,
and the Linux environment takes 3.1 GB (gpuwm 3.1.2, measured 27 Dec 2026). About 10 GB of disk is enough for the packages and the land and terrain data of
one area; the forecasts come on top.

On Linux:

```bash
python3 -m venv .venv   # on Debian and Ubuntu, first: sudo apt install python3-venv
. .venv/bin/activate
python -m pip install 'gpuwm[all-cu13]==3.1.5'
gpuwm doctor
```

On Windows, in PowerShell:

```powershell
py -m venv .venv
Set-ExecutionPolicy -Scope Process RemoteSigned -Force   # Windows runs no scripts until told; this window only
.\.venv\Scripts\Activate.ps1
python -m pip install 'gpuwm[all-cu13]==3.1.5'
gpuwm doctor
```

`all-cu13` needs NVIDIA driver 580 or newer. With an older driver, from 525 on, the extra is `all-cu12`.

Before its first forecast of an area, `gpuwm go` downloads the land, terrain and soil data under the forecast's domains
and keeps them: 73 MB, 241 MB on disk, for the forecast below. `gpuwm fetch-geog` stages the whole world instead, which
`gpuwm mesh` and a computer without a network connection need. It downloads about 2.2 GB and takes about 32 GB of disk
once unpacked, including the land-use datasets `gpuwm mesh` builds MPAS statics from. `--datasets wrf` stages only what
regional forecasts read (about 1.3 GB, about 19 GB unpacked), and `--list` shows each dataset and its size without
downloading.

`gpuwm doctor` opens with `READY` or with the one command that is still missing.

## First forecast

Three hours at 12 km over Iowa, from the 21 May 2024 18 UTC GFS analysis, a day of severe storms:

```sh
gpuwm domain --point 41.5,-94 --point-extent-km 720 --root-dx 12 --source gfs --cycle 2024-05-21T18 --hours 3 --out forecast.toml
gpuwm go forecast.toml --dry-run
gpuwm go forecast.toml
```

`gpuwm domain` measures the card in the computer and writes the grid and physics to `forecast.toml`; `--card 12gb` sizes
for another card. The dry run says the start, the area, the disk it needs, where it writes and the command to run, and
downloads nothing; `--stages` adds each stage's command. The last command fetches the land data and the analysis, runs
the forecast and draws the maps; the run folder it prints holds the hourly fields in `run/` and the maps in `png/`.
Start with the storms in `png/d01-12km/composite_reflectivity/`.

## Cards

The largest grid `gpuwm domain` writes for a card at 3 km, started from the HRRR, with everything else left as it is:

| Card | Grid cells | Area | Card memory set aside for the suite's kernels |
|---|---:|---:|---:|
| 8 GB | 438 x 350 | 1314 x 1050 km | 1.25 GiB |
| 10 GB | 512 x 408 | 1536 x 1224 km | 1.47 GiB |
| 12 GB | 584 x 466 | 1752 x 1398 km | 1.62 GiB |
| 16 GB | 694 x 556 | 2082 x 1668 km | 1.76 GiB |
| 24 GB | 868 x 694 | 2604 x 2082 km | 2.35 GiB |
| 32 GB | 1012 x 810 | 3036 x 2430 km | 2.89 GiB |
| 48 GB | 1038 x 830 | 3114 x 2490 km | 2.70 GiB |
| 96 GB | 1038 x 830 | 3114 x 2490 km | 3.08 GiB |

At 48 and 96 GB the HRRR's own grid, not the card, ends the domain at this point, and the wizard says so: the forecast
needs 30 GiB there. Started from the GFS (`--source gfs`) the same cards take 1280 x 1024 and 1838 x 1470 cells. The memory set aside depends on the physics suite and grows with the card; `gpuwm domain`
prints it ("Reserved from free VRAM") for the card and suite it sizes.

Host RAM does not follow the card. It is set by the forcing, which is decoded in float64 on the source's own grid for
every valid time in the files, so the same card needs about 1.4 GiB of RAM for a 40 x 50 degree ERA5 box and 44 GiB for
the global field over the same 8 times. Budget 8 to 16 times the forcing GRIB's size on disk; `gpuwm run` prints what
the decode holds. [Host memory](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/HARDWARE.md#host-memory-ram-which-nothing-above-prices) gives the sum.

Coarser grids and nests cover more ground on the same card. A grid larger than the card runs in tiles from the computer's
own memory, by itself and with the same result, more slowly.
[Sizes in tiles](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/TILES.md#how-large-a-domain-can-be-in-tiles)

Forecast kernels come ready-made for cards of compute capability 7.5, 8.0, 8.6, 8.9, 9.0, 10.0 and 12.0, on Linux and
Windows and under any NVRTC build of CUDA 12 or 13: the first forecast downloads the ones for the card in the computer. The
files for 7.5 (Turing) and 8.0 (Ampere data-centre) cards are built from the same sources and have not been run on such a
card. A kernel no file holds, for example under another physics selection, is compiled at first use and kept. On a 10 GB
card of compute capability 8.6 a short first run took 43 s with ready-made kernels and 128 s when it compiled all of
them. [Hardware and memory](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/HARDWARE.md)

## What is new

In 3.1.5:

- `physics_suite = "hrrr_next"`, experimental and off by default, runs a physics set for grids of 3 km and finer: TEMPO with wet hail,
  MYNN-EDMF 6.1.1, the RUC land surface and RRTMG with the shadows of anvils and terrain
  ([HRRR-Next suite](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/hrrr-next.md)).
- `gpuwm hunt` runs the best rotating storm of a finished forecast again with moving nests of about 300 m and 100 m, and leaves a page with
  maps and films. [Hunting storms](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/HUNT.md)
- A forecast from HRRR starts with HRRR's own snow, and patchy snow melts only with the heat that reaches it.
- Eight more physics schemes run in 32 bits by default.
- With `enable_severe_diagnostics` every history file holds the lowest and highest sea-level pressure since the file before.
- `gpuwm.live` is live weather for games and other programs.
  [Change list](https://github.com/recastsystems/arwen/blob/v3.1.5/CHANGELOG.md)

New with 3.1.4, 30 December 2026:

- A 300 m storm nest of 700 x 630 x 49 points with NSSL microphysics runs whole on a 16 GB card, where 3.1.2 ran it in tiles, and
  storm nests without a boundary-layer scheme take their fast parts by themselves.
- On Linux `gpuwm domain` fits larger domains on the same card: 694 x 556 points at 3 km on 16 GB, 584 x 466 on 12 GB.
- Forecasts larger than the card run in tiles with the usual sets of schemes and give the fields of the whole domain;
  [Tiles](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/TILES.md) names the options that need the whole domain.
- Every microphysics scheme takes up to 1,024 levels.
- Nests that follow a storm carry their clock, turbulence and totals through every move, and a stopped chain goes on.
- Maps are drawn in about half the time of 3.1.2.
- Runs, nests and starts of 3.1.2 go on.

New with 3.1.2, 28 December 2026:

- `gpuwm downscale` makes larger children on the same card: a streamed child is built through host memory. It downloads the
  terrain, land use and soil under the child itself.
- History and checkpoint intervals can fall between two steps, and a run with a step such as 1.2 s goes on from its checkpoint.
- Lakes, sea ice and the land beside them start from their own kind in the parent, in downscaled children and in nests that
  start during a run. HRRR runs with nests take a lake temperature analysis (`--lake-state`), and a nest can start and then move.
- `GPUWM_WRF_EXACT=1` covers nests on every route, moving nests and downscaled children. Prepare and start such a run anew;
  every other run of 3.1 goes on as it is.

3.1.1, 25 December 2026, brought the full set of CUDA libraries for CuPy into `gpuwm[gpu-cu12]` and `gpuwm[gpu-cu13]`, and the
source archive to PyPI.

New with 3.1.0, 24 December 2026:

- A forecast with nothing set runs in single precision with every fast part on, on one card, several cards, tiles,
  nests, ensembles and branches. One 6 h 3 km forecast (300 x 300 x 49, HRRR start, 16 GB card, 21 December
  2026) took a median 97 ms between steps against 163 ms with 3.0.19's default. `GPUWM_FAST_DEFAULTS=0` turns the fast parts off; `GPUWM_WRF_EXACT=1`
  is unchanged.
- A first forecast downloads the land data under its own domains, not the whole world: 73 MB instead of 2.2 GB for the
  forecast above.
- Runs from GFS, GDAS, ECMWF open data, ERA5, RAP, RRFS, GEFS, NARR, ICON-EU and ICON start with the cloud, rain and
  snow the source publishes; they started clear.
- The lowest 400 m of starts from GFS, ECMWF and ERA5 are no longer too warm and moist by day, too cold by night and too
  slow in wind. Snow over the US is carried to the hour of the start, and an HRRR start has open water between its ice floes.
- One failed ensemble member no longer costs the others their maps; humidity maps show the chance of dry air, and a storm
  that one member alone has is on the chance map.
- Experimental, off by default: WRF's fifth-order WENO transport for moisture and scalars (`moist_adv_opt` and
  `scalar_adv_opt` 3 and 4) beside momentum, from Python, a TOML or a WRF namelist.
  [How to turn it on](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/dynamics-options.md#fifth-order-weno-everywhere)
- `gpuwm doctor` says in its first line whether a forecast will run here and what to type next.

Starts prepared by 3.0.19 or older are prepared again: `gpuwm go CONFIG.toml --prepare-only`. A stopped forecast with
nests is finished under 3.0.19; one of a single domain goes on from its checkpoint.

Forecasts to run again:

- Made before 3.1.0 on a southern Lambert or polar grid: their winds were turned the wrong way, up to 21.8 degrees at Buenos
  Aires.
- Ensembles made before 3.1.0 whose humidity maps are used: they show the chance of 15, 20 and 30 % or more, not or less.
  `gpuwm ensemble-products` draws a finished set again.
- Made before 3.0.19 from `ecmwf-open-data`, `ecmwf-ens`, `aifs`, `gefs`, `gdas`, `aigfs`, `aigefs` or `20crv3-cf`,
  over snow outside the US or near sea ice: those starts had no snow on the ground, and the last four no sea ice.
- Winter forecasts made before 3.0.19 from HAFS starts, or from Earth-2 starts on GFS land: they had half the snow.
- Forecasts with CAMMGMP (`mp_physics = 11`), Morrison with CESM aerosols (`40`) or NTU (`56`) under moist theta, made
  with 2.9.12 to 3.0.18: those schemes heated the air on every step.
- Starts from ECMWF on Noah or Noah-MP made with 3.0.19: their soil water was dried.

[Changes in each release](https://github.com/recastsystems/arwen/blob/v3.1.5/CHANGELOG.md) · [Release notes and checksums](https://github.com/recastsystems/arwen/releases/tag/v3.1.5)

## More about installing

Pip installs four matching companions. `gpuwm-data` supplies physics tables, `gpuwm-kernels` and `gpuwm-kernels-startup`
prebuilt kernels, and `gpuwm-native` the native programs for decoding, preprocessing and rendering. A few programs and the
two large Thompson tables are fetched from the release on first use. The smaller `gpu-cu13` and `gpu-cu12` extras install
just the GPU runtime. The setup guide covers staging everything ahead of time, computers without a network, and source
builds. [Setup guide](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/SETUP.md)

`gpuwm fetch-tables forecast.toml` stages the physics tables and WRF's monthly aerosol climatology that forecast reads, and
nothing else: for the default suite finer than 4 km (HRRR's aerosol-aware Thompson, `mp_physics = 28`) that is HRRR's own
Thompson tables and the 225 MB aerosol file. A run stages whatever of them is missing itself, before its forecast starts,
and stops by name if it cannot; offline, `gpuwm fetch-tables forecast.toml --from DIR` takes them from a folder.

From a source checkout, `bash install.sh` on Linux or `powershell -File install.ps1` on Windows builds the native components.

One domain split across several cards (`--devices N`) runs at full speed only on free-threaded Python 3.14t. On an
ordinary Python the split runs, but its card threads take turns: two cards ran at 0.78 times the speed of one, and four
cards took 289 s per forecast hour against 130 s on 3.14t. For several cards, on Linux:

```bash
uv venv --python 3.14t .venv-t && uv pip install --python .venv-t/bin/python 'gpuwm[gpu-cu13]==3.1.5'
.venv-t/bin/gpuwm doctor   # it runs itself with PYTHON_GIL=0
```

`bash install.sh` makes its environment on 3.14t by itself.

The MPAS forecast commands also need gpuwm-hex 0.7.5 or newer in the same environment, on Linux, with the extra that matches:
`gpuwm-hex[gpu-cu13]` beside `all-cu13` or `gpu-cu13`, and `gpuwm-hex[gpu-cu12]` beside `all-cu12` or `gpu-cu12` (its plain
`gpu` extra is CUDA 12, and in a CUDA 13 environment it would replace the toolkit and add a second CuPy).
[ArWen with gpuwm-hex](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/WITH-GPUWM-HEX.md)

The integration kit of 3.1.0, with the developer guide, command and plan examples, catalogs and client design notes, is on the
[release pages](https://github.com/recastsystems/arwen/releases).

### Without an NVIDIA GPU

On a CPU, `python -m pip install gpuwm==3.1.5` installs the base package.
It can fetch data, prepare inputs with `gpuwm prep --preprocess-backend cpu`,
run `gpuwm doctor`, render existing output and extract soundings. Forecast
stepping requires a GPU, including through `gpuwm.core.dycore.step`. NumPy states support preparation and export.
For a CUDA installation, `gpuwm check` sizes the forecast and `gpuwm doctor` identifies the runtime and matching extra.
[CPU preparation walkthrough](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/WITHOUT-A-GPU.md)

On supported AMD hardware, the experimental backend is opt-in with
`--backend amd` or `GPUWM_BACKEND=amd`. The backend guide lists the ROCm
installation steps, single-card measurements and numerical limits.
[AMD backend](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/amd-backend.md)

## Forecast timings

Regional, seconds of wall time per forecast hour at 3 km with full physics and hourly output, gpuwm 3.0.14 on 96 GB GPUs of compute capability 12.0:

| Grid | 1 GPU | 2 | 4 | 8 |
|---|---|---|---|---|
| 600 x 480 km, 200 x 160 x 49 | 7.3 | | | |
| 1500 x 1200 km, 500 x 400 x 49 | 33.0 | | | |
| 3600 x 3600 km, 1200 x 1200 x 50 | 228 | 132 | 77 | 54 |
| CONUS, 1799 x 1059 x 50, 20 s step | | 164 | 86 | 60 |

With nothing set, a 300 x 300 x 49 forecast at 3 km from HRRR on a 16 GB GPU took 20.5 s of model steps per forecast hour with the 3.1 line as it stood on 21 December 2026; 3.0.18 took 30.5 s. [Commands and statistic of each row](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/benchmarks.md) · [More timings](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/HARDWARE.md#throughput-reference-points)

### MPAS global

With the `gfs_v17` suite at 60 km, the 24-hour binary64 forecast from 21 May 2024 00 UTC recorded its final output modification after 673.1 seconds with cold caches and 347.6 seconds with warm caches. Both used one reserved 96 GB GPU of compute capability 12.0 (the exact model is recorded in both receipts), 163,842 cells, 55 levels and a 360-second step. Elapsed time starts at launch and includes initialization and hourly output up to that file modification. The receipts identify engine `fbf7a4d20d` and hex `0037af998`. The hex benchmark page gives the measured differences, timings by mesh, source revisions and rerun commands. [Benchmark tables](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.0/tree/docs/benchmarks.md) · [Cold receipt](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.0/tree/benchmarks/receipts/global-60-cold.json) · [Warm receipt](https://github.com/recastsystems/gpuwm-hex/blob/v0.7.0/tree/benchmarks/receipts/global-60-warm.json)

## Guides

- Forcing, nests and physics. [Configuration](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/CONFIGURATION.md) · [Sources](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/SOURCES.md) · [Physics](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/PHYSICS.md) · [Smoke and air quality](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/SMOKE-AND-AIR-QUALITY.md)
- WRF inputs, forecast restarts and multi-GPU runs. [Pipeline stages](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/PIPELINE-STAGES.md) · [WRF inputs](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/WRF-INPUTS.md) · [Multi-GPU guide](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/MULTIGPU.md)
- Sensitivity to the starting state. [Adjoints and their checks](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/adjoint.md) · [PyTorch interface](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/ad-torch.md)
- Speed benchmarks: case, commands and statistic of each row. [Benchmark recipe](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/benchmarks.md)
- The best rotating storms of a finished forecast, again at 100 m, with one command. [Hunting storms](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/HUNT.md)
- Storm surge and coastal flooding from a finished forecast. [Storm surge](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/SURGE.md)
- Commands, output fields and products. [CLI manual](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/CLI-USER-MANUAL.md) · [Fire danger](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/FIRE-DANGER.md) · [Output variables](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/OUTPUT-VARIABLES.md) · [GRIB2 export](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/grib2-export.md)

Sub-kilometer storm diagnostics are not resolved tornado dynamics;
the [scale note](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/RESOLVED-SCALE.md) explains their interpretation.

The provenance index identifies the upstream sources and verification records for individual physics ports. [Source provenance](https://github.com/recastsystems/arwen/blob/v3.1.5/PROVENANCE.md)

## Report a problem

A problem report includes the gpuwm version, platform, command and error text.
`gpuwm report RUN --output diagnostics.zip` collects diagnostics for a run.
The reporting guide lists the contents to review for private information before
sharing the archive. [Reporting guide](https://github.com/recastsystems/arwen/blob/v3.1.5/docs/public/REPORTING-A-PROBLEM.md) · [GitHub issues](https://github.com/recastsystems/arwen/issues)

ArWen is research software. Use official meteorological services for safety
warnings. The engine uses the Apache 2.0 license. Third-party components
retain their terms. [License](https://github.com/recastsystems/arwen/blob/v3.1.5/LICENSE) · [Notices](https://github.com/recastsystems/arwen/blob/v3.1.5/NOTICE)
