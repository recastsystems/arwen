# Speed and memory switches

A plain run needs none of these: every fast path that suits a run is on by itself. They are environment variables, read
when a run starts, for comparing a run with and without one path or for a computer with little memory to spare. Settings
that belong to a forecast are in [SETTINGS.md](SETTINGS.md); the fused fast paths (`ARWEN_PLUS`) have
[a page of their own](../arwen-plus.md).

Where a switch takes `1` or `0`, `true`, `yes` and `on` mean `1`, and `false`, `no` and `off` mean `0`.

## Arithmetic

| Variable | Without it | What it does |
|---|---|---|
| `GPUWM_NUMERICS=strict` | fast | Strict arithmetic: no contracted multiply-adds and no fast paths. |
| `GPUWM_WRF_EXACT=1` | off | WRF's own arithmetic, for comparing with a WRF run bit by bit. The slowest mode. |
| `GPUWM_FAST_DEFAULTS=0` | on | The path of version 3.0.12, without the speed paths of dynamics, microphysics and radiation that came after it. |
| `GPUWM_RK_STAGE_FUSED=0` | `wide` | The separate kernels of a Runge-Kutta stage in place of the joined one. The joined ones run in fast arithmetic: one for `use_theta_m = 1`, one for `use_theta_m = 0` in the stages that advect explicitly. |

One Python process runs one numerics mode. To change between fast, strict and WRF-exact, start a new process.

## A storm nest

These act in a `gpuwm downscale` child with NSSL or Thompson microphysics (`mp_physics` 18 or 8), whole or in tiles, on a
card of the RTX 30, 40 or 50 series. The run prints one line at its start when a nest keeps the ordinary steps, with the
settings that keep it there.

| Variable | Without it | What it does |
|---|---|---|
| `GPUWM_LES_FAST=0` | automatic | The ordinary mixing and transport of a child without a boundary-layer scheme (`bl_pbl_physics = 0`), in place of the joined ones. [Which children take them](LES-FAST.md). |
| `GPUWM_STORM_NSSL=0` | on | The radar of an output step in a pass of its own, in place of the joined one with the last part of the microphysics. |
| `GPUWM_STORM_SHINHONG=0` | on | The separate column sweeps of the Shin-Hong boundary layer in place of the shared one. RTX 50 cards. |

## A domain in tiles

These matter only for a run in [tiles](TILES.md). None of them changes a value of the forecast.

| Variable | Without it | What it does |
|---|---|---|
| `GPUWM_SHARE_TILE_WORKSPACE` | by size | The two tiles on the card share one working memory when a tile has more than 100,000 columns, its edge included. `1` shares at any size, `0` never. Sharing saves card memory, not sharing lets more copies overlap. |
| `GPUWM_DEFER_SWEEP_CHECKS=0` | on | Checks each sweep before the next one starts to load. By default the check runs beside the loading; output, health, checkpoint and last steps are always checked first. |
| `GPUWM_BATCH_MEMCPY=0` | on | One copy per field between system memory and card, in place of one batch per tile. The batch needs a CUDA 13 driver. |
| `GPUWM_TILES_KEPT` | by proof | The run looks at what a step leaves on a tile for the next part of the domain. A latitude or longitude of another part stops the run, with the name of what holds it. Any other value it does not know is one line in the log. `stop` stops at both, `allow` at neither. |

## A nest that follows

| Variable | Without it | What it does |
|---|---|---|
| `GPUWM_FOLLOW_AHEAD=off` | on | The next segment of a `--follow` child is prepared only when the present one has ended. The files are the same, each move takes longer. |
| `GPUWM_FOLLOW_STILL=1` | off | Experimental. A `--follow` child whose box stays where it is goes on with the state on the card; without it, or where it cannot, the next segment starts from the checkpoint. It acts only on a whole child on one card in fast numerics, on its own terrain, with NSSL microphysics (`mp_physics = 18`) and the RUC land surface, and without lakes, land mosaics or time-series sites. Where it does not act, the log says why. Checkpoints and histories are written as before. |

## History and checkpoints

| Variable | Without it | What it does |
|---|---|---|
| `GPUWM_HISTORY_COMPRESSION=none` | `deflate` | Classic NetCDF files without compression. Same values, about three times the size. |
| `GPUWM_HISTORY_COMPRESSION_LEVEL` | 4 | Compression level, 1 to 9. |
| `GPUWM_HISTORY_COMPRESSION_THREADS` | every one up to 8, then all but 3, at most 12 | Processor threads that compress a history file. `0` takes every processor. |
| `GPUWM_ASYNC_HOST_HISTORY=0` | on | A forecast in tiles waits until its history file is written. By default the file is written from a copy while the forecast goes on, where system memory has room for the copy. |
| `GPUWM_HISTORY_QUEUE_BYTES` | a quarter of system memory, at most 64 GiB | System memory for history files that wait to be written. |
| `GPUWM_CHECKPOINT_PINNED=0` | on | Checkpoints are copied from the card without page-locked memory. |

## Compiled programs

| Variable | Without it | What it does |
|---|---|---|
| `GPUWM_SOURCE_CACHE_DIR` | beside CuPy's kernel cache | Where the single-precision form of each kernel is kept between starts. An empty value keeps none. |

For example, a tiled run on a computer that is short of system memory:

```sh
GPUWM_ASYNC_HOST_HISTORY=0 gpuwm downscale parent/ --child-config child.toml --out child-run
```

In Windows PowerShell, set the variable first: `$env:GPUWM_ASYNC_HOST_HISTORY = "0"`.
