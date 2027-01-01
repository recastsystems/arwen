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
| `GPUWM_FLAT_FAST=1` | off | A domain with forced edges and no map factors (a made-up world) takes the joined kernels of a domain on a map, with factors of one. Faster; the last digits differ. |
| `GPUWM_RK_STAGE_FUSED=0` | `wide` | The separate kernels of a Runge-Kutta stage in place of the joined one. The joined ones run in fast arithmetic: one for `use_theta_m = 1`, one for `use_theta_m = 0` in the stages that advect explicitly. |

One Python process runs one numerics mode. To change between fast, strict and WRF-exact, start a new process.

## Health checks

| Variable | Without it | What it does |
|---|---|---|
| `GPUWM_LATE_VERDICTS=0` | on | The run waits for each health scan and each radiation guard. Without it they are read at most one step of the outer domain later, and always before a history file, a checkpoint or a nest move. The checks and the forecast are the same. |

## A storm nest

These act in a `gpuwm downscale` child with NSSL or Thompson microphysics (`mp_physics` 18 or 8), whole or in tiles, on a
card of the RTX 30, 40 or 50 series. The run prints one line at its start when a nest keeps the ordinary steps, with the
settings that keep it there.

| Variable | Without it | What it does |
|---|---|---|
| `GPUWM_LES_FAST=0` | automatic | The ordinary mixing and transport of a child without a boundary-layer scheme (`bl_pbl_physics = 0`), in place of the joined ones. [Which children take them](LES-FAST.md). |
| `GPUWM_NSSL2_DEEP_FALLOUT=1` | off | Use two columns per block for fast NSSL sedimentation at 129 to 320 levels on SM 12.0 with NVRTC 13.4.92. Other combinations keep the usual solver. |
| `GPUWM_STORM_NSSL=0` | on | The radar of an output step in a pass of its own, in place of the joined one with the last part of the microphysics. |
| `GPUWM_SHINHONG_ONE_PASS=0` | on | The shared column sweeps of the Shin-Hong boundary layer in place of the column that reads each level once. Same values. Domains with 20 to 128 levels and no ocean currents, RTX 50 cards. |
| `GPUWM_STORM_SHINHONG=0` | on | The separate column sweeps of the Shin-Hong boundary layer in place of the shared one, in any domain with 20 to 128 levels. RTX 50 cards. |

## A run that must go on beside a game

All are off without the variable, and a run then keeps every word it had. They are read when a run builds its model, act in fast
arithmetic, and are refused by strict numerics and `GPUWM_WRF_EXACT=1`, except the memory ceiling.

| Variable | Without it | What it does |
|---|---|---|
| `GPUWM_NOAH_TRUE_LONGWAVE=1` | WRF's line | Noah's ground gives off its true longwave. WRF takes it from a straight line about the air temperature, which is far too little where dry ground stands 50 C and more over the air. |
| `GPUWM_SKIN_CAP_K=350` | the run stops at 400 K | Skin and soil warmer than this are held at it (320 to 400 K), and colder than 160 K at that. The log says so once, with the place and the highest temperature met. A temperature that is not a number still stops the run. |
| `GPUWM_CALM_SUN_EXCHANGE=0.008` | WRF's MM5 scheme | Sunlit land without snow keeps at least this heat exchange coefficient (m/s), in full from 400 W/m2 of sunshine. With the MM5 surface layer (`sf_sfclay_physics` 1 or 91). |
| `GPUWM_ENERGY_SUMS=0` | on | The running sums `ACSWDNB`, `ACHFX` and their like are neither kept nor written to history. No other value changes. |
| `GPUWM_CARD_MEMORY_MIB` | what the card has free | The most card memory a run of the `gpuwm` command takes in all, the driver's share included. The engine limits its own pool so far below it that the driver's part fits beside it; the driver itself knows no limit, and in runs of two domains the driver's count stayed 34 MiB and more below ceilings of 1300 to 3000 MiB. Radiation then works in smaller pieces. A run whose start alone takes more says so and does not begin; one that needs more for a step stops for lack of memory. A program that runs the engine itself calls `gpuwm.core.card_room.keep_inside(MiB)` after it has built the model, and again to change the number. |

What the first three do to the weather, read on two domains of 900 and 300 m with Thompson, Shin-Hong, the MM5 surface layer and
Noah, on a sunny July day with almost no wind:

- True longwave: ordinary land at noon is 0.2 C cooler at the ground and 0.05 C at 2 m, and gives the air 2 % less heat (211 for
  215 W/m2). On a bare, dry plateau 5 km up, the ground is 1.1 C cooler, its hottest place 2 C (343 K for 345 K), and the
  air gets 5 % less heat. A single dry column at 420 hPa in calm sunshine settles at 361 K, where WRF's line takes it to 401 K.
- Skin cap: nothing where no ground is that warm. A cap is for ground that has gone wrong; the true longwave takes away the case
  it was made for.
- Calm-sun exchange: it acts on 13 % of the land, mostly dry and smooth ground in a breath of wind. There the ground and the air at
  2 m are 1.4 C cooler at noon, and the hottest ground of the day is 317 K in place of 321 K. The other land changes by about
  0.1 C. WRF's scheme runs through the same day without trouble, so this is a matter of taste and no repair.

## A domain in tiles

These matter only for a run in [tiles](TILES.md). None of them changes a value of the forecast.

| Variable | Without it | What it does |
|---|---|---|
| `GPUWM_WINDOW_EDGE_FIELDS=1` | off | For eligible single-card windows, copy the specified boundary of acoustic pressure velocity and radar reflectivity when the step replaces the interior. A restart, frame or other reader still receives the complete fields. |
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
| `GPUWM_RESUME_UPGRADE=1` | off | Experimental. Resume a verified forcing prefix after a preprocessing bridge rebuild or a change of child cache writer version. Bridge names, ABI and prepared data must still match. |

## Compiled programs

| Variable | Without it | What it does |
|---|---|---|
| `GPUWM_SOURCE_CACHE_DIR` | beside CuPy's kernel cache | Where the single-precision form of each kernel is kept between starts. An empty value keeps none. |

## A live run beside a game

| Variable | Without it | What it does |
|---|---|---|
| `GPUWM_LIVE_CARD_MIB` | the card's memory | [`gpuwm.live`](LIVE.md) takes the card for one with this much memory, for trying what a smaller card gets. |
| `GPUWM_LIVE_CARD_FACTOR` | `1` | The speed of this card against an RTX 5070 Ti, which `prefer="clock"` counts with. |

For example, a tiled run on a computer that is short of system memory:

```sh
GPUWM_ASYNC_HOST_HISTORY=0 gpuwm downscale parent/ --child-config child.toml --out child-run
```

In Windows PowerShell, set the variable first: `$env:GPUWM_ASYNC_HOST_HISTORY = "0"`.
