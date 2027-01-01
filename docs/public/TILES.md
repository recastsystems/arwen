# Tiling a domain that does not fit on the card

[`[devices]`](MULTIGPU.md) is the resident split across cards; `[tiles]` is the stream through a
card. Beside `[devices]`, `[tiles]` streams one domain over all the cards when their split does
not fit them ([multi-card refusals](MULTIGPU.md#refusals)).

**This page is not [Streaming: forecasts that run as their source posts](STREAMING.md).** That page
is about when a forecast starts and waits against a source still posting its
cycle, and the `gpuwm stream PLAN.toml` controller. This page is the `[tiles]` table, which runs
one domain out of core on one card. The two share no configuration and no
code path, and either can be used without the other.

How large a domain one card holds resident is what `gpuwm domain` prices for
that card. For the default 3 km suite
(`thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1`, 49 levels), started from
the HRRR at 41.5 N 94 W for 6 hours with nothing else set
(`gpuwm domain --point 41.5,-94 --source hrrr --cycle 2024-05-21T18 --hours 6 --root-dx 3 --card 32gb`),
it writes:

| Card | Grid cells | Area | Set aside |
|---|---:|---:|---:|
| 12 GB | 584 x 466 | 1752 x 1398 km | 1.62 GiB |
| 16 GB | 694 x 556 | 2082 x 1668 km | 1.76 GiB |
| 24 GB | 868 x 694 | 2604 x 2082 km | 2.35 GiB |
| 32 GB | 1012 x 810 | 3036 x 2430 km | 2.89 GiB |
| 48 GB | 1038 x 830 | 3114 x 2490 km | 2.70 GiB |
| 96 GB | 1038 x 830 | 3114 x 2490 km | 3.08 GiB |

"Set aside" is the card memory the wizard reserves before it prices the domain.
The 48 and 96 GB rows are bounded by the HRRR's own grid, not by the card: the
domain search stops at the edge of the source. Started from GFS, a 48 GB card
holds 1280 x 1024 cells and a 96 GB card 1838 x 1470;
`gpuwm domain --source gfs --card 96gb` prices it. Other physics, more
levels or nests change every row; `gpuwm domain --card N` (or `--vram-gib N`)
prices the configuration at hand, and `tests/test_readme_card_table.py` checks
these rows against the wizard. A domain larger than its card is what `[tiles]`
is for.

## How large a domain can be in tiles

The computer's memory sets the size, more than the card: the whole domain lives there. The planner gives these largest
domains for the same 3 km suite, started from GFS for 6 hours
(`gpuwm domain --point 41.5,-94 --source gfs --cycle 2024-05-21T18 --hours 6 --root-dx 3 --card 16gb --tiles auto`), on a
computer with 6 GB of its memory in use by other things:

| System memory | System | 12 GB card | 16 GB card | 24 GB card | 32 GB card |
|---:|---|---:|---:|---:|---:|
| 32 GB | Windows, WSL2 | 1088 x 872 | 1098 x 878 | 1098 x 878 | 1098 x 878 |
| 32 GB | Linux | 1184 x 948 | 1192 x 952 | 1192 x 952 | 1192 x 952 |
| 64 GB | Windows, WSL2 | 1504 x 1204 | 1568 x 1256 | 1576 x 1262 | 1576 x 1262 |
| 64 GB | Linux | 1732 x 1386 | 1822 x 1458 | 1824 x 1460 | 1824 x 1460 |
| 128 GB | Windows, WSL2 | 2000 x 1600 | 2000 x 1600 | 2000 x 1600 | 2000 x 1600 |
| 128 GB | Linux | 2000 x 1600 | 2000 x 1600 | 2000 x 1600 | 2000 x 1600 |

Under Windows (WSL2) the driver pins about half of the memory WSL2 has, so a table row counts the memory given to WSL2
(`memory=` in `.wslconfig`), not the memory in the computer. 2000 x 1600 is where the search around a point stops,
6,000 km; `--point-extent-km` widens it. These are the planner's sizes, not runs. `gpuwm domain --tiles auto`
sizes the computer it runs on, `gpuwm go CONFIG --dry-run` says whether a configuration fits, and
`python tools/tile_sizes.py` writes this table.

`[tiles]` turns on the out-of-core mode: **the whole domain lives in
pinned host RAM and one tile of it at a time is cycled through the GPU**.
The forecast is not an approximation of the resident one — it is bit-exact
against it, carrier by carrier, at every physics rung of the gate, on a real
Lambert projection with real terrain and specified lateral boundaries.
[What was compared](#what-was-compared) lists the suites whose whole and tiled
forecasts were run from a real start and compared.

That holds when both start from the same preparation. Preparation on the
CPU and on the card give slightly different start states (about 5e-4 K in
temperature, and the last digits of the ice, rain and droplet numbers that
the analysis lacks), and a forecast grows that difference like any other. With
`--preprocess-backend auto`, the default, a machine whose card can be used
prepares there, with `[tiles]` and without, so a streamed run and a resident
one of the same configuration start from the same words. A preparation larger
than the free card memory runs there in batches and gives the same words too.
A machine without a card it can use prepares on the CPU. To compare runs of
two machines, prepare both with the same `--preprocess-backend`.

## Turning it on

`gpuwm go`, `gpuwm run` and `gpuwm downscale` turn it on by themselves for a
domain the card cannot hold whole, and say so in one line. To run in a set amount of card memory instead, see
[A limit on the card memory](#a-limit-on-the-card-memory).

```bash
gpuwm go conus5km.toml
```

```
go: memory -- the resident forecast does not fit this card (53.69 GiB against 30.46 GiB free) and this config names no [tiles] mode, so it streams: [tiles] mode = 'auto' (identical output; --tiles off restores the refusal)
```

A domain that fits stays whole.  `--tiles off` keeps every domain whole and
refuses one that does not fit, with the memory it needs and the memory that
is free; `--tiles on` streams whatever the size.  A run over several cards
(`--devices`) and one with `--no-memory-gate` are left as they are.  The same
choice can stand in the configuration:

```toml
[tiles]
mode = "auto"
```

That is the whole configuration for a normal run — and it is also the
per-domain configuration: the same table may sit inline on a `[[domain]]`
as `tiles = { mode = "auto" }`, which overrides the tree-wide one for that
domain (see [Saying which end streams](#saying-which-end-streams-tiles-is-per-domain)).
Three modes:

| `mode`  | what happens |
|---------|--------------|
| `"off"` | the default.  The run is exactly the run it was before this feature existed — same call, same function, same bytes, same fingerprint. |
| `"auto"` | the planner (`tilestream.autoplan`) sizes the resident domain against the card.  It fits → **nothing streams**; it does not → the domain streams with the tiling the planner chose, as long as that tiling does no more than `max_redundancy` (4.0×) the necessary work.  When no tiling within that limit fits, a domain whose resident envelope still fits the card's measured free memory runs resident inside the 0.5 GiB kept back for other programs, and says so; otherwise the run is refused before the download, with the numbers and what works. |
| `"on"`  | stream regardless.  For benchmarks and for the bit-exactness proof; a forecast wants `"auto"`. |

Some settings need the whole domain on the card, and a domain that uses one
does not run in tiles:

- dust on a periodic domain;
- `obs_scl_neg_qv_innov = 1` with `obs_nudge_mois = 1` in the nudging toward reports;
- the Tiedtke cumulus scheme (`cu_physics = 6`) in strict numerics, except in tiles of whole rows;
- `[spectral_numerics]` with a `mode` other than `"off"`;
- the switches `GPUWM_SPARSE_RADIATION=1`, `GPUWM_MULTIRATE_PBL_EXTRAP=ab2` and `GPUWM_MULTIRATE_MP_STEPS` above 1;
- a `gpuwm downscale` child with `mp_physics = 40` and aerosol (`aercu_opt`) under Kain-Fritsch.

With `mode = "on"` the configuration is refused before the run, by the name of the setting; `auto` runs the domain whole, or
says before the download that it does not fit.  The `[radar_heating]` table supports one grid or a
prepared tree of fixed grids with separate `windows = "heating/{domain}"` series.

Chemistry (`chem_sets = "smoke"`, `"dust"`, `"gocart_primary"`, `"cams_aq"`
and the two GOCART sulfur sets with `cams-oxidants`) runs in tiles.
A run whose smoke does not fit the card whole goes into tiles, and says so.
A cumulus scheme may run with them, and lifts the smoke or the dust.
Every tracer has the words of the whole run. The checkpoint's mass bookkeeping (`chemdiag_ledger_*`),
which no step reads, is added up tile by tile and differs from the whole run's in its last digits:
by at most 5.5e-11 of the sum in a 20-minute run with dust, sea salt and carbon, and by up to 3.6e-9 of a small sum
in the comparisons of 16 steps.
Where `mode = "off"` is written in the file or `--tiles off` is given, or where no tiling
fits either, it goes on without smoke, and says so.

Wind farms, three-dimensional cloud shadows (`cloud_shadow_3d = 1`), the storm-cell lightning schemes
(`lightning_option = 1` and `2`) and trajectories (`traj_opt = 1`) run in tiles, on one card or several. The run puts
the domain's turbine power, cloud, storm cells and points together over all tiles before a tile reads them.

SASE (`bl_pbl_physics = 900`) takes its constants from sums over the whole domain and runs in tiles, on one card or
several, and over the cards of `[devices]`. Before each step that calls it the tiles go once as far as the scheme and
give what the sums are made of (24 bytes a cell of host memory), so each comes up twice; `bldt` above zero makes that
rarer. The sums are the undivided run's own, so the tiling does not change them.

Tiedtke convection (`cu_physics = 6`) runs in any tiles.  In strict numerics
(`GPUWM_NUMERICS=strict`) it runs in tiles that are as wide as the domain,
because there, as in WRF, one convecting column counts for its whole row: `auto` plans
such tiles when the domain does not fit whole; with a pinned tiling, set
`tile_nx` to the domain's `nx`.  Over several cards, cut the domain in y only
(`[devices] grid = "2x1"`).

A run in tiles looks at its first steps for anything a scheme keeps from one
tile to the next: a latitude, a count, a word on the card.  The domain's own
values travel with the tiles.  A latitude or longitude that belongs to another
tile stops the run, by the name of the scheme that keeps it.  Any other value the
run does not know is one line in the log.

A `[tiles]` table with `vram_budget_bytes`, `host_budget_bytes`, `max_redundancy`,
`store`, `write_mode` or `pipeline` and no `mode` is `"auto"`.

`auto` does not stream a domain that fits, because streaming is not free.
Measured tiling tax against the identical resident run (dry, RTX 4090,
1024² × 49, 150 steps): tile 128 → 1.359×, tile 256 → **1.217×**, tile 512 →
1.346×.

What counts is the card memory that is free. When another program holds part of
the card, `auto` puts a run into tiles that the empty card would hold whole, and
the start says how much is free and what the run needs whole and in tiles. It
leaves 0.5 GiB more for the other program than `on` does, so where `auto` finds
no tiles that fit, `--tiles on` may still find some.

Nor does `auto` stream a domain in tiles too small to pay for themselves.
Every tile repeats its halo cells and launches its own kernel sequence, so
a tiling past the limit costs far more than its columns.  Measured on a
206×204×49 3 km domain that missed its resident budget by 0.3 GB: streamed
in 1,190 tiles of 6×6 at 49.95× the necessary work, each 15 s step took
237 to 547 s, against 0.6 to 1.9 s resident on the same card.  Every streamed
plan names its tile size, tile count and redundancy in the review
(`gpuwm run-plan --estimate`), in `gpuwm go`'s log and on the forecast's
run log line, and the pace the review quotes counts the redundancy and the
cost of each tile.

The optional keys are for benchmarks and controls, not for forecasts:

```toml
[tiles]
mode = "on"
tile_nx = 512          # pin the tiling instead of asking the planner
tile_ny = 512
nbuffers = 2           # tile i+1's gather overlaps tile i's compute
store = "host"         # "device" keeps the store in VRAM: tiling without transport
write_mode = "ring"    # one store + a few per cent, vs "shadow"'s two stores
host_budget_bytes = 47244640256   # /proc/meminfo lies inside a container
```

A surface that is off must be empty: `mode = "off"` with a `tile_nx` set is a
refusal, not a hint, so a run cannot start streaming because a block was
inherited and a mode was flipped somewhere else.

Beside `mode = "auto"` the same keys wait for the planner's first answer: a
domain that fits the card stays whole, and one that does not is cut as they
say. `--tiles auto` on the command line leaves the planner free and says which
keys of the file it sets aside.

`halo` need not be set: the run takes the number of cells one step reads past
the edge of a tile by itself: `10 + 3*time_step_sound//2`, one more where the
transport is limited (`moist_adv_opt` or `scalar_adv_opt` 1, 2 or 4, the
default among them), two more instead with updraft helicity, and more with
terrain shadows.  A smaller one would give a wrong forecast, so it is refused,
and the message names the number needed.  A file that lacks only the limiter's
cell, as 3.1.3 and earlier took it, runs with the right number, and one line
says so.  A larger one gives the same forecast, slower.

A tile and those cells on both sides of it must fit in the domain, unless it
wraps around, and an edge between two tiles must keep some distance from the
domain's own edge.  A `tile_nx` or `tile_ny` that does not allow that gives way
to the fewest tiles that run, and one line names the size.  A tile as wide or
as high as the domain needs no room there and runs as it is.

## What it does not change

* **The answer.**  A streamed domain and a resident one produce identical
  bytes.  Held by `tilestream/test_gate.py` (57 physics cases, 16 rungs, every
  negative control), `tilestream/test_join.py` (a real forecast
  configuration, 229 carriers), `tests/test_tiled_first_step_gpu.py` (each
  P3 scheme, and RUC and MYNN with either radiation, from a run's first step,
  and its first history frame), `tools/tiles_door_legs.py` `LEG=C` (RUC and MYNN
  through `gpuwm run --met-em`, whole and tiled) and
  `tests/test_tiled_hail_size_gpu.py` (Thompson graupel-hail, `mp_physics = 38`:
  its three hail-size rows, `GRAUPEL_MVD`, `GRAUPEL_MVD_MAX` and
  `GRAUPEL_DENSITY`, carried by the tiles and published as a resident run
  publishes them).
* **The restart contract.**  `[tiles]` contributes nothing to the restart
  identity, deliberately: a checkpoint written by a resident run resumes
  streamed and one written streamed resumes resident.  That is the operation
  the mode exists for — a forecast that outgrew its card resuming on the card
  it outgrew — and binding the mode into the fingerprint would refuse it.
* **The loop.**  Output cadence, restart cadence, diagnostics and nest
  coupling are the model's, unchanged.  Streaming replaces one thing: the
  callable that takes one model step.
* **Noah-MP.**  From 3.0.12 to 3.0.15 `tilestream/test_gate.py` failed its
  Noah-MP rows before they ran: the gate builds each tile buffer with one
  warm-up step, which compacted Noah-MP's list of land columns on the
  buffer's own surface, and the check that a tile holds only gathered
  geography refused that list.  3.0.16 drops the list when a run takes its
  buffers, and the gate passes every row.  `gpuwm go` builds its buffers
  with no warm-up step, so its forecasts were not affected: a 3 km
  HRRR-started Noah-MP run streamed in 96 x 96 tiles writes the resident
  run's history, every field the same bytes at 1, 2 and 3 h, before this
  fix and after it.

## What was compared

Each row is one real start run twice, whole and with `--tiles on`, on one card, and every variable of every history frame compared
byte for byte.  All are 3 km with 49 levels, but for the last, 12 km.  Nothing differed in any of them.

| door | start | suite | length |
|------|-------|-------|--------|
| `gpuwm run --met-em` | Great Lakes, 15 Feb 2014 00Z, ERA5, 294 x 296 | Thompson (8), MYNN, RUC, RTE-RRTMGP | 6 h, 7 frames |
| `gpuwm go` | 41.5N 94W, 21 May 2024 15Z, HRRR | the HRRR suite: Thompson aerosol (28), MYNN, RUC, legacy RRTMG | 6 h, 7 frames |
| `gpuwm go` | the same | the same with RTE-RRTMGP | 1 h; two slabs of `[devices]` equal as well |
| `gpuwm run --met-em` | the Great Lakes start, by night and with the clock moved to 15Z | Thompson, MYNN, RUC, with RTE-RRTMGP and with legacy RRTMG | 2 min |
| `gpuwm run --met-em` | the 15Z start | one run each with RTE-RRTMGP: WSM6, YSU, Noah, Kain-Fritsch; Thompson, Shin-Hong, RUC; Thompson, MYNN, Noah-MP; NSSL (18), MYNN, Noah-MP, Grell-Freitas; P3 (50), YSU, RUC, cumulus 16; Morrison, MYJ, Noah, Betts-Miller-Janjic; Morrison, MYJ, Noah, Kain-Fritsch; Thompson, MYNN, Noah, lake model | 2 min |
| `gpuwm run --met-em` | the 15Z start | Thompson aerosol (28), MYNN, RUC, legacy RRTMG | 2 min |
| `gpuwm run --met-em` | the Great Lakes start | CAMMGMP (11), GBM (12), Noah, UW shallow convection, RTE-RRTMGP | 2 min |
| `gpuwm run CONFIG` | the Great Lakes start | Thompson, MYNN, RUC, RTE-RRTMGP, whole against two slabs of `[devices]` on one card | 2 min |
| `gpuwm run --wrfinput` | US Midwest at 12 km, 21 May 2024 12Z, GFS, 250 x 200 | Thompson, YSU, Noah, Kain-Fritsch, legacy RRTMG, adaptive time step; four tiles | 1 h, 2 frames |

The two-minute runs take eight steps with radiation on every fourth and the
land surface on every one.  A suite not in the table rests on the engine gates
above, which start from a sounding.

From 2.5.1 through 3.0.18 the `gpuwm run --met-em` rows with RTE-RRTMGP did not
hold.  A whole domain under `gpuwm run --met-em` or `--wrfinput`, and every
domain of a nested tree, solved the RTE-RRTMGP longwave with another rounding of
the Planck source than a tile or a single domain from a configuration file did.
On the Great Lakes start 87 of 191 history variables differed one minute in
(last-bit differences in the longwave heating, which grow as any other does).
Since 3.0.19 every road runs the one solve the tiles ran, so a tiled run is
unchanged and those whole-domain runs differ from 3.0.18's.  Legacy RRTMG was
the same on every road.

## The safety gate has to be told where the domain is

The run loop's per-substep gate — `nan_free`, `w_max`, the CFL, the `swdown`
peak and the radiation call count — used to read the resident `DomainState`.
Under a host store that state is never written again: it holds the condition
the store was FILLED from, so the gate was healthy at t=0 and healthy forever.
MEASURED at 672² × 49, tile 168, with the store poisoned through the tile hook
at step 50 and the state never touched: the run completed **200 of 200
substeps reporting `nan_free=True`**, with `w_max` pinned at 17.272114 for
every one of them, while the store ended with **22 579 196 of 22 579 200**
`w` cells non-finite.  The identical poison applied to a resident run's state
raised at substep 50.

Every quantity in that report is a max fold or an OR fold, so it is
associative and is now taken **per tile inside the sweep**
(`tilestream.health_fold`), over the memory the forecast is actually in.
Float max selects an operand and never rounds, so the folded report is
bit-identical to the whole-domain one — measured equal on every one of
250 substeps × 8 fields, with radiation and cumulus firing on both legs.
It costs a fraction of a millisecond per step and it REPLACES a whole-domain
reduction that a streamed run was paying for on data nobody read.

The full check of every field against its bounds (`gpuwm.core.health`) reads
the store too, or the cards of a split domain. It runs every fourth step and at
every frame and checkpoint, and with `health_debug` after every step. Before
such a step the windows are told to be checked on the card as they pass; if one
fails, the whole store is read, and the message names the field, the cell with
the domain's own numbers, and the step.

## What it costs

Host RAM, and it is the binding constraint at every capacity limit measured.
A single store is 32.3 B/cell dry and, with full physics, what the suite's own
arrays add up to, and never less than 233.3: 233 to 420 B/cell at 49 levels for
most suites.  CAM radiation, whose absorptivities are kept between calls, takes
456, CAM deep convection 519, the FAST_SBM bins 803 (899 with their
[radar rows](FAST-SBM-RADAR.md)) and BEP+BEM urban 2,019.
The planner counts those arrays by name for the configured suite
(`tests/test_tiled_store_price_gpu.py` holds it to the store of every shipped
profile and every registry option).  Through 3.0.18
it used one figure for every suite with a boundary layer and radiation (233.3,
or 279.5 with MYNN or Noah-MP), and the dearer suites prepared a whole start
and then stopped with "store needs 1.18 GiB but budget_bytes is 1.14 GiB".
Every door asks before it fetches or prepares anything, and a store the host
cannot hold is refused there with its size and what may be pinned.

How much may be pinned depends on the system.  On plain Linux it is the memory
that is free when the run starts, less 8 GiB for the system (an eighth of the
memory below 64 GiB) and less a fifth of the rest for the run's own files and
buffers: on a 128 GiB computer with 120 GiB free, about 90 GiB.  Windows and WSL2
stop page-locking at half of the memory, so there it is 47 percent of all
memory: 60 GiB of 128.  Other large programs count against it on plain Linux,
because they hold memory the store would need.  `GPUWM_PINNED_CEILING_BYTES`
states a limit you have measured.

The dry figure
against a measured 44.14 GiB pinned ceiling that is 5476² × 49 dry.  The
planner refuses with `resource="host"` rather than sizing a pinned store from
someone else's memory, and inside a container it will refuse to guess at all
unless `host_budget_bytes` is given — `/proc/meminfo` there reports the
**host's** RAM (measured: 503 GiB reported against a 241.7 GiB cgroup limit).

## What the capacity numbers on this page do and do not say

Every per-cell cost and card capacity above is measured, and each carries the
rung it was measured at. None of them is a capacity multiplier against a
vanilla resident run, and there is no measured full-physics multiplier to
quote. Two figures that look like one are not: the dry per-cell cost is about
8.5× more generous than the full-physics cost (32.26 against 279.5 B/cell),
and a prediction that dry scaling would merely be pessimistic was measured and
refuted — predicted 91% and 7.3×, measured 52.6% and 4.21×.

`tilestream/NO-DRY-NUMBERS.md` lists the specific values that may not be
quoted and why, and it governs this page.

## Streaming nested domains

A parent, child, or both may stream. The parent footprint corridor supplies
live forcing; the child frame corridor and per-tile rolling table windows
consume it. The composed CUDA control in `tests/test_both_streamed_nesting.py`
compares all retained carriers and physics cadence against the resident tree,
including two-way feedback.

### Saying which end streams: `[tiles]` is per domain

`[tiles]` is a **tree-wide default with a per-domain override**.  Any
`[[domain]]` may carry its own inline table, and it replaces the tree-wide
one for that domain entirely — it does not merge key by key, because a
half-inherited tiling ("mode from the tree, store from the domain") is a
configuration nobody can read off the file.

```toml
[tiles]
mode = "on"                    # the default for every domain below

[[domain]]
grid_id = 1
# ... inherits mode = "on": the parent streams

[[domain]]
grid_id = 2
parent_id = 1
tiles = { mode = "off" }       # ... and the child stays resident
```

That is a **streamed parent over a resident nest**, said rather than
inferred, and the inverse — `tiles = { mode = "on" }` on the nest alone,
with no tree-wide `[tiles]` at all — is a **streamed child under a resident
parent**.  Both roads are gated bit-identical to the all-resident tree
(`tilestream/test_nest_executor.py`, `tilestream/test_streamed_child.py`).

The two budget keys, `vram_budget_bytes` and `host_budget_bytes`, are
**refused** on a per-domain table: they name a card, not a domain, and the
tree decision prices every domain against one number.  Set them on the
tree-wide table.

`max_redundancy` is the planner's halo-work limit: the multiple of the
necessary work a tiling may do on halo cells before the planner passes
it over (4.0 when the key is absent).  `auto` honours it and never lifts
it on its own: where no tiling within the limit fits, it runs the domain
resident inside the margin or refuses, as the table above says.  Tiles you
ask for with `mode = "on"` run past it where nothing within it exists, a
domain too small to tile efficiently at its halo for one, and the run says
how many times each step does the work of the whole domain, and what would
make it less.  A number
replaces the limit for both modes, and `false` lifts it for both.  It may
sit on the tree-wide table or on one domain's.

A per-domain road contributes nothing to the restart identity, on the same
law as the tree-wide one: a domain that streamed must be able to resume
resident, and one that outgrew its card must be able to resume streamed.

### Shared budgets and moving domains

`mode = "on"` streams every domain that does not override the tree-wide
setting. Both endpoints may stream, subject to the same shared device and
host memory accounting. A nest that moves streams from host memory: each
move rebuilds its tiles, its ground and its boundary rows there.
With `store = "device"` a domain that moves keeps its store in host memory all
the same, and one line says so.

A nest that is born during the run (`[domain.spawn]`) can run in tiles as well.
It is built tile by tile in host memory at the moment it is born, moves and
retires there, and gives the same numbers as a nest that is whole on the card.
`mode = "auto"` plans this at the start when the card cannot hold the nest beside
its parents, and `tiles = { mode = "on" }` in the nest's own table asks for it.
If the memory is taken after the start, by another program for example, the run
builds the nest in tiles that fit what is left. If none fit, it says that the
nest waits, goes on without it and looks again at the next check for storms.

`mode = "auto"` on a tree is accepted and prices each domain against one
budget.  It is a **joint** decision, not a first-come one: before a streamed
domain chooses its tile, the walk reserves what every domain still undecided
below it needs — a resident price where the domain fits the card, one buffer
of the smallest compute window within the redundancy limit where it does
not, plus each child's coupling corridor at that window.  Without that reservation the parent's tile search took
the largest window that fit (measured: 3.98 of 4.00 GiB, 99.5%) and the child
then met "no tile fits in 0.02 GiB".  The reservation constrains the **tile**
and never the stream-or-resident **verdict**, so an all-resident tree decides
all-resident exactly as before. Both-streamed decisions retain the same
per-domain and coupling-corridor reservations.

Where no road within the redundancy limit fits the tree and the limit is
the first thing that binds, the tree runs resident inside the 0.5 GiB
margin when the card's measured free memory holds the whole tree's
envelope, and says so, as a single domain does.  Every other refusal of a
tree stands in its own words: a shared floor above the budget, a domain
whose host store no tiling can hold, the pinned host copy a moving nest
stages through, and a card no tiling fits even with the limit lifted.

The run receipt's `tiles` block records every grid's decision, its road, its
claim, and — where a reservation was taken — `reserved_bytes` and
`reserved_for`, so a domain that was asked and left resident is
distinguishable from a run that never asked.

### A limit on the card memory

`--tiles-vram-gib GIB` sets the most card memory the tiles may use, and it is all a run in about 10 GiB needs:

```bash
gpuwm go conus3km.toml --tiles-vram-gib 10
```

Every command that runs or writes a forecast in tiles takes it: `run`, `resume`, `go`, `ensemble`, `downscale`, `check`,
`domain`, `import-namelist`, `cyclone-setup`, `race`, `standby` and `research create`. Given alone it turns tiles on. Beside a `[tiles]` table that
is `on` or `auto` it sets `vram_budget_bytes` there and leaves the rest of the table. The limit covers the whole
forecast process: the tiles, the boundary tables, the work space, the programs and the driver's own share. With nests,
keep about 1 GiB free above the limit for the programs' and the driver's share. A limit below what the smallest tiles
need is refused before the run, with both figures. Preparing the input data is a step of its own;
where it runs on the card (`--preprocess-backend cuda`) its memory comes on top.

A run in tiles says what it uses when it starts, in one line: `d01 runs in N tiles of X x Y cells, one after another,
with up to A GiB of card memory (limit B GiB) and C GiB of system memory`. The figures are the plan's.

## Which front doors stream

| door | how the table gets there | `[tiles]` |
|------|--------------------------|-----------|
| `gpuwm run CONFIG.toml` | the `[tiles]` table written in `CONFIG.toml` beside its `[case_data]` table.  `--tiles {off,auto,on}` replaces the table's mode for one run and keeps its two memory budgets; `--tiles-vram-gib GIB` sets the card budget.  With neither, a run the card cannot hold whole runs in tiles by itself. | streams.  The single-domain arm builds through `standalone_domain_builder`; the tree arm builds the whole mapping through `builders_for_tree`, honouring the per-domain tables.  A nest that is born during the run (`spawn`) runs the way the plan at the start says, whole or in tiles, whatever its parent and its siblings run in. |
| `gpuwm go CONFIG.toml` | the `[tiles]` table written in `CONFIG.toml`.  The authority stage carries it into the hash-bound `experiment.toml` byte for byte, and the forecast stage reads it there -- no flag, no relay. | streams (the forecast stage is one of the two runners below).  The routing is said before any stage runs: the plan records it, the banner and `--dry-run` print it, and the memory gate prices the streamed envelope -- tile buffers, the measured RRTMGP per-call transient on top of them, and the pinned host store -- before the download.  All selected domains and coupling corridors share the same memory budget. |
| `gpuwm-prepared-forecast` (`python -m gpuwm.prepared_single_domain_forecast`) | the hash-bound experiment's own `[tiles]` table (the `gpuwm go` route), or `--tiles {off,auto,on}`, or `--tiles JSON` -- the same keys as the table, as a JSON object, validated by the same `StreamingOptions.from_mapping`; `--tiles-vram-gib GIB` sets the card budget. `gpuwm sim` takes the same and hands it on.  The flag exists for the native HRRR chain, whose preparer-published authority is rendered from tables built in code and cannot carry a user's `[tiles]`; supplied beside a declared table, the flag is the later statement and replaces it, out loud. | streams (`builders_for_tree`). |
| `gpuwm-prepared-tree-forecast` (`python -m gpuwm.prepared_domain_tree_forecast`) | the hash-bound experiment's own `[tiles]` table, or `--tiles` and `--tiles-vram-gib` as above, which replace it as at `gpuwm run`: here, at `gpuwm sim` and at `gpuwm go --prepared-root`. | streams (`builders_for_tree`). |
| `gpuwm run-plan PLAN.json` | the plan's `config`, inline or by path. | relays whichever of the above the chain dispatches to; the `experiment` chain resolves as `tiles_delivery: tree`. |
| `gpuwm run --met-em DIR --tiles {on,auto}` | the door translates `namelist.input` itself, so a table cannot be written beside it: `--tiles MODE` appends `[tiles] mode = "MODE"` to the translated configuration (`gpuwm.metem_door.with_tiles_table`, the one writer `gpuwm import-namelist --tiles` uses too).  Absent, no table is written and the run is unchanged.  `--tiles-vram-gib GIB` adds the table's `vram_budget_bytes` (a card shared with other work); alone it means `on`.  `gpuwm check --met-em DIR --tiles MODE` prices the same table. | streams through the prepared tree runner, which restores a streamed met_em domain straight into the pinned host store as it restores a native one.  Without `--tiles`, a met_em forecast the card cannot hold resident still streams on its own (`_external_door_streams`), with its restored state kept on the card beside the tiles (a tree with a nest that starts late goes to the host store instead).  A nest that starts late is born from a streamed parent, or into its own store, as it is resident. |
| `gpuwm run --wrfinput DIR --tiles {on,auto}`, `gpuwm go --wrfinput DIR --tiles {on,auto}` | as for `--met-em`: `--tiles MODE` appends the table to the configuration translated from `namelist.input`, and both take `--tiles-vram-gib GIB`, alone or beside it. | streams through the prepared tree runner.  A single domain is read off `wrfinput_d01` straight into the pinned host store, a few rows at a time, and the tiles have all of the card's free memory; without `--tiles`, a domain the card cannot hold takes the same road by itself.  Strict numerics (`GPUWM_WRF_EXACT=1`) takes that road too: a 3 km 701 x 601 x 50 domain run strict for 1 h wrote the same bytes in all 271 variables whole and with `--tiles on`.  So does a WRF restart (`--restart-from wrfrst_d01_...`): each slab lays the restart's carriers over its own rows, and WRF 4.6.1's 3 km 151 x 151 x 50 restart continued 45 min whole and with `--tiles on` wrote the same bytes in all 209 variables of its four frames.  Nests, an analysis and nudging keep the restored state on the card beside the tiles. |

`gpuwm downscale` does the same for a child: one the card cannot hold whole
runs in tiles by itself.  It writes the child's TOML for you, so `--tiles
{off,auto,on}` and `--tiles-vram-gib GIB` are how you choose there; see
[CLI-OPTIONS.md](CLI-OPTIONS.md#gpuwm-downscale).

Two-way feedback (`feedback = 1`) runs with `[tiles]` through every route.  It
needs the same number of levels in the nest and its parent, because the
feedback averages level by level; the refusal names both counts.  A parent and
a nest with different `mp_physics` may feed back: the nest's species become the
parent's before they are averaged, with the same numbers whether the nest runs
whole, in tiles or on several cards.

Every route above reads `[tiles]`, for main domains, nests and moving nests
alike.
