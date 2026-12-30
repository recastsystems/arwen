# gpuwm 3.1.4: every change

This list holds everything since 3.1.2. Install or upgrade with `python -m pip install --upgrade "gpuwm[all-cu13]==3.1.4"`, or
`all-cu12` on Windows (docs/install.md). gpuwm-native, gpuwm-kernels and gpuwm-kernels-startup are new with this version.

## Speed

- **A 300 m nest runs whole on a 16 GB card.** Under a 3 km HRRR run, 700 x 630 x 49 points with NSSL microphysics, MYNN, RUC and
  the severe weather fields run whole on a 16 GB card of compute capability 12.0, where 3.1.2 ran the nest in tiles. The fast parts
  give the fields of the ordinary steps.
- **Storm nests without a boundary-layer scheme take their fast parts by themselves**, whole and in tiles, with NSSL or Thompson
  microphysics, `km_opt = 2`, RUC, dry or moist potential temperature, 49 to 320 levels, 10 to 400 m and 48 cells a side or more:
  up to 2,880 x 640 with NSSL and 500 x 500 with Thompson. The nests `gpuwm domain` writes from HRRR are among them. The start line
  names the settings that keep a nest on the ordinary steps. `GPUWM_LES_FAST=0` turns the parts off (docs/public/LES-FAST.md).
- The fast nest parts run with NVIDIA's compiler packages 13.4.92, 13.2.86 and 12.9.86 on cards of compute capability 12.0. A line
  at the start names a part that is off and the command that turns it on.
- Cards of compute capability 8.9 take the fast nest parts too, with the compiler packages 13.4.92 and 12.9.86, and cards of compute
  capability 8.6 take the fast steps of storm nests with both. Large-eddy nests there differ from the ordinary steps by rounding.
- Large-eddy storm nests take the fast sixth-order filter also with the slope taper and under an HRRR forecast (cards of compute
  capability 12.0 and 8.9).
- Large-eddy storm nests are charged what they hold, so larger ones run whole on a card.
- A whole domain with Grell-Freitas, MYNN and the older RRTMG needs less card memory, and its price counts the stack of its first cumulus
  call on every card.
- **`gpuwm domain` fits larger domains on the same card** on Linux: at 3 km 438 x 350 points on 8 GB, 512 x 408 on 10 GB, 584 x 466 on 12 GB,
  694 x 556 on 16 GB, 868 x 694 on 24 GB and 1012 x 810 on 32 GB; at 12 km from the GFS 374 x 298 on 8 GB, 444 x 354 on 10 GB and
  500 x 400 on 12 GB. Arrays of a step that are never needed at the same time share their memory, with the same numbers in the
  files. A larger domain takes longer by as much, and the command names the option that gives a smaller, faster one.
- `gpuwm domain` never offers a smaller domain for a card with more memory, plans large domains in tiles on 9 to 11 GB cards too, and
  says when the computer's own memory sets the size.
- The RUC land surface takes a shorter pass over the soil columns, in nests and in the 3 km default of `gpuwm domain`.
- A 3 km main domain of up to a full HRRR cut-out runs whole on a 16 GB card where its memory allows, and a run that just misses
  says how much card memory is free and how much it needs.
- **Main domains of ordinary size stay whole on a 16 GB card.** The card memory a whole main domain needs is counted from what such
  runs hold, so 598 x 480 x 49 points with Thompson microphysics run in one piece.
- 449 x 369 points with 122 levels and Thompson microphysics, started from met_em files on a 16 GB card of compute capability 12.0,
  stay whole on the card and take 229 ms a step. 3.1.2 ran this forecast in 8 tiles at 1,989 ms a step.
- MYNN takes as many columns at a time as the card has processors for, in whole domains and in every window of a run in tiles.
- Domains that choose their own time step keep their fields on the card in tiles when the step changes.
- A run goes on while its log, its progress record, a checkpoint and a history frame are written, and a frame is packed on the card
  where that saves time; the pause after a frame is shorter.
- Main domains with moist theta (`use_theta_m = 1`) and `diff_opt = 2`, as in WRF's own example settings, take the fast steps.
- Main domains with fifth-order vertical advection move and mix their water species and number concentrations in fewer passes over
  the card's memory, the 3 km default of `gpuwm domain` among them.
- NSSL microphysics takes its fast form with 65 to 80 levels too, and nests down to 10 m take the storm nest's fast parts.
- Storm nests, and main domains with Thompson microphysics, skip the empty blocks in the transport of their moisture and
  hydrometeors where they run with moist theta (`use_theta_m = 1`), `diff_opt = 1`, `km_opt = 4` and third-order vertical
  advection, with the same results to the last bit.
- **Fast SBM (`mp_physics = 30`) takes much less time a step and less card memory**, with the same results to the last bit.
- NSSL microphysics takes its short column loops up to 128 levels, and its first step above 64 levels leaves up to 3 GB more of the
  card free.
- Every microphysics scheme takes up to 1,024 levels, whole and in tiles. The partly implicit vertical advection runs with up to
  512, and radiation with more than 191 layers.
- **A run in tiles picks its layout by itself.** A run in tiles reads the speed of the card's connection
  at its start and takes the layout with the shortest estimated time: large windows with the busiest fields kept on the card, or
  two windows of which one is copied while the other is computed. The nest above gives the same
  fields in tiles (docs/public/TILES.md).
- **Larger main domains fit in tiles:** 776 x 696 x 49 points with Thompson microphysics run on a 16 GB card of compute capability
  12.0 at 303 and 306 ms a step. 3.1.2 ran out of memory there.
- `--tiles-vram-gib 10` runs a forecast in tiles in at most 10 GiB of card memory, on every command that has `--tiles`. The start
  line of a run in tiles names their number and size and the card and system memory they use.
- A run in tiles checks its fields for bad values on the card, window by window, goes on while its checkpoint is written, and
  starts by filling system memory slab by slab, so the whole domain never has to stand on the card.
  Nests that start from WRF input files do the same.
- Tiles that a configuration asks for in its only `[[domain]]` are used by prepared runs as well.
- **`gpuwm sim` and `gpuwm-prepared-forecast` take `--tiles off`, `auto` and `on`** and `--tiles-vram-gib`, also for a nested
  preparation and with `gpuwm go --prepared-root`.
- A run in tiles keeps one row of its start on the card while it loads, so a large domain starts within its planned card memory.
- `gpuwm run --met-em` and `gpuwm run --wrfinput` take the fast steps and the memory plan of `gpuwm go` for one main domain.
- Large-eddy nests in windows keep their fields on the card where that is faster, and the review announces the windows that run.
- Large-eddy nests inside one forecast take the fast mixing, filter and, with moist theta, transport steps, each by its own size, at
  the sizes and levels of a downscaled nest: up to 2,880 x 640 with NSSL and 500 x 500 with Thompson, 49 to 320 levels.
- Slope radiation with topographic shading (`slope_rad = 1`, `topo_shading = 1`) runs in tiles.
- SASE (`bl_pbl_physics = 900`) runs in tiles and over several cards and gives the fields of the whole domain.
- Domains with a fire start in tiles without needing the whole domain on the card, and burn exactly as they do whole.
- A tiling written beside `[tiles] mode = "auto"` is used when the domain does not fit whole.
- `--cyclone-products` works in tiles and on a domain split over several cards.
- The nests of `gpuwm downscale` in tiles copy only the fields a step needs, from their first step on.
- Storm nests of `gpuwm downscale` take the joined fast steps with WSM6, Thompson, Morrison, NSSL2 and Thompson-aerosol microphysics:
  20 to 44 ms a step (16 GB card of compute capability 12.0, 210 x 210 x 49, whole on the card).
- Storm nests of `gpuwm downscale` take the fused steps with every suite that has moist theta. The line at the start names the parts a
  nest takes.
- Windows may end at the edge of the domain and take any width, and storm-scale nests in tiles take the same fast parts as whole.
- A run in tiles that is started again takes the windows of the last start without measuring anew, and finds the list of the fields
  its steps copy, with every set of schemes.
- **Nests and main domains with more than 128 levels run in tiles.** The plan holds the memory their kernels use for it. With the older
  radiation, 200 and 300 levels run in tiles within 8,000 MiB of card memory (measured with 200 x 160 points).
- Main domains above 64 levels with RRTM and Dudhia radiation run in tiles: 200 x 160 x 129 points with
  8,000 MiB of card memory free.
- Nested domains take MYNN in pieces where one launch does not fit, so `gpuwm domain` writes larger ones: 12, 3 and 1 km from the
  GFS with 214 x 170, 432 x 336 and 468 x 360 points on 24 GB, and 254 x 202, 512 x 400 and 552 x 432 on 32 GB.
- UDM, RCON and the Thompson scheme of WRF 4.4 above 64 levels keep their columns in at most 1 GiB of card memory.
- `gpuwm go`, `gpuwm run` and the waits of a chain count time with a clock that a change of the computer's time does not touch.
- `gpuwm run` from met_em files, from wrfinput files and from a checkpoint keeps the fields of a domain that fits on the card, as
  `gpuwm go` does, and `gpuwm check` and the run read the card's memory once and name the same number. A refusal for want of card
  memory names the limit that holds.
- Goddard radiation (`ra_lw_physics = 5`, `ra_sw_physics = 5`) is charged the stack memory it uses, so larger domains run, whole or in
  fewer tiles.
- Main domains with GFDL (`ra_lw_physics = 99`) or CAM (`3`) radiation in tiles stay within the card memory their plan names.
- Grell-Freitas cumulus shares the memory of a window with the other schemes, which leaves room for larger windows.
- Domains in tiles with Grell-Freitas cumulus give the same result as the whole domain on busy machines too.
- A nest that moves inside a run in tiles gets its next window ready beside the steps, so the pause at a move is shorter.
- Runs in tiles give the fields of the whole domain for more settings, among them Noah-MP across the equator, `uh_layers` over high
  ground, the deep-soil update (`tmn_update = 1`) and the storm-scale profile.
- **Wind farms, three-dimensional cloud shadows (`cloud_shadow_3d = 1`), storm-cell lightning (`lightning_option` 1 and 2) and
  trajectories (`traj_opt = 1`) run in tiles** and give the numbers of the whole domain.
- **HRRR-Smoke and dust run in tiles**, with fires and with a nest that feeds back to its parent, and give the numbers of the whole
  domain.
- Grid and spectral nudging run in tiles and over several cards and give the forecast of the whole domain; spectral nudging in tiles
  says its price at the start (docs/public/NUDGING.md).
- Surface analyses (`grid_sfdda`) and the soil nudging of Pleim-Xiu (`pxlsm_soil_nudge`) run in tiles too.
- Observation nudging (`obs_nudge_opt = 1`) works in tiles, and a run started with 3.1.2 can be carried on.
- Observed clouds (`madwrf_opt`) start nested domains, and domains with smoke, dust, a warm bubble or observed clouds start in tiles
  without the whole domain on the card. A start that does need it says so before anything is downloaded.
- `pbl3d_opt = 1` runs in tiles.
- The monthly aerosol of the Kain-Fritsch scheme (`cu_physics = 11` with `mp_physics = 40`, `aercu_opt` 1 and 2) runs in tiles and
  over several cards with the numbers of the whole domain: each tile takes the aerosol of its own place. The
  numbers of such runs in tiles change. It starts with RTE-RRTMGP radiation too.
- Tiles carry one cell more on each side where the transport is limited, as it is by default, and give the numbers of the whole run
  there too. A `[tiles] halo` that lacks only this cell is widened, and one line says so.
- Three nested domains that feed back, and a two-way nest that starts later, give the same forecast in tiles as whole.
- A two-way nest with Eta Ferrier (`mp_physics = 95`) gives its ice, rain and rime fractions back to its parent together with the
  masses, as WRF does, whole and in tiles. The numbers of such runs change.
- In tiles, a two-way nest with another microphysics scheme than its parent feeds all water and ice back.
- **The Tiedtke cumulus scheme (`cu_physics = 6`) runs in any tile layout.** Each column decides by itself, so the last digits of
  columns without convection can change. Strict numerics keeps WRF's rule for whole rows and takes windows of whole rows.
- **A nest that follows a storm gives the same numbers in tiles as whole:** the ground it newly reaches takes its temperature at
  the nest's own height. A forecast with a moving nest fits into windows from 12 GB of free card memory on.
- A run in tiles looks at what a scheme leaves for the next part of the domain and stops where that is another part's place on the
  map (`GPUWM_TILES_KEPT`, docs/public/SWITCHES.md).
- Grell cloud averages, Grell 3D on a periodic domain, lightning potential, SSiB, prescribed surface fluxes and a moving domain run
  in tiles and over several cards.
- **Several cards share the tiles of one domain** with wind farms, lightning counts (`lightning_option = 1` and `2`), cloud shadows
  (`cloud_shadow_3d = 1`), trajectories (`traj_opt = 1`), the fire model and one chemistry set (`smoke`, `dust`, `gocart_primary` or
  `cams_aq`) too.
- **Chemistry with dust, sea salt and carbon** (`chem_sets = "gocart_primary"`) and the CAMS gases (`"cams_aq"`) run in tiles and on a
  domain split over several cards, also with a cumulus scheme.
- P3 with one three-moment ice category (`mp_physics = 53`) runs with the default radiation.
- P3 (`mp_physics` 50 to 53) and RCON (29) give the same forecast in tiles as on the whole domain.
- Noah-MP with a USGS land map gives the same result in tiles as whole. Pleim-Xiu and SSiB start their ground in tiles and over
  several cards as on the whole domain.
- Nested runs that do not fit whole are planned by what the windows of all their domains hold together, also with
  nests that move.
- A run in tiles that finds less card memory than planned moves fields it kept on the card to system memory and goes on.
- A run in tiles holds no more system memory than its start says, also while it reads its inputs and writes a checkpoint.
- A run needs less system memory for its history files, its checkpoints and the edges of a start from met_em files. A checkpoint that
  does not fit into the memory that is left is written in parts, and the run goes on: in tiles with 450 x 369 points and 122 levels it
  takes 0.3 GiB more while it is written, 4.7 GiB before.
- A forecast that holds a memory lease of the card queue is planned for the lease and keeps to it.
- When a domain cannot run in tiles on a given card memory, the answer names the least it runs on, and a run started at that number
  ends.
- When another program holds part of the card, `gpuwm run`, `run --met-em`, `run --wrfinput` and `gpuwm stream` go into tiles
  where the run does not fit whole into what is free. The start says how much is free and what the run needs whole and in tiles,
  and `--tiles` and `--tiles-vram-gib` count there.
- Eta Ferrier (`mp_physics = 95`) and SBU-YLin microphysics (`13`) run in tiles.
- RCON (`mp_physics = 29`) in tiles writes the rain total in every history file.
- A digital filter start (`dfi_opt`) runs in tiles, with and without nests, and on a domain split over several cards, with a wind farm, a
  coupled ocean and rivers too.
- The outflow edge in tiles reads the same row of the wind profile as the whole domain, whatever the size of a tile.
- A nested run in tiles beside another program on the card is refused before it starts, with the memory it needs, when it does not fit.
- Exact mode (`GPUWM_WRF_EXACT=1`) runs nests in tiles.
- Rivers (`[hydro]`) run beside a domain in tiles or split over several cards, also with a stage that gathers rain and weather and
  with `bucket_mm`.
- The coupled ocean and the waves (`ocean_config`, `waves`) run under a domain in tiles.
- `relax_theta_inflow_only = true` runs in tiles, and the log says so where the setting has no effect.
- A `halo` under `[tiles]` that is narrower than one step reads stops the start with the number it needs.
- `gpuwm check` accepts every forecast in tiles that the run itself starts, and its answer grows with the card.
- A parent domain that runs in tiles can write its strip for a later nest.
- `gpuwm downscale` takes a parent whose two-way nest moved, was born or ended, for a child that stands still and for one that follows,
  and a parent with a two-way nest inside a two-way nest. The child stands on the ground of its first parent frame.
- A downscaled child with `use_theta_m = 1` reads the perimeter strip of a parent with `use_theta_m = 0` as well, with the same words as
  from the parent's history files. See [Downscaling](DOWNSCALE.md).
- A nest in tiles runs in the fewest windows its card memory holds: two where it took four, when there is room.
- A main domain in tiles takes larger tiles where the free card memory holds them.
- With the older RRTMG and `[tiles] mode = "auto"`, a run with nests under `vram_budget_bytes` stays in one piece from a limit 1 GB lower:
  12 and 4 km under 7.5 GB take 0.15 s a step.
- A nested run in strict arithmetic keeps its few large windows on a card with more memory, and a nest that is born during the run gets
  the fastest windows that fit.
- Tiles asked for with `--tiles on` run on small domains too, and the run says how many times each step does the work of the whole
  domain. `max_redundancy` still sets a limit.
- A large domain in tiles starts also when only part of its fields fit on the card.
- RTE-RRTMGP radiation with Thompson or NSSL microphysics packs its gas inputs on cards of compute capability 12.0.
- `gpuwm check` and the start refuse a radiation width set by hand that is too wide, and name the largest that fits.
- The wheel carries ready kernels for the default runs on cards of compute capability 8.9 and 12.0, so a first run does not wait for
  the compiler.
- Ready kernels serve every domain size: a first start on a size of your own compiles 5 kernel texts (3 km default, 32
  GB card of compute capability 12.0), and none once this release's kernel packages hold those five.
- A first start goes on while the ready kernels are downloaded: only a kernel the package does not hold waits for the file, 20 seconds
  at most. `gpuwm go` says which kernels it downloads.
- A first start compiles only the boundary-layer kernels the run uses.
- The GFDL eta radiation (`ra_physics = 99`) compiles in much less time when no ready kernel is at hand.
- Fire, WSM7 and smoke plume-rise kernels are kept after the first start.
- Forecasts with Grell-Freitas compile its program once and keep it.
- With `mp_physics = 8`, a forecast larger than the card compiles its kernels while the start is still being checked
  (`GPUWM_TILE_PRECOMPILE=0` turns it off).
- A resumed run restores its checkpoint first and compiles after that.
- A run with wildfire smoke reads the fire hours of the day before four at a time: the first step of a 3 km domain with a nest took
  61 s where it took 137 s.
- Preparing a GFS start takes about a quarter less time than with 3.1.2.
- A preparation asks for the free memory of the card once.
- A start is prepared in batches when little card memory is free, from ERA5 and met_em files too.
- A run whose start waited for card memory can be stopped and carried on like any other.
- **A nest from `gpuwm downscale` reads from its parent only the columns under it**, and each file once: a nest of 360 x 360 cells in
  a 1 km parent of 920 x 1000 cells was ready to step after 15 to 26 seconds. `gpuwm nests` does the same. A nest that follows a storm (`--follow`) reads as before.
- The list of maps at the end of `gpuwm go` reads only the headers of the earlier frames, so a long run with winter maps ends
  sooner.
- With a slow disk a run holds a set number of finished history frames in memory and waits for the disk. A
  stop writes the frames it holds, then its checkpoint.

## Nests (docs/public/DOWNSCALE.md)

- **`gpuwm nests run PARENT --out DIR --storms 8`** runs many fine nests from one finished run at the same time, one on each card, on
  the strongest storms or at the places you name. Each nest is an ordinary `gpuwm downscale` with the same numbers. With more nests
  than cards the others wait their turn, a nest that fails does not stop the rest, and the same command again runs only what is not
  finished (experimental, docs/public/MANY-NESTS.md).
- **A following nest carries on through its moves.** `gpuwm downscale --follow` keeps the clock, the schedules of radiation,
  boundary layer and output, the turbulence, the rain totals and the interval maxima on the ground it keeps. All places share
  one map point, so the terrain of a place stays the same from move to move; this changes the numbers of `--follow` runs a little.
- A following nest prepares its next segment while the present one runs (`GPUWM_FOLLOW_AHEAD=off` turns it off), reads the files
  of a move once and frees the card before it prices the next segment.
- **A nest that follows a storm goes on sooner after it moves.** `gpuwm downscale --follow` prepares the next place while the nest
  still runs at the last one. On a 16 GB card of compute capability 12.0, nests of 252 x 252 x 64 cells at 333 m and 180 x 180 x 64
  cells at 167 m that looked for their storm every 5 minutes took 2 to 3.5 seconds from the last step at one place to the first at
  the next; 3.1.2 took 10 to 14. The start at the next place is made only for the cells the move newly covers and those near the
  edges, which leaves more of the processor to other work, such as drawing maps; the numbers in the files are those of a whole
  start.
- `nest_seconds` and the progress of a following nest count from the start of the chain and of its segment.
- A nested HRRR start waits for the report of its parent's preparation.
- A nest that follows a storm steps on while the files of its last segment are finished: three pauses of a chain took 10.7 instead
  of 19.0 seconds on a 16 GB card of compute capability 12.0.
- `GPUWM_FOLLOW_STILL=1` lets a following nest whose box stays in place go on with the state on the card, experimental and off by
  default (docs/public/SWITCHES.md).
- `gpuwm downscale --follow --carry-on` continues a stopped chain, or makes a finished one longer with a larger `--hours`.
- `gpuwm downscale --follow` takes `--child-config`, and `--dry-run` shows the plan of the whole chain, also without a card.
- `gpuwm downscale --dry-run` on a terminal prints its plan as lines to read; a script gets the JSON as before.
- `gpuwm downscale` says when a child's size is adjusted to the grid ratio (400 x 400 becomes 399 x 399 at ratio 3), and
  `GPUWM_WRF_EXACT=1` runs a child with derived settings, still or following.
- `--child-eta-levels` gives a child its own list of levels, fine at the ground and at the model top at once.
- A child takes `--moist-adv-opt`, `--scalar-adv-opt`, `--nwp-diagnostics` and `--severe-diagnostics` of its own.
- A downscale nest that keeps the ordinary dynamics names the settings that do it, in one line at its start.
- `--parent-pressure` carries the parent's pressure onto the child's own terrain in place of the balanced columns of WRF's
  `ndown`, which stay the default.
- A followed nest with Noah, Noah-MP, Pleim-Xiu or SSiB takes the water on the leaves from its parent.
- A nest that has moved carries on from a checkpoint with the radiation times of its run, and a nest carried on in tiles writes the
  checkpoint of the nest in one piece.
- A nest that follows a storm moves with an urban canopy running, and a storm-following run may change `history_interval_s` at a
  restart.
- A nest on the HRRR route keeps its own damping, advection and flux settings. A Kain-Fritsch trigger runs above a nest without a
  cumulus scheme.
- `gpuwm downscale` starts storm-scale children of default 4 to 15 km runs, of Noah, MYNN, MYJ, QNSE and TEMF parents, of long GFS
  and ERA5 runs and of WRF runs with a physics suite, and says which settings of the parent the child leaves behind.
- A WRF folder with a nest that starts later is answered with the plan and the command that runs it.
- A nest that starts or moves during a run takes all transported species of its parent, with the graupel volume, hail number and
  CCN its own scheme uses, and smooths its parent as `smooth_option` asks. A storm track goes on through resumes and later nests.
- Two-way runs count the rain under a nest once, take its sea ice whole, and resume with a nest inside a nest or a nest that has
  ended.
- A moving nest gives its old memory back after each move and is planned with the memory it uses, so more of them start on 9 to
  12 GB.
- The lake model (`sf_lake_physics = 1`) runs on nests that move, follow a storm or start during the run, and on a downscaled
  child that follows a storm. The numbers of such runs change over and near lakes, with feedback in the parent too; a run carried
  on from an older checkpoint goes on without it.
- A nest that moves with the lake model keeps its own skin temperature and ice on the lakes of its old outermost row for the first step
  after a move, as WRF does.
- A nest may start between two forcing times: it is born from its running parent, on its own terrain and land use.
- A storm nest that does not fit the card beside its parents at its birth (`spawn`) is built, moves and retires in tiles; `[tiles]
  mode = "auto"` plans this at the start. A nest that finds little card memory at its birth starts in tiles that fit what is left,
  or waits for room while the run goes on, also under a limit on the run's card memory (`CUPY_GPU_MEMORY_LIMIT`).
- Moves, later starts, storm looks and output of nests may fall between two steps of the outer domain. They take effect on the
  first step at or after their time, and the run says so.
- `--storm-nests N` and `slots = N` give the number of nests they name. A `max_slots` in the configuration still limits it, and
  the start line says so.
- `--nest-at` outside the domain stops the start with the distance to the nearest edge. For a point near an edge the start line
  says how far the nest was moved.
- A nest may stop before the run does, at its own `end_*` in the namelist or `end_time` under `[[domain]]`, as in WRF.
- `gpuwm downscale` writes the station, pressure-level, height-level, mean and `auxhist3` files its settings ask for, and the child
  follows the sea temperature and sea ice of its parent's history files.
- Storm nests leave the configuration's own fine terrain alone and say what they change.
- `gpuwm go --storm-nests` says which boundary layer scheme and closure a nest at 250 m or finer runs with, and
  [Storm nests](../storm-nests.md#250-m-and-finer) gives the keys for the large-eddy form. A storm nest under 13 cells of its parent
  starts, `size_km = 30` in a 3 km parent for one.
- The mean sea level pressure of `mean_diag` in a domain with nests is WRF's, and the same in tiles as whole.
- Nests write every frame they are asked for, down to one a second, and time steps such as 5/3 s are counted exactly.
- Storm nests run in GFS and ERA5 forecasts of more than a day, and a nest may follow a storm inside a moving nest.
- **Moving, spawned and late-starting nests follow the forcing's sea temperature and sea ice** (`sst_update = 1`, which
  `gpuwm domain` writes for runs over 24 hours). A nest that moves in a run from WRF's own files follows the outer domain's
  `wrflowinp` or met_em series.
- In a run from WRF's own files (`gpuwm run --wrfinput` and `--met-em`) the history of a nest that has moved holds the coordinates, map
  factors, Coriolis terms and vegetation bounds of the place it stands on, whole and in tiles.
- A nest that starts late inside a nest that has moved stands on the ground, sea temperature and sea ice of its place.
- The sea of a moving nest near a coast follows the outer domain's water alone, as in `gpuwm go`, in runs from met_em and wrfinput
  files with `sst_update = 1`.
- Storm nests that look for rotation run with `nwp_diagnostics = 0`: the run takes 1 and says so. With `diff_opt = 1` a storm nest is
  born whole on the card as well.
- A nest that starts or moves onto sea ice during the run has 271.4 K under its ice, as every start gives. A nest with sea ice in only
  a part of it moves in tiles and starts over several cards.
- A nest may use MYNN with transported turbulence, EEPS or K-epsilon under a domain with another boundary layer.
- A nest may use WSM3, WDM5, WDM7 or UDM (`mp_physics = 3`, `14`, `26`, `27`), Ferrier-Aligo or Eta Ferrier (`5`, `15`, `95`), or P3 with
  predicted droplets, two ice categories or three-moment ice (`51`, `52`, `53`) under a parent with another scheme, and another scheme
  under a parent with one of these. The start from an analysis keeps the condensate of the classes such a nest does not have
  (docs/public/PHYSICS.md).
- A nest that moves over steep ground runs in `gpuwm run CONFIG` straight from forcing files too. The run builds one smoothed ground
  for everything the nest can reach, as a preparation does, and says so.
- **Storm trackers, births and retirements look when they are asked to**, with or without a history file of the parent: the
  `cadence_seconds` of a `follow` table needs to be no multiple of `history_interval_s`, `history_begin_s` and `history_end_s` may stand
  on a watched parent, and a birth by reflectivity reads the echo of its own time. `[storm_nests]` leaves the parent's
  `history_interval_s` as it is written.
- **A nest may lie inside one that starts during the run**, by `spawn` or by a late `start_time`, and others inside it in turn. It
  starts with its parent or by its own trigger, ends with it, and may follow a storm or carry `moves`
  ([Nest lifecycle](../nest-lifecycle.md)).
- `gpuwm run --wrfinput` runs a namelist whose nests start later than the outermost domain: as in WRF such a nest starts from its own
  `wrfinput_dNN`, which real.exe writes for the nest's `start_*`. `--restart-from` goes on with a set of WRF restart files in which a
  nest started late ([WRF inputs](WRF-INPUTS.md)).
- `gpuwm run` takes a nest added to a file whose WPS namelist lists only the outer domain.
- With `gpuwm go` a moving nest takes any terrain smoothing.

## Ground maps (docs/public/HIGHRES-TERRAIN.md)

- Fine terrain beside storm nests reaches every domain it is meant for: a domain as fine as the storm nests keeps its 30 m terrain, and
  the new `except_domains = [3, 4]` in `[static.highres]` leaves out the domains it names. `gpuwm fetch --prefetch` loads the tiles for
  everything such a nest can reach, and where the source has no data there `gpuwm go` says so.
- `enabled = false` in `[static.highres]` is enough to turn the fine terrain off.
- **The first fine nest of a new region loads only the land cover and soil under it.** For a 45 km nest that is 0.24 MB of land
  cover in place of the 2.28 GB world file, and 0.9 MB of soil. The values are the same.
- Soil comes from ISRIC's window service first, and from its file server when the service does not answer.
- **Annual NLCD land cover comes by window.** With `landcover_source = "annual-nlcd"` a domain loads only its own part of the map of
  the United States, 15 MB for a 100 km nest instead of 1.4 GB, with the same land cover. Cases from 2025 on take the map of 2025;
  `landcover_year` names another, and `GPUWM_LANDCOVER_WHOLE=1` loads the whole map. The default land cover is unchanged.
- `gpuwm fetch --prefetch CONFIG --only terrain,landcover,soil` loads just these kinds.
- `gpuwm fetch-geog` leaves a folder of the user's own where it is.
- A nest that is to follow a track loads the terrain, land cover and soil of its whole path at the start, and says there what
  cannot be had.
- Lake, snow and soil analyses and the physics tables of a start are fetched beside its forecast data, with one line that says
  so, and a stopped download goes on where it was. Past days that a lake server no longer holds are remembered.
- With `GPUWM_OFFLINE=1` a start over the Great Lakes takes the lakes of its forcing at once, and no command waits for a server.
- A start goes on when the snow archive does not answer: it is asked once, and the snow of the forcing is used.
- A start that finds too little free card memory waits up to ten minutes for it; `GPUWM_PREP_WAIT_SECONDS` sets the time.
- `--waves on` goes on when NOAA's sea floor server does not answer: after 30 s without data the part around the grid comes from a
  second NOAA server, and the start shows what is being fetched.

## Starts

- Whole-globe ERA5 files start domains over Greenwich and the date line, from GRIB and NetCDF, with today's Copernicus units.
- WRF restart files start a run in more cases: files of a run that was itself restarted, a folder without `wrfinput` with
  `sst_update = 1`, and the RCON and graupel-hail Thompson schemes.
- `met_em` and `wrfinput` files bring more of their own: urban fraction, 61 land categories without an urban canopy, `gwd_opt = 3`
  and lake fields, SST 0 on a coast without sea ice.
- A WRF namelist with HAILCAST or lightning on some domains only is imported as written. One with `input_from_file = .false.` on a
  nest is imported too: the nest starts from its own terrain and analysis, and the import says so.
- A WRF namelist import reads `physics_suite`, `hybrid_opt` 0 and 1, the aerosol climatology keys, `dust_emis`, `wif_fire_emit`
  and `qna_update`, and files with Latin-1 comments or a byte order mark.
- **A `wrfinput` file that gpuwm wrote runs gpuwm's own scheme versions**, as `gpuwm go` does; files from WRF's own real.exe keep the
  versions of the release that wrote them. With `cu_physics = 3` it is the Grell-Freitas of WRF 4.8, which rains more (after three
  hours at 12 km 0.12 mm in the mean instead of 0.07 over the Midwest), and with the RUC land model the soil form of the HRRR, 0.2 K
  warmer there. `--scheme cu_gf_version=wrf_461`, `--scheme ruc_soilprop=wrf_461` or `--wrf-version 4.6.1` choose the former ones.
- `gpuwm run --wrfinput DIR --scheme KEY=VALUE` runs one scheme in the version named, and can be repeated.
- The aerosol climatology is fetched for every aerosol-aware Thompson scheme, and `nssl_cccn` sets what an NSSL start fills with.
- `rdmaxalb = false` starts domains with lakes. Noah-MP with dynamic vegetation starts from the leaf area of the place and date.
- Nudged runs read the analyses their own preparation wrote, for single runs, members and staged sources.
- Settings a run cannot take are answered at once, by the key and the table that holds it, with the change to make: a value of the
  wrong type or with a unit, a key in the wrong table, levels or `use_theta_m` that differ from the WRF files.
- Requests that a source cannot serve are answered before the download, with the setting to change: lead times, dates, model
  tops, soil layers, forecast lengths.
- `gpuwm domain --recipe` takes `--initial-source` and `--boundary-cycle`, and an option the command would not use is refused by
  name. A recipe without `--cadence` takes the finest boundary times its source gives and prints them.
- `gpuwm check` names an output field the run does not make, with the nearest names it does, and ends with 2 when it could not
  decide.
- What a message advises is what the command takes. `gpuwm check` and `gpuwm import-namelist` know `--tiles off`, and
  `gpuwm obs radar grid` has `--no-dealias`, `--dealias-engine` and `--dealias-refinement`.
- Runs with `sst_update = 1` start from forcing that carries no sea ice.
- The kernel pre-warm works with the Pleim-Xiu land model too.
- With CUDA 12 on a card of compute capability 12.0 the first forecast with Thompson microphysics makes its lookup tables on the
  card in seconds, and the run says in one line which tables it reads.
- A GFS download names the server that did not answer.
- **A download is kept only when it is whole.** For daily solar and tower observations, radar archives, the deposition for the snow,
  archive subsets, the storm catalogue and GRIB files fetched by their index, a connection that ends early makes the download fail or
  be asked again. A file that an earlier version cut short stays as it is: delete it and fetch it once more.
- Later hours can be added to a prepared HRRR forecast from a source checkout that has gained files since, and a refusal says what
  changed.
- A GFS or GDAS folder fetched for a lower model top can be used for a higher one; only the missing levels are downloaded.
- `GPUWM_START_W=wrf` starts the vertical velocity from the wind over the terrain, off by default.
- Sea ice keeps its own skin temperature under a water-temperature overlay, and open water beside it starts no colder than it
  freezes.

## Starts, edges and nests that take more from their source (the numbers of these runs change)

- HRRR starts lower the deep soil temperature to the height of the terrain. Rain, cloud and ice whose number a packed HRRR file holds
  as zero take the number the microphysics scheme gives their mass.
- HRRR, ERA5 and met_em starts build the land cells at a shore on the soil class the forecast runs.
- ERA5 starts give lakes the source does not resolve the daily mean air temperature of the run's own first day, and nests keep the
  lake ice of ERA5.
- **Long GFS and ERA5 runs in tiles or over several cards follow the sea temperature and sea ice of the forcing**
  (`sst_update = 1`), with the numbers of a run on one card. A run from met_em files takes the setting with `--tiles on` too, and a
  child of `gpuwm downscale` in tiles or over several cards follows its parent's sea.
- A run with `sst_update = 1` that is stopped and carried on between two forcing times gives the numbers of the run that never
  stopped. A digital filter start (`dfi_opt`) runs together with the setting, whole and in tiles.
- With the RUC land model and `alb_sol = 1` the albedo follows the sea ice at once when the ice changes, so long GFS and ERA5 runs
  with this suite run on where ice thins or leaves. Runs whose sea ice does not change keep their numbers.
- `gpuwm run --met-em` starts a namelist with `diff_opt = 2` whose `mix_full_fields` is false or left out, WRF's default for a
  large-eddy nest, as `--wrfinput` does.
- `gpuwm go` on a folder of WRF inputs takes `--tiles off`.
- **`gpuwm run --met-em` runs with `sst_update = 1`**, and such a run also goes on from a checkpoint in another output folder.
- With `sst_update = 1` open lakes keep their start, the edge of the sea ice moves in and out with the forcing, and a resumed run keeps
  the ice as it was.
- Water beside sea ice starts from the sea temperature of the source in nests and prepared runs. Freezing sea that the start turned
  into ice stays ice in a nest that moves or starts later.
- Starts from ERA5 and other files with specific humidity that are prepared in batches keep their rows on the card.
- A start prepared in batches has the numbers of one prepared in one piece, near the ground too.
- The maps of irrigation and tile drainage for Noah-MP are read in under a second.
- met_em starts take the cloud and rain of the files at the edges, and with Noah-MP the maps of irrigation and tile drainage. The sea
  temperature of a file wider than 180 degrees is read on both halves of the globe.
- GDPS starts past 120 h take the GFS soil below 10 cm, AIFS starts past 240 h the ECMWF soil below 28 cm. An AIFS start into RUC
  converts its soil water with and without the ECMWF soil archive.
- Soil from polar and turned grids, and across the date line, is refined with the true size of the source's cells.
- **Rain, snow and graupel come over the edge with their number** with NSSL microphysics (`mp_physics = 18`; 17 and 22 in a WRF
  namelist), Milbrandt-Yau (9) and NTU (56), in starts from HRRR, RRFS and met_em files. Where precipitation crosses the edge
  the forecast near it changes: less heavy rain and strong echo. A preparation made with an earlier version gets these numbers as
  it is read, and a run begun with an earlier version and carried on takes the new edges from there on. With RCON (29) the edges
  carry the aerosol of the start.
- A nest that moves or starts later keeps the vegetation HRRR analyzed. Under another microphysics scheme than its parent it takes the
  surface aerosol emission of the climatology.
- A forecast from HRRR takes a nest with its own `start_time` on a forcing hour: it starts from the analysis of that hour.
- Nests that move or start during the run need no new preparation: a start prepared before they were asked for, or for a shorter run,
  builds the fine ground they need at the start of the run and says so in one line. Every preparation writes that ground by itself
  when a nest will need it (docs/public/CONFIGURATION.md).
- A nest that stands still can be nudged to analyses (`[nudging.domain.N]`) beside a nest that moves.
- A tile size in `[tiles]` that leaves no room for the edges of a tile gives way to one that runs, and the run says which. A tile as
  wide or as high as the domain runs as it is.
- `store = "device"` on a nest that moves is taken: its store lies in the computer's memory, and a line says so. A nest also moves
  inside a parent in tiles whose store lies on the card.
- A nest may begin 3 parent cells from its parent's edge, with a warning below `spec_bdy_width + blend_width` cells (10).
- A nest that is born inside a moving nest (`spawn`) gets the ground of the place where it is born.
- A nest with the TKE-EDMF boundary layer takes its turbulence at the edge from its parent.
- A two-way nest without aerosol leaves the aerosol of the outer domain as it is.
- A two-way nest with Noah-MP feeds its snow layers and canopy water back to the outer grid, as WRF does, and runs over snow.
- Ground a moving Noah-MP nest newly covers, and its old edge, take snow layers that add up to the snow there.
- An outer grid with Noah-MP runs on under a two-way nest that starts later or moves.
- Land beside a lake keeps its own soil where a two-way nest moves away and comes back, or starts later.
- **A nest with `mp_physics` 4, 13 or 50 under a parent with another scheme starts with all the cloud water and ice its parent starts
  with**: snow, graupel and hail go into the class the scheme has. A start prepared earlier, and a run carried on from its checkpoint,
  goes on unchanged.
- **Land beside a frozen lake stays land when a two-way nest moves; cold-season runs of this kind change.** A checkpoint of 3.1.2 or
  3.1.3 that holds sea ice there is carried on with it until the nest moves again, and one line says on how many cells.
- `gpuwm downscale --follow` inside an outer grid that moves runs on near the edge of that grid.
- History files write cells with sea ice as WRF does: `LANDMASK` is 1 and `LU_INDEX` is the ice category there, and `SEAICE` shows
  which cells they are. A script that takes `LANDMASK` for land finds this ice in it. `gpuwm ml-export`, `export-grib2`,
  `fire-danger` and `downscale` read these cells as water.
- `gpuwm go` with HRRR takes a wind farm given as `wind_farm_scheme` with `wind_farm_table`, and a farm in a nest alone.
- Wind farms start from wrfinput files when the domain runs in tiles, and when the turbines are given by latitude and longitude.
- A WRF namelist with the Fitch scheme and `windfarm_ij = 2` is read as WRF reads it, from `windturbines.txt`.
- On cards of compute capability 8.6 and 8.9 CAM5 (`mp_physics = 11`), UDM (`27`) and SBU-YLin (`13`) microphysics and the
  Zhang-McFarlane, KF-CuP (`cu_physics = 10`) and UW shallow cumulus schemes are planned with the memory they take there.
- MAV wind farms with a rotor reaching into the lowest model layer give the same forecast every time.
- Rain and snow totals on ground a moving nest has just reached come from the outer grid, as in WRF, and the outer grid keeps its
  own totals at each move. `nest_accumulation_archive = true` gives the earlier totals. The totals of radiation, melted snow and
  runoff of a nest that starts during the run come from the outer grid as well.
- In a moving nest with a cumulus scheme smoke, dust and tracers are lifted by the convective rain that fell since the move, not by the
  totals the new ground brings along.
- A moving nest with Noah-MP keeps the ice in half-thawed soil, one that starts under a storm takes the ground temperature of its
  parent, and a nest held at one edge of its parent goes on along that edge.
- Nests stand on a deep soil temperature at the height of their own terrain, and a nest in tiles moves over sea ice. Under water a
  nest that has moved keeps a deep soil temperature too.
- Sea ice in a nest that starts during a run takes the freezing point of sea water as its deep temperature.
- With RUC, `fractional_seaice = 1` and `ruc_qvg_cold_start = "wrf"` an ice cell holds at least a quarter of ice, as in WRF. A
  start prepared with an earlier version gets it as it is read. Files written by `gpuwm domain` keep the ice of the analysis.
- A nest made with `gpuwm downscale` from a parent on the adaptive clock takes its own sound steps and with them the fast steps.
- A child of `gpuwm downscale` whose file has `use_adaptive_time_step = true` runs the adaptive clock of `gpuwm run`, whether it stands
  still or follows a storm. Its steps land on its own files and on every frame of the parent (docs/public/DOWNSCALE.md).
- Grell-Freitas and Grell 3D cumulus take the top of the boundary layer from the SASE scheme. With the BouLac boundary layer
  and a building canopy (`sf_urban_physics` 2 and 3) ground outside the city uses no building length.
- With the CUDA 12 packages the deformation of the horizontal mixing (`km_opt = 4`) rounds as with CUDA 13; the last digits differ
  from 3.1.2 there.
- In exact mode BouLac and k-epsilon go on, as WRF does, in a column whose length scale comes out negative.
- The sea ice of Noah and Noah-MP follows the adaptive step, and the air meets the water as the ocean model cooled it.
- A nest runs over the coupled ocean and the waves of the domain around it, and its history shows the fields of the waves. A fixed
  nest may have an ocean of its own, `ocean_config` in its `[[domain]]` table. With `roughness_feedback = true` the waves change the
  winds and fluxes of such nests over the sea, and with feedback those of the outer domain.
- Lakes that a moving nest or one that starts later reaches take their surface from the parent's lakes, and a moving nest with another
  nest inside it runs on over lakes, however often it moves (`feedback = 1`).
- Lakes that only a nest resolves are lakes in the outer grid too, as in WRF (`feedback = 1`). With `sf_lake_physics = 1` their water
  columns go along, and the forecast near them changes.
- With `feedback = 1` the history files of the outer grid give `LANDMASK` and `LU_INDEX` as the nest has them, together with `XLAND`,
  `IVGTYP` and `LAKEMASK`, also after a restart. `gpuwm downscale` from such files then takes land and water from the nest.
- With the MYJ surface layer and fractional sea ice `roughness_feedback = false` leaves the roughness of the sea alone, which
  changes the numbers of such runs.
- HAILCAST runs once a minute at every time step, and its hail sizes count from the first step after a history file. Light files
  hold the maxima of their own interval, and pressure- and height-level files the levels of their own time.
- Rivers with a digital filter start on `gpuwm go`: the river files at the end are those of the forecast, and with `dfi_opt = 1` their
  times count from its begin.
- After a digital filter the files `wrfinput_initialized_dNN`, of the main domain and of nests, hold the specific volume that belongs to
  their filtered pressure and temperature. The filtered run itself keeps every number.
- With the digital filter (`dfi_opt` above 0) and a two-way nest over terrain, the outer domain takes the nest's base state together
  with the nest's terrain height. Its pressure and its height above the ground under the nest are the nest's for the whole forecast,
  and such a run carries on word for word. The numbers of these runs change.
- With a nest, the older RRTMG (`ra_rrtmg_variant = "rrtmg_legacy"`) and a digital filter whose forward pass is not longer than `radt`,
  the nest computes its first `radt` with ozone; the numbers of such runs change.
- `[hydro] grid_id = N` names the grid whose runoff feeds the rivers, a fixed nest for example. The outermost grid feeds them by
  default, and one line in the log names every grid that feeds none.
- `tke_budget = 1` with `km_opt = 2` writes the budget of the subgrid turbulent kinetic energy to the history files, one profile
  over the levels for each term (`TKEB_SHEAR` and eleven more).
- `gpuwm run` of one domain on a fixed step writes the station, level and mean files its settings ask for. The level files of
  `gpuwm run` lie in the run's own folder. With an adaptive step, `mean_diag` leaves a file for every interval.
- A start in tiles hands the physics the sea ice and skin temperature of the input, and a Morrison start built in blocks sizes rain
  and ice at their own temperature.
- Ensemble members packed on one card take the edge numbers and graupel volume a single run takes.
- Ensemble members that share a card get the clouds and rain that the wind carries through their edges, as a member alone does.
- **Aerosol-aware Thompson runs mix their droplet, ice and aerosol numbers in the boundary layer as WRF does** when the aerosol comes
  from the input (`scalar_pblmix`, docs/public/PHYSICS.md). `scalar_pblmix = 1` works with every microphysics scheme but Fast SBM, and
  a child of `gpuwm downscale` keeps its parent's 1.
- Surface nudging (`grid_sfdda = 1` or `2`) works with any `fgdt`; with `fgdt = 10` minutes the 2 m temperature differs by about
  0.03 K (rms, one hour at 3 km) from nudging every step.
- Surface nudging whose analyses are further apart than a step (`fgdt` or `sgfdda` intervals) holds its rate between them, as WRF does.
- The column mass is drawn to the boundary data in every stage of a step, as in WRF 4.8.1, in every forecast with boundary data and in
  nests; a step takes as long as before (`mu_relax_version = "wrf_480"` gives the former). The other WRF 4.8.1 versions below change
  the HiResW configurations and imported namelists with `diff_opt = 1`, not the three default setups of `gpuwm domain`.

## Runs, stops and restarts

- **A forecast that becomes unstable goes on with shorter steps.** `gpuwm go`, `gpuwm run` and the prepared runners return to the
  newest checkpoint before the instability, or to the start, go on with half the step, and take their own step again once the
  weather allows, also with nests that move, are born, end or start late. This holds for the default fast mode and for single
  forecasts; the members of an ensemble run as before. `report.json` records it; `GPUWM_STABILITY_RECOVERY=off` turns it off
  (docs/PRODUCTION-STABILITY-RECOVERY.md).
- Ctrl-C and `kill -TERM` end a forecast on every door, also inside a digital filter: it finishes the checkpoint it is writing and
  leaves no worker on the card.
- A run that stops because its fields became unstable names the scheme in which it began and the grid cell, and what followed.
- A forecast that hangs is stopped, and the same command goes on from its last checkpoint.
- Every warning of a run stands on the screen once, whichever command started it. What the fast parts do stands in the run's log.
- A script may run several forecasts with different physics one after the other in one Python process.
- One Python process runs one numerics mode. To change between fast, strict and WRF-exact, start a new process.
- The regular check of every field of a nest in tiles reads the state after the nest's last step, so a bad value is named at once and
  with the right field.
- A card that another program fills up during the start ends it with one sentence that says so.
- With another program on the card a run is asked for the memory it takes at that room: a domain that fits with smaller radiation
  pieces starts whole.
- `gpuwm run --met-em` with `--vertical-levels` or `--vertical-grid` asks the card for the memory of the levels they give.
- A budget that leaves a domain in very small tiles is named before the start, with the work a step then does and the budget that
  makes it faster.
- A radiation call that finds less card memory than planned takes fewer columns at a time and goes on, with the same numbers.
- A full disk ends a nest's run with one sentence: which disk it is, which segments are finished and the command that goes on.
- **A run begun with 3.1.2 or 3.1.3 goes on with 3.1.4 and keeps the settings it began with**, the versions of its schemes among
  them, unless its configuration names another; one line says so. This holds for `go`, `resume`, `run`, nests, runs in tiles,
  `downscale --restart` and `downscale --follow --carry-on`. Corrections apply from where it goes on; a new start takes the new code.
- Hourly rain maps of the outer grid stay right when a two-way moving nest in tiles is stopped and carried on. A checkpoint in tiles of
  an earlier version is carried on, and one line says that the note of the replaced rain begins there.
- A start from a WRF restart file (`--restart-from`) in tiles can be stopped and carried on whole, and a run with CAM radiation
  (`ra_lw_physics = 3`, `ra_sw_physics = 3`) that was computed whole can be carried on in tiles.
- **A stopped run goes on in another layout:** begun whole and carried on in tiles, or the other way round, with another number of
  windows or on another number of cards. It says so in one line, and a storm-following chain does the same.
- A run goes on with an earlier end, and with fewer boundary files where the ones that stay are the same.
- A run whose nest has moved can be stopped and carried on, however often it moved, one-way and two-way, whole and in tiles, also from
  checkpoints of 3.1.2 and 3.1.3. In a two-way run one line says that the moves are gone through again.
- **`merge_overlap` acts between nests that start at set times.** The younger of two that overlap ends when the run next looks at its
  nests, as a rule at the next history time of the outer domain, with or without a stop in between. Runs with `[storm_nests]`,
  `--storm-nests` or `--nest-at` keep their numbers.
- A run with NSSL microphysics goes on from its checkpoint after one of its nests has moved.
- A run started from met_em or wrfinput files goes on with another output or checkpoint interval.
- A start from met_em files reads the next hours while it works on the present one.
- A start from met_em files reads the files with the program's own reader, 0.13 s for one of 300 MB, and prepares from the later ones
  only the columns near the edges: with 25 files it is ready in 24 seconds on a 16 GB card of compute capability 12.0. The values are
  the same.
- A start from whole-globe GFS files keeps only the pressure levels around the domains: four times leave 0.37 GB of temporary files
  instead of 4.5, with the same start.
- `gpuwm go --smoke` keeps the smoke when the card does not hold the run whole: the run goes in tiles. Smoke and dust (`chem_sets`)
  run with a cumulus scheme in tiles and on a domain split over several cards.
- A forecast with smoke whose fire files are all on the disk runs without a network.
- A namelist with `sppt = 1` or `skebs = 1` in `&stoch` runs with these random patterns under `gpuwm run --met-em`, `--wrfinput` and
  `gpuwm go`, whole and in tiles, and a line at the start names them. `spp_pbl` and `spp_lsm`
  need no `[ensemble]` table. A run begun with an earlier version goes on without them and says so.
- `gpuwm downscale` takes the folder that `gpuwm go` names at its end.
- `gpuwm downscale` takes a parent run with microphysics scheme 5, 11, 27, 29, 30, 52, 95 or 96, whole and in tiles, and one with
  scheme 40 and aerosol (`aercu_opt`), whole on the card. With schemes 7, 14, 24, 26 and 55 the child reads every water field
  of its parent. For scheme 30 the child makes its size bins from the parent's masses and numbers and says so.
- `gpuwm downscale` takes a parent that ran with two-way nests (`feedback = 1`), and a parent with moist potential temperature
  (`use_theta_m = 1`). A child may have moist potential temperature where its parent has none, a vertical coordinate of its own
  (`hybrid_opt`, `etac`), and a parent whose history files are not evenly spaced in time.
- `gpuwm downscale --all-water-pressure` (experimental).
- A nest may start late inside one that moves: with a `start_time` later than the run's it is born at the place the nest around it has
  reached then, from that nest's weather, on its own terrain and land use, and one line says so. See
  [Configuration](CONFIGURATION.md).
- **Nests move in a run from WRF's own files:** `gpuwm run --wrfinput` and `gpuwm run --met-em` take a namelist with `num_moves` or
  `vortex_interval`. New ground is the parent's, interpolated as WRF does, or fine ground from larger `geo_em` files or static data
  (`--nest-ground`). See [Moving nests from WRF's files](WRF-INPUTS.md#moving-nests-from-wrfs-files).
- Radar heating works in tiles and gives the result of the whole domain: the `[radar_heating]` table on one domain, and
  `mp_tend_radar = 1` on every domain of `gpuwm run --wrfinput`.
- Spectral nudging works in tiles together with stochastic physics, an analysis increment (IAU), observation nudging, cloud
  shadows and lightning.
- A digital filter start runs with fire (`ifire = 2`, `dfi_opt` 2 and 3) and with nudging toward reports (`obs_nudge_opt = 1`), and its
  nests are filtered in tiles where they do not fit whole. `shcu_physics = 5` with `dfi_opt` 2 or 3 is refused before the start, as
  WRF ends it.
- A domain with a digital filter of WRF's usual length is planned with the card memory it uses: 300 x 300 points with one hour back
  take 12.45 GiB in the plan instead of 29.85.
- A digital filter start runs with three and more nested domains, and with a nest whose step does not divide the filter's length.
- A run with a nest that starts later takes a digital filter start, and the nest has no part in the filter. Rivers go on in tiles
  after a stop, also under a filter.
- A digital filter start with `dfi_opt` 2 or 3 and `nwp_diagnostics = 1` runs when the backward pass is as long as the history
  interval or longer, and one from met_em files goes on into the forecast without `dfi_write_filtered_input` being set.
- An analysis increment works on a domain split over several cards of one computer, and a domain whose tiles run on several
  cards takes increments, stochastic physics and nudging.
- A run with CAM 5.1 microphysics (`mp_physics = 11`) and a step under 60 s says at its start that the scheme is made for steps
  of many minutes.
- Files a remote job hands over are known by the checksum their writer made.
- A forecast goes on when only the date of an input file changes during it (a backup, a new hard link); a changed byte ends it.
- A downscaled child that was stopped goes on in tiles or whole, whichever way it ran before.
- `gpuwm go` with nudging runs with `--run-stamp off` too; the downloaded files then lie in `<outdir>-inputs`.
- `gpuwm run --wrfinput FOLDER --restart` goes on from a 3.1.2 checkpoint too.
- `gpuwm go` on a folder of met_em files takes `--tiles on`, and after a stop it also draws the maps of the frames before the
  checkpoint.
- `gpuwm resume` finds a run made with `--run-stamp off`.
- `gpuwm resume` takes `--tiles`, `--hours` again after a stop, ensembles, moved nests and folders with a space in their name, and
  goes on with the run's own cards, products and web page. The lines a run prints can be pasted as they stand.
- A map program of another version is named together with the `gpuwm-native` that this version uses.
- Runs over several cards resume over their cards, and long GFS and ERA5 runs stopped there go on whole on one card where it
  holds them.
- `gpuwm run` of one domain writes the quick-look frames and the light frames between full ones that its configuration asks for.
- `gpuwm go` plans members, nudging, delivery and blended starts with the options on its command line, and `--dry-run` prints the
  command that runs what it showed.
- A run with `--tiles on` that is resumed keeps its tiles, and the hourly maxima keep their window across a quick look.
- The maxima since the last history file (updraft helicity, gusts, hail, lightning) go on over a stop.
- Starts prepared with 3.1.2 go on in this version; one line names the settings that now run in the form of WRF 4.8.1.
- `GPUWM_OFFLINE=1` holds at every door: forecast data, terrain, land cover, ocean analyses, physics tables, radar, observations, storm
  tracks, rivers, waves, lightning and hail reports. A command that needs what is not here stops at once and names what brings it.

## Physics

- Lin microphysics (`mp_physics = 2`) runs at any depth, and above 128 levels it needs about half the card memory (5.6 instead of
  10.2 GiB at its peak for a 64x64x200 nest on a 16 GB card of compute capability 12.0); a run with more than 128 levels differs
  from 3.1.2 in the last digits.
- Deep nests and deep whole domains stay within the memory they announce.
- **WRF 4.8.1.** NTU, UDM and WDM7 microphysics, the Shin-Hong boundary layer, fog settling, `km_opt = 5`, mixing along coordinate
  surfaces (`diff_opt = 1`) and the pull of the column mass at the edges run as WRF 4.8.1 has them. `ntu_version`, `udm_version`,
  `wdm7_version`, `shinhong_version`, `fogdes_version`, `km5_version`, `diff_opt1_version` or `mu_relax_version = "wrf_480"` gives
  them as before. `gwdo_version` and `hailcast_version` take `"wrf_481"` as an option.
- A start prepared with 3.1.2 or 3.1.3 goes on with these versions, and the run names the setting that moved. A run that goes on from
  a checkpoint keeps the settings it began with, the older code among them, unless its configuration names the newer; one line says
  so. This holds for `go`, `resume`, `run`, the nests inside a run and `downscale`.
- **A namelist can name the version of a scheme**, also for a run from met_em files: `shinhong_version = 'wrf_480'` in `&physics`,
  and the same for the other version keys. A namelist imported as an older WRF keeps that version's code, and `--wrf-version` works
  with `--met-em` as with `--wrfinput`.
- **Fast SBM (`mp_physics = 30`) writes WRF's polarimetric radar rows** with `sbm_diagnostics = 1`: reflectivity in both
  polarisations, ZDR, LDR, KDP and correlation coefficient of drops, snow, hail and all particles together, and `gpuwm render`
  maps them (`var:Total_zdr@1km`). Off by default, as in WRF. See [the radar rows of Fast SBM](FAST-SBM-RADAR.md).
- The second start of Fast SBM finds its kernel program ready.
- The hourly maximum echo (`REFD_MAX`) is written with UDM and Jensen-ISHMAEL microphysics (`mp_physics = 55`) too. With ISHMAEL
  `REFL_10CM` is 0 on the outermost row of the domain, and tiles give the echo of the whole run.
- RUC can count separate hail as dense ice, charge the ground for its melting and use a snowmelt rate that does not depend on the
  time step: `ruc_hail_melt = true` in `[shared]`, off by default. See [RUC hail](RUC-HAIL.md).
- The RUC hail option changes only the places where hail fell, and a restart keeps how much hail lies on the ground.
- MYNN `wrf_471` and `wrf_480` with a lowest layer thicker than 100 m give the same answer every time.
- **Snow in the boundary data of a domain with NSSL microphysics (`mp_physics = 18`) has the number of flakes of WRF 4.7.0 and
  later**, 31.6 times as many for the same mass: `nssl_snow_number = "edge"`, the default. `"wrf_461"` gives the number of WRF 4.6.1,
  as `--wrf-version 4.6.1` does, and `"wrf_470"` (experimental) the later one at the start and in nests too. A run that is carried on
  keeps its number. A start prepared earlier gets the later one as it is read; prepare it again for the former. A nest made
  from the finished files of a forecast takes the later one at its edge too. See [Configuration](CONFIGURATION.md).
- MAD-WRF microphysics (`mp_physics = 96`) runs with a cumulus scheme on a coarse grid.
- With NSSL microphysics the first radar frame uses the size limits of the scheme, as every later frame does.
- Winds of southern Lambert and polar grids are read and written by the angle of the grid, in every reader, map and score.
- Every radiation scheme takes the cloud fraction the run asks for (`icloud` 2 and 3, Kain-Fritsch and UW feedback).
- `aer_opt` 1, 2 and 3 run with the default radiation too.
- `aer_opt = 2` with aerosol fields from a file runs in tiles and over several cards.
- Runs with `aer_ra_feedback = 1` use wider radiation pieces and fit larger domains whole on 8 to 12 GB cards.
- Smoke or dust that a run carries acts on the radiation (`aer_ra_feedback = 1`) together with `aer_opt` 1, 2 or 3, as in WRF: with 2 or
  3 it takes the place of the other aerosol in the layers that have some (docs/public/SMOKE-AND-AIR-QUALITY.md).
- Grell-Freitas cumulus (`cu_gf_version = "wrf_461"`) runs with the random parameter patterns of an ensemble (`spp_conv = 1`).
- Nudging with moist theta (`use_theta_m = 1`) keeps to its own memory in runs that step on the card's fast path.
- City forecasts (`sf_urban_physics` 1, 2, 3) run in tiles and over several cards, and read edited URBPARM tables from
  `urban_table_dir`.
- `gwd_opt = 3` finds its terrain statistic on nests, ERA5 starts and downscaled children.
- The K-epsilon and EEPS boundary layers run with nests, and a fire run mixes the number concentrations its boundary layer computes.
- A nest without a boundary layer, or on K-epsilon, says that it runs without the shared terrain drag.
- A start says in one sentence what its wind farm does.

## Several cards and ensembles

- A two-way moving nest may be cut over several cards; its card memory stays level from move to move.
- Station time series (`tslist`) go with a domain split over several cards or machines, and the files are those of one card.
- One domain split over cards is priced like a whole one: 920 x 1000 x 50 points fit four 16 GB cards.
- A run asked for a number of cards uses that many, and takes fewer only where a part would not fit, or where an option reads
  the whole grid.
- A grid split over cards runs `cloud_shadow_3d = 1` (experimental) and gives the surface sunshine of one card.
- A nest split over several cards takes the same steps as the whole nest and gives the same numbers, without a second whole
  copy on the first card.
- A nest split over several cards starts from the same temperature and vapour as on one card.
- Cards that share a domain exchange half the bytes a step, in two exchanges instead of three.
- Ensemble members with sea ice in the domain run one at a time.
- The product files of an ensemble packed on one card name their map projection and grid spacing.

## Derivatives (docs/adjoint.md)

- `gpuwm sensitivity` runs through storms, and counts what enters at the edges for every species.
- The TEMPO derivative of the GFS v17 suite runs on cards of compute capability 8.9 with any mix of columns. A faster version is
  an experimental option, `GPUWM_GFS_V17_ANALYTICAL_AD=1`.

## Maps

- **Maps are drawn in about half the time of 3.1.2**: the 28 standard pictures of a 3 km frame of 438 x 350 points in 2.3 to 3.7 s where
  3.1.2 took 5.1 to 7.2 s, and all 172 pictures in 8 to 10 s where it took 14 to 15 s, in turn on the same processor.
- On Windows the page with the maps of a run (`www/index.html`) opens from an ordinary user folder too: its files lie in short folders.
- **`--look next`** on `gpuwm render`, `go`, `run` and `downscale` draws the maps on lit ground with roads and towns, plain titles,
  local time and inches, feet, °F and mph. Experimental, off by default. See [Map looks](MAP-LOOKS.md).
- With `GPUWM_LIVE_MAPS=memory` the maps of a running forecast are drawn from memory as soon as a frame is there. Experimental, Linux,
  off by default. See [First light](FIRST-LIGHT.md).
- The 2 m dew point map and those at 700 and 850 hPa give each degree Fahrenheit its own color, and the hue changes exactly on 40,
  50, 60, 70 and 80 °F.
- Maps of simulated infrared and of outgoing longwave radiation show each color at its own temperature. Relative humidity aloft and
  probability maps change color exactly on 40 and 90 %.
- `gpuwm render` draws NetCDF files with CF coordinates (`--cf`) and a part of a map (`--bounds W,E,S,N`), and a colour bar with
  uneven steps labels each step at its place.
- `gpuwm render` draws `var:` fields of a file named without its folder, and a request with a vertical section leaves out only the
  maps the file cannot give.

## Setup

- Nested runs start on an install with the CUDA 12.8 compiler, the one PyTorch brings.
- An install whose CUDA compiler and CUDA headers are of two versions says so in one sentence, with the command that mends it; if
  the compiler's own toolkit has the headers, these are used.
- Input data of the GFS v17 suite, soil and moved nests are read by gpuwm's own programs, so fewer Python packages with C
  libraries take part in a start.
- `gpuwm-native` brings 19 more of gpuwm's own programs, the wind turbine tables among them, so these need no second download.
- Folders with accented letters, drives without hard links and `--publish-cmd` work on Windows.
- `gpuwm doctor` names what the first run fetches by itself, the version of NVIDIA's compiler package it found and the command that
  installs the right one. `gpuwm setup --with-geog` prints the command that repeats a missing download.
- A damaged folder of the packaged deep-soil temperature is noticed and built anew.
