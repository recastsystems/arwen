# The HRRR-Next physics suite (experimental)

`physics_suite = "hrrr_next"` runs a convection-allowing physics set in one piece: TEMPO microphysics with wet hail,
MYNN-EDMF 6.1.1 and MYNN-SFC 6.1.0 with a winter boundary layer, the RUC land surface with refined surface fluxes, and
RRTMG with the shadows of anvils and terrain. It is off unless a file or a command names it, and it is made for grids of
3 km and finer.

## Turn it on

From the command line, with HRRR as the start:

```
gpuwm domain --point 41.6,-95.0 --source hrrr --cycle 2024-05-21T18 --hours 6 --card "RTX 4090" \
    --physics-suite hrrr_next --out storm.toml
gpuwm go storm.toml
```

In a file you already have, one line in `[shared]`:

```toml
[shared]
physics_suite = "hrrr_next"
```

The name sets the schemes of every domain, in place of the ones the file spells; the program prints which rows it
replaced. A nest keeps its own `cu_physics`. `configs/hrrr_next_3km_demo.toml` is a complete file, and
`gpuwm physics-catalog` lists the suite with every setting it stands for.

## What runs

| Part | Scheme | Added stage |
|---|---|---|
| Microphysics | TEMPO (`mp_physics = 900`) | `wet_hail`: wet growth and shedding of hail, S-band reflectivity of the same spectra, largest hail diameter |
| Boundary layer | MYNN-EDMF 6.1.1 (`bl_mynn_version = "mynn_v611"`) | `winter_pbl`: heat, moisture and wind mixing under winter inversions |
| Surface layer | MYNN-SFC 6.1.0 (`mynn_sfclay_variant = "mynnsfc_v610"`) | |
| Land surface | RUC, 9 levels (`ruc_version = "ruc_8c9f1a8"`) | `land_flux`: surface fluxes that close the energy budget |
| Radiation | RRTMG (`ra_rrtmg_variant = "rrtmg_legacy"`) | `rad_shade`: shadows of anvils and of terrain at the surface |
| Gravity-wave drag | `gwd_opt = 3` | |

A stage switched off in the file stays off: `rad_shade = false` beside the suite's name runs the rest without it.
`wet_hail_refl_blend` weighs the S-band reflectivity against the plain one (1 is the S-band one alone).

## Speed and memory

One case, 320 x 320 points and 49 levels at 3 km, 6 hours from HRRR (21 May 2024, 18 UTC, 677 steps, a frame every 15
minutes), on one 32 GB GPU of compute capability 12.0 with the output in memory:

| Set | Seconds of steps for a forecast hour | Card memory, 21 GiB free |
|---|---|---|
| the default set (Thompson, MYNN, RUC, RRTMG) | 7.3 | 9.7 GiB |
| `hrrr_next` | 11.4 | 10.2 GiB |

A child of `gpuwm downscale` runs at the speed of a main domain. Seconds for the first forecast hour of the same case
inside a 3 km run, 49 levels, output written to disk; the memory is the child's, the same on both clocks:

| Card, grid | Child, `--clock fixed` | Child | Main domain of that size | Card memory |
|---|---|---|---|---|
| 32 GB, 1 km, 480 x 384 | 88.5 | 42.9 | 44.3 | 13.1 GiB |
| 16 GB, 1 km, 528 x 420 | | 101.7 | 101.6 | 13.5 GiB |
| 16 GB, 500 m, 528 x 420 | | 194.3 | 199.7 | 13.5 GiB |

The schemes of the suite work in one block of card memory after one another, and the block follows the card: the same
case runs in 9.2 GiB where no more is free, with the same result in every digit. `gpuwm check` prints what a domain
needs before anything is fetched; it asks for about 1 GiB more than the run then takes.

The kernels of the suite are in page files of their own, one for each CUDA compiler. The first run that names the suite
fetches its file and keeps it; a run without the suite never does. Without a connection the kernels are compiled once.

A few boundary-layer kernels carry the number of columns of a domain, and a first run on a domain of another size compiles
them while it prepares its input: five, in about 25 seconds of processor time together, for a 3 km run with a 1 km nest.
The next run on the same domains compiles none.

## Where it runs

It was run on Linux, on one 32 GB, one 24 GB and one 16 GB card, from HRRR for 21 May 2024. It has not been run on a card under
Windows yet.

- One domain, one-way and two-way nests, a restart from a checkpoint, and one domain divided over several cards
  (`[devices]`).
- As a child of a finished run (`gpuwm downscale`), at rest or following a storm, with the fast steps of a main domain
  (docs/arwen-plus.md) and its adaptive clock, up to 12 s at 1 km. `--clock fixed` gives one step of 5 s per km
  throughout. A child finer than 333 m takes the fixed step unless `--clock adaptive` is given. The child of a run of
  this suite runs the suite too; `--physics-profile ID` gives it another. At 250 m and finer it runs without the
  boundary-layer scheme (`--les-below-m`).
- In fast numerics. Strict numerics and `GPUWM_WRF_EXACT=1` refuse the four added stages by name, since no WRF release
  has them to match. The adjoint refuses them too.
- With its domain whole on the card. Tiles (`[tiles]`) are refused by name: take a smaller domain or several cards where
  `gpuwm check` says the card is too small.
