# Fast large-eddy nests

A `gpuwm downscale` child without a boundary-layer scheme (`bl_pbl_physics = 0`) takes joined mixing, transport and
sixth-order filter by itself when it has:

- NSSL (`mp_physics = 18`) or Thompson (`mp_physics = 8`) microphysics, RUC land and `km_opt = 2`;
- 48 to 640 cells on its shorter side and up to 2,880 on the longer one (Thompson: 48 to 500 a side), 49 to 320 levels,
  10 to 400 m spacing;
- `diff_opt = 2`, `diff_6th_opt = 2`, a fixed time step and `h_sca_adv_order = 5` (with the slope taper
  `diff_6th_slopeopt = 1`, and with NOAA's form of the filter, `diff_6th_form = "noaa_wrf39"`, which forecasts from HRRR
  carry, the joined filter runs on RTX 50 and RTX 40 cards with NVRTC 13.4.92 or 12.9.86);
- dry or moist potential temperature (`use_theta_m` 0 or 1) and any number of relaxation rows the nest has room for.

The size of the whole child decides, and a child in tiles or split over several cards runs the same parts. With
`km_opt = 3` a child takes the joined sixth-order filter alone. A child that keeps the ordinary steps says so in one
line at its start and names the settings that keep it there. The `child_les` entry of the log names the parts that run.

| Card | Compiler (`nvidia-cuda-nvrtc`) | Parts |
|---|---|---|
| RTX 50 | 13.4.92 | all |
| RTX 50 | 12.9.86 | transport, sixth-order filter, storm radar, ordered mixing, large-eddy mixing |
| RTX 50 | 13.2.86 | transport, sixth-order filter, storm radar, ordered mixing |
| RTX 40 | 13.4.92 | all but the shared Shin-Hong sweep |
| RTX 40 | 12.9.86 | transport, sixth-order filter, storm radar, ordered mixing, large-eddy mixing |
| RTX 30 | 13.4.92, 12.9.86 | transport, sixth-order filter, storm radar, ordered mixing, large-eddy mixing |

With another compiler the parts stay off, and one line on the screen names the one to install, for example
`python -m pip install nvidia-cuda-nvrtc==13.4.92`.

`GPUWM_LES_FAST=0` turns the automatic choice off, `=1` asks for the parts by name. A part's own switch (`GPUWM_LES_ROUTES`,
`GPUWM_LES_MOMENTUM`, `GPUWM_LES_SCALAR_STRESS`, `GPUWM_LES_SCALAR_TILE`, `GPUWM_LES_DIFF6_PACK`) goes before it. Strict
numerics, `GPUWM_WRF_EXACT=1` and `GPUWM_FAST_DEFAULTS=0` run the ordinary steps.

## Nests inside a running forecast

A nest that steps together with its parent (`gpuwm run` or `gpuwm go` with two or more domains, with or without feedback,
fixed or moving, whole or in windows) takes the same diffusion kernels and the same packed sixth-order filter when it has
no boundary-layer scheme (`bl_pbl_physics = 0`), `km_opt = 2`, `diff_opt = 2`, NSSL (`mp_physics = 18`) or Thompson
(`mp_physics = 8`), the sizes and levels given above for a child of its own, and 10 m to 1 km spacing. The clock may be
fixed or adaptive. Each nest of a run is judged by its own size, that of the whole nest where it runs in windows.
With `use_theta_m = 1`, third-order vertical advection and a fixed clock its moisture and TKE take the joined transport too.
With dry theta they already had a joined transport. The output was compared word for word at 49, 64 and 200 levels and up
to 639 x 477 cells on an RTX 50 card and is the same; only the step takes less time.
The start line of the domain names the parts (`LES mixing (...)`). `GPUWM_LES_FAST=0` turns them off.
