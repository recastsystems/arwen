# Regional fast switches

Every switch on this page is off by default, experimental, and changes forecast values when it is on.
Strict numerics (`--numerics strict`) and `GPUWM_WRF_EXACT=1` refuse each of them by name. With all of
them off a forecast is byte-identical to one without them.

Turn one on with its environment variable before `gpuwm run`, `gpuwm sim` or `gpuwm go`, for example:

```bash
GPUWM_FWD_SPEED=1 gpuwm run case.toml
GPUWM_THOMPSON_F32=1 GPUWM_REGIONAL_LES_FAST_LIBM=1 gpuwm run les.toml
```

## The `GPUWM_FWD_SPEED=1` group (since 3.0.9)

`GPUWM_FWD_SPEED=1` turns on the six switches below together. Set any one of them to `0` to leave that
part off, or set one alone to `1` to turn on only that part.

| Switch | What it changes |
|---|---|
| `GPUWM_REGIONAL_FAST_LIBM` | The regional physics units' software binary64 math words (YSU, revised MM5 and MYNN surface layers, Noah, RUC, Noah-MP, MYNN PBL, WSM/WDM/Morrison microphysics, Grell-Freitas and others) become CUDA's binary32 hardware math, and the acoustic Rayleigh damping uses `__sinf`. Thompson, the large-eddy closure and RRTMG longwave are not in it. |
| `GPUWM_REGIONAL_DYCORE_FAST` | Fused face mass fluxes, the acoustic substeps replayed as one CUDA graph, cached unit map factors for the sixth-order filter. |
| `GPUWM_REGIONAL_PHY_PREP_REUSE` | One fused kernel for the physics preparation (destaggered winds, heights) into reused scratch. |
| `GPUWM_REGIONAL_YSU_REUSE` | YSU's column workspace and outputs reused across steps. |
| `GPUWM_REGIONAL_RUC_DEVICE_EXNER` | RUC's 2 m Exner powers on the card instead of a host round trip. |
| `GPUWM_REGIONAL_MYNN_SCRATCH` | MYNN's scalar-mixing workspace reused across steps. |

No whole-forecast speed for this group has been measured yet; 3.0.9 stated none.

## Binary32 Thompson: `GPUWM_THOMPSON_F32=1` (3.0.10)

The classic Thompson scheme (`mp_physics = 8`, the WRF 4.6.1 generation) keeps WRF's binary64 collection
and freezing tables and does its rate arithmetic in binary64. On cards whose binary64 rate is 1/64 of
binary32 (RTX 5090, RTX PRO 6000, the B300 class) each of those instructions runs at that rate. With the switch on the scheme runs as a
separate unit whose tables, rates and constants are binary32: its compiled code for compute capability 12.0
has no binary64 instruction (6,442 before). The tables are copied to binary32 once per card.

Not covered: the WRF 4.4 generated column route, the aerosol-aware scheme (`mp_physics = 28`) and TEMPO. With
moist potential temperature (`use_theta_m`) the adapter's entry and finish kernels keep the ordinary unit. The
regional adjoint refuses the switch by name.

## Large-eddy closure math: `GPUWM_REGIONAL_LES_FAST_LIBM=1` (3.0.10)

The TKE closure (`km_opt = 2` and `3`: calculate_N2 and tke_km) and the `km_opt = 5` closure call float32
math words that compute in binary64, on every cell of every step. With the switch on they use CUDA's binary32
`powf`, `expf` and `logf`; their compiled code for compute capability 12.0 has no binary64 instruction
(892 and 587 before). The units keep their IEEE division and square root. `GPUWM_FWD_SPEED=1` does not turn
this switch on.

## Fast legacy RRTMG: `GPUWM_RRTMG_FAST=1` (3.0.12)

The legacy RRTMG lane (`ra_lw_physics = ra_sw_physics = 4`, or `ra_physics = 4`, with
`ra_rrtmg_variant = "rrtmg_legacy"`) rounds every shortwave and longwave operation as WRF's Fortran does. Its shortwave
solves each g-point in its own thread with its profiles in global memory; its longwave march and flux sums run as one
kernel, one block per column, the radiances in shared memory and summed in WRF's order
(`rlw_rtrn_march_accum_ordered`, 3.0.12). With the switch on, both engines compile a second module, assembled from the
ordinary one when the first radiation call runs; the ordinary modules are not changed:

| Part | What it changes |
|---|---|
| Shortwave solver | The spectral solver and the band sums run as one kernel, one block of 128 threads per column (the 112 g-points), with the upward sweep in shared memory. It replaces `rsw_spcvmc_gpt_b` and `rsw_spc_accum_b` and their per-g-point slabs. A column with no subcolumn cloud stops after its clear-sky pass. Columns whose two profiles do not fit the shared memory the card grants a block on request keep the ordinary pair: deeper than 108 layers on cards that grant 96 KiB or more, deeper than 71 layers on cards of compute capability 7.5 (64 KiB). |
| Longwave march | `rlw_rtrn_march_accum_fused` replaces `rlw_rtrn_march_accum_ordered`: also one block of 160 threads per column, but the sums are reduced across the block (warp shuffles) instead of in WRF's band order, and a cloudy layer's gas source is formed as (Planck fraction x source) x transmittance from the untabled optical depth. Columns deeper than 64 layers take the ordered kernel, compiled with the fast arithmetic below. |
| Arithmetic | In both modules the round-to-nearest words become plain operators the compiler may fuse into multiply-adds; shortwave division becomes `__fdividef`; the software binary64 `logf`, `expf` and `powf` become CUDA's binary32 ones; the shortwave's exponential table lookups become `__expf`. |

The band sums are added in a different order, the shortwave multiplies by the reciprocal of the cosine of the zenith
angle where the ordinary solver divides by it, and the arithmetic above rounds differently, so every flux and heating
rate moves and the forecast with them. `GPUWM_FWD_SPEED=1` does not turn this switch on. Its group is the six switches
above, and its fast libm leaves RRTMG longwave out on purpose.

## Algebraic powers in classic Thompson: `GPUWM_THOMPSON_FAST_POW=1` (3.0.12)

The classic Thompson scheme (`mp_physics = 8`, the WRF 4.6.1 generation) forms its drop and crystal size slopes and its
rain fall speeds with library power calls whose exponents are constants. With the switch on, the scheme runs as a
separate unit whose source has:

- `powf(x, 1.0f / 3.0f)` replaced by `cbrtf(x)` (14 places);
- binary64 `pow(x, 3.0)`, `pow(x, 4.0)`, `pow(x, -5.0)`, `pow(x, 2.5)` and `pow(x, -3.5)` replaced by products of `x`,
  still in binary64 (19 places);
- `powf(x, 3.0f)` replaced by `x * x * x` (2 places).

On a 24 GB card of compute capability 8.9 the binary64 products are within 5 units in the last place of the `pow` they
replace and `x * x * x`
within 2 of `powf(x, 3.0f)`. `cbrtf` is within 1 unit of the true cube root; `powf(x, 1.0f / 3.0f)` raises to the
binary32 one third and lies up to 9.5 units from it, so the two differ by up to 10 units. No form equals the call it
replaces, so the forecast moves.
With `GPUWM_THOMPSON_F32=1` set as well, the binary32 unit is built from the rewritten source. Not the WRF 4.4 column
route, `mp_physics = 28` or TEMPO. With moist potential temperature, the adapter's entry and finish kernels keep the
ordinary unit. The regional adjoint refuses the switch by name. `GPUWM_FWD_SPEED=1` does not turn it on.
## Dycore acoustic columns: `GPUWM_DYCORE_FAST_ACOUSTIC=1` (3.0.12)

The acoustic substep runs two column kernels. With the switch on, the mass, theta and Omega update forms the
stage's reference mass divergence once, on the first substep, and reads it back on the later substeps (the winds and
the stage-start mass it is built from do not change within a stage); it takes one reciprocal of the map factor and
copies the old theta and pressure in the same pass. The w-phi solve runs as two column passes in registers: the
forcing with the forward sweep, then the backward sweep with the Rayleigh damping, the geopotential update and the
pressure diagnosis. The reassociated arithmetic moves values at the 1e-7 relative level per call. It applies to
map-factor domains with specified or periodic lateral boundaries; radiative open boundaries and the joined column
launch keep the ordinary kernels. `GPUWM_FWD_SPEED=1` does not turn this switch on. The regional adjoint refuses it
by name.

## Dycore scalar advection: `GPUWM_DYCORE_FAST_ADVECTION=1` (3.0.12)

On a domain with specified lateral boundaries at fifth-order horizontal advection, the scalar flux divergence shares
each x face flux across a warp and each y face flux through shared memory, so every face is formed once, and the 1/60
and 1/12 of the fifth- and third-order stencils become reciprocal multiplies (the advection unit compiled with
`GPUWM_ADVECTION_RECIPROCAL`). In RK stages 1 and 2 the same kernel writes the coupled update of each moisture species
that has no lateral tendency of its own (not qv), so its tendency array is never written or read. The u momentum flux
divergence uses the same reciprocals. The positive-definite limiter of the last stage forms each cell's scale once,
into one more domain-sized scratch field that the memory plan prices only with the switch on, and writes the same
words as the one-pass limiter. Where the last stage allows it (no IEVA, no exported qv forcing for cumulus 16,
fifth-order horizontal advection) the limiter instead runs as three kernels of its own: the six face fluxes with
1/dt taken once and the stencils' 1/60 and 1/12 as reciprocal multiplies, then each cell's low-order divergence
stored once beside its scale, then the limited divergence read back from that store with the specified-zone ring
excluded and the coupled update with its clamp in the same pass. That needs a second planned domain-sized field
and moves values at the 1e-7 relative level. `GPUWM_FWD_SPEED=1` does not turn this switch on. The regional adjoint
refuses it by name.

## Smagorinsky deformation: `GPUWM_DYCORE_FAST_DEFORMATION=1` (3.0.12)

With `km_opt = 4` each step forms WRF's deformation tensors D11, D22 and D12 for the Smagorinsky coefficient. With
the switch on they come from `wrf_smag_deform_fast`: one thread per mass cell on a 32 x 8 block, the 1/g of each
slope folded into the grid spacing once per thread, the vertical interpolation pairs formed only where they are read,
and the unit compiled with contracted multiply-adds and flushed subnormals (the ordinary unit is IEEE). On synthetic
terrain-following fields the tensors differ from the ordinary kernel's by at most 1.1e-6 of their largest value, so
the forecast moves. The ordinary kernel keeps the diff_opt = 2 TKE route, the km_opt = 5 package and the ensemble
batch. Strict numerics, `GPUWM_WRF_EXACT=1` and the regional adjoint refuse it by name; `GPUWM_FWD_SPEED=1` does not
turn it on.
