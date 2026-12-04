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
