# Schemes in 32 bits

These physics schemes computed in 64 bits on every default run up to 3.1.4. Cards of compute capability 12.0 do 64-bit
arithmetic at 1/64 of the 32-bit rate, so a forecast that picked one of them waited for it. A default run now computes them
in 32 bits. Nothing has to be set.

| Name for `GPUWM_BINARY64` | Scheme | Setting |
|---|---|---|
| `uwshcu` | UW shallow convection | `shcu_physics = 2` |
| `cammgmp` | CAM5 (Morrison-Gettelman) microphysics | `mp_physics = 11` |
| `fast_sbm` | spectral bin microphysics: collisions, condensation and activation | `mp_physics = 30` |
| `wsm7` | WSM7 microphysics | `mp_physics = 24` |
| `gsfcgce` | Goddard three-ice microphysics | `mp_physics = 97` |
| `rcon` | RCON microphysics | `mp_physics = 29` |
| `sase` | SASE boundary layer | `bl_pbl_physics = 900` |
| `milbrandt2` | Milbrandt-Yau two-moment microphysics | `mp_physics = 9` |

## Keeping 64 bits

`GPUWM_BINARY64=gsfcgce gpuwm go case.toml` (more names with commas) computes the named schemes in 64 bits, as 3.1.4 did, and leaves everything else
as it is. A name that is not in the table is refused before anything is fetched. `GPUWM_BINARY32=0` keeps the 64 bits of every
kernel.

Strict numerics (`--numerics strict`), `GPUWM_WRF_EXACT=1` and the regional adjoint always compute them in 64 bits. The
comparisons with WRF's own words on [the physics page](PHYSICS.md) are made there.

The run's `report.json` names the schemes kept in 64 bits (`fast_numerics_defaults`, `binary32`, `kept_in_binary64`).

## Checkpoints

A run that is carried on keeps the width it began with. A checkpoint written in 64 bits, by 3.1.4 or before or with
`GPUWM_BINARY64`, goes on in 64 bits with nothing set, and the restart says so once:

```
note: Goes on in 64 bits, as the run began: Goddard microphysics (mp_physics = 97).  A new run computes it in 32 bits, in a fraction of the time; GPUWM_BINARY32=1 goes on in 32 bits here too.
```

`GPUWM_BINARY32=1` in front of the command takes the 32 bits from the checkpoint on. The restart then says which schemes changed.

