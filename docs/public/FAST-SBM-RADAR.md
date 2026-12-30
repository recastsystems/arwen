# The radar rows of Fast SBM (`sbm_diagnostics`)

WRF's Fast spectral bin microphysics (`mp_physics = 30`) has a polarimetric
radar operator of its own: it takes the 33 size bins of drops, snow and hail
and writes what an 11 cm dual-polarisation radar would measure. ArWen writes the
same rows. They are off by default, as in WRF.

## Turn it on

```toml
[shared]
mp_physics = 30
sbm_diagnostics = 1
```

A WRF `namelist.input` with `mp_physics = 30` and `sbm_diagnostics = 1` in
`&physics` imports as it stands. With any other `mp_physics` the setting is
refused by name: only this scheme has the bins.

The operator runs on the steps whose history file is due, on the card, after the
scheme's own work of that step. It changes no number of the forecast, and a run
with `sbm_diagnostics = 0` does and holds what it did before the setting existed.

## What the history files get

Fifty-four 3-D rows, named and described as in WRF's own registry: six
quantities for nine classes of particle.

| Quantity | Meaning | Units | Where there is nothing |
|---|---|---|---|
| `<class>_zh` | horizontal reflectivity | dBZ | -35 |
| `<class>_zv` | vertical reflectivity | dBZ | -10 |
| `<class>_zdr` | differential reflectivity | dB | -10 |
| `<class>_ldr` | linear depolarisation ratio | dB | -100 |
| `<class>_kdp` | specific differential phase | deg/km | 0 |
| `<class>_crs` | correlation coefficient | 1 | 0 |

The classes that carry values are `Drops`, `Snow`, `Hail` and `Total`, the sum of
the three. WRF writes rows for `Freezing_D` (freezing drops), `Graupel`, `Plates`,
`Dendrites` and `Columns` too, and Fast SBM fills none of them: they hold the values
of the last column everywhere, there as here.

The first history file of a run is written before the scheme has run. A run that
starts from an analysis has no bins yet, and its rows hold the values of the last
column; a run carried on from a checkpoint has them, and its rows are computed. WRF
writes zeros there, and so does ArWen with `GPUWM_WRF_EXACT=1`.

## Maps

```bash
gpuwm render wrfout_d01_2024-05-21_20_00_00 \
  --products var:Total_zh@1km,var:Total_zdr@1km,var:Total_kdp@1km,var:Total_crs@1km \
  --out maps
```

Any class, quantity and level works (`var:Hail_zh@4km`, `var:Drops_zdr@850hPa`).
The maps use the colour tables of the observed dual-polarisation radar maps, and
cells where the operator found no particles are left blank. See
[Fields at any level](RENDER-LEVELS-AND-RADAR.md). A vertical section takes the
same names: `--products xsec:Total_zdr --section lat,lon,lat,lon`.

## What to expect of it

- It is an 11 cm (S band) operator with no beam, no attenuation and no noise.
- Fast SBM has no melting particles of its own: snow is computed dry, and hail
  with 1 % of water, the least WRF gives it. So there is no bright band of melting
  snow, and a lowered correlation coefficient comes from mixtures of drops, snow
  and hail, and from large hail, not from melting.
- Snow holds both the ice crystals and the aggregates of the scheme.
- On one 3 km storm case (Iowa, HRRR start, 21 May 2024 18 to 20 UTC) the rain
  under the storms has ZDR of 2 to 3 dB and KDP of up to 5 deg/km. Both end within
  about 500 m above the freezing level, also in updrafts of 40 m/s, so there is no
  ZDR column. The correlation coefficient stays above 0.97.

## Tiles, restarts, memory

The rows work in [tiles](TILES.md) and across a restart. While they are on, the
domain holds 24 more 3-D single-precision arrays on the card, 96 bytes a cell; the
planner counts them. The other 30 rows are constants and hold no memory.

## Where the tables come from

The scattering amplitudes are WRF's own, from the archive the scheme's other
tables come with, packed as `gpuwm/data/fast_sbm/radar-tables.npz` with the
checksum of every file they were read from (`radar-manifest.json`). The run
checks them before it starts.
