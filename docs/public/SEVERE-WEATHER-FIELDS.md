# Severe weather fields

`enable_severe_diagnostics = true` in `[shared]` makes a run write rotation, gust, lightning, hail size
and the extremes of sea-level pressure on the GPU at every step. The extremes catch what happens between
two history frames. The forecast itself keeps every bit.

```toml
[shared]
enable_severe_diagnostics = true
```

```
gpuwm go storm.toml
gpuwm render RUN/wrfout/wrfout_d02_2024-05-21_20_00_00 --products storm_gust_10m_max,lightning_rate_max,storm_hail_size_max --out maps
```

| Field | Unit | What it is | Map |
|---|---|---|---|
| `UH25` | m2 s-2 | updraft helicity 2-5 km above ground, this step | `storm_uh_2to5km` |
| `UH03_NOW` | m2 s-2 | updraft helicity 0-3 km, this step | `storm_uh_0to3km` |
| `UH25_MIN` | m2 s-2 | strongest anticyclonic (negative) 2-5 km helicity since the last frame | `storm_uh_2to5km_anticyclonic` |
| `UH03_MIN` | m2 s-2 | the same for 0-3 km | `storm_uh_0to3km_anticyclonic` |
| `UH02_MIN` | m2 s-2 | the same for 0-2 km | `storm_uh_0to2km_anticyclonic` |
| `GUST10` | m s-1 | derived 10 m gust, this step | `storm_gust_10m` |
| `MAX_GUST10` | m s-1 | its maximum since the last frame | `storm_gust_10m_max` |
| `LTG_LPI` | J kg-1 | lightning potential index, this step | `lightning_potential_index` |
| `LTG_RATE` | km-2 min-1 | flash rate from graupel and ice flux at -15 C, this step | `lightning_rate` |
| `LTG_MAX` | km-2 min-1 | maximum flash rate since the last frame | `lightning_rate_max` |
| `LTG_JUMP` | 1 | largest lightning jump since the last frame, in standard deviations of the storm's own trend | `lightning_jump` |
| `HAIL_DIAM_2D` | mm | size of the largest hail anywhere in the column, this step | `storm_hail_size` |
| `HAIL_DIAM_MAX` | mm | its maximum since the last frame | `storm_hail_size_max` |
| `MSLP_MIN` | Pa | lowest sea-level pressure of all steps since the last frame | `var:wrf_mslp_min` |
| `MSLP_MAX` | Pa | highest sea-level pressure of all steps since the last frame | `var:wrf_mslp_max` |

In `namelist.input` the switches are `enable_severe_diagnostics = .true.` and `uh_layers = 1` in
`&time_control`.

The maxima of updraft helicity (`UP_HELI_MAX`, `UP_HELI_MAX03`) and of up- and downdraft
(`W_UP_MAX`, `W_DN_MAX`) are the fields of `nwp_diagnostics = 1` and `uh_layers = 1`. They keep their
meaning and work together with this switch.

- **The gust is derived.** In the boundary layer it is the formula of the `10m_wind_gusts` map: the
  fastest wind the turbulence can carry to the ground. A downdraft that reaches the ground adds the
  wind of the air it sinks from, by no more than three quarters of its own speed.
- **One helicity.** All five are WRF's `UP_HELI_MAX`, nine-point smoothing included, as HRRR's files carry it:
  `UH25` is what this step adds to that maximum, the 0-3 and 0-2 km fields use the same formula for their
  layers, and the minima are the same with the sign turned.
- **Both hemispheres.** Helicity is positive for cyclonic rotation north and south of the equator, so
  the maxima hold cyclonic updrafts and the minima anticyclonic ones.
- **Pressure between the frames.** A low that crosses a cell between two frames is in `MSLP_MIN` of that
  cell. The reduction to sea level is that of the maps: the virtual temperature 100 hPa above the lowest
  level, brought down at 6.5 K per kilometre. So the sea-level pressure of a frame lies between its own
  `MSLP_MIN` and `MSLP_MAX`.
- **Not the `slp` of wrf-python.** This is WRF's usual reduction, with the plain interpolation in the
  logarithm of pressure. wrf-python multiplies two logarithms where the interpolation divides them, and
  makes the heights with 9.81 for gravity instead of 9.80665. Its `slp` differs over high ground, on one
  real file by up to 5 Pa below 500 m, 29 Pa at 500 to 1000 m, 69 Pa at 1000 to 2000 m and 94 Pa at 2000
  to 3000 m, so there it can lie outside the two.
- **High ground.** There the reduced pressure swings with the temperature of the ground, without any
  change of the weather. It also jumps from one step to the next where the formula's sea-level temperature
  passes 290.66 K: by about 0.4 hPa at 2000 m, by 3 hPa at 4000 m and by more above. Do not read a minimum
  over mountains as a storm.
- **Two-way nests.** A domain with a two-way nest counts its own pressure of the step and the one after the
  nest's feedback. An extreme under a nest can therefore be one that no file shows.
- **0 is no pressure.** `MSLP_MIN` and `MSLP_MAX` are 0 where no step has counted yet: in the file at the
  start, until `severe_diagnostics_start_minutes` have passed, and on ground a moving nest has just reached.
  Leave those cells out: `gpuwm render` would draw them as 0 hPa.
- **The start.** The graupel an analysis brings falls out in the first quarter of an hour and would read
  as hail. The maxima begin after `severe_diagnostics_start_minutes` (15 by default); 0 counts from the
  first step. Until then they read 0, and `MAX_GUST10` the gust of the moment. The files carry the value as
  the global attribute `SEVERE_DIAGNOSTICS_START_MINUTES`. The file at the start is written before the first
  step: its gusts are those of the `10m_wind_gusts` map, and helicity, lightning and hail read 0.
  From a 3 km analysis such as HRRR the storms it holds strengthen together for about 25 minutes (seen in a
  forecast of 15 March 2025). First-hour maxima of lightning and rotation hold that burst, and so do
  `W_UP_MAX` and `UP_HELI_MAX`, which count from the first step; 30 leaves it out of the fields here.
- **Hail aloft.** The size is that of the stones in the column, before they melt on the way down. For
  hail at the ground use [HAILCAST](HAIL-DIAMETER.md).
- **Schemes.** Lightning and hail read graupel and hail as the microphysics carries them. The hail size is
  the diameter that one stone in 2000 cubic metres of air exceeds, in the scheme's own size distribution:
  of its hail where it has hail (NSSL, Milbrandt-Yau, WSM7, WDM7), of its graupel else. Schemes that also
  carry the number of their graupel (TEMPO, hail-aware Thompson, Morrison) tell many small pellets from few
  large stones. Thompson 8 and 28 carry only its mass: 20 mm and more then covers wide areas of heavy
  graupel, so read their maps by the largest values. Schemes without such a category (P3, ISHMAEL and those
  with no graupel) give no hail size, no potential index, and a flash rate from the ice alone.
- **Restarts and tiles.** The fields are in the checkpoints, and a domain streamed in tiles gives the
  same values as one on the card.
