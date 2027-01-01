# Snow at startup and 2 m temperature

On a registered HRRR crop, the start uses the snow water equivalent and
physical depth of the source cell. The projection origin can round by a
fraction of a metre even when the grid cells coincide. Interpolating across
that gap can put a trace into a bare cell. A fractional crop or a finer grid
uses the same four-point weights for both quantities, with the land-only
fallback of WPS `METGRID.TBL.ARW`. The land model still handles trace snow
and any absent depth in the source. No temperature adjustment is made at
startup.

## Experimental 2 m diagnostics

The usual diagnostics remain the default (`GPUWM_SNOW_T2=native`). Use
`GPUWM_SNOW_T2=bounded` for an endpoint limit or
`GPUWM_SNOW_T2=log_profile` for a nocturnal log profile. To include
atmospheric stability, select `GPUWM_SNOW_T2=stable_profile`. For example,
with an existing single-domain case run

```sh
GPUWM_SNOW_T2=log_profile gpuwm go case.toml
```

In a Noah, RUC or Noah-MP surface step, this limits diagnosed air temperature
at 2 m to the interval between the current skin and first model level on
snow-covered land. It uses positive snow water equivalent and excludes sea
ice and water. Where the limit changes T2, it also computes TH2 at the
surface pressure. The calculation does not set HFX, Q2 or soil temperature.
Since air evolves after a land call, the history writer checks the
bounds again against the air at frame time. It leaves the initial frame
and the model's live buffers alone.

The log profile additionally replaces T2 in forecast history where snow
depth is positive, incoming shortwave is at most 1 W/m², the air is
warmer than the skin and the first mass level is above 2 m. It uses the
fraction `log(1 + 2 / z0h) / log(1 + z1 / z0h)` of the skin-to-air
temperature difference. Here `z1` is half the first layer thickness and
`z0h` is 0.1 mm, a trial thermal roughness one tenth of the 1 mm momentum
roughness of exposed snow in Noah. This option changes the reported
temperature. It does not change the surface layer's momentum roughness,
the snow thermal conductivity or the heat flux.

The stable profile uses the same conditions and adds `5 z / L` to each
logarithm. The inverse Obukhov length comes from RMOL. The first-level
`z1 / L` is limited to 0–20, matching the range of the stable MYNN land
diagnosis. A negative value recovers the neutral profile and unavailable
stability leaves the endpoint bound alone. Strong stable stratification
moves the estimate toward the colder surface. The linear stability law
is an extrapolation at large `z1 / L`. Both profiles are experimental.
Check temperatures against independent observations before using either
one for guidance.

Ordinary Noah in WRF 4.8.1 (`module_sf_sfcdiags.F`, lines 60–73) inverts
sensible heat flux using the 2 m transfer coefficient. The resulting
temperature can exceed either endpoint. RUC already applies a bound in
`module_sf_sfcdiags_ruclsm.F` (lines 50–78). Noah-MP blends canopy and
bare-patch temperatures, so a bulk skin is an imperfect reference.
The option changes the diagnostic convention. Its physical range alone
does not establish smaller station errors.
