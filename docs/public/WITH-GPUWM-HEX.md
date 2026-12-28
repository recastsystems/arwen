# ArWen with gpuwm-hex

gpuwm-hex is the mesh model of this family: a GPU port of the MPAS-Atmosphere v8.4.2 dynamical core on unstructured,
variable-resolution meshes, global and regional. ArWen (`gpuwm`) runs forecasts on a WRF grid. The two install side by side
and share one Python environment.

## Installing both

On x86-64 Linux, in the environment that holds `gpuwm[all-cu13]`:

```sh
python -m pip install 'gpuwm-hex[gpu-cu13]'
gpuwm-hex doctor
```

Beside `gpuwm[all-cu12]` the extra is `gpuwm-hex[gpu-cu12]`. gpuwm-hex 0.7.5 or newer works with this gpuwm: it asks for
gpuwm 3.0.14 or later in the 3.x series, so installing it leaves the installed gpuwm in place. The plain `gpu` extra is
CUDA 12; in a CUDA 13 environment it would replace the toolkit and add a second CuPy.

`gpuwm preset list` says which model presets the installed gpuwm-hex can run, and `gpuwm preset check` names what is missing.

## What each one brings

gpuwm-hex carries MPAS's own physics suites (`convection_permitting`, `mesoscale_reference`) and NOAA's `hrrrv5`. ArWen
supplies the rest:

- **Physics on MPAS columns.** `gfs_v17`, the default of a global run, and every scheme selection of ArWen's registry run
  through `gpuwm.core.mpas_column_suite.run_mpas_column_physics`.
- **Starts and boundaries.** The analyses gpuwm-hex starts from are fetched and decoded by gpuwm's Rust readers.
- **Maps, soundings and meteograms.** `rw_mpas_convert`, `rw_wrfbatch` and `rw_hex_points` draw them; they ship in
  `gpuwm-native`. `$GPUWM_HEX_RW_HEX_POINTS` names another build of the last one.
  `gpuwm point RUN --point PLACE` draws the same meteogram, and prints its table, from an ArWen run's point-forecast
  series (`RUN/columns/<domain>/series.wser`, read by `rw_hex_points --series`).

## Global composed sources through rw-wps

`gpuwm source-intermediate` composes a packaged source into the canonical
rw-wps state, then exports one global frame to WPS intermediate v5 in Rust.
It reads the same packaged profile and composition used by `gpuwm prep`.
For an `earth2-<key>` source the model table supplies the profile; name
`--profile` when the fetch receipt selects a different donor composition.
No Earth-2 adapter is needed in hex.

```bash
gpuwm source-intermediate --source earth2-fcn3 \
  --input fetched/earth2-fcn3.nc \
  --supplement physical_analysis_surface_data=fetched/analysis/era5-combined.nc \
  --valid-time 2024-09-24T12:00:00 --work-dir intermediate-work --out composed.met
```

The input must cover one complete longitude period without a duplicate seam
and the global latitude grid, with earth-relative winds and pressure levels.
A cropped forecast is refused. The composition closes the donor fields and
soil layer depths. `wps-intermediate-fields.v1.json` defines the source-neutral
canonical-to-WPS names and units. Land fraction is classified at 0.5 for the
binary WPS interpolation mask; permitted missing masks become WPS's -1e30.
The export receipt binds the frame stream, composition, field contract and
WPS bytes by SHA-256, and reports `nfglevels` and `nfgsoillevels`.

Pass the resulting file to the existing `gpuwm-hex init --met composed.met`
with those two counts, `--use-spechumd yes`, a global grid and static, and the
usual explicit vertical/physics switches. Also pass `--sfc-met composed.met`
to consume the composed SST and sea ice through the existing surface door.
The init door and forecast door remain the standard hex paths.
