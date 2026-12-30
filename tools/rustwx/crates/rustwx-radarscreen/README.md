# rustwx-radarscreen

Storm maps in the manner of a radar screen. A chosen style: `rw_wrfbatch --style radar-screen ...`; without `--style`
`rw_wrfbatch` draws as before. The small program `rw_radarscreen` takes the same options.

    rw_wrfbatch --style radar-screen --cf FILE.nc --variable refc --valid 2026-08-20T21:00:00Z \
      --bounds -84.9,-79,25.9,31.0 --title "Florida storms in our forecast" --out map.png

`--panel "file=F;field=echo;caption=Radar echo"` up to three times puts maps side by side; `{time}` in a file name draws
every time with `--out-dir`. `--track` with `--follow auto|LAT,LON` keeps the camera on the strongest rotation.
`--ground light` gives the light ground. `--help` lists the rest. `RUSTWX_BASEMAP_DIR` names the folder that holds
`us_radar_screen/usmap.rsgeo`.

Cells and gates are drawn as they are, never smoothed. Places without data are hatched, so that they do not read as
"no rain". Roads, counties and towns come in as the map covers less ground.
