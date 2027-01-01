# Another look for the maps (`--look`)

```bash
gpuwm render wrfout_d01_2024-05-21_21_00_00 --products all --look next --out maps
gpuwm render wrfout_d01_2024-05-21_21_00_00 --products all --look next:sbcape,2m_temperature_10m_winds --out maps
```

`--look next` draws every map on lit ground with roads and towns, 1600 pixels wide, as high as the region asks for. The title
says what the colors are and in which unit. In the United States, most of Canada, northern Mexico and the nearer Caribbean the
valid time stands on the local clock with UTC beside it; everywhere else it is in UTC. Units are inches, feet, °F, mph and
miles on every map, wherever the run lies: `--units metric` does not change this look. Temperature and dew point on pressure
levels are in °C, pressure is in millibars. With product names behind a colon only those maps change; a name that no map was
drawn for is said. The option is on `gpuwm render`, `gpuwm go`, `gpuwm run` and `gpuwm downscale`. It is experimental and
off by default: without it every map is drawn as before.

A map in another look never takes the place of the ordinary one: its product is called `sbcape_look-next` in the folder and in
the file's name, so both can stand in one output folder, and the pages list both. The quick set of a look lies in
`quick/d01_look-next`.

What a map gets:

- **Colors and title** come from a table with a row for every name of a wrfout file and every product of the list. A
  variable without a row, or a row without levels, is drawn on a scale fitted to the values of the first map of the run and
  kept for all later ones, in the run's `colour-scales` folder. A quantity that outgrows its scale by more than half, such as
  a total that began near zero, gets a wider scale from then on. `RUSTWX_FIELD_TABLE=FILE.json` adds rows of your own
  or changes ours; `rw_wrfbatch --fields WRFOUT` prints what a file holds and a ready row for each name without one.
- **Hills** come from the terrain of the run where it is finer than the shipped ground, so they fit any place on earth.
- **Roads, rivers and towns** come from a 25 MB folder in the renderer's bundle (`gpuwm fetch-bridges`). Without it the maps stand
  on the shores, borders and counties of the ordinary maps and on the terrain of the run, without towns, and all times are in UTC.

These keep the ordinary style: a product whose scale you set with `--scale`, `--range` or `--ladder`, every map of a command
with `--overlays`, and sheets of ensemble members and other pictures made of several maps. Precipitation type becomes one
map of kinds; cloud cover by level three maps side by side. An overlay file that has `"in_look": true` and nothing but lines
and labels is drawn in the look: the lines under the names of the towns, the labels among them.

`--size WxH` sets another size. `RUSTWX_LOOK_WIDTH=1100` sets the width alone, and the page stays as high as the region asks
for; `RUSTWX_LOOK_RUN="Storm S1"` puts a name of your own where the model's name stands. The other looks are `atlas`, `relief`, `radar-screen`, `tv`, `phone` and `cells`.
