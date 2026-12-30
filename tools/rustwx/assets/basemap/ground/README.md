# The ground of the drawing styles

Lit heights and depths, map lines, numbered roads and places for `--look next` and the other styles of `rw_wrfbatch`. Without this
folder a style draws the map lines beside it and the terrain of the model run.

| File | Holds | From |
| --- | --- | --- |
| `ground.bin` | heights and depths: the earth at 0.13 degrees, 130 W to 55 W and 19 N to 54 N at 0.033 degrees | NOAA ETOPO 2022, doi:10.25921/fd45-gt74 |
| `lines.bin` | land, lakes, rivers, coast, borders, states, counties | US Census Bureau cartographic boundary and TIGER/Line files, Natural Earth |
| `usmap.rsgeo` | numbered interstates and highways | US Census Bureau TIGER/Line 2024 roads |
| `places.tsv` | towns, people, time zones | US Census Bureau, USGS Geographic Names, Natural Earth |

All of it is in the public domain. NOAA and the Census Bureau do not endorse this product; the lines are simplified for drawing and
are no legal boundary. Made from the full ground pack by `cargo run --release -p rustwx-atlas --bin ground_pack FROM TO`.
The gpuwm-data wheel has no room for it (98.6 of 100 MB); it comes with the renderer's bundle.
