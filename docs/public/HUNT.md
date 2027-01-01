# Hunting storms: from nothing to a first hunt in ten minutes

`gpuwm hunt` takes a finished forecast, finds the best rotating storm in it and runs that storm again with two nests that
move with it: about 300 m, and inside it about 100 m, where the vortices at the ground begin to show. It ends when nothing
is left to follow, and leaves you a page with the maps.

Ten minutes are what you need for the commands. The forecast below then takes about 4 minutes on an RTX 5070 Ti after its
downloads (about 4 GB), and the hunt from half an hour to some hours: the table says what your card does in what time.

## The first hunt

1. Install gpuwm ([README](../../README.md#install)); `gpuwm doctor` opens with `READY`.

2. Write a forecast of a day with rotating storms. This one is north Texas on the evening of 25 May 2024, six hours at 1 km
   from the HRRR:

   ```sh
   gpuwm domain --point 33.6,-98.2 --point-extent-km 320 --root-dx 1 --source hrrr --cycle 2024-05-25T21 --hours 6 --out storms.toml
   ```

3. Hunt. This runs the forecast first, with output every 5 minutes, then the 20 minutes of the best storm with the most
   rotation near the ground:

   ```sh
   gpuwm hunt storms.toml --minutes 20
   ```

4. Open `hunt-storms/index.html` with a double click. The maps come up while the nests run; load the page again to see
   new ones.

The forecast above takes about 19 GB of your disk, its downloads included; hunt says so before it starts when there is no room
for it and a first hunt.

To go on from there:

```sh
gpuwm hunt storms.toml --list                      # every storm of this forecast
gpuwm hunt storms.toml --storm S2 --minutes 20     # the second one, beside the first
gpuwm hunt hunt-storms/forecast --outdir whole     # the best storm for as long as it lives, in a folder of its own
```

A storm that was hunted with `--minutes` stays as it is in its folder; that is why the whole of it wants another `--outdir`. So does
a `storms.toml` you have changed: hunt does not mix two forecasts.

Do you have a forecast already? Give the folder that `gpuwm go` made in place of the TOML, and look first at what is in it:

```sh
gpuwm hunt storms-go/run-20261231-210858Z_i202405252100Z --list
```

`--list` shows every storm with its place, time and score, and what the best one would take on your card. It runs nothing,
and it works on a computer without a card. Any forecast from 400 m to 4.5 km spacing will do. Without `--minutes` the nests
stay with the storm as long as it lives. The same command again goes on where it stopped.
[All options and how it decides](../hunt.md)

## Cards, time and disk

The best storm of the forecast above, as `gpuwm hunt --list` prices it; times are for an RTX 5070 Ti, and another card's are
in proportion to its speed. The spacing is the finest at which the card holds a fine nest of 45 km, or 40 km at least, in one piece.
Counted with 0.6 to 0.9 GB of each card taken by the system; a browser or a game takes more, and then the boxes get smaller.

| Card | Outer nest | Fine nest | `--minutes 20` | `--minutes 60` | the whole storm (4 h 20 min) |
|---|---|---|---:|---:|---:|
| 6 GB | 500 m, 81 km, in tiles | 250 m, 44 km | 10 min, 18 GB | 12 min, 26 GB | 29 min, 51 GB |
| 8 GB | 333 m, 81 km | 167 m, 40 km | 16 min, 39 GB | 22 min, 54 GB | 58 min, 100 GB |
| 12 GB | 333 m, 113 km | 167 m, 45 km | 27 min, 70 GB | 35 min, 89 GB | 1 h 25 min, 160 GB |
| 16 GB and more | 333 m, 120 km | 111 m, 45 km | 38 min, 90 GB | 1 h, 130 GB | 3 h 10 min, 245 GB |

- 6 GB is less than gpuwm itself asks for, and the edge here: with a little less free both nests run in tiles at 333 m and 167 m, about twice as long.
- This storm is there from the forecast's first minutes on, so the outer nest runs 2 h 50 min of it even for the 20 minutes
  of the fine one. A storm that begins later takes less.
- Measured on an RTX 5070 Ti (16 GB) with 64 levels and the forecast's own physics: an hour of the storm takes about 9 minutes
  in the outer nest and about 33 minutes in the 111 m one, output included. The table is reckoned from that. Whole hunts
  of other storms, of this evening and two other days, that were timed against such a price:

  | On an RTX 5070 Ti | Priced | Took |
  |---|---|---|
  | `--minutes 10`, in one go | 18 min | 18 min |
  | `--minutes 10` on a 3 km forecast, three nests | 18 min, 50 GB | 17 min, 52 GB |
  | `--minutes 20`, stopped and taken up again four times | 38 min, 86 GB | 41 min, 85 GB |
  | `--minutes 20` from a CONFIG.toml, the forecast (3 min) not counted, stopped twice | 48 min, 81 GB | 39 min, 91 GB |
  | the whole storm, 2 h of it at 333 m and 1 h 20 min at 111 m | 1 h 3 min, 132 GB | 1 h 4 min, 132 GB |
  | `--minutes 20` with 7.5 GB of the card free (333 m and 167 m) | 12 min, 29 GB | 13 min, 30 GB |
  | `--minutes 10` with 7.5 GB of the card free (333 m and 167 m) | 8 min, 20 GB | 7.5 min, 19 GB |
  | `--minutes 10` with 5.4 GB free (333 m and 167 m, in tiles) | 14 min, 20 GB | 13 min, 19 GB |

  The smaller cards were stood in for by this one with its memory filled; none of them has run a hunt itself.

- When not even the smallest box fits the card, the nest runs in tiles, which takes about twice as long.
- The disk is nearly all the nests' own output files. `--delete-files` deletes a nest's files once its maps are drawn; the
  maps and films of an hour are a little under 1 GB.
- The maps are drawn on the processor while the nests run. They do not take the card.
- Less memory than the smallest nest needs, a full disk, a storm too close to the forecast's edge: hunt says so in one
  sentence, with what would help, before it starts.

## What you get

`index.html` shows each storm with six kinds of maps for both nests, a slider for the time and the storm in a few sentences:

| Map | What to look for |
|---|---|
| Radar echo | the storm's shape; the hook at its rear side. The lines are strong rotation 2 to 5 km up at that moment, either way round |
| Rotation at the ground | small dark spots of one colour that stay together from picture to picture. Orange turns counterclockwise and blue clockwise north of the equator; south of it the other way round |
| Wind at the ground | the strongest wind and the edge of the cold outflow, some metres above the ground |
| Pressure | the low under the updraft, down to small deep dips in the strongest vortices. The colours are spread around the pressure of the storm's own surroundings |
| Rotating updraft | the rotation 2 to 5 km up, either way round, which the search for storms goes by |
| Temperature | the cold air the storm has made, and the warm air it lives on |

The thin black line marked 40 on the maps of rotation, wind, pressure and temperature is the edge of the storm's strong radar echo
(40 dBZ), so that you see where in the storm you are.

The tracks (rotation, wind, pressure, updraft) are the largest or lowest values over all the ground a nest has passed. A
straight step in one is where the nest's edge lay before it moved on: the ground beyond it was only seen later. The
films are the same maps, one GIF each. The colours of a map stay the same from the first picture to the last. Numbers and
places are also in `S1/storm.json`, the tracks as NetCDF in `S1/swaths-*.nc`, and the nests' output files are ordinary
`wrfout` files for any program that reads WRF.

## What the result means, and what it does not

- The nests start from the forecast's storm. If the forecast has the storm in the wrong place, at the wrong time or not at
  all, the hunt has it so too. It shows what this storm of this forecast can do, not what the real one did.
- At 100 m the model makes tornado-like vortices: columns that turn fast at the ground, with low pressure inside. A tornado
  is often as wide as one or two cells of this grid. Its width, its strongest wind and its lowest pressure are not resolved,
  and a finer grid gives other numbers.
- It does not forecast that a tornado happens. Run the storm again with a small change and it has other vortices, at other
  places and times. Trust the larger picture more than a single vortex: where the storm rotates, how it moves, whether it makes
  vortices at all.
- The nests have no boundary layer scheme (large-eddy runs), but start from a forecast that has one. The turbulence of the
  air around the storm needs time and room to build up, so the first minutes and the edges of a nest are smoother than they
  should be. The finds in `storm.txt` leave out the first minute after the start and a strip along the edges.
- A strong value in one cell at one time is not a vortex. `storm.txt` therefore gives the rotation also as the mean over
  1 km, and counts the vortices that lasted 5 minutes or more.
- `storm.txt` calls a vortex weak, moderate, strong or very strong by how much the wind changes across it: by less than 7, 15 or 30 m/s,
  or more. A strong one is a tornado-like vortex; a weak one is a turn of the wind that a map barely shows.
- Its numbers are the storm's own: nothing farther than 15 km from where the nest followed it counts, because an outer nest holds
  the neighbours too. The lowest pressure is that of the deepest dip against the 10 km around it, not the lowest on the weather map.
- The vortices it counts, and those in the track of the rotation, turn the way the storm turns. The map of the rotation at the
  ground shows both ways; when the strongest one turned against the storm, `storm.txt` names it too.

For warnings and decisions about safety, use the official weather services.

## Not the same as `--storm-nests`

| | `gpuwm go --storm-nests` | `gpuwm hunt` |
|---|---|---|
| works | while a forecast runs | on a forecast that is finished |
| nests | about 1 km, born where a storm rotates at that moment | about 300 m and 100 m, begun before the storm got going |
| which storm | the ones it sees then, several at once | the best of the whole forecast, one after another |
| for | the forecast itself, in one run | a close look at one storm afterwards |

They go together: a forecast with storm nests can be hunted too. [Storm nests](../storm-nests.md)
