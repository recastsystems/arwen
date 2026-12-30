# Many nests at the same time

Experimental in 3.1.4.

`gpuwm nests` runs many fine nests from one finished (or still running) parent
run, one nest per card. Every nest is an ordinary `gpuwm downscale`: its files
are word for word those of the same nest run alone.

```
gpuwm nests run PARENT --out DIR --storms 8 --start 2023-03-31T22:00 --hours 2 --child-size 360
gpuwm nests status DIR --watch
gpuwm nests stop DIR
```

`PARENT` is the parent's run folder. The parent must have written its full
history files at the start and the end of the nests; the more often it wrote
in between, the better the edges of the nests.

## Which nests

One of three:

- `--storms N`: a nest on each of the N strongest storms.
- `--point LAT,LON` or `--point NAME=LAT,LON`, repeated.
- `--list FILE`: a TOML file, for nests that differ in size, time or place, for
  a parent cell instead of a point, and for a nest on a track.
  `gpuwm nests run --help` shows an example.

`--ratio` (default 3), `--child-size`, `--start` and `--hours` hold for every
nest that says nothing else. `--finer RATIO,NX[,NY][,after=S][,hours=H]` puts a
finer nest inside each nest. It runs after it, on the same card, from its
files, and takes its edges from every minute of it. With a 1 km parent,
`--ratio 3 --child-size 360 --finer 3,300,after=1800` is 333 m and then 111 m.

### How the storms are ranked

The storms come from a field the parent already wrote: `UP_HELI_MAX`, its
largest updraft helicity since the file before (`--storm-field`,
`--storm-threshold`; `REFL_10CM` finds any thunderstorm).

1. In each parent file from the start to the end of the nests, the maxima of at
   least the threshold (75 m2/s2 for `UP_HELI_MAX`, 50 dBZ for `REFL_10CM`), 20 km
   apart or more.
2. A storm is a chain of maxima, one per file, no faster than 40 m/s, each the
   nearest to where the chain is due. That is known from its own motion and
   from the motion the storms around it share, so storms that move farther than
   the distance to their neighbour between two files are still told apart. Of two
   maxima about as near, the one more alike in strength carries the storm on. The
   strongest storm picks first.
3. `UP_HELI_MAX` is the largest value since the file before, so its maximum lies behind the storm. The storm is put
   ahead of it by half its way between two files (10 km for files 15 min apart and a storm of 22 m/s).
4. The storms are ranked by the largest value each one reaches.
5. Going down the ranking, each storm gets a nest over the middle of the ground
   it crosses, moved as far as needed to hold its strongest moment. A nest that
   would overlap the nest of a stronger storm is moved beside it, if it then
   still holds its own storm all the time.
6. If that is not possible, or the nest does not fit into the parent, the storm
   gets no nest, and the command says which storm and why.

A nest that its storm leaves, the finer one inside it too, is named with the
times, and so is a storm the parent does not show to the end. With `--finer`, a
storm that is not there in the hours of the finer nest, or is last seen as they
begin, gets no nest. `--follow-storms` moves
each nest with its storm instead: it is put on the storm again before the storm
has crossed a quarter of the nest (`--follow-every SECONDS` sets it).

## Which cards

All visible cards, or `--cards 0,1`. One nest per card; if there are more nests
than cards, the longest start first and the others wait their turn. On a
machine with one card the nests run one after the other. A nest split over
several cards starts when that many are free together; smaller nests use them in
the meantime.

A nest that asks for more cards than the command has can never start. The
command then ends at once, before it reads or starts anything, and says which
nest it is, how many cards it needs, and what to change.

`--devices N` splits every nest over N cards, which makes it faster. A nest too
large for one card is split over as few cards as hold it; if no split holds it,
one card takes it in tiles, as `gpuwm downscale` does alone. (In this version
`gpuwm downscale --devices` builds the whole nest on its first card, so a nest
too large for one card always runs in tiles.)

A nest starts only when its card is free, no other `gpuwm` forecast holds that
card's lock, and the computer has the memory it needs beside what the running
nests will still take. Each nest keeps to its share of the processor threads
next to its card. A card on which some other program computes is used last, and
only if the nest fits beside that program. The first nest is never held back:
`gpuwm downscale` itself then says whether it fits.

Every nest unpacks the parent's files one after the other into the folder for
temporary files, every number as 8 bytes, at most 2 GiB at a time. Nests that would fill that folder wait until the others
have read theirs. `TMPDIR=/dev/shm` in front of the command keeps these files in
the computer's memory, which is faster and spares the disk.

## How long it takes

Measured with RTX 5080 cards (16 GB) and other work on the computer: a 1 km parent of 920 x 1000 x 50 cells, nests of
360 x 360 x 50 cells at 333 m, 15 minutes of forecast (540 steps), no maps.

| | from the start of the first nest to the end of the last |
| --- | --- |
| one nest on one card | 160 s |
| seven nests, with an eighth beside them, on eight cards | 225 s; the first was done after 178 s |
| eight nests, one after the other on one card | about 21 minutes, calculated from the one nest |

A step took 0.11 to 0.13 s. The rest is the start of a nest, before its first step: 83 s for one nest alone, 97 to 150 s for
eight at once. A longer forecast adds only its steps, so the start weighs less there. The eighth nest was ended on purpose
after 7 % of its forecast, to see that the others go on.

## While it runs

`--dry-run` chooses and prices the nests, writes `DIR/nests.json`, and starts
nothing. The same command without it keeps that choice of nests and prices each
nest again for the cards it then has. A plan that never ran gives way to another
request in the same folder.

| file | what it holds |
| --- | --- |
| `DIR/nests.json` | the nests, why each was chosen, which storms were left out, the price of each |
| `DIR/nests-status.json` | the state of all nests, rewritten every few seconds |
| `DIR/<nest>/333m/` | one nest: what `gpuwm downscale` writes |
| `DIR/<nest>/333m.log` | its log; the first line is the command, ready to be typed alone |

A nest that fails, or that cannot even be started, is reported with its last
message and does not stop the others. Ctrl+C (or `gpuwm nests stop DIR`) stops all of them cleanly. The same
command again carries on: finished nests stay, stopped ones go on from their
last checkpoint, or start again if they had none. What a failed nest without a
checkpoint had written is kept beside the new try, as `333m.failed-1`,
`333m.failed-2` and so on, so that the reason can still be found; delete these
folders when you no longer need them. A nest writes checkpoints as
often as its parent did (`restart_interval_s`), and one at its end. A command
that asks for other nests in the same folder is refused.

Exit status: 0 when all nests finished, 1 when one failed or was refused, 69
when only maps are missing, 130 or 143 after a stop.

## While the parent still runs

`--wait` starts each nest as soon as the parent has written the hours it needs.
Cards on which the parent (or anything else) computes are left alone until the
parent is done. With `--storms`, the storms are chosen once the parent has
written the end of the nests.

## Further options

Everything after `--` goes to each `gpuwm downscale` as it stands, for example
`-- --render-products none`.

### The boundary layer of a nest of a few hundred metres

`--les-below-m` says from which grid spacing on a nest runs without its boundary
layer scheme. It is your choice, and it changes the wind near the ground a lot.
Without the option the engine switches the scheme off below 250 m, so a 333 m
nest keeps it. Measured on one evening of thunderstorms (31 March 2023, 23:00 to
23:45 UTC, eight nests of 120 km in a 1 km parent):

| 333 m nest | mean 10 m wind |
| --- | --- |
| scheme off (`--les-below-m 400 --les-closure tke`), 24 comparisons | 36 to 64 % more than the 1 km run over the same ground |

One of these nests at 23:15 UTC, over the same ground:

| | mean 10 m wind |
| --- | --- |
| 333 m, scheme off (`--les-below-m 400 --les-closure tke`) | 9.3 m/s |
| the same with `mix_isotropic = 0` | 6.4 m/s |
| 333 m, scheme on (the engine's own rule) | 5.2 m/s |
| the 1 km parent | 5.7 m/s |
| an analysis of that hour (HRRR, 3 km) | 7.1 m/s |

A 111 m nest runs without the scheme in any case. Started from the 333 m nest
with the scheme on, its mean 10 m wind rose from 5.2 to 7.6 m/s. Which of these
is nearest to the truth is not known.
