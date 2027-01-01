# gpuwm hunt: a forecast's best storms at 100 metres

`gpuwm hunt` takes a finished forecast, finds its rotating storms, goes back to before the best one got going and runs it
again with two nests that move with it: an outer one of about 300 m and in it a fine one of about 100 m. Both are
large-eddy runs, without a boundary layer scheme. When nothing is left to follow it stops and draws the maps.

    gpuwm hunt FORECAST_FOLDER --list     the storms, and what the best one would cost; runs nothing
    gpuwm hunt FORECAST_FOLDER            hunts the best one
    gpuwm hunt CONFIG.toml                makes the forecast first, with all that a hunt needs

`FORECAST_FOLDER` is the `run-...` folder that `gpuwm go` made, or the folder of a hunt, which goes on there. Nothing is written into it: everything goes to a folder
`hunt-NAME` beside it, or where `--outdir` says.

The model makes tornado-like vortices. It does not forecast that a tornado happens, and two runs of the same storm have
different vortices.

## The forecast it starts from

- Spacing from 400 m to 4.5 km. Of several domains the finest one that stands still is used.
- Output every 5 minutes is right; up to 15 minutes is used. When it is farther apart, hunt runs the forecast again with
  5 minutes. That fetches nothing again, because the run's folder still has its prepared input.
- A checkpoint (`gpuwmrst_*`), from any time of the run: the nests take the physics from it. `gpuwm go` keeps the newest
  one. When there is none, hunt runs the first 10 minutes again for one.
- A nest has to stay clear of the forecast's edge. The fine nest leaves out the time in which its storm is nearer than about
  35 km to it, and a storm that never stays farther inside for 20 minutes gets none. For a storm that is far from the
  middle, make the forecast with a grid that lies around it.
- When a storm is still strong as the forecast ends, a longer forecast (`hours` in the CONFIG.toml) follows it longer.

## Which storm

`--list` shows every storm that rotates, the best first. The score has 70 points for strength (rotation 2 to 5 km up,
rotation near the ground, updraft) and 30 for a long life, compared with the strongest storm of this forecast.

    --storms 3                        the three best, one after another
    --storm S2                        this one; may be repeated
    --at 35.2,-97.4@2024-05-06T23:30  the storm at this place and time (UTC); south of the equator --at=-33.9,151.2@TIME

Each command says for itself which storms it means; what other commands have begun in the same folder stays as it is. When no
storm rotates near a place of `--at`, hunt says so, names the nearest one, and hunts the place all the same.

A storm that another one's nest holds already is passed over when `--storms` fills up. South of the equator the storms
that turn clockwise are the ones that count as cyclonic.

## Size, spacing and time

The fine nest is 45 x 45 km. Its spacing is the finest at which your card holds that box in one piece; before the box gets
smaller than 40 km the spacing gets coarser, and it runs in tiles only when nothing else is left. hunt asks the engine for
this with the memory that is free on the card, and says in one line what it chose and why. For a forecast of 1 km with 50
levels and aerosol-aware Thompson:

| card | free on it | outer nest | fine nest |
|---|---|---|---|
| 24 GB | 23.2 GB | 333 m, 120 km | 111 m, 45 km |
| 16 GB | 15.1 GB | 333 m, 120 km | 111 m, 45 km |
| 12 GB | 11.3 GB | 333 m, 113 km | 167 m, 45 km |
| 10 GB | 9.4 GB | 333 m, 98 km | 167 m, 45 km |
| 8 GB | 7.4 GB | 333 m, 81 km | 167 m, 40 km |
| 6 GB | 5.4 GB | 500 m, 81 km, in tiles | 250 m, 44 km |

What other programs hold of the card counts: close them first, on a small card above all. 6 GB is the edge: with a little
less free, both nests run in tiles at 333 m and 167 m.

A forecast coarser than 1.6 km gets a third nest of about 1 km around the two. `--dx 167` asks for a spacing of your own,
from 50 to 260 m. Each nest divides the one before by 2, 3, 4 or 5, so you get the step next to your number, and hunt says which.

The outer nest begins with the storm, or 30 minutes before the fine one, whichever is sooner. When it is done the storm is
looked for in it again: it is another run, and the storm may go another way in it. The fine nest follows that one. While a
nest runs, its own files are looked at every 2 minutes of the forecast and the path is corrected; another storm more than 25 km
from that path never draws the nest away. It ends when the storm has had no rotating updraft for 45 minutes.
`--minutes 60` runs only the hour with the most rotation near the ground.

`--list` says how long that takes and how much disk it needs. An hour of the fine nest at 111 m is roughly 30 to 60 GB of
files and half an hour to an hour on an RTX 5070 Ti.

## When it stops

The same command again goes on where it was, after a power cut, Ctrl-C, a full disk or a failed run. Finished parts are not
run again, and a nest goes on from its last finished move: at most 15 minutes of the outer nest or 5 of the fine one are
computed again. Closing the terminal stops it as Ctrl-C does; `nohup gpuwm hunt ... &` or `tmux` lets it run on.

- `--keep-files` keeps every file of the nests even when the disk gets tight; `--delete-files` deletes a nest's files once
  its maps are drawn. Without either, a finished nest's files go only when the disk needs the room.
- Hunt always leaves 10 GB or 5 % of the disk free. From a CONFIG.toml it also asks, before the forecast runs, whether there is
  room for it and a small hunt.
- `--no-maps` first and the maps later is fine: the same command without `--no-maps` draws them, as long as the files are there.
  `--delete-files` on a storm that is done deletes its files.
- A checkpoint that a power cut has cut short costs one more move: the nest goes on from the one before.
- A CONFIG.toml that has changed since its hunt began is another forecast: hunt asks for another `--outdir`.

Exit codes: 0 done or listed; 1 a run failed (its log is named); 2 something is in the way, with the way out; 3 no storm
gets a nest; 69 done, but some maps are missing (the same command draws them); 130 stopped.

## What you get

    hunt-NAME/
      index.html                 open this first: the storms, their maps with a time slider, and what they had
      storms.json, plan.json     the storms found; the nests and why they are what they are
      hunt.log, log/             what was said, and the full logs of the runs
      overview/                  one map of the forecast with the storms' paths
      S1/
        storm.txt, storm.json    the results of this storm, in words and as numbers
        maps/                    the maps of both nests, and the tracks of rotation, wind and pressure over the ground
        films/                   the same maps as short films
        outer/, fine/            the nests' output (wrfout_d*), as of any other run
        path-fine.csv            the way the fine nest went

`storm.txt` has the strongest rotation at the ground, the lowest pressure, the strongest wind and the vortices that lasted,
with their times and places. Only what is within 15 km of the storm counts, so a neighbour in the outer nest is left out; the
lowest pressure is the deepest dip against the 10 km around it; the updraft is the strongest of the whole column.

## Not to be mixed up with `--storm-nests`

`gpuwm go --storm-nests` puts 1 km nests on storms while a forecast runs, on what it sees at that moment. `gpuwm hunt` works
on a forecast that is finished: it knows which storm will be the best one and starts before it does.
