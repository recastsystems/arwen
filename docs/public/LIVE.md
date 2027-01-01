# Weather that runs live inside another program

`gpuwm.live` lets a program run the forecast model while it runs itself: a game, a simulator, a tool on a wall. The
program gives the ground and the place of the player, and gets clouds, rain, wind and temperature back, new ones about
every second, while the model goes on. It can push the weather around as it runs, save it and go on another day.

```python
from gpuwm.live import Session, World, Weather

world = World(heights, spacing_m=100.0, east0_m=0.0, north0_m=0.0, land=land)
with Session(world, Weather("supercell")) as session:
    session.wait("running")
    session.move_to(1200.0, 3400.0)
    frame = session.frame(wait_s=10)
    rain = frame.value("rain", "inner")          # mm/h, an array [north, east]
```

[examples/live_weather.py](../../examples/live_weather.py) is a whole program of that kind. What is needed is what the
model needs anyway: an NVIDIA card and the package ([SETUP.md](SETUP.md)). The first start on a card compiles what the
package does not bring ready made; `python -m gpuwm.live --prepare auto` does that ahead of time.

To look at it without writing a line:

```
python -m gpuwm.live --world hills --weather supercell --seconds 120
```

## The parts

**World.** Heights in metres above the sea, from an array, from a function, or both. With `source=`, a function
`(east0_m, north0_m, nx, ny, spacing_m)` that returns `dict(heights=..., land=...)`, the world has no end: the model asks
for more ground as the player travels, on a thread of its own. `land` is a class per cell:

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| water | grass | crops | forest | dry shrub | bare | wet | town | ice |

Left out, cells at or below 0 m are water and the rest is grass. `soil_wet` (0 to 1), `sea_c` and `climate_c` may be given
too. Positions are game metres, east and north of an origin; `latitude` and `longitude` say where on the earth the origin
is, for the sun. Row 0 of every array is the south edge.

**Weather.** `Weather(kind, when="2026-07-01T12:00Z")`. The kinds are `fair`, `summer_storms`, `supercell`,
`squall_line`, `rain`, `winter_snow`, `tropical` and `desert`; `profile=` takes a column of your own. It is where the
weather begins, not what it does afterwards: clouds and storms come from the model.

**Session.** Two grids run together: a coarse outer one and a fine inner one three times as sharp, which follows the
player. `start()` returns at once and the model runs on its own thread; every method may be called from any thread.

| Call | What it does |
|---|---|
| `wait("running", timeout)` | waits for a state: `compiling`, `building`, `running`, `paused`, `recovering`, `stopped`, `failed` |
| `move_to(east_m, north_m)` | where the player is; the fine grid follows, and the coarse one is set anew when it has to be |
| `frame(newer_than, wait_s)` | the newest frame; `on_frame=` calls a function with every one |
| `set_clock(rate, paused, card_share)` | how fast the weather's time runs and how much of the card's time it may take |
| `steer(wind, warmer_k, moister, lift_ms, over_s)` | pushes the air towards something else, slowly |
| `trigger(east_m, north_m)` | a warm bubble that may grow into a storm; `kind="cold_pool"` for the opposite |
| `column(east_m, north_m)` | the air over a place, from the ground up |
| `read(names, grid)` | copies of the model's own arrays |
| `save(name)`, `carry_on(path, world)` | writes the run to a file and goes on from it |
| `wish(frames)` | changes what frames hold |
| `stop()` | ends the run and gives the run's memory back; the programs loaded on the card (about 1 to 1.5 GB) stay until the process ends |

A save goes on over the ground it was made on: where the world has become another one by more than 25 m, the session ends as
`failed` and says so.

`steer` counts from the start of the run: `wind` (m/s, east and north), `warmer_k` and `lift_ms` are added, and `moister` is a
factor from 0.05 to 4: 1 is as at the start, 1.2 a fifth more vapour. What a call does not take it refuses with a
`ValueError` before it touches the weather.

`steer`, `trigger`, `read`, `column` and `save` return something with `.ready` and `.result(timeout)`: the model does them
at its next step. `state`, `why` (which preset and why), `clock` and `error` can be read at any time.

## Frames

A frame is one moment of the weather. `frame.value(name, grid)` gives a field in its unit, `frame.raw(name, grid)` the
packed bytes, which go straight into a texture; `frame.head` says how they are packed.

- `inner` and `outer` are maps. Their fields: `ground land t2 td2 tskin u10 v10 gust w_low rain snow ice hail_mm rain_sum
  snow_depth cloud_low cloud_mid cloud_high cloud_base cloud_top dbz_max dbz_low sun vis mslp cape shear1 shear6 uh vort_low
  warm_nose flash soil_wet`.
- `inner3` and `outer3` are volumes `[up, north, east]`: `cloud` and `precip` in g/m³, `graupel`, `dbz`, `w`, `u`, `v`,
  `temp`. The heights of their levels above the sea are `z0 + a k + c k²`, with the numbers in `frame.grids["inner3"]["z"]`.
- A frame holds only a state that has passed the model's own check. If the weather breaks, nothing of the broken state is
  handed out: the session goes back to its last good moment, takes a shorter step and says so in an event.

`Frames(every_s=1.0, ground="all", volume=("cloud", "precip", "dbz", "w"), inner_stride=2, outer_stride=2, levels=64)` is
the default. Fields that nobody reads cost time on the card and in memory: leave them out.

## Which grid

`preset="auto"` goes by the memory of the card and leaves room for the game. Before the clock starts the model is timed for
a second, and `session.why` says in plain words what was taken and how fast this card runs it. `presets()` lists them,
`pick_preset()` only asks.

| Preset | Card | Outer grid | Inner grid | Levels | The model holds up to | Times real time |
|---|---|---|---|---|---|---|
| `card6` | 6 GB | 112 x 112 at 900 m | 114 x 114 at 300 m | 40 | 2.3 GB | 255 |
| `card8` | 8 GB | 144 x 144 at 900 m | 144 x 144 at 300 m | 40 | 3.8 GB | 189 |
| `card12` | 12 GB | 160 x 160 at 600 m | 150 x 150 at 200 m | 40 | 6.5 GB | 116 |
| `card16` | 16 GB | 256 x 256 at 600 m | 255 x 255 at 200 m | 48 | 9 GB | 36 |
| `card24` | 24 GB | 352 x 352 at 600 m | 360 x 360 at 200 m | 48 | 15 GB | 19 |

The speeds were measured on an RTX 5070 Ti that did nothing else, in a stormy start, at the 6 and 4 second steps; where the
wind allows it a run takes a longer step and goes about a quarter faster. A session gets its `card_share` of them: with the
usual 0.6, `card16` keeps the usual rate of 24 on that card only with the longer step, and `card24` stays below it.
`prefer="clock"` is for a program that needs the rate more than the grid.

`memory_mib=` sets another limit, of at least 1500. The model never asks the card for more than its limit. With `auto`, a preset that turns
out not to fit is left for the next smaller one, with a `warning` event and new weather; a preset asked for by name is not
swapped for another: the session ends as `failed` and says what it lacked, which can be some model minutes after the start,
at the first call of the radiation. `rate=24` makes a day last an hour. A slower card keeps the grid and runs behind the wished
rate, says so once (`too_slow`) and shows what it holds in `clock["rate_now"]`; `prefer="clock"` takes a coarser grid
instead when the timing falls short.

At 100 and more times real time with a player who moves quickly, frames can come up to 0.4 s apart where the grid moves.

A session switches on the engine's quick parts for the process and sets a limit on its memory pool. When the last session
has stopped, its switches and the limit are as they were before, so that an ordinary run in the same process gives the
numbers it always gives.

## A program in another language

The model can also run in a process of its own and talk over a local socket:

```
python -m gpuwm.live --link 127.0.0.1:PORT --save-dir saves
python -m gpuwm.live --record weather.wlk --weather supercell --seconds 60
```

The program listens, the model connects. A message is its length (4 bytes), a kind (1 byte), three zero bytes and its
body; both directions begin with `WOOFLK01`. Bodies are JSON, except frames and terrain, which are a JSON header and the
arrays behind it. `gpuwm/live/link.py` is the reference; a `.wlk` file is what the model would have sent, for trying a
program without a card. The word in the environment variable `WOOF_LINK_TOKEN` is sent back in the first message, so that
a program can tell its own model from a stranger. A message the model cannot take is answered with `ok: false` and a
sentence, and the run goes on, also after a START that is refused; a word it does not know is told in a `warning` event.

## Building the model yourself

`gpuwm.live.parts` holds the pieces a session is made of, for a program that wants its own set-up. Such a program calls
`gpuwm.library.enter()` first, before anything else of the engine: it switches on what the `gpuwm` command switches on.
With `gpuwm.config` and `gpuwm.experiment` for the settings it needs nothing else of the engine:

| for | parts |
|---|---|
| settings of a physics suite | `switches` |
| the outer domain | `air_at_rest`, `root_state`, `balanced_heights`, `balance`, `update_diagnostics` |
| a nest on ground of its own | `own_ground`, `nest_initializer`, `keep_parent_map` |
| physics and the tree | `attach_physics`, `build_tree`, `mixing_reference` |
| open edges | `edge_fields`, `edge_sides`, `refresh_edges` |
| the run | `nest_mover`, `keep_inside`, `run`, `consume_reflectivity` |
| looking at it | `Reader`, `Ticket` |

`tests/test_live_card.py` (`test_a_program_of_parts_alone`) builds and runs a small one from nothing else.

## What it is not

It is a weather model in a made-up world: the air begins as one column everywhere, the earth does not turn under it and
nothing is a forecast for a real place. For that there is [`gpuwm run`](CLI-USER-MANUAL.md).
