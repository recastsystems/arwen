# Restarts: what a checkpoint keeps, and what may change

A run with `restart_interval_s` set writes a checkpoint
(`gpuwmrst_d<NN>_<time>__<id>.npz`) for every domain at that interval.
`gpuwm run CONFIG --restart <d01 checkpoint>` (or `gpuwm resume CONFIG`)
continues from it. A downscaled child continues from its own checkpoint
with `gpuwm downscale ... --out CHILD --restart latest` (DOWNSCALE.md,
"Continuing a stopped child"), under the same rules. This page says what
may change at that point and what may not.

A checkpoint is written compressed, on every core: most condensate
fields are zero nearly everywhere. The arrays read back bit for bit, and
any version reads either form. `GPUWM_RESTART_COMPRESS=0` writes it
uncompressed, as an exact-physics run always does.

A checkpoint of version 3.0.19 or earlier resumes too. Those versions
computed radiation on the step that begins each radiation interval and
newer ones on the step that ends it (`ra_call_offset`, CONFIGURATION.md),
so the resumed run says so and computes radiation on its first step.
That holds for a forecast of one domain. A forecast with nests started by
`gpuwm go` goes on only under the version that wrote the checkpoint.

A scheme that a new run computes in 32 bits and the checkpoint's run computed in 64
goes on in 64, and the restart says so ([Schemes in 32 bits](SCHEMES-IN-32-BITS.md)).

## May change at a restart

| Setting | Where | Effect |
|---|---|---|
| `run_seconds` | `[experiment]`, or `gpuwm resume CONFIG --hours N` | the run goes on to the new end |
| `history_interval_s` | each `[[domain]]` | history frames are written at the new cadence from the restart on |
| `history_begin_s`, `history_end_s` | each `[[domain]]` | the window of time that reaches the history files |
| `output = { ... }` (preset, `history_vars`, `history_drop`) | each `[[domain]]` | which fields the history files hold; a full run may continue trimmed and back |
| `restart_interval_s` | `[shared]` or a domain | checkpoints keep being written, at the new cadence |
| `time_step`, `time_step_sound` | the outermost `[[domain]]`, `[shared]` | a fixed-step run goes on at the new step (see below) |
| output-only diagnostics (`nwp_diagnostics`, `uh_layers`, HAILCAST and the others named in the refusal) | run settings | diagnostics on or off; the model state is not touched |
| `[tiles]` | `[tiles]` | a domain may continue resident or streamed |

So a run that writes 5-minute output and hourly checkpoints keeps doing
both after a restart with the same configuration, and a restart may ask
for more fields (for example `output = { preset = "severe" }` for a full
3-D frame) or a different cadence.

These rules are in the engine: `CONFIG_RUN_LENGTH_FIELDS` in
`gpuwm/io/restart.py`, and `RESTART_TOLERATED_RUN_FIELDS`,
`RESTART_TOLERATED_DOMAIN_FIELDS`, `RESTART_STEP_RUN_FIELDS` and the dropped
`output` table in `gpuwm/core/model.py`. `tests/test_restart_time_step_rule.py` holds them.

The same changes are free on a finished preparation: after
`gpuwm go CONFIG --prepare-only`, edit the output or the run length and
launch with `gpuwm go CONFIG --prepared-root RUN/prepared`.

## REFD_MAX after a restart at a history frame

A checkpoint carries the reflectivity of the last history frame
(`scratch/refl_10cm`), which REFD_MAX reads on every step until the next
frame, so a run resumed at a history frame writes the same REFD_MAX as its
uninterrupted run. Native WRF 4.7.1 does not keep this field in its restart
file (its Registry entry for `refl_10cm` has no restart flag), so in the
first REFD_MAX after a restart at a history frame a resumed run equals its
own uninterrupted run, not a natively restarted `wrf.exe` run.

## The time step

A run with a fixed step may go on from a checkpoint at another one, shorter
for a forecast its step made unstable, or longer once the weather that
needed the short step is over. Set `time_step` of the outermost `[[domain]]`
in the configuration and restart as above, or make the change on the command
line, in a folder of its own:

    gpuwm branch CONFIG --from-run RUN --outdir NEW --set time_step=10

The run folder keeps the configuration as the run read it (`run-config.toml`),
so the file itself may be edited. A run folder without that copy is an older
run's: put its file back as it was and use `gpuwm branch`.

The nests follow by their `parent_time_step_ratio`. The checkpoint's time
must be a whole number of the new steps; the refusal names steps that fit.
Radiation, cumulus and the other schemes called every so many minutes keep
their times, because their calls are counted from model time. The change is
reported in the log, and `time_step_sound` may change with it.

From the change on it is another numerical run: its forecast is the new
step's, not a continuation of the old one bit for bit.

A run on the adaptive clock (`use_adaptive_time_step = true`) chooses its own
step. Its checkpoints store the step it had reached and its step count, and
its controller settings (target CFL, step limits) may be changed at a
restart; the change is reported in the log.

## A run that loses stability

With fast numerics a forecast whose state leaves its bounds goes back by
itself, in the same process: to its newest checkpoint before the failure (to
its start when it has none) and on with steps half as long, once more with a
quarter. At the first checkpoint more than 30 min past the place that failed it
takes its own step again. The run's last lines, `evidence/step-retry.json` and
`step_retry` in the run's receipt say from which checkpoint it went on, from
when to when it was made with shorter steps, and how long those were
(`shorter_steps`; `to_seconds` is `null` where they held to the end).
`GPUWM_STABILITY_RECOVERY=off` ends the run at the first failure instead, and
strict numerics always does.

This serves nests that move, that wait for a storm, that end with it or that
start late (they stand where the checkpoint had them, and are born, moved and
ended again from there), runs from `wrfinput` and `met_em` files, and the members
of an ensemble. The frames a nest of its own storm wrote after the
checkpoint are moved to `evidence/frames-before-step-back-N`, because the storm
may be found at another time now; every other frame is written again under its
own name. A member of an ensemble goes back alone. Its hours whose maps are drawn
keep them; the ones that still wait for other members take the new values.
Members that step together in one pack each begin again by themselves when the
pack fails. A branch of `gpuwm ensemble --branch-from` begins again at its branch
point, in a new `attempt-NNN` folder. A run with `--analysis` that goes back inside the
analysis window forces only the part that is still missing.

## May not change

Geometry, physics, nesting and the prepared inputs must be those of the run
that wrote the checkpoint. A changed setting is refused before anything is
restored, and the refusal names each one. For another physics scheme or grid
start a new run, or run a nest alone from its parent's saved history or
checkpoint with `gpuwm downscale` (DOWNSCALE.md).

## After an upgrade

A run goes on under a newer release (PREPARED-RESTART.md, "After an upgrade")
with the settings it began with. What its configuration names counts, and what
it does not name is taken from the checkpoint, not from the newer release's
defaults. One line says so: "It goes on with the settings it began with
(3.1.2)". The same holds for `gpuwm go`, `resume`, `run` from WRF's own files,
the nests inside a run, `gpuwm downscale --restart` and `--follow --carry-on`.

* To run on with a newer default, write it into the configuration
  (`mu_relax_version = "wrf_481"`). The log then names the setting with both
  values.
* Errors mended in the program since then are mended in the rest of the run.
* A prepared folder without a checkpoint is a new run: it takes the newer
  release's defaults, and one line names those that matter.

## Disk

Each checkpoint holds the whole state of its domain, so a large domain
writes large checkpoints. A run keeps the newest complete set, which is
what a resume reads: once a new set is whole on disk the older ones in the
run's folder are removed, and the log says so. `--keep-checkpoints N` on
the command that starts or continues the run (`gpuwm go`, `ensemble`,
`run`, `resume`, `branch`, `sim`, `downscale`) keeps the newest N, and `0`
keeps every one. Ask for more than one before the run if you will want to
branch, restart or downscale from an earlier hour.
