# Forecasts that lose stability

Two answers work together. A nested run on the adaptive clock is rewound in
place, as the next section describes. Every other run goes back in its runner
(`gpuwm/stability_retry.py`): one domain, a fixed step, a nest that moves or
starts during the run, `gpuwm run`, and a run that has no checkpoint yet.

- The run returns to its newest checkpoint before the failure, or to its start
  when it has none, and goes on in the same process with half the step. A second
  failure there takes the checkpoint before that one, when the run keeps more
  than the newest (`--keep-checkpoints`), and a quarter of the step; a third ends
  the run with the original error. Checkpoints of an earlier run into the same
  folder are left alone.
- At the first checkpoint 1,800 s of model time past the failure, with two hours
  or more still to run, the run takes its own step again. A fixed step that does
  not divide the checkpoint interval waits for a checkpoint it has a step for.
  If the run fails once more after that, it keeps the shorter step to its end.
- Hours already written stay, and are written again from the checkpoint on.
- Checkpoints written on shorter steps carry the run's own settings, so a plain
  restart from one goes on with the run's own step.
- `evidence/step-retry.json` and `step_retry` in `report.json` record each
  attempt: the time, the error, the steps and the checkpoint. The step log of an
  attempt that goes on ends with `RETRYING`.
- Only a state out of bounds is answered this way. When a scheme stops the run
  over its input, the state is read first: a broken one is answered, and a sound
  one ends the run with the scheme's own error. These end at the failure: a run
  whose state is out of bounds before its first step under `gpuwm run`, strict
  numerics, ensemble members, downscaled children (`gpuwm downscale`), runs over
  several machines, and every run with `GPUWM_STABILITY_RECOVERY=off`.

## Prepared nested runs on the adaptive clock

The prepared nested runner automatically retries a typed full-state health
failure from the run's last committed restart. There are at most two retries,
and one more when a failure came after the step was raised back (below).
This path addresses the Toronto and Boston nested d02 `w` health-gate failure
immediately after d01 synchronization (`post-d01-sync.d02`). It does not
replace the separate adaptive-clock fix for earlier d01 nonfinite failures.
The third health failure terminates the forecast with the original health
error and an exhausted recovery receipt. Memory, capacity, configuration,
untyped nonfinite and user interruption failures are never retried here.

The error a stopped run ends with names the domain, the field and the cell of
the first bad value found where the run stopped. A scheme that refuses its
input is answered as a health failure when the state itself is broken, and
raised as it is when the state is sound. A record read after the stop does
not replace the step gate's reason and its advice on the step. A domain split
over several machines is not scanned again at the stop, so its error names no
cell.

For every adaptive domain, each retry caps future steps at half the smallest
of the previous cap, failed step and checkpoint step. The value is rounded
down to the 0.01 s adaptive clock lattice. Both CFL targets are halved. The
minimum clamp is lowered when needed so it cannot overrule the reduced cap.
The adaptive resume driver applies a retuned cap before the first resumed
step. No health bound, physics setting or restart identity check is relaxed.

The shorter clock is not kept for the rest of the run. Once the retried run is
1,800 s of model time past the failed time, the caps and both CFL targets go
back to the configured values in four equal parts, one every 900 s, so a run
that recovers once is on its own clock 4,500 s after the failed time. Each raise
is a row in the receipt (`attempts[].clock_raises`) and a
`stability_clock_raised` line in the log. If the health check fails again after
a raise, the run rewinds to its last restart, goes back to the shorter clock
that had carried it and keeps it to the end; that retry is marked
`after_clock_raise` and does not count against the two.

Restart settings must write a checkpoint before failure. Production templates
should set `restart_interval_s = 3600.0`. A missing, torn, incompatible,
outside-run or unhealthy checkpoint ends recovery with its concrete reason.
The complete domain set is validated before any stored state is applied.
Arrays, physics state, clock state and coupler invalidation use the ordinary
`restore_tree_restart` contract.

Before restoring, asynchronous history writers are drained. Render consumers
must stop before history is rewound. Only this writer's registered frames
strictly after the restart are discarded, with their matching ready markers.
The frame bytes must still match their writer-completion proof. Earlier
history and unrelated files remain. Discarded paths, sizes and frame digests
are recorded in `evidence/stability-recovery.json`.

The same receipt records each health cause, domain, variable, restart model
time, retry number and clock policy before and after recovery. It is included
in `report.json`; failed-run receipts link to it. Hosted observers receive a
`stability_retry` warning record, and subprocess logs receive a JSON retry
line. Each retry has one retry number with a `validating_restore` start and
`resumed` outcome. A failed restore or output rewind records `refused` with
the original health cause and concrete refusal. These phases are written to
the receipt and subprocess output before replay can proceed. They remain
visible when no observer is attached. Repeated phases share the same retry
number and do not increase the two-retry bound.
An interruption during restore, writer draining or output rearm publishes an
`interrupted` terminal phase and preserves the original health cause before
propagating the interruption. It does not start another replay leg.
The site's existing event
forwarding preserves hosted warning metadata,
and its receipt upload includes `run/report.json`. No new normalized retry
count is added to the database run row. This lane does not qualify delivery
to the live database.

The prepared-cache comparison permits forecast-only changes to `epssm`,
`diff_6th_opt`, `diff_6th_factor` and `diff_6th_slopeopt`. Preparation constructs
the analysis and external boundary arrays without advancing an acoustic or
diffusion step. One verified prepared copy therefore serves these forecast
policies. Payload hashes and all other prepared identities remain checked.
Checkpoint restart identity continues to bind all four settings strictly.

Automatic recovery currently covers static prepared domain trees with
adaptive clocks. Moving, spawned, retired or delayed domains, active ensemble
capture, simulated radar history and standalone render consumers without a
rearm hook fail closed because rollback of their additional state has not
been qualified. Their ordinary forecast execution is unchanged. Fixed-clock
timesteps remain restart identity and are not changed automatically.

The CPU tests exercise real two-domain checkpoint writing and restoring,
bounded retry, selective error handling, policy reduction, torn checkpoints
and owned output rewind. `tools/proof_stability_retry.py` injects one out of
bound child `w` cell after a durable restart, asks the real full-state gate to
fail it, and requires default recovery and real solver completion. That
injection proves the recovery path. It does not prove that an archived
production incident or a complete revised city template is stable.

Run the GPU proof only on an authorized device through its ownership protocol:

```text
python tools/proof_stability_retry.py <ordinary prepared-tree arguments>
```

For an in-process prepared replay, wrap its ordinary runner call with
`tools.proof_stability_retry.health_fault_after_checkpoint(output_directory)`.
