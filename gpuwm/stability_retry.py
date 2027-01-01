"""A prepared forecast that loses stability goes back, takes shorter steps, and goes on.

:mod:`gpuwm.stability_recovery` rewinds a live tree of nests to its last checkpoint. It does not serve a run that has no
checkpoint yet (the first hour), a fixed time step (the step is part of the run's restart identity), a nest that moves
or is born, or the one-domain runner. THE BREAKAGE THIS PREVENTS: all of those ended at the first unstable step, and
the hours after it were never made.

This is the same answer one level up, in the runner's ``main``: the attempt ends, its memory goes back to the card, and
the forecast starts again in the same process from its newest checkpoint (from its start when it has none) with steps
half as long. The hours already written stay. :data:`HOLD_PAST_FAILURE_S` of model time past the place that failed, the
next checkpoint ends the shorter steps and the run goes on with its own; a run that then fails somewhere else keeps the
shorter steps to its end. A run fails for good on steps a quarter of its own.

A member of an ensemble does it for itself while the others go on: what the ensemble holds of it goes back to the same
checkpoint (:mod:`gpuwm.ensemble.step_back`).

Strict numerics never does this: its steps are the reference. ``GPUWM_STABILITY_RECOVERY=off`` ends the run at the first
failure.

While shorter steps are in force the run keeps the identity it was asked for (:func:`declared_run`,
:func:`declared_experiment`, :func:`declared_cadence`): its checkpoints are this run's, whatever step wrote them, and a
plain resume of one takes the run's own step.
"""
from __future__ import annotations

import contextlib
import contextvars
import os
import re
import sys
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

ENV = "GPUWM_STABILITY_RECOVERY"
SCHEMA = "gpuwm.step-retry/v1"
RECEIPT = "step-retry.json"
#: Steps go down to a quarter of the run's own, as in the in-place recovery.
HALVINGS = 2
#: How far past the failure the shorter steps hold, and how much forecast must be left for the way back to be worth a restore.
HOLD_PAST_FAILURE_S = 1800.0
WORTH_A_RESTORE_S = 7200.0
#: The newest checkpoints an ensemble member's marks are kept of, beside its start: one failure goes back one of them.
MARKS_KEPT = 3
#: Set on a failure the in-place recovery already gave its retries.
SPENT_ATTRIBUTE = "gpuwm_stability_retries_spent"
#: Set on a scheme's own refusal (``microphysics RAINNC contains a non-finite value``) once the state was read and is broken.
BROKEN_ATTRIBUTE = "gpuwm_state_out_of_bounds"
#: What a failure carries from the runner: each domain's step (``{grid_id: Fraction}``) and its driver's cadence.
STEPS_ATTRIBUTE = "gpuwm_model_step_seconds"
CADENCE_ATTRIBUTE = "gpuwm_physics_cadence"
#: The driver's cadence in steps, and the seconds they stand for: a function of the step, not a setting.
CADENCE_FIELDS = ("bldt_seconds", "stepbl", "radt_seconds", "stepra", "cudt_seconds", "stepcu")


_FRAME = re.compile(r"wrfout_d(\d{2})_(\d{4})-(\d{2})-(\d{2})_(\d{2})[_:](\d{2})[_:](\d{2})")


class ShorterStepsServed(RuntimeError):
    """Raised at a checkpoint past the failure: the run goes on from it with its own step."""


@dataclass(frozen=True)
class _Leg:
    """What one attempt runs under: the declared domains when its steps are shorter, and where those end."""

    retry: "StepRetry"
    declared: dict = field(default_factory=dict)       # grid_id -> DomainConfig
    cadence: dict = field(default_factory=dict)        # grid_id -> {name: value}
    until: float | None = None


_LEG: contextvars.ContextVar[_Leg | None] = contextvars.ContextVar("gpuwm_stability_leg", default=None)


def cadence_of(run) -> dict:
    """What the physics driver makes of the minutes ``run`` declares, at the step it declares (PhysicsDriver.__init__)."""

    from gpuwm.core.physics import _physics_interval_seconds, _physics_interval_steps, _physics_period_seconds
    dt = run.dt
    radt, cudt = (run.radt if run.radt > 0.0 else run.radt_minutes), run.cudt_minutes
    bldt_seconds = _physics_interval_seconds(run.bldt, dt)
    stepra, stepcu = _physics_interval_steps(radt, dt), _physics_interval_steps(cudt, dt)
    adaptive = run.use_adaptive_time_step
    return {"bldt_seconds": bldt_seconds, "stepbl": max(int(round(bldt_seconds / dt)), 1),
            "radt_seconds": _physics_period_seconds(radt, run) if adaptive else stepra * float(dt), "stepra": stepra,
            "cudt_seconds": _physics_period_seconds(cudt, run) if adaptive else stepcu * float(dt), "stepcu": stepcu}


def _cadences(declared, recorded) -> dict:
    """The cadence of every declared domain on its own step: the one its driver had, else what its settings give.

    THE BREAKAGE THIS PREVENTS: a failure records the nests that live at that moment. A nest born later, or one that had
    retired, was missing; its checkpoint stated its own 5 s step beside the counts of the 2.5 s one, and the way back
    ended with "these components differ: driver".
    """

    cadences = {int(gid): dict(values) for gid, values in recorded.items()}
    for domain in getattr(declared, "domains", ()):
        try:
            if int(domain.grid_id) not in cadences:
                cadences[int(domain.grid_id)] = cadence_of(domain.run)
        except Exception:  # noqa: BLE001 - the way back comes first; a restart that needs these counts says so itself
            continue
    return cadences


def _declared(grid_id):
    leg = _LEG.get()
    return None if leg is None else leg.declared.get(int(grid_id))


def _clock_fields() -> tuple[str, ...]:
    from gpuwm.stability_recovery import CLOCK_POLICY_FIELDS
    return ("dt", *CLOCK_POLICY_FIELDS)


def declared_run(run):
    """``run`` with the clock it was asked for; the same object when no shorter step is in force."""

    asked = _declared(getattr(run, "grid_id", 1))
    if asked is None:
        return run
    return replace(run, **{name: getattr(asked.run, name) for name in _clock_fields()})


def declared_experiment(exp):
    """``exp`` with every domain's own clock; the same object when no shorter step is in force."""

    if _LEG.get() is None or not _LEG.get().declared:
        return exp
    domains = []
    for domain in exp.domains:
        asked = _declared(domain.grid_id)
        domains.append(domain if asked is None else replace(
            domain, run=declared_run(domain.run), time_step=asked.time_step,
            time_step_fract_num=asked.time_step_fract_num, time_step_fract_den=asked.time_step_fract_den))
    return replace(exp, domains=tuple(domains))


def declared_cadence(run, name, value):
    """The driver's ``name`` on the run's own step; ``value`` itself when no shorter step is in force."""

    leg = _LEG.get()
    if leg is None:
        return value
    return leg.cadence.get(int(getattr(run, "grid_id", 1)), {}).get(name, value)


def _whole_and_part(step: Fraction) -> dict:
    whole = step.numerator // step.denominator
    part = step - whole
    return {"time_step": whole, "time_step_fract_num": part.numerator, "time_step_fract_den": part.denominator}


def halved(exp, steps=None):
    """``exp`` on steps half as long: a fixed step halved exactly, an adaptive one capped at half of what it took."""

    import numpy as np
    from gpuwm.stability_recovery import reduced_clock_policy

    chained, domains = {}, []
    for domain in exp.domains:
        gid, run = int(domain.grid_id), domain.run
        if run.use_adaptive_time_step:
            took = Fraction((steps or {}).get(gid) or exp.dt_exact(gid))
            domains.append(replace(domain, run=reduced_clock_policy(run, failed_dt=took, checkpoint_dt=took)[0]))
            continue
        if domain.parent_id == 0:
            clock = _whole_and_part(exp.dt_exact(gid) / 2)
            # WRF's REAL arithmetic, as the loader derives a root's step and chains a child's.
            chained[gid] = (np.float32(clock["time_step"])
                            + np.float32(clock["time_step_fract_num"]) / np.float32(clock["time_step_fract_den"]))
        else:
            clock, chained[gid] = {}, chained[int(domain.parent_id)] / np.float32(domain.parent_time_step_ratio)
        domains.append(replace(domain, run=replace(run, dt=float(chained[gid])), **clock))
    return replace(exp, domains=tuple(domains))


# ---------------------------------------------------------------------- what a runner calls


def checkpoint_written(seconds: float, run_seconds: float, wait=None) -> None:
    """After each checkpoint: past the failure, with enough forecast left, the shorter steps end here."""

    leg = _LEG.get()
    if leg is None:
        return
    leg.retry.checkpoint(float(seconds))
    if (leg.until is None or float(seconds) < leg.until
            or float(run_seconds) - float(seconds) < WORTH_A_RESTORE_S
            or not leg.retry.own_step_ends_at(seconds)):
        return
    if wait is not None:
        wait()      # durable before the run starts from it
    raise ShorterStepsServed(f"past the unstable place at {float(seconds):g} s")


def mark(error: BaseException, model) -> None:
    """Record on ``error`` the step and cadence of each of ``model``'s domains; never in the way of the failure itself."""

    try:
        nodes = list(model.walk_parent_first()) if hasattr(model, "walk_parent_first") else [model]
        nodes = [node for node in nodes if getattr(node, "state", None) is not None]
        setattr(error, STEPS_ATTRIBUTE, {
            int(node.cfg.grid_id): Fraction(int(node.clock.step_ticks), int(node.clock.tick_den)) for node in nodes})
        setattr(error, CADENCE_ATTRIBUTE, {
            int(node.cfg.grid_id): {name: getattr(node.state.physics, name) for name in CADENCE_FIELDS}
            for node in nodes if getattr(node.state, "physics", None) is not None})
    except Exception:  # noqa: BLE001 - the failure itself is what matters
        return
    if hasattr(model, "walk_parent_first"):
        from gpuwm.core.health import health_validator_for_domain
        mark_broken(error, (lambda node=node: health_validator_for_domain(model, node).validate(phase="failed-step").ok
                            for node in nodes))


def mark_broken(error: BaseException, sound) -> None:
    """A scheme that refuses its input ends the run in its own words; ``sound`` reads each domain's state for the reason.

    THE BREAKAGE THIS PREVENTS (12 km, a 300 s step): between two gates the microphysics met the broken state first, its
    ``FloatingPointError`` is no gate's, and the run ended without a way back. On a sound state the error stays what it is.
    """

    if not isinstance(error, (FloatingPointError, ValueError)) or lost_stability(error) or not StepRetry._allowed():
        return
    for reads in sound:
        try:
            broken = not reads()
        except Exception:  # noqa: BLE001 - a state that cannot be read says nothing
            continue
        if broken:
            setattr(error, BROKEN_ATTRIBUTE, True)
            return


def final_gate(message: str, model, clock) -> BaseException:
    """The error of a run whose last state is out of bounds, marked like a step's.

    Breakage it prevents: the gate after the last step stands outside the step loop, so its failure carried no time and
    was read as one at 0 min: the whole forecast began again instead of its last hour.
    """

    from gpuwm.core.health import StabilityGateError
    from gpuwm.prepared_single_domain_forecast import _mark_failure_clock
    error = StabilityGateError(message)
    _mark_failure_clock(error, clock)
    mark(error, model)
    return error


def mark_step(error: BaseException, *, domain_id: int, step, physics=None) -> None:
    """:func:`mark` for the one-domain loop, which has no tree of nodes."""

    setattr(error, STEPS_ATTRIBUTE, {int(domain_id): Fraction(step)})
    if physics is not None:
        setattr(error, CADENCE_ATTRIBUTE, {int(domain_id): {
            name: getattr(physics, name) for name in CADENCE_FIELDS if hasattr(physics, name)}})


def closing_status(error: BaseException) -> str:
    """How an attempt's step log ends: ``RETRYING`` when the runner goes back and on, else ``FAIL``."""

    leg = _LEG.get()
    return "RETRYING" if leg is not None and leg.retry.goes_on(error) else "FAIL"


def lost_stability(error: BaseException | None) -> bool:
    """Whether a runner's failure is the model state leaving its bounds, and nothing else.

    A run that stopped for one of :data:`gpuwm.core.health_ledger.RUN_FAULTS` did not, whatever state it left: shorter steps
    find the same fault again.
    """

    from gpuwm.core.health import StabilityGateError
    from gpuwm.core.health_ledger import RUN_FAULTS
    from gpuwm.stability_recovery import HEALTH_FAILURES
    seen = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, RUN_FAULTS):
            return False
        if isinstance(error, (*HEALTH_FAILURES, StabilityGateError)) or getattr(error, BROKEN_ATTRIBUTE, False):
            return not getattr(error, SPENT_ATTRIBUTE, False)
        seen.add(id(error))
        error = error.__cause__
    return False


def goes_back_within_a_fresh_run() -> bool:
    """Whether this attempt follows one of the same run, which this process began from the run's own start.

    THE BREAKAGE THIS PREVENTS (a 3 km nest, a 200 s step): a fresh run refuses an ``evidence`` folder that exists, and the
    second attempt met the one of the first: the run ended with ``File exists`` instead of on shorter steps.
    """

    leg = _LEG.get()
    return leg is not None and bool(leg.retry.attempts) and leg.retry.first_restart is None


def current_receipt() -> dict | None:
    """What the report of a run that went back says about it; ``None`` for a run that never did."""

    leg = _LEG.get()
    return None if leg is None or not leg.retry.attempts else leg.retry.receipt("RECOVERED")


# ---------------------------------------------------------------------- what the runner's main holds


def _clock_words(seconds: float) -> str:
    minutes = int(round(float(seconds) / 60.0))
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h" + (f" {minutes % 60} min" if minutes % 60 else "")


def _step_words(step) -> str:
    return f"{float(step):.4g} s"


@dataclass(frozen=True)
class Again:
    """How the runner starts its forecast again."""

    restart: Path | None
    said: str
    #: Where and how it goes on, for the restart's own line: ``said`` stands on the line before it already.
    anew: str


def _wanted() -> bool:
    from gpuwm.numerics import is_strict
    return os.environ.get(ENV, "").strip().lower() not in ("0", "off", "no", "false") and not is_strict()


def pack_goes_on_alone(error: BaseException, collector) -> bool:
    """Whether the members of a pack that ``error`` ended run again, each by itself with its own way back.

    A pack steps its members together: it has no checkpoint of one member and no step of one member's own.
    """

    return lost_stability(error) and _wanted() and callable(getattr(type(collector), "member_take_back", None))


class StepRetry:
    """One run's retries: the experiment now in force, what failed, and the receipt."""

    def __init__(self, experiment, outdir, *, restart=None, observer=None):
        self.declared, self.experiment = experiment, experiment
        self.outdir, self.first_restart, self.observer = Path(outdir), restart, observer
        self.depth, self.until, self.failed_at, self.served = 0, None, None, False
        self.cadence: dict = {}
        self.attempts: list[dict] = []
        self.written: set[float] = set()       # the model times of the checkpoints this run wrote
        #: An ensemble member's marks: the model time of a checkpoint to what the ensemble held of the member then.
        from gpuwm.ensemble.runtime_context import current_capture
        capture = current_capture()
        self.member = capture if capture is not None and getattr(capture, "steps_back", False) else None
        self.marks: dict[float, dict] = {}
        if self.member is not None and restart is not None:
            self._mark(self._seconds_of(restart))

    def checkpoint(self, seconds: float) -> None:
        """A checkpoint of this run was written at ``seconds``."""

        self.written.add(seconds)
        if self.member is not None:
            self._mark(seconds)

    def _mark(self, seconds: float) -> None:
        held = self.member.mark(seconds)
        if held is not None:            # else the member's way back is to its start
            self.marks[seconds] = held
            for old in sorted(self.marks)[:-MARKS_KEPT]:
                del self.marks[old]

    def bound(self, inputs):
        """``inputs`` on the steps now in force; the same object for a run that never failed."""

        return inputs if self.experiment is self.declared else replace(inputs, experiment=self.experiment)

    @contextlib.contextmanager
    def leg(self):
        """The enclosed attempt runs on the steps now in force."""

        shorter = self.experiment is not self.declared
        token = _LEG.set(_Leg(
            self, declared={int(d.grid_id): d for d in self.declared.domains} if shorter else {},
            cadence=self.cadence if shorter else {}, until=self.until if shorter else None))
        try:
            yield
        finally:
            _LEG.reset(token)

    def own_step_ends_at(self, seconds: float) -> bool:
        """Whether a step of the run's own ends at ``seconds``, so that it can go on from there.

        THE BREAKAGE THIS PREVENTS: a fixed 54 s step is no divisor of an hour, and a checkpoint is written on the first step
        at or after it.  On steps of 27 s that is 2:00:09, between two steps of 54 s: the run that had come past the unstable
        place was refused there by its own step.  An adaptive step fits itself to any time.
        """

        root = self.declared.root
        if root.run.use_adaptive_time_step:
            return True
        steps = float(seconds) / float(self.declared.dt_exact(int(root.grid_id)))
        return abs(steps - round(steps)) < 0.05        # half and quarter steps miss by a quarter or more

    def goes_on(self, error: BaseException) -> bool:
        if isinstance(error, ShorterStepsServed):
            return True
        return lost_stability(error) and self.depth < HALVINGS and self._allowed()

    def after(self, error: BaseException, elapsed: float) -> Again | None:
        """What to run now that ``error`` ended an attempt; ``None`` lets it end the run."""

        again = self._after(error, elapsed)
        if again is None and self.member is not None:
            # The ensemble's loop stands around a runner's own: what this one gave up is not tried once more there.
            seen = set()
            while error is not None and id(error) not in seen:
                setattr(error, SPENT_ATTRIBUTE, True)
                seen.add(id(error))
                error = error.__cause__
        return again

    def after_pack(self, said: str) -> None:
        """This member's first attempt ran in a pack that lost stability: it begins again, by itself, in the same folder."""

        self.attempts.append({"said": said, "from_checkpoint": None, "from_seconds": 0.0})

    def _after(self, error: BaseException, elapsed: float) -> Again | None:
        if not self.goes_on(error):
            if self.attempts:
                self.write("STOPPED")
                if lost_stability(error):
                    self._say(f"the forecast lost stability again at {_clock_words(elapsed)} on steps {2 ** self.depth} times "
                              "shorter than its own; it stops here", "STOPPED")
            return None
        if isinstance(error, ShorterStepsServed):
            restart = next((path for _, path in self._checkpoints()), None)
            self.depth, self.until, self.experiment, self.served = 0, None, self.declared, True
            own = "its own step"
            self._take_member_back(restart)
            if not self.declared.root.run.use_adaptive_time_step:
                own += f" of {_step_words(self.declared.dt_exact(int(self.declared.root.grid_id)))}"
            return self._again(restart, f"the forecast is past the unstable place at {_clock_words(self.failed_at)}; "
                                        f"from {self._where(restart)} it takes {own} again", with_=own)
        # The newest checkpoint before the failure; a second try in the same place takes the one before that, when there
        # is one: a state on its way out of bounds may be in the newest.
        earlier = [path for seconds, path in self._checkpoints()
                   if seconds < float(elapsed) and (self.member is None or self._mark_at(seconds) is not None)]
        if self.first_restart is not None and not earlier and self.member is None:
            return None
        tried = {row["from_checkpoint"] for row in self.attempts if row.get("failed_at_seconds") is not None}
        restart = next((path for path in earlier if str(path) not in tried), earlier[0] if earlier else None)
        steps, root = getattr(error, STEPS_ATTRIBUTE, None) or {}, int(self.declared.root.grid_id)
        was = steps.get(root) or self.experiment.dt_exact(root)
        try:
            shorter = halved(self.experiment, steps)
        except ValueError as refused:
            self._say(f"the step cannot be made shorter ({refused}); the forecast stops here", "STOPPED")
            return None
        self._take_member_back(restart)
        self._set_lives_aside(restart)
        if not self.cadence:
            self.cadence = _cadences(self.declared, getattr(error, CADENCE_ATTRIBUTE, None) or {})
        run = shorter.root.run
        now = (Fraction(int(run.max_time_step), int(run.max_time_step_den) or 1) if run.use_adaptive_time_step
               else shorter.dt_exact(root))
        self.depth, self.experiment, self.failed_at = self.depth + 1, shorter, float(elapsed)
        # A run that fails again after it went back to its own step keeps the shorter one to its end.
        self.until = None if self.served else self.failed_at + HOLD_PAST_FAILURE_S
        return self._again(
            restart, f"the forecast lost stability at {_clock_words(elapsed)}; it goes back to {self._where(restart)} and on "
                     f"with steps of {_step_words(now)} instead of {_step_words(was)}", with_=f"steps of {_step_words(now)}",
            failed_at_seconds=float(elapsed), error=f"{type(error).__name__}: {error}", step_seconds=[float(was), float(now)])

    def _mark_at(self, seconds):
        return next((held for held in self.marks if abs(held - seconds) < 0.5), None)

    def _take_member_back(self, restart) -> None:
        """What the ensemble holds of this member goes back to the same checkpoint, or to nothing at the start."""

        if self.member is None:
            return
        at = None if restart is None else self._mark_at(self._seconds_of(restart))
        drawn = self.member.take_back(None if at is None else self.marks[at])
        self.marks = {key: held for key, held in self.marks.items() if at is not None and key <= at}
        if drawn:
            print(f"gpuwm: member {self.member.member_id}: {len(drawn)} hour(s) keep the maps they were drawn with before "
                  f"it went back: {', '.join(drawn[:6])}{' ...' if len(drawn) > 6 else ''}", file=sys.stderr, flush=True)

    def _set_lives_aside(self, restart) -> None:
        """Move the frames, after the restart, of the nests that begin or end during the run into the evidence.

        The next attempt writes every hour of the other domains again.  A nest of its own storm may start later there, or
        end sooner: its old frames would stand in the folder as hours of a nest that did not exist.  They keep their
        bytes under another name, which no reader of a run folder takes for a frame.
        """

        grids = {int(d.grid_id) for d in getattr(self.declared, "domains", ())
                 if getattr(d, "spawn", None) is not None or getattr(d, "retire", None) is not None}
        if not grids:
            return
        start = self.declared.start_time.replace(tzinfo=None)
        after = 0.0 if restart is None else self._seconds_of(restart)
        kept = self.outdir / "evidence" / f"frames-before-step-back-{len(self.attempts) + 1}"
        for path in sorted(self.outdir.rglob("wrfout_d*")):
            named = _FRAME.fullmatch(path.name)
            if (named is None or int(named[1]) not in grids or "evidence" in path.relative_to(self.outdir).parts
                    or (datetime.strptime("".join(named.groups()[1:]), "%Y%m%d%H%M%S") - start).total_seconds() <= after
                    or not path.is_file()):
                continue
            goes = kept / path.relative_to(self.outdir).with_name(f"set-aside-{path.name}")
            try:
                goes.parent.mkdir(parents=True, exist_ok=True)
                path.replace(goes)
            except OSError:                 # Windows, while a reader has it open: the next attempt's frame replaces it
                continue

    def finished(self) -> None:
        if self.attempts:
            self.write("RECOVERED")
            if self.shorter_steps():
                print(f"gpuwm: {self._whose()}{self.in_words()}", file=sys.stderr, flush=True)

    def shorter_steps(self) -> list[dict]:
        """The stretches of this forecast that shorter steps made; ``to_seconds`` is ``None`` where they held to its end.

        Each attempt writes anew what comes after its checkpoint, so a stretch ends where a later attempt begins.
        """

        kept, own = [], None
        for row in self.attempts:
            since = float(row["from_seconds"])
            kept = [{**held, "to_seconds": since if held["to_seconds"] is None else min(held["to_seconds"], since)}
                    for held in kept if held["from_seconds"] < since]
            if "step_seconds" not in row:
                own = None
                continue
            own = own or row["step_seconds"][0]
            kept.append({"from_seconds": since, "to_seconds": None, "step_seconds": row["step_seconds"][1],
                         "own_step_seconds": own})
        for held in kept:
            held.update({f"{end}_time": self._valid(held[f"{end}_seconds"]) for end in ("from", "to")})
        return kept

    def in_words(self) -> str:
        """What a reader of the finished forecast has to know: from when to when, and with which steps."""

        def at(held, end):
            seconds, valid = held[f"{end}_seconds"], held[f"{end}_time"]
            if seconds is None:
                return "its end"
            return _clock_words(seconds) + ("" if valid is None else f" ({valid} UTC)")
        kept = self.shorter_steps()
        most = "at most " if kept and self.declared.root.run.use_adaptive_time_step else ""
        if not kept:
            return "this forecast went back and was made with its own step"
        return ("this forecast lost stability on the way and was made with shorter steps " + " and ".join(
            f"from {at(held, 'from')} to {at(held, 'to')} ({most}{_step_words(held['step_seconds'])} instead of "
            f"{_step_words(held['own_step_seconds'])})" for held in kept) + f"; see evidence/{RECEIPT}")

    def _valid(self, seconds) -> str | None:
        start = getattr(self.declared, "start_time", None)
        if start is None or seconds is None:
            return None
        return (start.replace(tzinfo=None) + timedelta(seconds=round(float(seconds)))).strftime("%Y-%m-%d_%H:%M:%S")

    def receipt(self, status: str) -> dict:
        return {"schema": SCHEMA, "status": status, "attempts": list(self.attempts),
                "shorter_steps": self.shorter_steps(), "in_words": self.in_words()}

    def write(self, status: str) -> None:
        from gpuwm.supervisor import atomic_write_json
        path = self.outdir / "evidence" / RECEIPT
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, self.receipt(status))
        except OSError:
            pass

    # ------------------------------------------------------------------ inside

    @staticmethod
    def _allowed() -> bool:
        from gpuwm.core import multihost
        from gpuwm.ensemble.runtime_context import current_capture, current_session
        capture = current_capture()
        return (_wanted() and (capture is None or getattr(capture, "steps_back", False)) and current_session() is None
                and multihost.session() is None)

    def _checkpoints(self):
        """``(seconds, checkpoint)`` of the whole checkpoints this run wrote, newest first, then the one it was started from.

        THE BREAKAGE THIS PREVENTS: the folder can hold later checkpoints of an earlier run into it, which gpuwm.resume
        keeps. The way back to the run's own step took the newest of them and left hours out of the forecast. The one the run
        was started from may be gone by now, retired like any other once a newer one was whole.
        """

        from gpuwm import resume
        for found in resume.discover_checkpoint_sets(self.outdir):
            try:
                seconds = self._seconds_of(found.handle)
                if not any(abs(seconds - written) < 0.5 for written in self.written):
                    continue
                resume._check_set(found, resume._default_validate, resume._default_read_header)
            except Exception:  # noqa: BLE001 - a set that cannot be read is not one to start from
                continue
            yield seconds, found.handle
        if self.first_restart is not None:
            try:
                seconds = self._seconds_of(self.first_restart)
            except Exception:  # noqa: BLE001
                return
            yield seconds, Path(self.first_restart)

    @staticmethod
    def _seconds_of(checkpoint) -> float:
        from gpuwm.io.restart import read_restart_header
        return float(read_restart_header(Path(checkpoint))["elapsed_seconds"])

    def _where(self, restart) -> str:
        return "its start" if restart is None else _clock_words(self._seconds_of(restart))

    def _again(self, restart, said, *, with_: str, **facts) -> Again:
        self.attempts.append({"said": said, "from_checkpoint": None if restart is None else str(restart),
                              "from_seconds": 0.0 if restart is None else self._seconds_of(restart), **facts})
        self._say(said, "RETRYING")
        return Again(restart, said, f"from {self._where(restart)} with {with_}")

    def _whose(self) -> str:
        """The member, on the lines of an ensemble: its log holds those of every member."""

        return "" if self.member is None else f"member {self.member.member_id}: "

    def _say(self, said: str, status: str) -> None:
        print(f"gpuwm: {self._whose()}{said}", file=sys.stderr, flush=True)
        self.write(status)
        warn = getattr(self.observer, "warn", None)
        if warn is not None:
            warn("stability_retry", said, recovery=self.receipt(status))


__all__ = ["Again", "ENV", "ShorterStepsServed", "StepRetry", "checkpoint_written", "closing_status", "current_receipt",
           "declared_cadence", "declared_experiment", "declared_run", "final_gate", "goes_back_within_a_fresh_run", "halved",
           "lost_stability", "mark", "mark_broken", "mark_step", "pack_goes_on_alone"]
