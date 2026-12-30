"""When the model itself reads a domain's echo: storm trackers, birth and retirement watches.

``refl_10cm`` is a diagnostic of the microphysics call, so somebody has to ask
for it on the step whose end it is read at.  Only the history alarm asked, and
a look between two frames found the echo of the last file; the loader
therefore refused every cadence the output interval did not divide.  The looks
now ask for themselves: a step that ends on one computes the echo with
:data:`FOR_A_LOOK`, writes no file and starts no history interval.

A tree whose looks all fall on history times asks for nothing here and keeps
every word it had.
"""
from __future__ import annotations

from fractions import Fraction

#: ``refl_10cm_due`` of a step whose echo the model reads and no file does.
#: ``True`` is a history step, 2 a file beside the interval
#: (:data:`gpuwm.core.nwp_diagnostics.FILE_BESIDE_THE_INTERVAL`).
FOR_A_LOOK = 3

#: Strict numerics without ``do_radar_ref``: the lowest level REFD_MAX goes on
#: reading between two frames, kept apart from the volume a look overwrites.
FILE_ECHO_SLOT = "refl_of_last_file"


def file_due(refl_10cm_due):
    """The history part of a step's flag: ``False`` where only a look asked."""
    return False if refl_10cm_due == FOR_A_LOOK else refl_10cm_due


def _reads_echo(field) -> bool:
    from gpuwm.core.storm_tracking import STASH_BACKED_FIELDS

    # Rotation hands over to the echo where nothing rotates.
    return field in STASH_BACKED_FIELDS


def watched_domains(domains, relocation=None) -> frozenset[int]:
    """The grid ids whose echo a declared follower, birth or retirement reads."""
    parents = {int(dc.grid_id): int(dc.parent_id) for dc in domains}
    out = set()

    def follower(gid, tracker):
        if not _reads_echo(getattr(tracker, "field", None)):
            return
        if gid in parents:
            out.add(parents[gid])
        refine = getattr(tracker, "refine_grid_id", None)
        if refine is not None:
            out.add(int(refine))

    for dc in domains:
        gid = int(dc.grid_id)
        follower(gid, getattr(getattr(dc, "follow", None), "tracker", None))
        for policy in (getattr(dc, "spawn", None), getattr(dc, "retire", None)):
            if _reads_echo(getattr(policy, "trigger", None)):
                out.add(parents[gid])
    if relocation is not None and getattr(relocation, "enabled", False):
        follower(int(relocation.grid_id), getattr(relocation, "follow", None))
    return frozenset(gid for gid in out if gid in parents)


def _on_frames(clock, ticks, step) -> bool:
    """Whether every ``ticks`` of the run is one of this domain's history times.

    A time inside a root ``step`` goes up to the end of it, and a frame's to its own domain's: these are not compared.
    """
    spec = clock.spec
    every = int(spec.history_ticks or 0)
    return (every > 0 and ticks % every == 0 and ticks % step == 0
            and int(spec.start_ticks) % every == 0
            and int(getattr(clock, "dfi_start_ticks", 0) or 0) % every == 0
            and not spec.history_begin_ticks
            and spec.history_end_ticks is None
            and spec.history_interval2_ticks is None)


class SignalLooks:
    """The looks of one executor call: which domain's echo is read at the end of which step."""

    def __init__(self, model, *, relocation_runner=None, files=True, experiment=None):
        self.model = model
        feedback = bool(getattr(experiment, "feedback", 0))
        self._asks: dict[int, list] = {}
        period = int(model.schedule.period_ticks)
        looks: dict[int, list] = {}
        runners = getattr(relocation_runner, "runners", None)
        for runner in (() if relocation_runner is None else
                       (relocation_runner,) if runners is None else runners.values()):
            self._follower(runner, period, looks)
        self._watches(getattr(model, "_spawn_runner", None), looks)
        for gid, asks in looks.items():
            node = model.nodes_by_grid_id[gid]
            if files and all(_on_frames(node.clock, ticks, period) for ticks, _ in asks):
                continue
            for reached in self._sources(node, feedback):
                self._asks.setdefault(reached, []).extend(due for _, due in asks)

    def _follower(self, runner, period, looks):
        config = getattr(runner, "config", None)
        follow = getattr(config, "follow", None)
        node = self.model.nodes_by_grid_id.get(int(getattr(config, "grid_id", 0) or 0))
        if node is None or node.parent is None or not _reads_echo(getattr(follow, "field", None)):
            return
        from gpuwm.core.relocation_runner import _clock_adapts
        adaptive = _clock_adapts(self.model)
        cadence, periods = getattr(config, "cadence_seconds", None), runner.cadence_periods

        def due(ticks):
            # The live period: an adaptive clock changes it.
            return (not node.clock.spec.ended(ticks)
                    and runner._on_cadence(ticks, int(self.model.schedule.period_ticks), periods, cadence, adaptive))

        for gid in {int(node.parent.cfg.grid_id), getattr(follow, "refine_grid_id", None)}:
            if gid is not None and int(gid) in self.model.nodes_by_grid_id:
                looks.setdefault(int(gid), []).append((period * periods, due))

    def _watches(self, spawner, looks):
        leg = getattr(self.model, "_spawn_leg_seconds", None)
        if spawner is None or not leg:
            return
        every = Fraction(str(float(leg))) * int(self.model.schedule.clock.tick_den)
        # A leg ends on the first of the root's own steps at or after its multiple, whatever an adaptive clock does
        # between.  One declared in decimals (33.333333 s) is the step it was rounded from.
        step = int(self.model.root.clock.spec.step_ticks)
        if abs(every / step - round(every / step)) <= Fraction(1, 10 ** 6):
            every = Fraction(max(1, round(every / step)) * step)
        for gid in spawner.echo_watched_parents():
            if gid in self.model.nodes_by_grid_id:
                looks.setdefault(gid, []).append((every, lambda now: now % step == 0 and now % every < step))

    @staticmethod
    def _sources(node, feedback):
        """The domain itself and, where nests feed back, every nest inside it: feedback puts the mean of
        a nest's echo over its parent's after each step, so an old one there would hide the storm."""
        waiting = [node]
        while waiting:
            node = waiting.pop()
            yield int(node.cfg.grid_id)
            if feedback:
                waiting.extend(node.children)

    def __bool__(self) -> bool:
        return bool(self._asks)

    def rings_within_step(self, grid_id: int, clock) -> bool:
        """Whether the step now being solved ends where this domain's echo is read."""
        asks = self._asks.get(int(grid_id))
        if not asks:
            return False
        root = self.model.root.clock
        end = clock.ticks + clock.step_ticks
        # The root is stepped first: behind it, its clock stands at the end of the root step.
        if end != root.ticks + (root.step_ticks if clock is root else 0):
            return False
        return any(due(end) for due in asks)


def holds_file_echo(exp, dc) -> bool:
    """Whether a domain needs :data:`FILE_ECHO_SLOT`: REFD_MAX reads a held level and a look would overwrite it."""
    from gpuwm.core.nwp_diagnostics import reads_held_reflectivity

    run = getattr(dc, "run", None)
    return (run is not None and reads_held_reflectivity(run)
            and looks_beside_frames(exp, int(dc.grid_id)))


def looks_beside_frames(exp, grid_id: int) -> bool:
    """From the configuration alone: may this domain's echo be read at a time it writes no frame?"""
    domains = {int(dc.grid_id): dc for dc in exp.domains}
    watched = watched_domains(exp.domains, getattr(exp, "relocation", None))
    if int(getattr(exp, "feedback", 0) or 0):
        inside = set(watched)
        for dc in exp.domains:                      # parents are listed before their nests
            if int(dc.parent_id) in inside:
                inside.add(int(dc.grid_id))
        watched = inside
    dc = domains.get(int(grid_id))
    if dc is None or int(grid_id) not in watched:
        return False
    every, step = Fraction(str(float(dc.history_interval_s))), exp.dt_exact(int(exp.root.grid_id))
    return not (_plain_frames(dc, exp) and all(
        seconds is not None and every > 0
        and (Fraction(str(float(seconds))) / every).denominator == 1
        and (Fraction(str(float(seconds))) / step).denominator == 1
        for seconds in _declared_cadences(exp)))


def _plain_frames(dc, exp) -> bool:
    return (not float(getattr(dc, "history_begin_s", 0.0) or 0.0)
            and getattr(dc, "history_end_s", None) is None
            and not getattr(dc.run, "history_interval2_s", None)
            and getattr(dc, "start_time", None) in (None, getattr(exp, "start_time", None))
            and getattr(dc, "spawn", None) is None)


def spawn_leg_seconds(exp) -> float:
    """How often the walk stops to ask whether a nest should be born.

    Coarse on purpose.  Every boundary costs one schedule rebuild, and a
    boundary is only USEFUL where the trigger could newly fire, so this
    takes the relocation cadence when the config sets one (the same
    instant the tracker is already consulted), else the root's history
    interval, which is also where the reflectivity signal is stashed.  A
    length that is no whole number of root steps ends its legs on the first
    root step at or after each multiple (:func:`gpuwm.runtime._leg_end`), where the
    tracker looks and the history frame is written too.

    This is the lattice FIELD signals are read on.  A ``time`` trigger is
    not read off it:
    :func:`gpuwm.runtime.spawn_leg_boundary` ends a leg on its instant.
    """
    cadence = getattr(getattr(exp, "relocation", None),
                      "cadence_seconds", None)
    if cadence:
        return float(cadence)
    # A dormant slot that says how often to look sets the leg (the shortest
    # one wins); slots that say nothing keep the history-interval leg.
    looks = [float(dc.spawn.cadence_s) for dc in exp.domains
             if getattr(getattr(dc, "spawn", None), "cadence_s", None)]
    if looks:
        return min(looks)
    history = float(getattr(exp.root, "history_interval_s", 0.0) or 0.0)
    return history if history > 0.0 else float(exp.run_seconds)


def _declared_cadences(exp):
    """Every interval at which a watch or follower of this experiment looks, seconds (``None``: every step)."""
    relocation = getattr(exp, "relocation", None)
    if (relocation is not None and getattr(relocation, "enabled", False)
            and _reads_echo(getattr(getattr(relocation, "follow", None), "field", None))):
        yield relocation.cadence_seconds
    watches = False
    for dc in exp.domains:
        follow = getattr(dc, "follow", None)
        if _reads_echo(getattr(getattr(follow, "tracker", None), "field", None)):
            yield follow.cadence_seconds
        watches = watches or any(
            _reads_echo(getattr(policy, "trigger", None))
            for policy in (getattr(dc, "spawn", None), getattr(dc, "retire", None)))
    if watches:
        yield spawn_leg_seconds(exp)


__all__ = ["FILE_ECHO_SLOT", "FOR_A_LOOK", "SignalLooks", "file_due", "holds_file_echo",
           "looks_beside_frames", "spawn_leg_seconds", "watched_domains"]
