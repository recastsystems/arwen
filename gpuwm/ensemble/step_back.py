"""What an ensemble holds of one member at its checkpoints, so that a member can go back to one.

A forecast that loses stability goes back to its newest checkpoint and takes shorter steps
(:mod:`gpuwm.stability_retry`).  THE BREAKAGE THIS PREVENTS: a member of an ensemble could not, because its hours after
the checkpoint were in the ensemble's files already and a second one of the same hour is refused; so one unstable hour
cost the member, and with it a part of every chance on every later map.

:func:`mark` notes what the collector holds of the member at a checkpoint, and :func:`take_back` puts the member there
again.  An hour that is still waiting for other members gives the member's words back and takes the new ones.  An hour
whose maps are drawn, or are with the map process, stays as it was drawn, as the hours of a single run stay that were
written before it went back; the member's rain, ice and snow totals go on from the checkpoint in either case.
"""
from __future__ import annotations

#: The collector's tables with one row for each grid, episode and member: ``{(grid, episode, member, ...): value}``.
_TABLES = ("rain_history", "rain_initial_ticks", "rain_masks", "_placements", "hail_hours")
#: The mark of a member that has filed nothing.
_NOTHING = {"tables": {}, "output_ticks": set(), "moves": (), "hours": set(), "files": set(), "archive": set()}


def _tables(collector):
    """``(name, table)`` of every per-member table; one that nothing has filled yet is made here."""

    for name in _TABLES:
        yield name, collector.__dict__.setdefault(name, {})
    for part in ("ice", "ptype"):
        yield part, getattr(collector, part).history
    ptype = collector.ptype
    if getattr(ptype, "day_snapshots", None) is None:
        ptype.day_snapshots = {}
    yield "days", ptype.day_snapshots


def _row(value):
    # The planes are never written into, only replaced: a copy of the table row is enough.
    return dict(value) if isinstance(value, dict) else value


def _hours(collector, member):
    """``(spool, hour, frame)`` of every hour that has the member in it."""

    for spool in tuple(collector.spools.values()):
        for valid, frame in tuple(spool.frames.items()):
            if member in frame["members_received"]:
                yield spool, valid, frame


def mark(collector, member, seconds) -> dict | None:
    """What ``collector`` holds of ``member`` at its checkpoint at ``seconds``; no plane is copied.

    None where only the member's start will do: a storm's swaths are running maxima on the card, which no checkpoint
    holds, and a member that goes on after a restart may have filed hours past its checkpoint before the stop."""

    with collector._lock:
        latest = max((tick for key, tick in collector.output_ticks if key[2] == member), default=0)
        if member in collector.cyclone_captures or latest > (float(seconds) + 0.5) * 1e6:
            return None
        return {
            "tables": {name: {key: _row(value) for key, value in table.items() if key[2] == member}
                       for name, table in _tables(collector)},
            "output_ticks": {row for row in collector.output_ticks if row[0][2] == member},
            "moves": [row for row in collector.rain_relocations if row["member_id"] == member],
            "hours": {(spool.domain, valid) for spool, valid, _ in _hours(collector, member)},
            "files": {row["path"] for row in collector.member_files if row["member_id"] == member},
            "archive": (set() if collector.member_archive is None else
                        {key for key in collector.member_archive.entries if key[3] == member}),
        }


def take_back(collector, member, held) -> list[str]:
    """Put ``member`` where it was at the mark ``held`` (None: before its first hour); the hours that stay as drawn."""

    held = _NOTHING if held is None else held
    drawn = []
    with collector._lock:
        for name, table in _tables(collector):
            for key in [key for key in table if key[2] == member]:
                del table[key]
            table.update((key, _row(value)) for key, value in held["tables"].get(name, {}).items())
        collector.output_ticks = ({row for row in collector.output_ticks if row[0][2] != member} | held["output_ticks"])
        collector.rain_relocations[:] = [row for row in collector.rain_relocations
                                         if row["member_id"] != member or any(row is kept for kept in held["moves"])]
        # A member goes through its hours again on other steps: nothing it filed before a restart is repeated word for word.
        collector._resume_output_ticks = {row for row in collector._resume_output_ticks if row[0][2] != member}
        collector._resume_rain_ticks = {key: tick for key, tick in collector._resume_rain_ticks.items() if key[2] != member}
        for spool, valid, frame in _hours(collector, member):
            if (spool.domain, valid) in held["hours"]:
                continue
            with_maps = len(frame["members_received"]) == spool.members and not collector.defer_replay
            if frame["status"] == "pending" and not with_maps and spool.give_back(member, valid):
                _leave_cohort(collector, spool, valid, member)
            else:
                collector.drawn_before.add((spool.domain, valid, member))
                drawn.append(f"{spool.domain} {valid}")
        gone = [row for row in collector.member_files if row["member_id"] == member and row["path"] not in held["files"]]
        if gone:
            paths = {row["path"] for row in gone}
            collector.member_files[:] = [row for row in collector.member_files if row["path"] not in paths]
            collector.history_ledger.forget(paths)
            for spool in collector.spools.values():
                spool.forget_member_files(paths)
        if collector.member_archive is not None:
            collector.member_archive.take_back(member, held["archive"])
        collector.cyclone_captures.pop(member, None)
    return sorted(drawn)


def packs_members_back(collector, members, *, observer=None, reason) -> None:
    """Every member of a pack to its start: nothing of a pack is kept of one member alone."""

    for member in members:
        collector.member_take_back(member, None)
    restarting = getattr(type(observer), "pack_restarting", None)
    if restarting is not None:
        restarting(observer, members, reason)


def run_member(runner, inputs, *, output_directory, options, progress_key, release, after_pack=None):
    """One member's forecast by its ordinary runner and, where it loses stability, its attempts on shorter steps.

    The prepared runners have this loop in their own command (``main``), which an ensemble does not go through.
    ``release`` frees what an attempt left on the card; ``after_pack`` says why the member runs a second time.
    """

    from gpuwm.prepared_single_domain_forecast import _failure_clock
    from gpuwm.stability_retry import StepRetry
    from gpuwm.supervisor import restart_attempt
    observer = options.get(progress_key)
    retry = StepRetry(getattr(inputs, "experiment", None), output_directory, restart=options.get("restart"), observer=observer)
    if after_pack is not None:
        retry.after_pack(after_pack)
    while True:
        try:
            with retry.leg():
                result = runner(retry.bound(inputs), output_directory=output_directory, **options)
            retry.finished()
            return result
        except Exception as error:  # noqa: BLE001 - what is not the model state's failure goes on up
            again = retry.after(error, _failure_clock(error, 0.0))
            if again is None:
                raise
        # Outside the handler: its traceback held the attempt's arrays on the card.
        release()
        restart_attempt(observer, again.anew)
        options = dict(options, restart=again.restart)


def _leave_cohort(collector, spool, valid, member):
    for (_, _, when), entries in collector.cohorts.items():
        if when == valid:
            for entry in entries.values():
                if entry["spool"] is spool:
                    entry["members"].discard(member)


__all__ = ["mark", "packs_members_back", "run_member", "take_back"]
