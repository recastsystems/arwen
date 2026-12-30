# SPDX-License-Identifier: Apache-2.0
"""``gpuwm nests``: many fine nests from one parent run at the same time, one per card."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

PLAN_FILE = "nests.json"
LOCK_FILE = ".nests.lock"
PLAN_SCHEMA = "gpuwm.nests-plan/v1"
LIST_EXAMPLE = """\
Everything after -- goes to each gpuwm downscale as it stands, for example: -- --render-products none

A --list file (what [defaults] and [[nest]] leave out is taken from the command line):

  [defaults]
  start = 2023-03-31T22:00:00
  hours = 2
  ratio = 3
  child_size = 360            # or [360, 300]

  [[nest]]
  name = "wynne"
  point = [35.2, -90.8]       # its middle; or corner = [i, j], a parent cell; or track = "path.csv" to move it

  [[nest.finer]]              # a finer nest inside it, run after it from its files
  ratio = 3
  child_size = 300
  start_after = 1800          # seconds after the nest around it
  hours = 1

  [[nest]]
  name = "wide"
  point = [36.0, -90.4]
  child_size = 720
  devices = 2                 # split over two cards
"""
#: How often a waiting call looks for new files of its parent.
WAIT_POLL_SECONDS = 5.0


def _defaults(args) -> dict:
    """What the command line says about every nest."""
    from gpuwm.nests.request import finer_of, pass_on

    held = {"start": args.start, "hours": args.hours, "ratio": args.ratio, "child_size": args.child_size,
            "output_interval_s": args.output_interval, "devices": args.devices, "options": list(pass_on(args.options))}
    held = {key: value for key, value in held.items() if value is not None}
    if args.follow_every is not None:
        held["follow_every"] = args.follow_every
    if args.finer:
        held["finer"] = [finer_of(text) for text in args.finer]
    return held


def _asked(args) -> dict:
    """The request as it is kept: the same command again must ask for the same nests."""
    held = {"parent": str(Path(args.parent).resolve()), "parent_domain": args.parent_domain,
            "parent_restart": args.parent_restart, "storms": args.storms, "points": args.point,
            "storm_field": args.storm_field, "storm_threshold": args.storm_threshold,
            "follow_storms": bool(args.follow_storms), "defaults": _defaults(args)}
    if args.list is not None:
        held["list"] = Path(args.list).read_text(encoding="utf-8")
    return json.loads(json.dumps(held, default=str))


def _difference(before: dict, now: dict) -> str | None:
    for key in sorted(set(before) | set(now)):
        if before.get(key) != now.get(key):
            if key == "list":
                return "the list file has changed"
            if key == "defaults":       # what holds for every nest: only the option that differs is named
                return _difference(before.get(key) or {}, now.get(key) or {})
            return f"{key.replace('_', ' ')} was {json.dumps(before.get(key))} and is {json.dumps(now.get(key))}"
    return None


class _ParentFiles:
    """The parent's frames, looked up again at most every few seconds while it may still be writing."""

    def __init__(self, folder, domain, checkpoint, *, fresh: bool):
        self.folder, self.domain, self.checkpoint, self.fresh = folder, domain, checkpoint, fresh
        self._held, self._at = None, None

    def __call__(self):
        from gpuwm.nests.plan import Parent, read_parent

        at = time.monotonic()
        if self._held is None or self.fresh and at - self._at > WAIT_POLL_SECONDS:
            found = read_parent(self.folder, self.domain)
            self._held = Parent(found.folder, found.domain, found.frames, self.checkpoint, found.ended)
            self._at = at
        return self._held


def _wait_for(files: _ParentFiles, start, end, why: str) -> None:
    """Until the parent has written everything from ``start`` to ``end``."""
    from gpuwm.nests.status import clock

    from gpuwm.nests.request import NestsRefusal

    said = None
    while (lacks := files().lacks(start, end)) is not None:
        if (never := files().never(start, end)) is not None:
            raise NestsRefusal(never)
        if lacks != said:
            print(f"{clock()} {why}: {lacks}; waiting", flush=True)
            said = lacks
        time.sleep(WAIT_POLL_SECONDS)


def _two_files(files: _ParentFiles) -> None:
    """Until the parent has written the two files a price needs."""
    from gpuwm.nests.request import NestsRefusal
    from gpuwm.nests.status import clock

    said = False
    while len(files().frames) < 2:
        if files().ended:
            raise NestsRefusal(f"the parent in {files.folder} has ended with fewer than two history files")
        if not said:
            print(f"{clock()} waiting for the parent's first two history files", flush=True)
            said = True
        time.sleep(WAIT_POLL_SECONDS)


def _storm_nests(args, files: _ParentFiles, defaults: dict) -> tuple[list, dict]:
    """The nests on the parent's strongest storms, and the record of how they were chosen."""
    from gpuwm.cycle.placement import DEFAULT_KEEPOUT_PARENT_CELLS
    from gpuwm.nests import storms
    from gpuwm.nests.request import NestsRefusal, from_storms, links_of

    link = links_of({}, defaults, "every storm's nest")[0]
    if args.wait:
        _wait_for(files, link.start, link.end, "choosing the storms needs the whole time of the nests")
    lacks = files().lacks(link.start, link.end)
    if lacks:
        raise NestsRefusal(f"{lacks}. A parent that is still running: add --wait")
    parent = files()
    name = args.storm_field
    threshold = args.storm_threshold if args.storm_threshold is not None else storms.THRESHOLDS.get(name)
    if threshold is None:
        raise NestsRefusal(f"--storm-field {name} needs --storm-threshold: from which value on it is a storm")
    frames = [(when, path) for when, path in parent.frames if link.start <= when <= link.end]
    with ThreadPoolExecutor(max_workers=min(8, len(frames))) as pool:
        read = list(pool.map(
            lambda row: storms.peaks_of_frame(row[1], row[0], field=name, threshold=threshold), frames))
    grid = read[0][1]
    found = storms.join([peaks for peaks, _grid in read], dx_m=grid["dx_m"])
    if name in storms.SINCE_LAST_FILE:
        found = [storms.at_file_time(storm) for storm in found]
    if args.follow_storms:      # a nest that moves starts on its storm, so the storm must be there at the start
        late = [storm for storm in found if storm.peaks[0].when > link.start]
        found = [storm for storm in found if storm.peaks[0].when <= link.start]
    finer = links_of({}, defaults, "every storm's nest")[1:]
    if finer and args.follow_storms:
        raise NestsRefusal("--finer stands still inside a nest that stands still; it cannot be given with --follow-storms")
    # The finer nest, and the cells it keeps from the edge, must fit into the nest around it.
    inner = storms.Inner(finer[0].start, finer[0].end, max(finer[0].size) / finer[0].ratio / link.ratio,
                         (DEFAULT_KEEPOUT_PARENT_CELLS + 1) / link.ratio) if finer else None
    chosen, left = storms.choose(found, args.storms, inner=inner,
                                 span_i=link.size[0] // link.ratio, span_j=link.size[1] // link.ratio,
                                 nx=grid["nx"], ny=grid["ny"], keep=DEFAULT_KEEPOUT_PARENT_CELLS,
                                 moving=args.follow_storms)
    if args.follow_storms:
        left += [(None, storm, "it was not there yet at the start of the nests") for storm in late]
    if not chosen:
        raise NestsRefusal(f"no storm: {name} reaches {threshold:g} nowhere in the parent's files from "
                           f"{link.start:%Y-%m-%dT%H:%M} to {link.end:%Y-%m-%dT%H:%M}" if not found and not left else
                           "no storm could be given a nest: " + "; ".join(sorted({why for _r, _s, why in left})))
    record = {"rule": storms.RULE.format(place=storms.PLACE_RULE if name in storms.SINCE_LAST_FILE else "", field=name, threshold=threshold, speed=storms.MAX_SPEED_M_S,
                                         start=f"{link.start:%Y-%m-%dT%H:%M}", end=f"{link.end:%Y-%m-%dT%H:%M}"),
              "found": len(chosen) + len(left),
              "left_out": [{"storm": rank, "strongest": round(storm.strength, 1),
                            "at": [round(storm.strongest.lat, 3), round(storm.strongest.lon, 3)],
                            "time": f"{storm.strongest.when:%Y-%m-%dT%H:%M:%SZ}", "why": why}
                           for rank, storm, why in left]}
    if len(chosen) < args.storms:
        print(f"gpuwm nests: {args.storms} storms were asked for and {len(chosen)} can have a nest", flush=True)
    nests = from_storms(chosen, defaults, moving=args.follow_storms, field_name=name, inner=inner)
    for nest in nests:
        if nest.why["seen"][-1] < f"{frames[-1][0]:%Y-%m-%dT%H:%M:%SZ}":
            nest.why["gone_after"] = nest.why["seen"][-1]
    return nests, record


def _nests_to_json(nests) -> list[dict]:
    import dataclasses

    return json.loads(json.dumps([dataclasses.asdict(nest) for nest in nests], default=lambda v: v.isoformat()))


def _nests_from_json(rows) -> list:
    from gpuwm.nests.request import Link, Nest, time_of

    nests = []
    for row in rows:
        links = tuple(Link(**{**link, "size": tuple(link["size"]), "start": time_of(link["start"]),
                              "options": tuple(link["options"])}) for link in row["links"])
        nests.append(Nest(row["name"], links, None if row["point"] is None else tuple(row["point"]),
                          None if row["corner"] is None else tuple(row["corner"]),
                          tuple((time_of(t), lat, lon) for t, lat, lon in row["track"]), row["why"],
                          row.get("follow_every")))
    return nests


def _make_plan(args, out: Path, chosen_cards) -> dict:
    """Choose, price and write down the nests of a first call."""
    from gpuwm.nests import plan as planning
    from gpuwm.nests.request import NestsRefusal, check_names, from_file, from_points
    from gpuwm.nests.schedule import too_wide

    files = _ParentFiles(Path(args.parent).resolve(), args.parent_domain, None, fresh=bool(args.wait))
    defaults = _defaults(args)
    record = None
    if args.storms is not None:
        nests, record = _storm_nests(args, files, defaults)
    elif args.list is not None:
        nests = from_file(args.list, defaults)
    else:
        nests = from_points(args.point, defaults)
    nests = check_names(nests)
    why = too_wide({nest.name: max(link.devices or 1 for link in nest.links) for nest in nests}, len(chosen_cards))
    if why:             # before anything is read or priced for it
        raise NestsRefusal(why)
    if args.wait:
        _two_files(files)
    parent = files()
    out.mkdir(parents=True, exist_ok=True)
    source = Path(args.parent_restart).resolve() if args.parent_restart else _checkpoint(args, files)
    files.checkpoint = planning.keep_checkpoint(source, out / "parent")
    parent = replace(parent, checkpoint=files.checkpoint)
    _has_files(nests, parent, wait=args.wait)
    grid = planning.parent_grid(parent)
    nests = [replace(nest, follow_every=planning.follow_every(nest, parent, grid["dx_m"]))
             if nest.track and nest.follow_every is None else nest for nest in nests]
    rows = _priced(out, nests, parent, grid, chosen_cards)
    return {"schema": PLAN_SCHEMA, "asked": _asked(args), "parent": {"folder": str(parent.folder), "domain": parent.domain,
            "checkpoint": str(files.checkpoint)}, "storms": record, "nests": _nests_to_json(nests), "rows": rows}


def _has_files(nests, parent, *, wait: bool) -> None:
    from gpuwm.nests.request import NestsRefusal

    for nest in nests:
        first = nest.links[0]
        lacks = parent.never(first.start, first.end) if wait else parent.lacks(first.start, first.end)
        if lacks:
            raise NestsRefusal(f"{nest.name}: {lacks}" + ("" if wait else ". A parent that is still running: add --wait"))


def _priced(out: Path, nests, parent, grid: dict, chosen_cards) -> list[dict]:
    """What each nest costs on these cards as they are now."""
    from gpuwm.nests import machine, plan as planning
    from gpuwm.setup_targets import write_track_csv

    total = machine.total_card_bytes(chosen_cards)
    vram = None if total is None else total / 1024 ** 3

    def price(nest):
        if nest.track:
            (out / nest.name).mkdir(parents=True, exist_ok=True)
            write_track_csv(out / nest.name / "track.csv", nest.track)
        # The review prices the box; where the nest moves changes neither its size nor its cost.
        return planning.price(nest, parent, grid, out / nest.name, cards=len(chosen_cards), vram_gib=vram)

    with ThreadPoolExecutor(max_workers=max(1, min(len(nests), (os.cpu_count() or 4) // 4))) as pool:
        rows = list(pool.map(price, nests))
    for row in rows:
        if "refused" not in row:
            row["host_bytes"], row["host_later_bytes"] = planning.host_bytes(row, grid)
            row["scratch_bytes"] = grid.get("file_bytes")
    return rows


def _priced_again(args, out: Path, plan: dict, chosen_cards) -> dict:
    """The plan of an earlier call for the cards of this one: every nest that has not started is priced anew.

    THE BREAKAGE THIS PREVENTS: a plan from a dry run was run as it stood, whatever cards the command had by then: a
    nest priced on eight cards took its two of them on a machine that had one.
    """
    from gpuwm.nests import plan as planning
    from gpuwm.nests.run import link_state

    nests, rows = _nests_from_json(plan["nests"]), {row["name"]: row for row in plan["rows"]}
    new = [nest for nest in nests
           if link_state(out / nest.name / rows[nest.name]["links"][0], following=bool(nest.track)) == "new"]
    if not new:
        return plan
    source = plan["parent"]
    parent = _ParentFiles(source["folder"], source["domain"], Path(source["checkpoint"]), fresh=False)()
    _has_files(new, parent, wait=args.wait)
    print(f"gpuwm nests: {len(new)} nests of {out / PLAN_FILE} have not started and are priced again", flush=True)
    rows.update({row["name"]: row for row in _priced(out, new, parent, planning.parent_grid(parent), chosen_cards)})
    return {**plan, "rows": [rows[nest.name] for nest in nests]}


def _plan_of(args, out: Path, chosen_cards) -> dict:
    """The plan this call runs: the one the folder holds, priced for the cards of today, or a new one."""
    from gpuwm.nests.status import STATUS_FILE, replace_text

    path, plan = out / PLAN_FILE, None
    if path.is_file():
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan.get("schema") != PLAN_SCHEMA:
            raise ValueError(f"{path} is not a plan of this version of gpuwm nests")
        changed = _difference(plan["asked"], _asked(args))
        if changed and (out / STATUS_FILE).exists():
            raise ValueError(f"{out} holds the nests of another request: {changed}. Repeat the first command to carry on, "
                             "or give another --out")
        if changed:             # only looked at with --dry-run so far, so nothing is lost with it
            print(f"gpuwm nests: the plan in {out} was of another request and never run ({changed}); this is a new plan",
                  flush=True)
            shutil.rmtree(out / "parent", ignore_errors=True)       # its checkpoint may be another parent's
            plan = None
    plan = _make_plan(args, out, chosen_cards) if plan is None else _priced_again(args, out, plan, chosen_cards)
    replace_text(path, json.dumps(plan, indent=1) + "\n")
    return plan


def _checkpoint(args, files) -> Path:
    from gpuwm.nests.plan import newest_checkpoint
    from gpuwm.offline_child import OfflineChildContractError

    said = False
    while True:
        try:
            return newest_checkpoint(files())
        except OfflineChildContractError:
            if not args.wait:
                raise
        if not said:
            print("gpuwm nests: waiting for the parent's first checkpoint, which names its physics", flush=True)
            said = True
        time.sleep(WAIT_POLL_SECONDS)


def _show(plan: dict, cards) -> None:
    from gpuwm.nests.plan import job_of
    from gpuwm.nests.storms import WEAKER
    from gpuwm.nests.schedule import in_order, time_line

    rows = {row["name"]: row for row in plan["rows"]}
    good = [job_of(row, k) for k, row in enumerate(plan["rows"]) if "refused" not in row]
    if plan["storms"]:
        print(plan["storms"]["rule"])
    for number, job in enumerate(in_order(good), 1):
        row = rows[job.name]
        grid, why = row["grid"], row["why"]
        text = (f"{number:3d}. {job.name}: {' then '.join(row['links'])}, {grid['nx']} x {grid['ny']} x {grid['nz']}, "
                f"{grid['run_seconds'] / 3600:g} h, {job.cards} card{'s' if job.cards > 1 else ''}")
        if job.card_bytes:
            text += f", {job.card_bytes / 1024 ** 3:.1f} GiB of a card"
        if job.host_bytes:
            text += f", {job.host_bytes / 1024 ** 3:.1f} GiB of the computer's memory"
        if why.get("storm"):
            text += (f"; storm {why['storm']}: {why['strongest']:g} at {why['strongest_at']} near "
                     f"{tuple(why['strongest_point'])}")
        if why.get("outside"):
            text += f"; the storm is outside this box at {', '.join(why['outside'])} (--follow-storms moves the nest)"
        if why.get("gone_after"):
            text += f"; the parent shows no storm there after {why['gone_after']}"
        if why.get("outside_finer"):
            text += (f"; the storm is outside the finer nest at {', '.join(why['outside_finer'])}: "
                     "a larger one, or one of fewer hours, holds it")
        print(text + (f"; {row['note']}" if row.get("note") else ""))
    for row in plan["rows"]:
        if "refused" in row:
            print(f"  -  {row['name']}: refused: {row['refused']}")
    left_out = (plan["storms"] or {}).get("left_out", ())
    weaker = [left for left in left_out if left["why"].endswith(WEAKER)]
    for left in left_out:
        if left not in weaker:
            print(f"     storm {left['storm'] or '-'} ({left['strongest']:g} near {tuple(left['at'])}) has no nest: "
                  f"{left['why']}")
    if weaker:
        print(f"     {len(weaker)} weaker storms (at most {weaker[0]['strongest']:g}) have no nest: {weaker[0]['why']}")
    if len(good) > 1 and len(cards) > 1:
        alone = sum(job.cost / job.cards for job in good)
        print(f"{len(good)} nests on {len(cards)} cards: about {time_line(good, len(cards)) / alone * 100:.0f} % of the time "
              "they take one after another, start-up not counted")


def run_main(args) -> int:
    from gpuwm.nests import machine
    from gpuwm.nests.request import NestsRefusal
    from gpuwm.nests.run import Nests

    out = Path(args.out).resolve()
    cards = machine.cards(args.cards)
    new = not out.exists()
    if not (out / PLAN_FILE).is_file() and not (out / "parent").is_dir() and out.is_dir() and any(
            path.name != LOCK_FILE for path in out.iterdir()):
        raise ValueError(f"--out {out} already holds files")
    out.mkdir(parents=True, exist_ok=True)
    held = _hold(out)           # before the plan is read: two calls at once would each price it and write it
    try:
        plan = _plan_of(args, out, cards)
        source = plan["parent"]
        files = _ParentFiles(source["folder"], source["domain"], Path(source["checkpoint"]), fresh=bool(args.wait))
        runner = Nests(out, _nests_from_json(plan["nests"]), plan["rows"], cards, files, wait_for_parent=bool(args.wait),
                       say=lambda text: print(text, flush=True))
        if (why := runner.too_wide()) is not None:
            raise NestsRefusal(why)
        _show(plan, cards)
        if args.dry_run:
            print(f"gpuwm nests: nothing was run; the plan is {out / PLAN_FILE}. The same command without --dry-run runs it")
            return 1 if any("refused" in row for row in plan["rows"]) else 0
        print(f"gpuwm nests: status: gpuwm nests status {out}", flush=True)
        code = runner.run()
    finally:
        held.close()
        if new and not (out / PLAN_FILE).exists():      # refused before a plan: leave no trace of the folder
            with contextlib.suppress(OSError):
                (out / LOCK_FILE).unlink()
                out.rmdir()
    from gpuwm.nests import status
    print(status.table(status.read(out)))
    return code


def _hold(out: Path):
    """One command at a time runs the nests of a folder."""
    stream = (out / LOCK_FILE).open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        stream.close()
        raise ValueError(f"another gpuwm nests is running the nests of {out}; see gpuwm nests status {out}") from None
    return stream


def status_main(args) -> int:
    from gpuwm.nests import status

    while True:
        document = status.read(args.out)
        if args.json:
            print(json.dumps(document, indent=1))
        else:
            print(status.table(document), flush=True)
        if not args.watch or not status.is_running(document):
            return 0
        time.sleep(args.watch)
        print()


def stop_main(args) -> int:
    from gpuwm import proc_identity
    from gpuwm.nests import status

    document = status.read(args.out)
    windows = os.name == "nt"           # no clean stop from another program there: the nests end where they are
    if not status.is_running(document) or not proc_identity.signal_process(
            document["process"], signal.SIGTERM, tree=windows):
        print(f"gpuwm nests: nothing is running in {args.out}")
        return 0
    if windows:
        print("gpuwm nests: ended; the same run command carries on, each nest from its last checkpoint")
        return 0
    print("gpuwm nests: asked to stop; the same run command carries on, each nest from its last checkpoint")
    return 0


def main(args) -> int:
    from gpuwm.cycle.contracts import CycleRefusal
    from gpuwm.offline_child import OfflineChildContractError
    from gpuwm.setup_targets import SetupTargetRefusal
    from gpuwm.supervisor import SupervisorError

    try:
        return args.nests_main(args)
    except (ValueError, OSError, OfflineChildContractError, SetupTargetRefusal, SupervisorError, CycleRefusal) as error:
        print(f"gpuwm nests: {error}", file=sys.stderr)
        return 2


def register_cli(subparsers) -> None:
    from gpuwm.cli_numbers import positive_float, positive_int
    from gpuwm.nests.storms import FIELD, THRESHOLDS

    parser = subparsers.add_parser(
        "nests", help="run many fine nests from one parent run at the same time, one per card (experimental)",
        description="Experimental. Many fine nests from one parent run at the same time, one per card. Each nest is an ordinary "
                    "`gpuwm downscale`; its files are those of the same nest run alone. See docs/public/MANY-NESTS.md.")
    actions = parser.add_subparsers(dest="nests_command", metavar="run|status|stop", required=True)
    run = actions.add_parser(
        "run", help="choose, price and run the nests; the same command again carries on",
        description="Choose, price and run the nests. The same command again carries on after a stop.",
        epilog=LIST_EXAMPLE, formatter_class=argparse.RawDescriptionHelpFormatter)
    run.add_argument("parent", metavar="PARENT", help="the parent's run folder (or its folder of history files)")
    run.add_argument("--out", required=True, metavar="DIR", help="folder for all nests, their logs and the status file")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--storms", type=positive_int, metavar="N",
                       help="a nest on each of the N strongest storms the parent wrote, ranked by --storm-field, "
                            "not overlapping")
    which.add_argument("--point", action="append", metavar="[NAME=]LAT,LON", help="a nest centred here; repeat for more")
    which.add_argument("--list", metavar="FILE", help="a TOML file with a [[nest]] table for each nest; an example is below")
    run.add_argument("--start", metavar="TIME", help="when the nests start, e.g. 2023-03-31T22:00: a time the parent wrote")
    run.add_argument("--hours", type=positive_float, help="how long the nests run")
    run.add_argument("--ratio", type=positive_int, help="how much finer than the parent (default 3)")
    run.add_argument("--child-size", metavar="NX[,NY]", help="the size of each nest in its own cells")
    run.add_argument("--finer", action="append", metavar="RATIO,NX[,NY][,after=S][,hours=H]",
                     help="a finer nest inside each nest, run after it from its files; repeat for one more inside that")
    run.add_argument("--output-interval", type=positive_float, metavar="SECONDS",
                     help="history interval of the nests (default: the parent's)")
    run.add_argument("--cards", default="all", metavar="all|0,1",
                     help="the cards to use: all, visible numbers or GPU UUIDs (default all). One nest per card; more "
                          "nests than cards wait their turn, the longest first")
    run.add_argument("--devices", type=positive_int, metavar="N",
                     help="split every nest over N cards (default: one card, more only for a nest one card cannot hold)")
    run.add_argument("--follow-storms", action="store_true",
                     help="with --storms: each nest moves with its storm instead of standing where it crosses")
    run.add_argument("--follow-every", type=positive_float, metavar="SECONDS",
                     help="how often a nest that moves is put on its storm again, a whole number of the parent's files "
                          "(default: before the storm has crossed a quarter of the nest, 1 h at most)")
    run.add_argument("--storm-field", default=FIELD, metavar="NAME",
                     help=f"the parent's field a storm is ranked by (default {FIELD}, its updraft helicity; REFL_10CM for "
                          "any thunderstorm)")
    run.add_argument("--storm-threshold", type=positive_float, metavar="VALUE",
                     help="from which value on it is a storm (default " + ", ".join(
                         f"{value:g} for {name}" for name, value in THRESHOLDS.items()) + ")")
    run.add_argument("--parent-domain", type=positive_int, metavar="N", help="the parent's domain when it wrote several "
                     "(default: the finest)")
    run.add_argument("--parent-restart", metavar="FILE", help="the parent checkpoint that names its physics (default: its "
                     "newest)")
    run.add_argument("--wait", action="store_true",
                     help="the parent is still running: start each nest as soon as the files it needs are written")
    run.add_argument("--dry-run", action="store_true", help="choose and price the nests, write the plan, run nothing")
    run.add_argument("options", nargs="*", metavar="OPTIONS", help="further options for each gpuwm downscale; write them last, after --")
    run.set_defaults(func=main, nests_main=run_main)
    status = actions.add_parser("status", help="one table for all nests of a run")
    status.add_argument("out", metavar="DIR", help="the --out folder of gpuwm nests run")
    status.add_argument("--watch", type=positive_float, nargs="?", const=10.0, metavar="SECONDS",
                        help="print it again every SECONDS (default 10) until the nests have ended")
    status.add_argument("--json", action="store_true", help="print the status file itself")
    status.set_defaults(func=main, nests_main=status_main)
    stop = actions.add_parser("stop", help="stop all nests of a run cleanly; the same run command carries on")
    stop.add_argument("out", metavar="DIR", help="the --out folder of gpuwm nests run")
    stop.set_defaults(func=main, nests_main=stop_main)
