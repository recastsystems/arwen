# SPDX-License-Identifier: Apache-2.0
"""One status file for all nests of a call, and the table it is read as."""
from __future__ import annotations

import json
import os
import shlex
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gpuwm import proc_identity

STATUS_FILE = "nests-status.json"
STATUS_SCHEMA = "gpuwm.nests-status/v1"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clock() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def typed(words) -> str:
    return shlex.join(["gpuwm", *map(str, words)])


def replace_text(path: Path, text: str) -> None:
    """Whole or not at all, so a reader never meets half a file."""
    part = path.with_name(f".{path.name}.{os.getpid()}.part")
    part.write_text(text, encoding="utf-8")
    part.replace(path)


def _tail(path: Path, size: int = 65536) -> list[str]:
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - size))
            return stream.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []


def _events(folder: Path) -> Path | None:
    """The newest event stream of a nest: its own, or that of the part a following nest is running."""
    found = [path for path in (folder / "events.jsonl", *folder.glob("segments/*/events.jsonl")) if path.is_file()]
    return max(found, key=lambda path: path.stat().st_mtime, default=None)


def progress(folder: Path, link) -> dict:
    """Where a nest is in its own forecast: model time, the finished part and the seconds one step takes."""
    path = _events(folder)
    if path is None:
        return {"stage": "starting"}
    stage, steps = "starting", []
    for line in _tail(path):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("event") == "stage_started":
            stage = str(event.get("stage"))
        elif event.get("event") == "model_progress":
            stage = "forecast"
            steps.append(event)
    shown = {"stage": stage}
    if steps:
        last = steps[-1]
        offset = 0.0
        if path.parent != folder:       # one part of a following nest: its start is the first frame it wrote
            times = [t for t in map(_frame_time, path.parent.glob("wrfout_d*")) if t is not None]
            offset = (min(times) - link.start).total_seconds() if times else 0.0
        model = float(last["model_seconds"])
        if model <= offset:             # a part that took over the one before it counts on from there; a new one from 0
            model += offset
        shown.update(model_time=f"{link.start + timedelta(seconds=model):%Y-%m-%dT%H:%M:%SZ}",
                     part=min(1.0, model / (link.hours * 3600.0)))
        if len(steps) > 1:
            first = steps[max(0, len(steps) - 6)]
            count = int(last["outer_step"]) - int(first["outer_step"])
            if count > 0:
                shown["step_seconds"] = round((last["wall_seconds"] - first["wall_seconds"]) / count, 4)
    return shown


def _frame_time(path: Path):
    from gpuwm.moving_downscale import MovingDownscaleRefusal
    from gpuwm.moving_downscale import _frame_time as read

    try:
        return read(path)
    except (MovingDownscaleRefusal, ValueError):
        return None


def write(out: Path, state: dict, *, cards, order, running: bool, stopped_by=None) -> None:
    counts: dict[str, int] = {}
    for row in state.values():
        counts[row["state"]] = counts.get(row["state"], 0) + 1
    document = {"schema": STATUS_SCHEMA, "written_at": now(), "running": running,
                "process": proc_identity.identify(os.getpid()) if running else None, "stopped_by": stopped_by,
                "cards": [{"card": card.label, "uuid": card.key, "half": card.half, "threads": list(card.cpus)}
                          for card in cards],
                "counts": counts, "nests": [{"name": name, **state[name]} for name in order]}
    replace_text(Path(out) / STATUS_FILE, json.dumps(document, indent=1) + "\n")


def read(out) -> dict:
    document = json.loads((Path(out) / STATUS_FILE).read_text(encoding="utf-8"))
    if document.get("schema") != STATUS_SCHEMA:
        raise ValueError(f"{Path(out) / STATUS_FILE} is not a status file of gpuwm nests")
    return document


def is_running(document: dict) -> bool:
    return bool(document.get("running")) and proc_identity.alive(document.get("process"))


def table(document: dict) -> str:
    """All nests at a glance."""
    alive = is_running(document)
    counts = ", ".join(f"{number} {name}" for name, number in document["counts"].items())
    head = f"{len(document['nests'])} nests: {counts}; {len(document['cards'])} cards; written {document['written_at']}"
    if document.get("running") and not alive:
        head += "\nThe command that ran them is gone. The same command again carries on."
    rows = [("nest", "part", "state", "card", "model time", "done", "step", "memory", "remark")]
    for nest in document["nests"]:
        step = nest.get("progress") or {}
        state = nest["state"] if alive or nest["state"] not in ("running", "waiting") else "stopped"
        rows.append((
            nest["name"], nest.get("link", ""), state, ",".join(nest.get("cards", [])),
            step.get("model_time", step.get("stage", "") if state == "running" else ""),
            f"{100.0 * nest['part']:.0f} %" if nest.get("part") is not None else "",
            f"{step['step_seconds']:.3f} s" if step.get("step_seconds") else "",
            f"{nest['host_peak_gib']:.1f} GiB" if nest.get("host_peak_gib") else "",
            nest.get("reason") or nest.get("maps") or ("waits " + nest["waits"] if state == "waiting" and nest.get("waits")
                                                       else "")))
    wide = [max(len(row[k]) for row in rows) for k in range(len(rows[0]) - 1)]
    return "\n".join([head, *("  ".join([*(cell.ljust(w) for cell, w in zip(row, wide)), row[-1]]).rstrip() for row in rows)])
