# SPDX-License-Identifier: Apache-2.0
"""From nests that were asked for to priced ``gpuwm downscale`` calls.

Every price and refusal is ``gpuwm downscale --dry-run``'s own, read from the plan it writes: this module knows no
memory figure and no physics of its own.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

from gpuwm.nests import machine
from gpuwm.netcdf_bridge import PREFETCH_BYTES
from gpuwm.nests.request import Link, Nest, NestsRefusal
from gpuwm.nests.schedule import Job

#: The memory of the process itself beside the fields its preparation holds: libraries, kernels, the file reader.
PROCESS_HOST_BYTES = 3 * 1024 ** 3
#: What a forecast's progress.json says once it no longer runs.
ENDED = frozenset({"PASS", "FAIL", "FAILED", "SUCCESS", "STOPPED"})


@dataclass(frozen=True)
class Parent:
    """A parent run as the nests read it: its frames by time, and the checkpoint that names its physics."""

    folder: Path
    domain: int | None
    frames: tuple[tuple[datetime, Path], ...]
    checkpoint: Path | None = None
    ended: bool = False         #: its own progress record says that it no longer runs

    @property
    def last(self) -> datetime | None:
        return self.frames[-1][0] if self.frames else None

    def window(self, start: datetime, end: datetime) -> list[Path]:
        """The files a nest from ``start`` to ``end`` reads: from its start to the first one at or after its end."""
        chosen = []
        for when, path in self.frames:
            if when >= start:
                chosen.append(path)
                if when >= end:
                    break
        return chosen

    def lacks(self, start: datetime, end: datetime) -> str | None:
        """What is missing for a nest from ``start`` to ``end``, in words; ``None`` when nothing is."""
        if not self.frames:
            return f"the parent has written no history file in {self.folder}"
        times = [when for when, _path in self.frames]
        if self.last < end:
            return f"the parent has written until {self.last:%Y-%m-%dT%H:%M} and the nest needs {end:%Y-%m-%dT%H:%M}"
        if start not in times:
            near = min(times, key=lambda when: abs((when - start).total_seconds()))
            return f"the parent has no history file at {start:%Y-%m-%dT%H:%M:%S}; the nearest is {near:%Y-%m-%dT%H:%M:%S}"
        return None

    def never(self, start: datetime, end: datetime) -> str | None:
        """The same, when waiting for the parent cannot mend it; ``None`` when it may."""
        lacks = self.lacks(start, end)
        if lacks is None or self.frames and self.last < end and not self.ended:
            return None
        return lacks if self.frames and self.last >= end else f"{lacks}, and the parent has ended"



def _has_ended(folder: Path) -> bool:
    try:
        state = json.loads((folder / "progress.json").read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError, AttributeError):
        return False
    return state in ENDED


def read_parent(folder, domain: int | None = None) -> Parent:
    """The frames ``gpuwm downscale`` would find in ``folder``, by the time in their names."""
    from gpuwm.downscale import (_FRAME_RE, _parent_history_files, _whole_frames, default_parent_domain,
                                 parent_domain_inventory)
    from gpuwm.moving_downscale import _frame_time

    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise NestsRefusal(f"the parent {folder} is not a folder")
    ended = _has_ended(folder)          # read before the files: after it, no more of them come
    files = _parent_history_files(folder)
    held = sorted({int(_FRAME_RE.match(path.name).group("dom")) for path in files})
    if domain is None and held:
        domain = held[0] if len(held) == 1 else default_parent_domain(parent_domain_inventory(folder))
        if domain is None:
            raise NestsRefusal(f"{folder} holds several domains ({held}) and none says its spacing; give --parent-domain")
    # A file has its final name only once it is whole, so a parent that still runs is read as it stands. Light files
    # between the full ones carry no wind and are left out; that is said once, by gpuwm downscale.
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        files = _whole_frames([path for path in files if int(_FRAME_RE.match(path.name).group("dom")) == domain])
    return Parent(folder, domain, tuple(sorted((_frame_time(path), path) for path in files)), ended=ended)


def newest_checkpoint(parent: Parent) -> Path:
    from gpuwm.downscale import PARENT_RESTART_LATEST, _resolve_parent_restart

    return Path(_resolve_parent_restart(PARENT_RESTART_LATEST, [path for _when, path in parent.frames], parent.domain))


def link_name(dx_m: float) -> str:
    return f"{dx_m:.0f}m"


def link_folders(nest: Nest, parent_dx_m: float) -> list[str]:
    names, dx = [], parent_dx_m
    for link in nest.links:
        dx /= link.ratio
        name = link_name(dx)
        names.append(name if name not in names else f"{name}-{len(names) + 1}")
    return names


def link_command(nest: Nest, index: int, *, parent: Parent, out: Path, track: Path | None = None, devices: int = 1,
                 ) -> list[str]:
    """The ``gpuwm downscale`` words of one link, as a person would type them."""
    link: Link = nest.links[index]
    frames = parent.window(link.start, link.end)
    words = ["downscale", *map(str, frames), "--parent-restart", str(parent.checkpoint)]
    if index == 0 and nest.corner is not None:
        words += ["--i-parent-start", str(nest.corner[0]), "--j-parent-start", str(nest.corner[1])]
    else:
        lat, lon = place(nest, link)
        words.append(f"--point={lat:.5f},{lon:.5f}")
    words += ["--ratio", str(link.ratio), "--child-size", f"{link.size[0]},{link.size[1]}", "--hours", f"{link.hours:g}",
              "--accept-parent-cadence"]
    if link.output_interval_s is not None:
        words += ["--output-interval-seconds", f"{link.output_interval_s:g}"]
    if track is not None:
        words += ["--follow", "target", "--follow-target", "path", "--follow-path", str(track)]
        if nest.follow_every is not None:
            words += ["--follow-every", f"{nest.follow_every:g}"]
    if devices > 1:
        words += ["--devices", str(devices)]
    if index + 1 < len(nest.links) and track is None:
        # The finer nest takes its edges from every minute of this one instead of from its history files.
        finer = nest.links[index + 1]
        lat, lon = place(nest, finer)
        words.append(f"--strip-point={lat:.5f},{lon:.5f},{finer.size[0]},{finer.size[1]},{finer.ratio}")
        if finer.start > link.start:
            words += ["--strip-start-seconds", f"{(finer.start - link.start).total_seconds():g}"]
    return [*words, "--out", str(out), *link.options]


def follow_every(nest: Nest, parent: Parent, parent_dx_m: float) -> float:
    """Seconds between two moves: the storm crosses at most a quarter of the nest from one to the next.

    The engine's own hour suits a wide nest; a fast storm leaves an 80 km one within it. Whole parent files, 1 h at most.
    """
    link = nest.links[0]
    times = [when for when, _path in parent.frames]
    step = min(((b - a).total_seconds() for a, b in zip(times, times[1:])), default=3600.0)
    width = min(link.size) / link.ratio * parent_dx_m / 1000.0
    count = max(1, int(3600.0 // step))
    while count > 1 and any(_km(a, b) > width / 4.0 for a in nest.track for b in nest.track
                            if timedelta(0) < b[0] - a[0] <= timedelta(seconds=count * step)):
        count -= 1
    return count * step


def _km(a, b) -> float:
    north, east = a[1] - b[1], (a[2] - b[2] + 180.0) % 360.0 - 180.0
    return 111.2 * math.hypot(north, east * math.cos(math.radians((a[1] + b[1]) / 2.0)))


def place(nest: Nest, link: Link) -> tuple[float, float]:
    """Where a link is centred at its start: on the track there, else the nest's point."""
    if nest.track:
        return min(nest.track, key=lambda row: abs((row[0] - link.start).total_seconds()))[1:3]
    if nest.point is None:
        raise NestsRefusal(f"{nest.name}: a nest given by its corner has no point for the finer nest inside it")
    return nest.point


def dry_run(words, *, vram_gib: float | None, environment=None) -> dict:
    """The plan ``gpuwm downscale`` writes for these words, or its refusal in its own words."""
    out = Path(words[words.index("--out") + 1])
    for name in (f"{out.name}.downscale-plan.json", f"{out.name}.child.toml"):
        (out.parent / name).unlink(missing_ok=True)
    capacity = [] if vram_gib is None or "--vram-gib" in words or "--card" in words else ["--vram-gib", f"{vram_gib:.2f}"]
    done = subprocess.run([sys.executable, "-m", "gpuwm.cli", *words, *capacity, "--dry-run"], stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, errors="replace", env=environment)
    text = done.stdout + done.stderr
    (out.parent / f"{out.name}.plan.log").write_text(text, encoding="utf-8")
    path = out.parent / f"{out.name}.downscale-plan.json"
    if done.returncode or not path.is_file():
        return {"refused": last_words(text) or f"gpuwm downscale --dry-run ended with status {done.returncode}"}
    return json.loads(path.read_text(encoding="utf-8"))


def last_words(text: str) -> str:
    """The last thing a ``gpuwm downscale`` log says to a person: no events, no step lines, no printed plan.

    A refusal is a line and an indented line below it with the ways out; both are returned.
    """
    below: list[str] = []
    for line in reversed(text.splitlines()):
        if not line.strip() or line.startswith(("{", "}", "[", "]", '"', "Timing for")):
            continue
        if not line[0].isspace():
            return " ".join([line.strip(), *below])[:1200]
        below = [line.strip()] if line.strip().startswith("remedy:") else []
    return " ".join(below)[:1200]


def host_bytes(row: dict, shape: dict) -> tuple[int, int] | tuple[None, None]:
    """The computer memory one nest holds: while it reads the parent, and at most after that.

    The engine's own preparation figure and the process itself. After the first link has read the parent, the most it
    holds is while it writes its last checkpoint, or while a finer link reads this one: both as from a parent its size.
    Called for one nest after the other: it reads configurations through the engine, which warns on stderr as it does.
    """
    from gpuwm.offline_child import child_preparation_host_bytes, resolve_child_run_config

    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):     # said in the plan log
            cfg = resolve_child_run_config(row["plan"]["child_config"])
        first, later = (child_preparation_host_bytes(cfg, parent_nx=nx, parent_ny=ny, parent_nz=nz,
                                                     source_mp_physics=int(row["plan"]["mp_physics"]))
                        for nx, ny, nz in ((shape["west_east"], shape["south_north"], shape["bottom_top"]),
                                           (cfg.nx, cfg.ny, cfg.nz)))
    except Exception:  # noqa: BLE001 - a figure that cannot be had holds nothing back; the nest checks itself
        return None, None
    # A split nest steps out of one store in the computer's memory that holds the whole of it.
    store = int(row["plan"]["peak"] or 0) if row["devices"] > 1 else 0
    # Reading holds unpacked fields beside that figure: 1.8 GiB more was measured for files of 12.8 GiB unpacked.
    unpacked = shape.get("file_bytes", 0) * (1.25 if machine.scratch_in_memory() else 0.25)
    first = int((first + store) * row["largest"]) + PROCESS_HOST_BYTES + int(unpacked)
    return first, min(first, int((later + store) * row["largest"]) + PROCESS_HOST_BYTES)


def _read_in_place(path) -> bool:
    """Whether ``gpuwm downscale`` reads this file in its own process, with no temporary file: no field is packed."""
    from gpuwm.parent_window import ParentFile

    try:
        with ParentFile(path) as file:
            return file.plain([name for name, field in file.variables.items() if len(field.dimensions) > 2])
    except (OSError, ValueError):
        return False


def parent_grid(parent: Parent) -> dict:
    """Spacing and shape of the parent, from the header of its first history file."""
    from gpuwm.netcdf_bridge import Dataset

    if not parent.frames:
        raise NestsRefusal(f"the parent has written no history file in {parent.folder}")
    path = parent.frames[0][1]
    with Dataset(path) as data:
        if "DX" not in data.ncattrs():
            raise NestsRefusal(f"{path} does not say its grid spacing (DX)")
        # A file with packed fields goes through the temporary folder: at most this much of it at a time, every value as
        # 8 bytes.  Any other is read where the nest is prepared.
        sizes = [8 * int(variable.size) for variable in data.variables.values()]
        unpacked = 0 if _read_in_place(path) else min(sum(sizes), max(PREFETCH_BYTES, *sizes))
        return {"dx_m": float(data.getncattr("DX")), "file_bytes": unpacked, **{name: len(data.dimensions[name]) for name in
                                                       ("west_east", "south_north", "bottom_top")}}


def _work(plan: dict) -> float:
    grid = plan["child_grid"]
    return float(grid["nx"]) * grid["ny"] * grid["nz"] * grid["run_seconds"] / grid["dt"]


def _whole(plan: dict) -> bool:
    return "refused" not in plan and (plan.get("would_run") or {}).get("how") == "whole"


def _stand_in(nest: Nest, parent: Parent) -> Nest:
    """The nest over the first files the parent wrote, for a price before the files of its own time exist.

    Size, step and memory do not depend on the time; work and disk are scaled to the nest's own length.
    """
    first = nest.links[0]
    lat_lon = None if nest.corner is not None else place(nest, first)
    start, end = parent.frames[0][0], parent.frames[1][0]
    link = replace(first, start=start, hours=(end - start).total_seconds() / 3600.0, output_interval_s=None)
    return replace(nest, links=(link,), point=lat_lon, track=())


def price(nest: Nest, parent: Parent, grid: dict, folder: Path, *, cards: int, vram_gib: float | None,
          environment=None) -> dict:
    """What one nest costs and how many cards it takes: the row ``nests.json`` keeps for it."""
    first = nest.links[0]
    names = link_folders(nest, grid["dx_m"])
    folder.mkdir(parents=True, exist_ok=True)
    shown = nest if parent.lacks(first.start, first.end) is None else _stand_in(nest, parent)
    longer = first.hours / shown.links[0].hours

    def plan_on(devices: int) -> dict:
        # Each count writes its own review files; the one that is taken is the one that is kept.
        name = names[0] if devices == 1 else f"{names[0]}.{devices}-cards"
        words = link_command(shown, 0, parent=parent, out=folder / name, devices=devices)
        return dry_run(words, vram_gib=vram_gib, environment=environment)

    devices, plan, note = first.devices or 1, None, None
    plan = plan_on(devices)
    if first.devices is None and cards > 1 and not _whole(plan):
        # All the cards first: when they cannot hold it, fewer cannot either.
        counts = [n for n in (2, 3, 4, 6, 8) if n < cards]
        split = {cards: plan_on(cards)}
        if _whole(split[cards]) and counts:
            with ThreadPoolExecutor(max_workers=len(counts)) as pool:
                split.update(zip(counts, pool.map(plan_on, counts)))
        fits = min((n for n in split if _whole(split[n])), default=None)
        if fits is not None:
            devices, plan = fits, split[fits]
            note = f"too large for one card, so it takes {fits}"
        elif "refused" not in plan:
            note = "too large for one card, and no split over the cards here holds it: one card takes it in tiles"
    # The nest keeps its cards for all its links, so it takes as many as the widest one is split over.
    row = {"name": nest.name, "links": names, "devices": devices, "why": nest.why,
           "cards": max(devices, *(link.devices or 1 for link in nest.links[1:]), 1)}
    if note:
        row["note"] = note
    if "refused" in plan:
        return {**row, "refused": plan["refused"]}
    plan["child_grid"]["run_seconds"] = first.hours * 3600.0
    work = [_work(plan)]
    cells = first.size[0] * first.size[1]
    scale = work[0] / (cells * first.hours)
    ratio = 1
    for link in nest.links[1:]:
        # A finer link cannot be priced before the files it starts from exist: by its cells and its shorter step.
        ratio *= link.ratio
        work.append(scale * link.size[0] * link.size[1] * link.hours * ratio)
    largest = max(link.size[0] * link.size[1] for link in nest.links) / cells
    peak = int((plan.get("memory") or {}).get("peak_envelope_bytes") or 0) or None
    return {**row, "cost": sum(work), "work": work,
            "card_bytes": None if peak is None or (plan.get("would_run") or {}).get("how") != "whole"
            else int(peak * largest / devices),
            "disk_bytes": int(((plan.get("disk") or {}).get("history_bytes") or 0) * longer
                              + ((plan.get("disk") or {}).get("checkpoint_bytes") or 0)),
            "how": (plan.get("would_run") or {}).get("sentence"),
            "grid": plan["child_grid"], "outline": plan.get("child_outline"), "largest": max(1.0, largest), "plan": {
                "child_config": plan["child_config"], "mp_physics": plan["physics_binding"]["mp_physics"],
                "peak": peak}}


def job_of(row: dict, order: int) -> Job:
    return Job(row["name"], float(row["cost"]), int(row["cards"]), row.get("card_bytes"), row.get("host_bytes"), order,
               row.get("scratch_bytes"), row.get("host_later_bytes"))


def keep_checkpoint(checkpoint: Path, folder: Path) -> Path:
    """The parent's checkpoint under this run's own folder: a parent that still runs deletes its older ones."""
    folder.mkdir(parents=True, exist_ok=True)
    held = folder / Path(checkpoint).name
    if held.exists():
        return held
    try:
        os.link(checkpoint, held)
    except OSError:             # on another disk, or a disk without links
        import shutil
        print(f"gpuwm nests: {checkpoint} cannot be linked into {folder} and is copied there "
              f"({Path(checkpoint).stat().st_size / 1024 ** 3:.1f} GiB)", flush=True)
        part = held.with_name(held.name + ".part")
        shutil.copyfile(checkpoint, part)
        part.replace(held)
    return held
