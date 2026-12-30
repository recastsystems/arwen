# SPDX-License-Identifier: Apache-2.0
"""The nests that were asked for: from a file, from points, or from the parent's strongest storms.

A nest is one or more links: a 333 m nest and, inside it, a 111 m one. Every link is one ordinary ``gpuwm downscale``
call; a finer link takes the files of the link above it as its parent.
"""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

SCHEMA = "gpuwm.nests/v1"

#: What a nest may say, in the file's [defaults], in [[nest]] and in [[nest.finer]].
_LINK_KEYS = frozenset({"ratio", "child_size", "hours", "start", "start_after", "output_interval_s", "devices", "options"})
_NEST_KEYS = _LINK_KEYS | {"name", "point", "corner", "track", "follow_every", "finer"}

#: Options of ``gpuwm downscale`` this command writes itself.
OWN_OPTIONS = {
    "--out": "each nest has its own folder under the --out of this command",
    "--point": "a nest's place is its point in the list",
    "--i-parent-start": "a nest's place is its corner in the list",
    "--j-parent-start": "a nest's place is its corner in the list",
    "--ratio": "use --ratio before the --", "--child-size": "use --child-size before the --",
    "--hours": "use --hours before the --", "--output-interval-seconds": "use --output-interval before the --",
    "--devices": "use --devices before the --", "--parent-restart": "use --parent-restart before the --",
    "--restart": "the same command again carries on by itself", "--carry-on": "the same command again carries on by itself",
    "--dry-run": "use --dry-run before the --", "--follow": "use --follow-storms, or a track in the list",
    "--follow-target": "use --follow-storms, or a track in the list", "--follow-path": "use a track in the list",
    "--follow-every": "use --follow-every before the --",
}


class NestsRefusal(ValueError):
    """A request that cannot be run as it stands, and why."""


@dataclass(frozen=True)
class Link:
    ratio: int
    size: tuple[int, int]
    hours: float
    start: datetime
    output_interval_s: float | None = None
    devices: int | None = None              #: None: as many cards as it needs
    options: tuple[str, ...] = ()

    @property
    def end(self) -> datetime:
        return self.start + timedelta(seconds=round(self.hours * 3600.0))


@dataclass(frozen=True)
class Nest:
    name: str
    links: tuple[Link, ...]
    point: tuple[float, float] | None = None
    corner: tuple[int, int] | None = None   #: (i, j) parent start, 1-based, of the first link
    track: tuple = ()                       #: (time, lat, lon) rows: the nest moves along them
    why: dict = field(default_factory=dict)
    follow_every: float | None = None       #: seconds between two moves; None: as often as its track asks for


def point_of(value) -> tuple[float, float]:
    parts = value.split(",") if isinstance(value, str) else list(value)
    try:
        lat, lon = (float(part) for part in parts)
    except (TypeError, ValueError):
        raise NestsRefusal(f"a point is LAT,LON, not {value!r}") from None
    if not (-90.0 <= lat <= 90.0 and -360.0 <= lon <= 360.0):
        raise NestsRefusal(f"the point {value!r} is not a latitude and a longitude")
    return lat, lon


def size_of(value) -> tuple[int, int]:
    parts = str(value).split(",") if not isinstance(value, (list, tuple)) else list(value)
    try:
        sizes = [int(part) for part in parts]
    except (TypeError, ValueError):
        sizes = []
    if len(sizes) not in (1, 2) or min(sizes, default=0) < 1:
        raise NestsRefusal(f"a nest's size is NX or NX,NY in its own cells, not {value!r}")
    return sizes[0], sizes[-1]


def time_of(value) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    text = str(value).strip().rstrip("Z").replace("_", "T")
    try:
        return datetime.fromisoformat(text).replace(tzinfo=None)
    except ValueError:
        raise NestsRefusal(f"a time is written 2023-03-31T22:00, not {value!r}") from None


def pass_on(options) -> tuple[str, ...]:
    """Further ``gpuwm downscale`` options for every nest; one this command writes itself is refused by name."""
    options = tuple(str(option) for option in options or ())
    for option in options:
        name = option.split("=", 1)[0]
        if name in OWN_OPTIONS:
            raise NestsRefusal(f"{name} cannot be passed on to each nest: {OWN_OPTIONS[name]}")
    return options


def finer_of(text: str) -> dict:
    """``--finer RATIO,NX[,NY][,after=SECONDS][,hours=H]`` as a [[nest.finer]] table."""
    sizes, table = [], {}
    for part in str(text).split(","):
        key, eq, value = part.partition("=")
        if not eq:
            sizes.append(part)
        elif key.strip() in ("after", "hours", "output"):
            table[{"after": "start_after", "hours": "hours", "output": "output_interval_s"}[key.strip()]] = float(value)
        else:
            raise NestsRefusal(f"--finer knows after=, hours= and output=, not {key.strip()!r}")
    if len(sizes) not in (2, 3):
        raise NestsRefusal(f"--finer is RATIO,NX[,NY][,after=SECONDS][,hours=H], not {text!r}")
    return {**table, "ratio": sizes[0], "child_size": sizes[1:]}


def _link(table: dict, above: Link | None, defaults: dict, where: str) -> Link:
    unknown = sorted(set(table) - (_NEST_KEYS if above is None else _LINK_KEYS))
    if unknown:
        raise NestsRefusal(f"{where} has unknown keys: {', '.join(unknown)}")
    # A finer link takes nothing but its options and output interval from the defaults: size, ratio and hours of the
    # nest above it would rarely be meant for it, so what it leaves out is said here.
    held = {**defaults, **table} if above is None else {**{k: defaults[k] for k in ("options",) if k in defaults}, **table}
    if above is not None and "child_size" not in held:
        raise NestsRefusal(f"{where} needs child_size: how many of its own cells it is wide")
    for key in ("child_size", "hours", "start") if above is None else ():
        if held.get(key) is None:
            raise NestsRefusal(f"{where} needs {key}")
    try:
        ratio = int(held.get("ratio", 3))
        after = float(held.get("start_after", 0.0))
    except (TypeError, ValueError):
        raise NestsRefusal(f"{where}: ratio is a whole number and start_after seconds") from None
    size = size_of(held["child_size"])
    if ratio < 2:
        raise NestsRefusal(f"{where}: a ratio of {ratio} makes nothing finer")
    if size[0] % ratio or size[1] % ratio:
        near = tuple(max(ratio, round(n / ratio) * ratio) for n in size)
        raise NestsRefusal(f"{where}: {size[0]} x {size[1]} cells is no whole number of parent cells at ratio {ratio}; "
                           f"{near[0]} x {near[1]} is")
    start = (time_of(held["start"]) if above is None else
             time_of(table["start"]) if "start" in table else above.start) + timedelta(seconds=after)
    hours = held.get("hours")
    if hours is None:
        hours = (above.end - start).total_seconds() / 3600.0
    if not float(hours) > 0.0:
        raise NestsRefusal(f"{where} has no time to run: it starts at {start:%Y-%m-%dT%H:%M} "
                           f"and the nest above it ends at {above.end:%Y-%m-%dT%H:%M}" if above else
                           f"{where}: hours must be more than 0")
    devices = held.get("devices")
    if devices in ("auto", None):
        devices = None
    elif isinstance(devices, bool) or int(devices) < 1:
        raise NestsRefusal(f"{where}: devices is auto or a whole number of cards")
    link = Link(ratio, size, float(hours), start,
                None if held.get("output_interval_s") is None else float(held["output_interval_s"]),
                None if devices is None else int(devices), pass_on(held.get("options")))
    if above is not None and (link.start < above.start or link.end > above.end):
        raise NestsRefusal(f"{where} runs from {link.start:%H:%M} to {link.end:%H:%M}, outside the "
                           f"{above.start:%H:%M} to {above.end:%H:%M} of the nest above it")
    return link


def links_of(table: dict, defaults: dict, where: str) -> tuple[Link, ...]:
    links = [_link(table, None, {k: v for k, v in defaults.items() if k != "finer"}, where)]
    for number, finer in enumerate(table.get("finer", defaults.get("finer", ())) or (), 1):
        links.append(_link(dict(finer), links[-1], defaults, f"{where}, finer nest {number}"))
    return tuple(links)


_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def check_names(nests) -> tuple[Nest, ...]:
    names = [nest.name for nest in nests]
    for name in names:
        if not _NAME.fullmatch(name):
            raise NestsRefusal(f"{name!r} cannot name a nest: it is a folder, so letters, digits, dot, dash and underscore")
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise NestsRefusal(f"two nests are called {twice[0]!r}, and each has a folder of its own")
    if not names:
        raise NestsRefusal("no nest was asked for: give --storms N, --point LAT,LON or --list FILE")
    return tuple(nests)


def from_points(points, defaults: dict) -> list[Nest]:
    """``--point LAT,LON`` or ``--point NAME=LAT,LON``, as often as there are nests."""
    nests = []
    for number, text in enumerate(points, 1):
        name, eq, place = str(text).rpartition("=")
        nests.append(Nest(name if eq else f"nest-{number:02d}", links_of({}, defaults, f"nest {number}"), point_of(place)))
    return nests


def from_file(path, defaults: dict) -> list[Nest]:
    path = Path(path)
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        raise NestsRefusal(f"the list {path} cannot be read: {error}") from None
    if document.get("schema", SCHEMA) != SCHEMA:
        raise NestsRefusal(f"{path} says schema {document['schema']!r}; this version reads {SCHEMA}")
    unknown = sorted(set(document) - {"schema", "defaults", "nest"})
    if unknown:
        raise NestsRefusal(f"{path} has unknown tables: {', '.join(unknown)}")
    own = document.get("defaults", {})
    odd = sorted(set(own) - (_LINK_KEYS | {"finer", "follow_every"}))
    if odd:
        raise NestsRefusal(f"{path}, [defaults] has unknown keys: {', '.join(odd)}")
    # What the command line says holds where the file says nothing.
    defaults = {**defaults, **own}
    nests = []
    for number, table in enumerate(document.get("nest", ()), 1):
        where = f"{path.name}, nest {table.get('name', number)}"
        places = [key for key in ("point", "corner", "track") if key in table]
        if not places or len(places) > 1 and set(places) not in ({"point", "track"}, {"point", "corner"}):
            raise NestsRefusal(f"{where} needs one place: point = [lat, lon], corner = [i, j] or track = \"file.csv\"")
        links = links_of(table, defaults, where)
        if len(links) > 1 and "track" in table:
            raise NestsRefusal(f"{where}: a finer nest stands still inside a nest that stands still, not in one on a track")
        if len(links) > 1 and "point" not in table:
            raise NestsRefusal(f"{where} needs point = [lat, lon] beside its corner: the middle of the finer nest")
        corner = table.get("corner")
        if corner is not None and (len(corner) != 2 or min(int(c) for c in corner) < 1):
            raise NestsRefusal(f"{where}: corner is [i, j], the parent cell of its south-west corner, counted from 1")
        track = ()
        if "track" in table:
            from gpuwm.setup_targets import SetupTargetRefusal, read_path
            try:
                track = tuple(read_path(path.parent / table["track"]))
            except (OSError, SetupTargetRefusal, TypeError, ValueError) as error:
                raise NestsRefusal(f"{where}: the track {table['track']} cannot be read: {error}") from None
        nests.append(Nest(str(table.get("name", f"nest-{number:02d}")), links,
                          None if "point" not in table else point_of(table["point"]),
                          None if corner is None else (int(corner[0]), int(corner[1])), track,
                          follow_every=table.get("follow_every", defaults.get("follow_every"))))
    return nests


def from_storms(chosen, defaults: dict, *, moving: bool, field_name: str, inner=None) -> list[Nest]:
    """One nest for each chosen storm, named by its rank."""
    nests = []
    for rank, storm, boxes in chosen:
        top = storm.strongest
        why = {"storm": rank, "field": field_name, "strongest": round(top.strength, 1),
               "strongest_at": f"{top.when:%Y-%m-%dT%H:%M:%SZ}", "strongest_point": [round(top.lat, 4), round(top.lon, 4)],
               "seen": [f"{p.when:%Y-%m-%dT%H:%M:%SZ}" for p in storm.peaks]}
        links = links_of({}, defaults, f"storm {rank}")
        if moving:
            nests.append(Nest(f"storm-{rank:02d}", links, (storm.peaks[0].lat, storm.peaks[0].lon),
                              track=tuple((p.when, p.lat, p.lon) for p in storm.peaks), why=why,
                              follow_every=defaults.get("follow_every")))
        else:
            box = boxes[None]
            gone = [p for p in storm.peaks if not box.holds(p.j, p.i)]
            if gone:
                why["outside"] = [f"{p.when:%Y-%m-%dT%H:%M:%SZ}" for p in gone]
            at = storm.strongest if inner is None else inner.at(storm)
            if inner is not None:
                gone = [p for p in storm.peaks if inner.start <= p.when <= inner.end
                        and max(abs(p.j - at.j), abs(p.i - at.i)) > inner.span / 2.0]
                if gone:
                    why["outside_finer"] = [f"{p.when:%Y-%m-%dT%H:%M:%SZ}" for p in gone]
            nests.append(Nest(f"storm-{rank:02d}", links, (at.lat, at.lon), corner=(box.i_start, box.j_start), why=why))
    return nests
