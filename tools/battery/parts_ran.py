"""Which fast parts a forecast's own record says ran, and whether a pair of runs proves anything about them.

    python tools/battery/parts_ran.py LOG                      what ran
    python tools/battery/parts_ran.py LOG_A LOG_B              A with the parts, B without: refused when both name the
                                                               same parts, or when neither names any
    python tools/battery/parts_ran.py LOG_A LOG_B --as tiles   A whole, B in tiles: refused when a part ran in one of
                                                               them only, or when B did not run in tiles
    python tools/battery/parts_ran.py LOG_A LOG_B --as same    two versions or two cards, with the same rule
    ... --names "d02 scalar transport" --names "d02 ROUTES"    refused too when A does not name these

A LOG is what the forecast printed, or its run folder (``launch.log`` and the reports in it).

Two runs with equal words prove a part only when the part ran in one of them and not in the other.  The gate that admits
a nest is not the last word: ``child_les`` names ROUTES for a nest whose ordered stage then refuses its lateral zone.
So a part counts from the record a run writes at its end (``fast_numerics_defaults.arwen_plus``), and what only the
gate named is listed as refused.  A run without that record is not finished, and proves nothing.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

#: Names of ``child_les`` that run inside the ordered stage of the nest, so only when its scalar transport ran.
ORDERED = frozenset(("ROUTES", "STREAM_COLUMNS"))

_DOMAIN = re.compile(r"ArWen\+ on (d\d+), [^:]*: (.*)")


@dataclass
class Ran:
    names: set[str] = field(default_factory=set)
    refused: set[str] = field(default_factory=set)      # named by a gate, and not run
    finished: bool = False
    tiled: bool = False
    tiles: int = 0              # how many windows, 0 when the record does not say


def _labels(words: str) -> list[str]:
    """The parts of one domain's line; what is in brackets after ``LES mixing`` and the NSSL label is a part each."""
    ran = re.split(r"; ordinary ", words)[0]
    out, depth, start = [], 0, 0
    for i, c in enumerate(ran + ","):
        depth += (c == "(") - (c == ")")
        if c == "," and depth == 0:
            out.append(ran[start:i].strip())
            start = i + 1
    names = []
    for item in out:
        head, _, inner = item.partition(" (")
        names += ([f"{head}: {one.strip()}" for one in inner.rstrip(")").split(", ")] if inner else [head])
    return [name for name in names if name and name != "nothing"]


def _events(path: Path):
    """Every JSON object of a log, one a line, and of a run folder's reports; then the text of the log."""
    files = [path] if path.is_file() else [
        p for p in sorted(path.rglob("*")) if p.name in ("launch.log", "report.json") and p.is_file()]
    if not files:
        raise FileNotFoundError(f"{path}: no log and no report")
    for file in files:
        text = file.read_text(encoding="utf-8", errors="replace")
        if file.suffix == ".json":
            yield json.loads(text)
            continue
        for line in text.splitlines():
            if line.startswith("{"):
                try:
                    yield json.loads(line)
                except ValueError:
                    pass


def _tiles(ran: Ran, tiles: dict) -> None:
    """The tiles a run took, and whether their write-back was aligned.

    Aligned copies show in three things: the planner's record of them (``aligned_writeback``, only for windows it
    chose itself), inner x cuts on multiples of 16 cells, and host rows on a multiple of 64 bytes."""
    for grid, entry in (tiles.get("domains") or tiles.get("decisions") or {}).items():
        if not entry.get("streamed"):
            continue
        ran.tiled = True
        ran.tiles = int(entry.get("ntiles") or 0)
        where = f"d{int(str(grid).lstrip('d')):02d}"
        if entry.get("aligned_writeback") is None:
            continue        # the planner did not choose it
        cuts, rows = (entry["aligned_writeback"].get(key) for key in ("x_cuts", "host_row_bytes"))
        if rows and cuts is not None and all(int(x) % 16 == 0 for x in cuts) and all(int(n) % 64 == 0 for n in rows):
            ran.names.add(f"{where} aligned write-back")
        else:
            ran.refused.add(f"{where} aligned write-back")


def read(path) -> Ran:
    ran, les, allowed = Ran(), None, set()
    for event in _events(Path(path)):
        if event.get("event") in ("child_les", "child_les_windows"):
            les = event         # the windows of a nest in tiles come later, and are what its steps ask with
        defaults = event.get("fast_numerics_defaults")
        if defaults is not None:
            ran.finished = True
            if defaults.get("whole_domain_storage"):
                ran.names.add("d01 whole-domain storage")
            plus = defaults.get("arwen_plus") or {}
            for line in plus.get("domains", ()) if plus.get("on") else ():
                match = _DOMAIN.match(line)
                if match:
                    ran.names.update(f"{match[1]} {name}" for name in _labels(match[2]))
        elif event.get("event") == "complete" or event.get("final_state_digest"):
            ran.finished = True         # strict numerics, or GPUWM_FAST_DEFAULTS=0: a record without defaults
        tiles = event.get("tiles") or (event.get("memory") or {}).get("tiles")
        if isinstance(tiles, dict) and (event.get("event") == "complete" or "fast_numerics_defaults" in event):
            _tiles(ran, tiles)
    if les is not None:
        where = next((name[:3] for name in sorted(ran.names)), "d02")
        allowed = set(les.get("parts") or ()) | set(les.get("eligible_storm_operators") or ())
        ordered = f"{where} scalar transport" in ran.names
        for name in allowed:
            (ran.names if ordered or name not in ORDERED else ran.refused).add(f"{where} {name}")
    return ran


def judge(a: Ran, b: Ran, how: str = "parts", names=()) -> list[str]:
    """Why the pair proves nothing; ``[]`` when it does."""
    both = ("first", a), ("second", b)
    said = [f"the {which} run has no closing record" for which, run in both if not run.finished]
    if said:
        return said
    if not a.names and not b.names:
        said.append("neither run names a fast part")
    elif how == "parts" and a.names == b.names:
        said.append("both runs name the same parts: " + ", ".join(sorted(a.names)))
    elif how == "parts" and b.names - a.names:
        said.append("only the second run, the one without the parts, names " + ", ".join(sorted(b.names - a.names)))
    elif how != "parts":
        # A run in tiles copies back, a whole one has its own storage: neither is a part the other lacks.
        drop = {name for run in (a, b) for name in run.names
                if name.endswith((" aligned write-back", " whole-domain storage"))}
        for one, other, which in ((a, b, "first"), (b, a, "second")):
            if one.names - other.names - drop:
                said.append(f"only the {which} run names " + ", ".join(sorted(one.names - other.names - drop)))
    if how == "tiles" and (a.tiled or not b.tiled):
        said.append("the first run is not whole" if a.tiled else "the second run did not run in tiles")
    missing = [name for name in names if name not in a.names]
    if missing:
        said.append("the first run does not name " + ", ".join(missing))
    return said


def words(ran: Ran) -> str:
    out = ", ".join(sorted(ran.names)) or "none"
    if ran.refused:
        out += "; allowed at the start and not run: " + ", ".join(sorted(ran.refused))
    return out + ("; in tiles" if ran.tiled else "") + ("" if ran.finished else "; NOT FINISHED")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", metavar="LOG")
    parser.add_argument("--as", dest="how", choices=("parts", "tiles", "same"), default="parts")
    parser.add_argument("--names", action="append", default=[])
    args = parser.parse_args(argv)
    if len(args.logs) > 2:
        parser.error("one log or two")
    runs = [read(log) for log in args.logs]
    for log, ran in zip(args.logs, runs):
        print(f"{log}: {words(ran)}")
    if len(runs) == 1:
        return 0 if runs[0].finished and not set(args.names) - runs[0].names else 1
    said = judge(*runs, args.how, args.names)
    print("REFUSED: " + "; ".join(said) if said else "this pair compares them")
    return 1 if said else 0


if __name__ == "__main__":
    sys.exit(main())
