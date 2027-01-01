"""The names of the fields in the history files of one small case, against those of an earlier version.

A version that stops writing a field, or writes it on a whole domain and not in tiles, in a nest or in an ensemble
member, says nothing about it: the first one to see it was the reader of the files.  The small case, with a cycle of
the day, eight minutes on one card with 6 GB free::

    CASE="--point 35.4,-97.6 --source gfs --cycle CYCLE --hours 1 --root-dx 3 --history-interval 1800"
    gpuwm domain $CASE --grid 60x60 --out plain.toml          # tiles.toml: --grid 240x192, then [tiles] mode = "on"
    gpuwm domain $CASE --chain 3 --point-extent-km 180 --out nest.toml
    gpuwm go plain.toml --outdir plain                        # the same for tiles.toml and nest.toml
    gpuwm go plain.toml --recipe wofs --members 2 --members-per-card 1 --keep-member-files --outdir member
    python tools/release/history_fields.py read --version NEXT --out new.json plain=plain tiles=tiles nest=nest member=member
    python tools/release/history_fields.py compare tools/release/history_fields.json new.json

``compare`` ends with 1 where a name is gone, or where a way of running lacks a name the plain run writes, and
``dropped_history_fields.tsv`` beside this file does not say why (way<TAB>field<TAB>reason; ``*`` stands for every way).
``history_fields.json`` holds the names of the last public version (tests/test_history_fields.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DROPPED = HERE / "dropped_history_fields.tsv"
#: The way every other way of running is held against.
PLAIN = "plain"


def names_of_run(folder: Path) -> dict[str, list[str]]:
    """``{"d01": names}`` of every history file below ``folder``; refused where the files of a domain differ."""
    from netCDF4 import Dataset
    found: dict[str, dict[Path, frozenset[str]]] = {}
    for path in sorted(Path(folder).rglob("wrfout_d[0-9][0-9]*")):
        if not path.is_file() or path.suffix in (".json", ".sha256", ".tmp"):
            continue
        with Dataset(path) as nc:
            found.setdefault(path.name[7:10], {})[path] = frozenset(nc.variables)
    if not found:
        raise SystemExit(f"history_fields: no history file below {folder}")
    for domain, files in found.items():
        if len(set(files.values())) > 1:
            every, all_have = frozenset().union(*files.values()), frozenset.intersection(*files.values())
            raise SystemExit(f"history_fields: the files of {domain} below {folder} do not hold the same fields: "
                             f"{', '.join(sorted(every - all_have))}")
    return {domain: sorted(next(iter(files.values()))) for domain, files in sorted(found.items())}


def reasons(path: Path = DROPPED) -> dict[tuple[str, str], str]:
    rows = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split("\t")
        if len(cells) != 3 or not all(cell.strip() for cell in cells):
            raise SystemExit(f"{path.name}, line {number}: way<TAB>field<TAB>reason")
        rows[cells[0], cells[1]] = cells[2]
    return rows


def compare(before: dict, after: dict, dropped: dict[tuple[str, str], str]) -> tuple[list[str], list[str]]:
    """``(what stops a release, what is worth reading)``."""
    stops, notes = [], []

    def said(way, name):
        return dropped.get((way, name)) or dropped.get(("*", name))

    old, new = before["fields"], after["fields"]
    for way in old:
        for domain, names in old[way].items():
            if domain not in new.get(way, {}):
                stops.append(f"{way} {domain}: {after['version']} was not run this way")
                continue
            here = set(new[way][domain])
            for name in sorted(set(names) - here):
                why = said(way, name)
                (notes if why else stops).append(f"{way} {domain}: {name} is gone since {before['version']}"
                                                 + (f": {why}" if why else ""))
            more = sorted(here - set(names))
            if more:
                notes.append(f"{way} {domain}: new since {before['version']}: {', '.join(more)}")
    plain = set(new.get(PLAIN, {}).get("d01", ()))
    for way, domains in new.items():
        for domain, names in domains.items():
            if way == PLAIN:
                continue
            for name in sorted(plain - set(names)):
                why = said(way, name)
                (notes if why else stops).append(f"{way} {domain}: {name} is in the plain run and not here"
                                                 + (f": {why}" if why else ""))
    return stops, notes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    read = commands.add_parser("read")
    read.add_argument("--version", required=True)
    read.add_argument("--case", default="")
    read.add_argument("--out", type=Path, required=True)
    read.add_argument("runs", nargs="+", metavar="WAY=FOLDER")
    held = commands.add_parser("compare")
    held.add_argument("before", type=Path)
    held.add_argument("after", type=Path)
    args = parser.parse_args(argv)
    if args.command == "read":
        runs = dict(item.split("=", 1) for item in args.runs)
        document = {"version": args.version, "case": args.case,
                    "fields": {way: names_of_run(Path(folder)) for way, folder in runs.items()}}
        args.out.write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
        return 0
    stops, notes = compare(json.loads(args.before.read_text(encoding="utf-8")),
                           json.loads(args.after.read_text(encoding="utf-8")), reasons())
    for line in notes:
        print("note:", line)
    for line in stops:
        print("STOP:", line)
    print(f"history_fields: {len(stops)} stop(s), {len(notes)} note(s)")
    return 1 if stops else 0


if __name__ == "__main__":
    sys.exit(main())
