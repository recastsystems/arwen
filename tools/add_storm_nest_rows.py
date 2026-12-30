#!/usr/bin/env python3
"""Put the kernels of a storm nest's first start (``gpuwm downscale``), and of the schemes whose first start waits longest,
into the first-run packs, once, on the final tree.

The recordings are GPUWM_AOT_RECORD catalogs, one folder for each compiler and card.  A nest's and a default door's are of the
whole start; the ones
named ``size-`` (a nest of a usual size) and ``scheme-`` (a scheme that runs WRF 4.8.1's form by default, TEMPO,
mp_physics 30) serve :data:`GROUPS` only::

    DIR/nvrtc-13.4.92/sm_120/fine167-2230821.json.xz        (CASE-PROCESS.json or .json.xz)
    DIR/nvrtc-13.4.92/sm_120/scheme-tempo49-2230900.json.xz

TEMPO names its header folder in its options, so it is recorded from an installed engine: a row recorded from a source tree
matches on no other machine, and the step refuses it (:func:`own_folder`).

Run it in the environment of each compiler, after the default starts' rows are in and before the release files are made::

    python tools/add_storm_nest_rows.py --recordings DIR --work WORK [--also WHOLE_FIRSTRUN_PACK ...] [--workers N]
    python tools/add_storm_nest_rows.py --recordings DIR --check          # builds nothing: exits 1 unless the packs serve them

It takes each card's own requests, leaves out those whose text carries the nest's size (:func:`own_size`: they serve one
size only) and those a shipped pack answers, builds the rest on the CPU and writes them into the wheel's first-run file and
into every ``--also`` file of this compiler.  The requests go into ``tools/firstrun_doors.json`` with the cards that make
them, so ``tools/kernel_pack_sources.py --check`` holds the packs to them from then on; what was added, from which
recordings, stands in ``tools/storm_nest_rows.json``.  For the RTX 30 cards it writes the requests of sm_89 (the same ones,
compared for both compilers) to ``WORK/rec-storm-nest-VERSION.json``: give that file to ``tools/build_older_card_packs.py``
among its ``--recordings``.  Then ``tools/kernel_pack_sources.py --write --recordings`` finds the calls of the new texts.

The wheel takes the groups in their order while its file and the whole package stay below :data:`LIMIT` bytes (PyPI takes
104,857,600); a group that does not fit, and what a ``scheme-`` recording asks for besides, go into the ``--also`` files
alone, which a first start fetches.  When not even the storm nest's kernels fit, it stops and changes nothing.

A scheme that no default start runs (CAM's convection, SSiB, the GFS boundary layer, ...) gets its rows in the ``--also``
files only: a ``scheme-`` recording of it is enough.  sm_90 and sm_100 ask for the plain texts, so their rows come from
``DIR/nvrtc-VERSION/plain/scheme-*.json.xz``, recorded on any card and compiler without texts of its own
(``gpuwm.core.storm_platform``), and stand in the ``--also`` files only as well.  An ``--also`` file stays below the same
limit: where it would not, the rows of sm_100 stay out, then those of sm_90, and the ledger says so (``no_room_for``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)] if str(ROOT) not in sys.path else []
LEDGER = Path(__file__).resolve().parent / "storm_nest_rows.json"
SCHEMA = "gpuwm-storm-nest-rows-v1"
DOOR = ("gpuwm downscale: a storm nest of 3.1.4 (333, 167 and 111 m, 64 and 140 levels) and its 1 km parent; "
        "the default starts of 3.1.4 (3 km, 12 km, mp_physics 8, a severe nest, a WRF input file); "
        "first starts of the schemes that run WRF 4.8.1's form since 3.1.4, and of mp_physics 900 and 30")
LIMIT = 104_000_000
#: The cards whose images the wheel takes, and the card whose requests stand for the RTX 30 series.
CARDS, LIKE_RTX30 = ("sm_120", "sm_89"), "sm_89"
#: The folder of the recordings with the plain texts, and the cards of the packs that ask for these.
PLAIN, PLAIN_CARDS = "plain", ("sm_90", "sm_100")
#: One nest recorded in two sizes: without the texts that carry a size both must ask for the same kernels.
TWINS = ("fine167", "fine167b")
#: The recordings made for one group each, not of a nest's whole start.
SPECIAL = ("size-", "scheme-")
_SIZE_IN_TEXT = re.compile(r"constexpr int (?:nx|ny|ncol) = \d|#define GPUWM_SHAPE_N[XY] \d")
#: nz, ny and nx; behind them ``_v53`` and the like where the advection orders are not 3 and 3.
_SIZE_IN_NAME = re.compile(r"rk_stage_\w+?_(\d+)_(\d+)_(\d+)(?:_v\d+)?_stage")


def own_size(row) -> bool:
    """Whether the request's text or kernel name carries the domain's own nx or ny."""
    return bool(_SIZE_IN_TEXT.search(row["source"]) or _SIZE_IN_NAME.search(json.dumps(row.get("compile_request"))))


def nest_size(row):
    """``(nz, ny, nx)`` of a request that serves one domain size, where its name or text gives all three; else None."""
    name = _SIZE_IN_NAME.search(json.dumps(row.get("compile_request")))
    if name:
        return tuple(int(value) for value in name.groups())
    found = [re.search(rf"constexpr int {axis} = (\d+)|#define GPUWM_SHAPE_{axis.upper()} (\d+)", row["source"])
             for axis in ("nz", "ny", "nx")]
    return tuple(int(match[1] or match[2]) for match in found) if all(found) else None


def _usual_size(row) -> bool:
    from tools.kernel_pack_sources import NESTS
    return own_size(row) and nest_size(row) in NESTS


def tempo_levels(row):
    """The level count a TEMPO request names in its options, "any" for its one kernel that names none, else None."""
    counts = [int(option.partition("=")[2]) for option in map(str, row["options"]) if option.startswith("-DTEMPO_NZ_MAX=")]
    return counts[0] if counts else "any" if "tempo_arwen_prep_f32" in row["source"] else None


def later_forms() -> set:
    """The texts that run by default since 3.1.4 (``kernel_pack_sources.LATER_FORMS``, WRF 4.8.1's forms), by digest."""
    if not _LATER:
        from tools.kernel_pack_sources import LATER_FORMS, LEDGER as SOURCES
        calls = [call for listed in LATER_FORMS.values() for call in listed]
        _LATER.update(source for source, proof in json.loads(SOURCES.read_text(encoding="utf-8"))["sources"].items()
                      if proof["call"] in calls)
    return _LATER


_LATER: set = set()
#: What the packs get, in the order the wheel takes it: a name, and whether a request belongs to it.  TEMPO's level count
#: stands in its options, so 49 levels serve no other count.
GROUPS = (
    ("the kernels of a storm nest of any size", None),
    ("the usual nest sizes (kernel_pack_sources.NESTS)", _usual_size),
    ("the forms of WRF 4.8.1 a default run takes (mp_physics 27 among them), up to 64 levels",
     lambda row: hashlib.sha256(row["source"].encode("utf-8")).hexdigest() in later_forms()),
    ("TEMPO (mp_physics 900), 49 levels", lambda row: tempo_levels(row) in (49, "any")),
    ("mp_physics 30", lambda row: "fsbm_columns_f32" in row["source"]),
)


def group_of(row, cases):
    """The place in :data:`GROUPS` of a request, or None: it goes into the ``--also`` files alone."""
    if not own_size(row) and not all(case.startswith(SPECIAL) for case in cases):
        return 0
    return next((place for place, (_name, holds) in enumerate(GROUPS) if holds is not None and holds(row)), None)


def own_folder(row) -> list:
    """The header folders of a request that name the machine it was recorded on."""
    return [option for option in map(str, row["options"]) if option.startswith("-I") and not option.startswith("-I@SITE@/")]


def missing_folders(row) -> list:
    """The header folders of a request that this environment does not have: its kernel cannot be built or matched here."""
    from gpuwm.kernel_aot import local_options
    return [option[2:] for option in local_options(row["options"]) if option.startswith("-I") and not Path(option[2:]).is_dir()]


def catalogs(folder, version, card) -> dict:
    """``{file: case}`` of the recordings of one compiler and card."""
    found = {}
    for path in sorted((Path(folder) / f"nvrtc-{version}" / card).glob("*.json*")):
        case = re.fullmatch(r"(.+)-\d+\.json(?:\.xz)?", path.name)
        if case is None:
            raise SystemExit(f"{path}: a recording is named CASE-PROCESS.json or CASE-PROCESS.json.xz")
        found[path] = case[1]
    return found


def asked(folder, version, card) -> dict:
    """``{request: (row, entry, cases)}`` of everything the recordings of one compiler and card ask for."""
    from gpuwm import kernel_aot as aot
    from gpuwm.kernel_pack import compiler_of, read
    from tools.build_firstrun_pack import request_key, unbindable
    from tools.build_older_card_packs import portable
    out, snapshots = {}, {}
    for path, case in catalogs(folder, version, card).items():
        for entry in read(path, compiler_of(path)):
            entry = portable(entry)
            try:
                row = aot.recipe(entry)
            except ValueError:
                continue
            if own_folder(row):
                raise SystemExit(f"{path}: a request names {own_folder(row)[0][2:]}, a folder of the machine it was recorded "
                                 "on, and no other machine would find its kernel; record it from an installed engine")
            if missing_folders(row):
                raise SystemExit(f"{path}: a request needs the headers in {missing_folders(row)[0]}, which this environment does "
                                 "not have; install the engine of this tree and the recording's CuPy and CUDA packages here")
            if not unbindable(row, snapshots):
                out.setdefault(request_key(row), (row, entry, set()))[2].add(case)
    return out


def compare_twins(requests, where) -> None:
    """:func:`own_size` finds a size by its spelling; the nest recorded in two sizes shows that no spelling is missing."""
    sets = [{key for key, (row, _entry, cases) in requests.items() if case in cases and not own_size(row)} for case in TWINS]
    if all(sets) and sets[0] != sets[1]:
        names = sorted({str((requests[key][0].get("compile_request") or {}).get("filename") or key[0]) for key in sets[0] ^ sets[1]})
        raise SystemExit(f"{where}: {len(names)} kernel texts differ between {TWINS[0]} and {TWINS[1]} and own_size does not "
                         f"know why: {', '.join(names[:8])}")


def unanswered(requests, packs, card) -> dict:
    """The requests that no pack answers on this card, but for the texts of a size outside kernel_pack_sources.NESTS."""
    from gpuwm.kernel_aot import local_options
    return {key: value for key, value in requests.items() if (not own_size(value[0]) or _usual_size(value[0])) and not any(
        pack.select(value[0]["module_key"], value[0]["source"], local_options(value[0]["options"]), card,
                    metadata=value[0].get("compile_request"))[0] is not None for pack in packs)}


def shipped(identity) -> list:
    """Every pack a run of this compiler reads from the two wheels."""
    from gpuwm import kernel_aot as aot
    from tools.build_firstrun_pack import shipped_without_firstrun
    packs, first = shipped_without_firstrun(identity), aot.unit_pack_path("firstrun", identity)
    if first.is_file():
        packs.append(aot.Pack(first, identity=identity))
    return packs


def package_bytes(replaced, by) -> int:
    """What the kernel wheel holds once ``replaced`` is ``by`` (its files are compressed already)."""
    package = replaced.parents[2]
    return by.stat().st_size + sum(path.stat().st_size for path in package.rglob("*") if path.is_file() and path != replaced
                                   and "__pycache__" not in path.parts)


def list_requests(document, key, new, card) -> int:
    """Put requests into the door manifest's entry of this compiler, with the cards that make them."""
    from tools.build_firstrun_pack import request_key
    entry = document["compilers"][key]
    listed, added = {request_key(request): request for request in entry["requests"]}, 0
    for name, (row, _entry, _cases) in new.items():
        request = listed.get(name)
        if request is None:
            listed[name] = {"module_key": row["module_key"], "options": list(row["options"]),
                            "compile_request": row.get("compile_request"), "architectures": [card]}
            added += 1
        elif "architectures" in request and card not in request["architectures"]:
            request["architectures"] = sorted([*request["architectures"], card])
            added += 1
    entry["requests"] = [listed[name] for name in sorted(listed)]
    if DOOR not in entry["doors"]:
        entry["doors"].append(DOOR)
    return added


def add(args) -> int:
    from gpuwm import kernel_aot as aot
    from gpuwm.kernel_aot_build import build
    from gpuwm.kernel_pack import binding, binding_digest, compiler_of, read, write
    from tools.build_firstrun_pack import DOOR_MANIFEST, request_key
    identity = binding(aot.compiler_identity())
    version, key = identity["nvrtc_package"].partition("==")[2], binding_digest(identity)
    manifest = json.loads(DOOR_MANIFEST.read_text(encoding="utf-8"))
    default = {request_key(request) for request in manifest["compilers"][key]["requests"]}
    packs, requests, lacking, rows, told, places = shipped(identity), {}, {}, [], {}, {}
    for card in CARDS:
        requests[card] = asked(args.recordings, version, card)
        if not requests[card]:
            raise SystemExit(f"{args.recordings}: no recording for {version} on {card}")
        compare_twins(requests[card], f"{version} {card}")
        lacking[card] = unanswered(requests[card], packs, card)
    plain = {name: value for name, value in asked(args.recordings, version, PLAIN).items() if not own_size(value[0])}
    whole = [aot.Pack(path, identity=identity) for path in args.also] if plain else []
    for card in PLAIN_CARDS if plain and args.also else ():
        requests[card], lacking[card] = plain, unanswered(plain, [*packs, *whole], card)
    if args.check:
        no_room = json.loads(LEDGER.read_text(encoding="utf-8"))["compilers"].get(key, {}).get("no_room_for", ())
        for card in no_room:
            lacking.pop(card, None)
        for card in lacking:
            print(f"{version} {card}: {len(requests[card])} requests, {len(lacking[card])} without a ready kernel")
        return 1 if any(lacking.values()) else 0
    if plain and not args.also:
        raise SystemExit(f"{args.recordings}/nvrtc-{version}/{PLAIN}: its rows go into the --also files only; name one")
    args.work.mkdir(parents=True, exist_ok=True)
    for card in lacking:
        built = []
        if lacking[card]:
            catalog, single = args.work / f"ask-{version}-{card}.json", args.work / f"images-{version}-{card}.json"
            write(catalog, identity, [entry for _row, entry, _cases in lacking[card].values()])
            build(single, [catalog], architectures=(card,), workers=args.workers, base_pack=single if single.is_file() else None)
            built = [row for row in read(single, identity) if request_key(row) in lacking[card]]
            if len({request_key(row) for row in built}) != len(lacking[card]):
                raise SystemExit(f"{version} {card}: {len(lacking[card]) - len(built)} kernels did not build")
        images = {row["cubin_sha256"]: float(row.get("compile_seconds") or 0.0) for row in built}
        told[card] = {"asked": len(requests[card]), "own_size": sum(own_size(row) for row, _entry, _cases in requests[card].values()),
                      "rows_added": len(built), "images_added": len(images), "build_seconds": round(sum(images.values()), 1)}
        places[card] = {request_key(row): group_of(*lacking[card][request_key(row)][::2]) if card in CARDS else None for row in built}
        rows += built
    wheel = aot.unit_pack_path("firstrun", identity)
    for path in (wheel, *args.also):
        if not path.is_file() or binding_digest(compiler_of(path)) != key:
            raise SystemExit(f"{path}: not a first-run pack of {identity['nvrtc_package']}")

    def place(row):
        return places[row["arch"]][request_key(row)]

    def written(path, taken):
        """``path`` with the rows of the groups ``taken``, in the work folder, and the bytes that count against the limit."""
        part, there = args.work / path.name, read(path, identity)
        held = {(request_key(row), row["arch"]) for row in there}
        write(part, identity, [*there, *(row for row in taken if (request_key(row), row["arch"]) not in held)], grouped=True, first=lambda row: request_key(row) in default)
        return part, max(part.stat().st_size, package_bytes(wheel, part) if path == wheel else 0)

    taken, weights = [], {}
    for number, (name, _holds) in enumerate(GROUPS):
        more = [row for row in rows if place(row) == number]
        if number and not more:
            continue
        _part, size = written(wheel, [row for row in rows if place(row) in (*taken, number)])
        weights[name] = size
        if size <= args.limit:
            taken.append(number)
        elif number == 0:
            raise SystemExit(f"{wheel.name}: {size:,} bytes with the storm nest's kernels, over {args.limit:,}; nothing was changed")
    no_room, whole_parts = [], {}
    while args.also:
        whole_parts = {path: written(path, rows) for path in args.also}
        over = [f"{path.name}: {size:,} bytes" for path, (_part, size) in whole_parts.items() if size > args.also_limit]
        if not over:
            break
        least = next((card for card in reversed(PLAIN_CARDS) if any(row["arch"] == card for row in rows)), None)
        if least is None:
            raise SystemExit(f"{'; '.join(over)}, over {args.also_limit:,}; nothing was changed")
        no_room.append(least)
        rows = [row for row in rows if row["arch"] != least]
        del lacking[least], told[least]
    files, done = {}, []
    for path in (wheel, *args.also):
        part, _size = whole_parts[path] if path in whole_parts else written(path, [row for row in rows if place(row) in taken])
        files[path.name] = [path.stat().st_size, part.stat().st_size]
        done.append((part, path))
    left = [name for number, (name, _holds) in enumerate(GROUPS) if number not in taken and any(place(row) == number for row in rows)]
    if not args.also and any(place(row) not in taken for row in rows):
        raise SystemExit(f"{', '.join(left) or 'some kernels'} would be in no file: name the whole first-run pack with --also")
    for card in lacking:
        built = [row for row in rows if row["arch"] == card]
        told[card]["sources"] = sorted({row["source_sha256"] for row in built if place(row) in taken})
        told[card]["page_file_only"] = sorted({row["source_sha256"] for row in built if place(row) not in taken})
    for part, path in done:
        shutil.copyfile(part, path.with_name("." + path.name))
        os.replace(path.with_name("." + path.name), path)
    for card in CARDS:
        told[card]["listed"] = list_requests(manifest, key, {name: value for name, value in requests[card].items()
                                                             if group_of(*value[::2]) in taken}, card)
    DOOR_MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    older = [entry for row, entry, _cases in requests[LIKE_RTX30].values() if not own_size(row) or _usual_size(row)]
    write(args.work / f"rec-storm-nest-{version}.json", identity, older)
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    ledger["compilers"][key] = {
        "compiler": identity["nvrtc_package"], "cards": told, "bytes_before_and_after": files,
        "bytes_with_each_group": weights, "left_to_the_page_file": left, "no_room_for": no_room,
        "recordings": {path.relative_to(args.recordings).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                       for card in (*CARDS, PLAIN) for path in catalogs(args.recordings, version, card)}}
    LEDGER.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"compiler": identity["nvrtc_package"], "files": files, "older_cards": len(older),
                      "left_to_the_page_file": left, "no_room_for": no_room, "cards": {
        card: {name: value for name, value in row.items() if name not in ("sources", "page_file_only")}
        for card, row in told.items()}}, sort_keys=True))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recordings", type=Path, required=True, help="the folder with nvrtc-VERSION/sm_CARD/CASE-PROCESS.json[.xz]")
    parser.add_argument("--work", type=Path, help="a folder for the built images and the RTX 30 requests; kept, so a second run builds only what is new")
    parser.add_argument("--also", type=Path, nargs="*", default=[], help="whole first-run packs of this compiler that get the same rows")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--limit", type=int, default=LIMIT, help="the bytes the wheel's package may hold")
    parser.add_argument("--also-limit", type=int, default=LIMIT, help="the bytes an --also file may have")
    parser.add_argument("--check", action="store_true", help="build nothing: exit 1 unless the shipped packs answer the recordings")
    args = parser.parse_args(argv)
    if not args.check and args.work is None:
        parser.error("--work is required")
    return add(args)


if __name__ == "__main__":
    raise SystemExit(main())
