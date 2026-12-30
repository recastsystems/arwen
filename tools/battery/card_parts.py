# SPDX-License-Identifier: Apache-2.0
"""The release's card tests in named parts, cut from the device list itself, and the check that every file ran.

    python -m tools.battery.card_parts list  [--count N] [--first FILE]
    python -m tools.battery.card_parts run   --part NAME --out DIR [--count N] [--first FILE] [--workers N]
    python -m tools.battery.card_parts judge --out DIR [--count N]

``list`` names the parts and their files; the measured seconds of ``card_seconds.json`` make them about equally long, and
the files named in ``--first FILE`` fill the first parts. ``run`` runs one part on the card and writes
``DIR/card-<part>.json`` with the commit, the card, every file's counts and the card memory it asked for. ``judge`` says
which card ran which part and passes when every file of ``gpu_shard_files.txt`` ran without a failure: on the tree's own
commit, or on an earlier one when nothing that file can see changed since. A file whose tests all belong to strict or to
fast numerics runs in that leg: the leg's ``leg-<name>.json``, put into DIR, counts for it. ``run`` says which real inputs
its machine does not have, and ``judge`` names them beside a file that ran no test. A release uploads nothing before it has passed
(RELEASE_CHECKLIST.md, the card tests).

What breaks without this file: the parts of 3.1.2 were text files made by hand some days before. 29 device files that
came onto the list after that were in no part, and two of them failed only after the release was public; one was a
derivative that no longer compiled. A part is therefore never written down: it is computed from the list.

A file of ``whole_card_files.txt`` needs a card to itself and goes into the part ``whole-card``. The last run of a file
counts, so a file that ran out of card memory beside another program is repeated alone with ``--files``. Between two files
each test process gives its unused card memory back.
Standard library only.
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

from tools.battery.gate_legs import CARD, LEG_SCHEMA, WHOLE_FILE_SKIPS, LegRefused, _ask, changed, file_outcomes, listed, sha256, tree_revision, utc

SCHEMA = "arwen.card-part.v1"
MANIFEST = "tools/battery/gpu_shard_files.txt"
WHOLE_CARD = "tools/battery/whole_card_files.txt"
SECONDS = "tools/battery/card_seconds.json"
MEMORY = "GPUWM_CARD_PARTS_MEMORY"
MARKER = "gpu and not slow and not network"
COUNT = 24
#: What a commit may change after the card tests ran without asking for them again: words, and the release's own number.
WORDS = re.compile(r"[^/]+\.md|docs/.*|pyproject\.toml|gpuwm-kernels[^/]*/[^/]+/VERSION|tools/release/.*|tools/battery/(list_census\.json"
                   r"|[a-z0-9_]*files\.txt)")
#: The adjoint's record of its own card gates is written after they pass, and only the adjoint's doors read it: the files that
#: name the adjoint run again for it.  By imports alone every test that starts ``python -m gpuwm`` would (1,355 of 1,373).
ADJOINT_PROOF, ADJOINT = "gpuwm/ad/regional/PROVEN.json", re.compile(r"gpuwm[./]ad\b|adjoint")


#: What whole files of the device list read beside the tree: the folder a variable names, or a package.
INPUTS = {
    "GPUWM_TEST_WRF_REAL_DIRECTORY": "a folder with the wrfinput and wrfbdy of WRF's real.exe",
    "GPUWM_TEST_RUNTIME_CASE_CONFIG": "the TOML of a prepared case",
    "GPUWM_STOCH_WRF_ORACLE": "the compiled WRF stochastic routines",
    "GPUWM_NCAR_CONUS12KM": "NCAR's 12 km CONUS benchmark",
    "torch": "PyTorch in the gate's python",
}
HAS_PACKAGES = "import importlib.util, json\nprint(json.dumps({n: importlib.util.find_spec(n) is not None for n in %r}))\n"


def absent_inputs(python: str, env: dict, tree: Path) -> list[str]:
    """The rows of ``INPUTS`` this machine does not have for the tests."""
    packages = _ask(python, HAS_PACKAGES % ([name for name in INPUTS if name.islower()],), env, tree)
    return [name for name in INPUTS if not packages.get(name, bool(env.get(name)) and Path(env[name]).exists())]


def device_files(tree: Path) -> list[str]:
    return [line.partition("#")[0].strip() for line in listed(tree / MANIFEST)]


def parts(tree: Path, count: int = COUNT, first: list[str] = ()) -> dict[str, list[str]]:
    """``{name: files}``: every file of the device list in exactly one part, the longest files in different parts."""
    files = device_files(tree)
    alone = [line.partition("#")[0].strip() for line in listed(tree / WHOLE_CARD)]
    stray = sorted((set(alone) | set(first)) - set(files))
    if stray:
        raise LegRefused(f"card_parts: these files are not on {MANIFEST}: " + ", ".join(stray))
    known = json.loads((tree / SECONDS).read_text(encoding="utf-8"))["seconds"] if (tree / SECONDS).is_file() else {}
    usual = sum(known.values()) / len(known) if known else 1.0
    cost = {name: known.get(name, usual) + 1.0 for name in files}
    groups = [[n for n in files if n not in alone and (n in first) is early] for early in (True, False)]
    whole, named = sum(cost[n] for group in groups for n in group), []
    for group, left in zip(groups, (count, None)):
        if group:
            room = count - len(named) if left is None else round(count * sum(cost[n] for n in group) / whole)
            bins = [[0.0, []] for _ in range(max(1, min(room, count - 1 if groups[1] and left else count)))]
            for name in sorted(group, key=lambda n: (-cost[n], n)):
                lightest = min(bins, key=lambda b: b[0])
                lightest[0] += cost[name]
                lightest[1].append(name)
            named += [found for _, found in bins if found]
    return {**{f"part{n + 1:02d}": found for n, found in enumerate(named)}, **({"whole-card": alone} if alone else {})}


# pytest hooks: ``run`` loads this module as a plugin. A process keeps the card memory of every file it has run; two parts
# on one card then fill it with memory nobody uses. What each file asked for is written down.
_held = {"file": None, "mib": 0}


def _pool():
    cupy = sys.modules.get("cupy")
    return cupy.get_default_memory_pool() if cupy is not None and hasattr(cupy, "get_default_memory_pool") else None


def _file_done() -> None:
    pool = _pool()
    if pool is None or not _held["mib"]:
        return
    if os.environ.get(MEMORY):
        with open(os.environ[MEMORY], "a", encoding="utf-8") as handle:
            handle.write(json.dumps(_held) + "\n")
    gc.collect()
    pool.free_all_blocks()


def pytest_runtest_logstart(nodeid, location):
    name = nodeid.partition("::")[0]
    if name != _held["file"]:
        _file_done()
        _held.update(file=name, mib=0)


def pytest_runtest_logfinish(nodeid, location):
    pool = _pool()
    if pool is not None:
        _held["mib"] = max(_held["mib"], pool.total_bytes() >> 20)


def pytest_sessionfinish(session):
    _file_done()


def run_part(args) -> int:
    tree, out = Path(args.tree).resolve(), Path(args.out).resolve()
    known = parts(tree, args.count, _first(args))
    if args.part not in known:
        raise LegRefused(f"card_parts: no part {args.part}; there are " + ", ".join(known))
    files = args.files or known[args.part]
    out.mkdir(parents=True, exist_ok=True)
    attempt = len(list(out.glob(f"card-{args.part}*.json")))
    stem = f"card-{args.part}" + (f"-again{attempt}" if attempt else "")
    python, env = args.python or sys.executable, dict(os.environ)
    junit, log, before = out / f"{stem}.xml", out / f"{stem}.log", (tree_revision(tree), changed(tree))
    command = [python, "-u", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", MARKER, "--timeout=3000", "--tb=short",
               "-rfE", "-p", "tools.battery.card_parts", f"--junitxml={junit}", f"--basetemp={out / (stem + '.tmp')}"]
    if args.workers > 1:
        command += ["-n", str(args.workers), "--dist", "loadfile"]
    memory = out / f"{stem}.memory"
    env[MEMORY] = str(memory)
    absent = absent_inputs(python, env, tree)
    for name in absent:
        print(f"{args.part} runs without {name} ({INPUTS[name]}); the tests that read it skip")
    card, started = _ask(python, CARD, env, tree), utc()
    with open(log, "wb") as handle:
        code = subprocess.run([*command, *files], cwd=tree, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
    if code not in (0, 1, 5) or not junit.is_file():
        raise LegRefused(f"card_parts: {args.part} stopped (pytest exit {code}); it gives no verdict. Log: {log}")
    if (tree_revision(tree), changed(tree)) != before:
        raise LegRefused(f"card_parts: the tree moved while {args.part} ran; it gives no verdict")
    rows = file_outcomes(junit, files)
    for line in memory.read_text(encoding="utf-8").splitlines() if memory.is_file() else []:
        asked = json.loads(line)
        if asked["file"] in rows:
            rows[asked["file"]]["pool_mib"] = max(asked["mib"], rows[asked["file"]].get("pool_mib", 0))
    record = {"schema": SCHEMA, "part": args.part, "count": args.count, "revision": before[0], "changed_files": before[1],
              "manifest_sha256": sha256(tree / MANIFEST), "card": card, "hostname": socket.gethostname(),
              "started_utc": started, "ended_utc": utc(), "process_exit": code, "inputs_absent": absent,
              "files": rows}
    (out / f"{stem}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    total = {key: sum(row[key] for row in rows.values()) for key in ("passed", "failed", "skipped")}
    print(f"{args.part} at {before[0][:12]}: {total['passed']} passed, {total['failed']} failed, {total['skipped']} "
          f"skipped in {len(files)} files; {log}")
    for name, row in rows.items():
        if row["failed"]:
            print(f"  FAILED {row['failed']}: {name}")
    return 1 if total["failed"] else 0


def _names(path: Path, package: str) -> tuple[set[str], str]:
    """The project modules a file imports, starts or names in a string, and its text."""
    text = path.read_text(encoding="utf-8", errors="replace")
    found = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = package.split(".")[:len(package.split(".")) - node.level + 1] if node.level else []
            module = ".".join([*base, *([node.module] if node.module else [])])
            found |= {module, *(f"{module}.{alias.name}" for alias in node.names)}
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"[A-Za-z_][\w.]*", node.value):
            found.add(node.value)
    return found, text


def seen_by(tree: Path, paths: list[str]) -> set[str]:
    """The device files that can see one of ``paths``: they, or a module they reach, import it or name its file."""
    every = subprocess.run(["git", "-C", str(tree), "ls-files", "*.py"], capture_output=True, text=True, check=True).stdout.split()
    if any(Path(path).name == "conftest.py" for path in paths):
        return set(device_files(tree))
    modules = {path[:-3].replace("/", ".").removesuffix(".__init__"): path for path in every}
    marks = {path: Path(path).name for path in paths if Path(path).name != "__init__.py"}
    reach, direct = {}, {}

    def look(path):
        package = path[:-3].replace("/", ".")
        package = package.removesuffix(".__init__") if path.endswith("__init__.py") else package.rpartition(".")[0]
        names, text = _names(tree / path, package)
        found = set()
        for name in names:
            if name.endswith("."):   # a module name put together at run time: everything under it
                found |= {file for module, file in modules.items() if module.startswith(name)}
            while name:
                if name in modules:
                    found.add(modules[name])
                name = name.rpartition(".")[0]
            if "gpuwm" in names and "gpuwm.__main__" in modules and "-m" in text:
                found.add(modules["gpuwm.__main__"])
        reach[path], direct[path] = found, path in paths or any(mark in text for mark in marks.values())

    seen = set()
    for name in device_files(tree):
        todo, done = [name], {name}
        while todo:
            path = todo.pop()
            if path not in reach:
                look(path)
            if direct[path]:
                seen.add(name)
                break
            todo += [other for other in reach[path] if other not in done]
            done |= reach[path]
    unread = [path for path in marks if not path.endswith(".py") and not any(
        marks[path] in (tree / other).read_text(encoding="utf-8", errors="replace") for other in every)]
    return set(device_files(tree)) if unread else seen   # a file nobody names is read by its folder: every test counts


def runs_again(tree: Path, earlier: str, revision: str) -> set[str] | None:
    """The device files that can see what changed from ``earlier`` to ``revision``; None when git cannot tell."""
    if earlier == revision:
        return set()
    found = subprocess.run(["git", "-C", str(tree), "diff", "--name-only", earlier, revision], capture_output=True, text=True)
    if found.returncode:
        return None
    paths = [path for path in found.stdout.splitlines() if not WORDS.fullmatch(path)]
    proof = {name for name in device_files(tree) if ADJOINT.search((tree / name).read_text(encoding="utf-8", errors="replace"))
             } if ADJOINT_PROOF in paths else set()
    paths = [path for path in paths if path != ADJOINT_PROOF]
    return proof | (seen_by(tree, paths) if paths else set())


def judge(tree: Path, out: Path) -> list[str]:
    """What keeps the card tests of the tree's commit from being whole: one line for each file; nothing when they are."""
    revision, last, again, legs = tree_revision(tree), {}, {}, {}
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(out.glob("card-*.json"))]
    for record in sorted((r for r in records if r.get("schema") == SCHEMA), key=lambda r: r["ended_utc"]):
        if record["changed_files"]:
            continue
        earlier = record["revision"]
        if earlier not in again:
            again[earlier] = runs_again(tree, earlier, revision)
        if again[earlier] is not None:
            last.update({name: (record["part"], row, record.get("inputs_absent", ()))
                         for name, row in record["files"].items() if name not in again[earlier]})
    for path in sorted(out.glob("leg-*.json")):
        leg = json.loads(path.read_text(encoding="utf-8"))
        if leg.get("schema") != LEG_SCHEMA or "files" not in leg or leg["changed_files"]:
            continue
        seen = runs_again(tree, leg["revision"], revision)
        if seen is not None:
            legs.update({name: (leg["leg"], row) for name, row in leg["files"].items()
                         if name not in seen and (row["passed"] or row["failed"])})
    touched = set().union(*(files for files in again.values() if files))
    may_skip = {line.partition("#")[0].strip() for line in listed(tree / WHOLE_FILE_SKIPS)}
    missing = [f"changed since the commit: {changed(tree)} files"] if changed(tree) else []
    for name in device_files(tree):
        if name not in last:
            missing.append(f"runs again, it can see a later change: {name}" if name in touched else
                           f"not run at {revision[:12]}: {name}")
            continue
        part, row, absent = last[name]
        if not row["failed"] and not row["passed"] and name in legs:
            leg, row = legs[name]
            part = f"the {leg} leg"
        if row["failed"]:
            missing.append(f"{row['failed']} failed in {part}: {name}")
        elif not row["passed"] and name not in may_skip:
            text = (tree / name).read_text(encoding="utf-8", errors="replace") if (tree / name).is_file() else ""
            needs = [key for key in absent if re.search(rf"\b{key}\b", text)]
            missing.append(f"ran no test in {part}, which had no {', '.join(needs)}: {name}" if needs else
                           f"ran no test in {part} and is not named in {WHOLE_FILE_SKIPS}: {name}")
    return missing


def cards(out: Path) -> list[str]:
    """Which card ran which part, in the order they ended."""
    records = [json.loads(path.read_text(encoding="utf-8")) for path in out.glob("card-*.json")]
    return [f"{r['part']}: {len(r['files'])} files at {r['revision'][:12]} on {r['card']['name']} ({r['hostname']}), {r['ended_utc']}"
            for r in sorted((r for r in records if r.get("schema") == SCHEMA), key=lambda r: r["ended_utc"])]


def _first(args) -> list[str]:
    return [line.partition("#")[0].strip() for line in listed(Path(args.first))] if args.first else []


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="command", required=True)
    for name in ("list", "run", "judge"):
        action = actions.add_parser(name)
        action.add_argument("--tree", default=".")
        action.add_argument("--count", type=int, default=COUNT, help=f"how many parts share the card (default {COUNT})")
        if name != "judge":
            action.add_argument("--first", help="a list of device files that fill the first parts")
        if name != "list":
            action.add_argument("--out", required=True)
        if name == "run":
            action.add_argument("--part", required=True)
            action.add_argument("--workers", type=int, default=1, help="pytest processes at once on the card")
            action.add_argument("--python", help="the gate's python (default: this one)")
            action.add_argument("--files", nargs="+", help="only these files of the part, again")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run_part(args)
    tree = Path(args.tree).resolve()
    if args.command == "list":
        for name, files in parts(tree, args.count, _first(args)).items():
            print(f"{name}\t{len(files)}\t" + " ".join(files))
        return 0
    missing = judge(tree, Path(args.out).resolve())
    print("\n".join(cards(Path(args.out).resolve())))
    print("\n".join(missing) if missing else
          f"card tests whole at {tree_revision(tree)[:12]}: all {len(device_files(tree))} files ran, none failed")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
