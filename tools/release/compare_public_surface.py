#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""What a new release no longer has that the last public one had.

THE BREAKAGE THIS PREVENTS: a program written against the last release stops because a library, a name, an option, a
file or a switch it uses is no longer there, and nobody decided that it should go.

Both sides are the built files themselves (wheels, and source archives for the native programs), so what is compared is
what pip installs.  A name counts as gone when no file of the new side holds it at the same place:

  extra, requirement     what the metadata offers and what each extra asks for, a requirement's own extras included
  library                every distribution pip resolves for each extra, Linux and Windows (--resolve, needs uv)
  command                console scripts and ``python -m`` modules
  taken                  every option, choice and subcommand the commands really take (--commands: each one of both
                         releases is started and stopped at its parser, so options from shared code are seen)
  option, subcommand     without --commands: strings given to argparse, by module; a hint only
  program option         ``--x`` strings of the native programs' sources
  module, name, member, parameter
                         importable public modules and their top names, class members and function parameters
  environment            GPUWM_, ARWEN_, HEX_, WOOF_ ... switches named anywhere in the shipped code
  word                   any other name-like string of the shipped code that is nowhere in the new one: configuration
                         keys, output variables, file and column names
  file                   shipped data files

    python tools/release/compare_public_surface.py --old OLD/*.whl --new NEW/*.whl [--resolve] [--allow FILE]
    python tools/release/compare_public_surface.py --project gpuwm --new NEW/*.whl --cache DIR --resolve

The second form fetches the last public release from PyPI itself, and works for any package.  The publish step runs it
(``tools/release/publish_preflight.py``).  Exit 1 when something is gone that ``--allow`` does not name.  That file,
``dropped_names.tsv`` beside this one by default, holds ``kind<TAB>item<TAB>reason`` lines, one for each thing it
was agreed to drop by name; there are no patterns in it, on purpose.
"""
from __future__ import annotations

import argparse
import ast
import configparser
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import warnings
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from email.parser import Parser
from pathlib import Path, PurePosixPath

ENVIRONMENT = re.compile(r"\b(?:GPUWM|ARWEN|HEX|GPUWM_HEX|WOOF|NAM|WPS|WRF)_[A-Z][A-Z0-9_]+\b")
WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[_.-][A-Za-z0-9]+)*$")
OPTION = re.compile(r"--?[A-Za-z][A-Za-z0-9_-]*$")
DIGEST = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})$")  # a sum in a table is a record, nobody types it
RUST_STRING = re.compile(r'"((?:[^"\\\n]|\\.)*)"')
#: 3.1.0 on: folders that lay at the top of site-packages lie here, and a path file keeps their old import names.
MOVED = re.compile(r"^[a-z0-9_]+/_own/")
SKIP_PARTS = {"tests", "test", "vendor", "node_modules"}


def members(path: Path):
    """(name inside the package root, reader) for every file of a wheel or source archive."""
    if path.name.endswith((".whl", ".zip")):
        archive = zipfile.ZipFile(path)
        for info in archive.infolist():
            if not info.is_dir():
                yield info.filename, (lambda info=info: archive.read(info))
    else:
        archive = tarfile.open(path)
        for info in archive:
            if info.isfile():
                yield info.name.split("/", 1)[-1], (lambda info=info: archive.extractfile(info).read())


def normal(name: str) -> str:
    return re.sub(r"^[^/]+\.data/(?:purelib|platlib|data|scripts)/", "", MOVED.sub("", name))


def public(parts) -> bool:
    return all(not part.startswith("_") or part in ("__init__", "__main__") for part in parts)


class Surface:
    def __init__(self):
        self.items: dict[str, dict[str, str]] = defaultdict(dict)  # kind -> item -> where
        self.words: dict[str, str] = {}

    def add(self, kind, item, where):
        self.items[kind].setdefault(item, where)

    def metadata(self, text, where):
        head = Parser().parsestr(text)
        project = re.sub(r"[-_.]+", "-", head["Name"]).lower()
        for extra in head.get_all("Provides-Extra") or ():
            self.add("extra", f"{project}[{extra}]", where)
        for line in head.get_all("Requires-Dist") or ():
            spec, _, marker = line.partition(";")
            found = re.search(r"extra\s*==\s*['\"]([^'\"]+)", marker)
            base = re.match(r"\s*([A-Za-z0-9._-]+)\s*(?:\[([^\]]*)\])?", spec)
            owner = f"{project}[{found[1]}]" if found else project
            name = re.sub(r"[-_.]+", "-", base[1]).lower()
            self.add("requirement", f"{owner} -> {name}", where)
            for part in filter(None, (v.strip() for v in (base[2] or "").split(","))):
                self.add("requirement", f"{owner} -> {name}[{part}]", where)

    def module(self, name, text):
        parts = PurePosixPath(name).with_suffix("").parts
        dotted = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        shown = public(parts) and not SKIP_PARTS & set(parts)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(text)
        except SyntaxError:
            return
        if shown:
            self.add("module", dotted, name)
            self._names(dotted, tree, name)
            if "__main__" in text and re.search(r"__name__\s*==\s*['\"]__main__", text):
                self.add("command", f"python -m {dotted}", name)
        docs = {id(node.body[0].value) for node in ast.walk(tree)
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                texts = [v.value for v in node.args if isinstance(v, ast.Constant) and isinstance(v.value, str)]
                if node.func.attr == "add_argument":
                    for value in texts:
                        if value.startswith("-"):
                            self.add("option", f"{dotted} {value}", name)
                elif node.func.attr == "add_parser" and texts:
                    self.add("subcommand", f"{dotted} {texts[0]}", name)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
                self.text(node.value, name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.words.setdefault(node.name, name)
            elif isinstance(node, ast.Name):
                self.words.setdefault(node.id, name)
            elif isinstance(node, ast.Attribute):
                self.words.setdefault(node.attr, name)
            elif isinstance(node, ast.arg):
                self.words.setdefault(node.arg, name)
            elif isinstance(node, ast.keyword) and node.arg:
                self.words.setdefault(node.arg, name)

    def text(self, value, name):
        for found in ENVIRONMENT.findall(value):
            self.add("environment", found, name)
        if len(value) <= 80 and (WORD.match(value) or OPTION.match(value)) and not DIGEST.match(value):
            self.add("word", value, name)
            self.words.setdefault(value, name)

    def _names(self, dotted, tree, where):
        def targets(node):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                for leaf in ast.walk(target):
                    if isinstance(leaf, ast.Name):
                        yield leaf.id

        def body(owner, nodes, kind):
            for node in nodes:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if node.name.startswith("_") and node.name != "__init__":
                        continue
                    self.add(kind, f"{owner}.{node.name}", where)
                    if isinstance(node, ast.ClassDef):
                        body(f"{owner}.{node.name}", node.body, "member")
                    else:
                        arguments = node.args
                        for arg in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]:
                            if not arg.arg.startswith("_"):
                                self.add("parameter", f"{owner}.{node.name}({arg.arg})", where)
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    for value in targets(node):
                        if not value.startswith("_"):
                            self.add(kind, f"{owner}.{value}", where)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    # A name a module takes from elsewhere is still reachable through it: people import what they find.
                    for alias in node.names:
                        value = (alias.asname or alias.name).split(".")[0]
                        if not value.startswith("_") and value != "*":
                            self.add("imported", f"{owner}.{value}", where)
                elif isinstance(node, (ast.If, ast.Try)):
                    body(owner, [*node.body, *node.orelse, *(n for h in getattr(node, "handlers", ()) for n in h.body)], kind)
        body(dotted, tree.body, "name")

    def rust(self, name, text):
        text = re.sub(r"//[^\n]*", "", text)
        for value in RUST_STRING.findall(text):
            for found in ENVIRONMENT.findall(value):
                self.add("environment", found, name)
            if OPTION.match(value):
                self.add("program option", f"{'/'.join(name.split('/')[:2])} {value}", name)
            elif len(value) <= 80 and WORD.match(value):
                self.add("program word", value, name)
            self.words.setdefault(value, name)

    def take(self, path: Path):
        sdist = path.name.endswith(".tar.gz")
        for raw, read in members(path):
            name = normal(raw)
            parts = PurePosixPath(name).parts
            if raw.endswith(".dist-info/METADATA"):
                self.metadata(read().decode("utf-8"), raw)
            elif raw.endswith(".dist-info/entry_points.txt"):
                config = configparser.ConfigParser(delimiters=("=",))
                config.optionxform = str
                config.read_string(read().decode("utf-8"))
                for section in config.sections():
                    for key in config[section]:
                        self.add("command", key if section == "console_scripts" else f"{section}: {key}", raw)
            elif ".dist-info/" in raw or ".egg-info/" in raw:
                continue
            elif sdist:
                if name.endswith(".rs") and not SKIP_PARTS & set(parts):
                    self.rust(name, read().decode("utf-8", "replace"))
            elif name.endswith(".py"):
                self.module(name, read().decode("utf-8", "replace"))
            else:
                self.add("file", name, raw)


def resolved(files: list[Path], extra: str, platform: str, python: str) -> set[str]:
    """Every distribution pip brings for the plain package or one extra, by uv's resolver."""
    main = files[0]
    project = re.sub(r"[-_.]+", "-", main.name.split("-")[0])
    version = main.name.split("-")[1]
    asked = f"{project}[{extra}]=={version}" if extra else f"{project}=={version}"
    with tempfile.TemporaryDirectory() as folder:
        for path in files:
            (Path(folder) / path.name).symlink_to(path.resolve())
        out = subprocess.run(["uv", "pip", "compile", "-", "--find-links", folder, "--python-platform", platform,
                              "--python-version", python, "--no-header", "--no-annotate", "-q"],
                             input=asked, capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(f"compare: {asked} does not resolve on {platform}: {out.stderr.strip()[-600:]}")
    return {re.split(r"[=\s@;]", line, maxsplit=1)[0] for line in out.stdout.splitlines() if line and line[0].isalnum()}


def surface(files: list[Path], resolve: bool, python: str, jobs: int = 0) -> Surface:
    found = Surface()
    for path in files:
        found.take(path)
    if jobs:
        found.items.pop("option", None)
        found.items.pop("subcommand", None)
        for path, option in started(files, jobs):
            found.add("taken", f"{path} {option}".strip(), "the started command")
    if resolve:
        project = re.sub(r"[-_.]+", "-", files[0].name.split("-")[0]).lower()
        extras = [item.split("[")[1][:-1] for item in found.items["extra"] if item.startswith(project + "[")]
        for extra in ["", *extras]:
            for platform in ("x86_64-manylinux_2_39", "x86_64-pc-windows-msvc"):
                for name in resolved([p for p in files if p.suffix == ".whl"], extra, platform, python):
                    found.add("library", f"{project}{f'[{extra}]' if extra else ''} on {platform.split('-')[1].split('_')[0]}: {name}", "pip")
    return found


#: Runs in a process of its own: the command's function gets ``--help`` and the parser it hands its words to is written
#: down whole.  Options that reach a command through shared code are there because the parser holds them.
STARTER = r'''
import argparse, contextlib, importlib, io, json, sys
rows, module, name, argv = set(), sys.argv[1], sys.argv[2], sys.argv[3:]
def walk(parser, path):
    rows.add((path, ""))
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for word, child in action.choices.items():
                walk(child, path + " " + word)
            continue
        for option in action.option_strings:
            rows.add((path, option))
            if action.choices is not None:
                try:
                    rows.update((path, f"{option} {choice}") for choice in action.choices)
                except TypeError:
                    pass
        if not action.option_strings and action.choices is not None:
            rows.update((path, f"<{action.dest}> {choice}") for choice in action.choices)
def record(self, args=None, namespace=None):
    left = len(sys.argv) - 1 if args is None else len(args)  # the words this parser gets; those before it were taken
    walk(self, " ".join([name, *argv[:max(0, len(argv) - left)]]))
    raise SystemExit(0)
argparse.ArgumentParser.parse_known_args = record
argparse.ArgumentParser.parse_args = record
sys.argv = [name, *argv]
text = io.StringIO()
target, _, attribute = module.partition(":")
try:
    with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
        function = importlib.import_module(target)
        for part in attribute.split("."):
            function = getattr(function, part)
        function()
except SystemExit:
    pass
except BaseException as error:
    text.write(f"\n{type(error).__name__}: {error}")
print("@@" + json.dumps({"rows": sorted(rows), "text": text.getvalue()}))
'''


def start(module, name, words):
    # PYTHONSAFEPATH: ``-c`` puts the folder it is started in before PYTHONPATH, so inside a checkout of the engine both
    # releases would be read from that checkout and nothing could be missing.
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "GPUWM_NO_LOCAL_GPU": "1", "COLUMNS": "200",
                   "PYTHONSAFEPATH": "1"}
    done = subprocess.run([sys.executable, "-c", STARTER, module, name, *words, "--help"], capture_output=True, text=True,
                          env=environment, stdin=subprocess.DEVNULL, timeout=300)
    line = next((line for line in done.stdout.splitlines() if line.startswith("@@")), None)
    if line is None:
        return {"rows": [], "text": done.stdout + done.stderr}
    return json.loads(line[2:])


def offered_words(path, found):
    """The words a command takes next: what its parser holds, or what a command that picks by hand prints."""
    words = {row[0][len(path) + 1:].split(" ")[0] for row in found["rows"] if row[0].startswith(path + " ")}
    words |= set(re.findall(rf"^\s*(?:usage: )?{re.escape(path)}\s+([a-z][a-z0-9-]+)\b", found["text"], re.M))
    if not found["rows"]:
        words |= set(re.findall(r"^\s{2,6}([a-z][a-z0-9-]+)\s{2,}\S", found["text"], re.M))
    return words


def command_rows(commands, jobs, depth=2):
    """Every (command path, option) of ``commands``: each path is started, because a command may build only its own parser."""
    rows, level, tables = set(), [(name, module, ()) for name, module in sorted(commands.items())], {}
    with ThreadPoolExecutor(jobs) as pool:
        while level:
            following = []
            for (name, module, words), found in zip(level, pool.map(lambda job: start(job[1], job[0], job[2]), level)):
                path = " ".join([name, *words])
                rows.update(map(tuple, found["rows"]))
                if not found["rows"]:  # a command that reads its words by hand: its help text is what it says it takes
                    rows.add((path, ""))
                    rows.update((path, option) for option in re.findall(r"(?<![\w-])--[a-z][a-z0-9-]+", found["text"]))
                offered = offered_words(path, found)
                above = tables.get((name, words[:-1]), set()) if words else set()
                if above and len(offered & above) > len(above) / 2:  # an unknown word is answered with the whole table again
                    continue
                tables[name, words] = offered
                if len(words) < depth:
                    following += [(name, module, (*words, word)) for word in sorted(offered)]
            level = following
    return rows


def started(files: list[Path], jobs: int) -> set[tuple[str, str]]:
    """The options the console scripts of these wheels really take, started from the unpacked wheels."""
    with tempfile.TemporaryDirectory() as folder:
        commands = {}
        for path in files:
            if path.suffix != ".whl" or not path.name.endswith(("-any.whl", "manylinux_2_28_x86_64.whl")):
                continue
            with zipfile.ZipFile(path) as archive:
                archive.extractall(folder)
                for name in archive.namelist():
                    if name.endswith(".dist-info/entry_points.txt"):
                        config = configparser.ConfigParser(delimiters=("=",))
                        config.optionxform = str
                        config.read_string(archive.read(name).decode("utf-8"))
                        commands.update(config["console_scripts"] if config.has_section("console_scripts") else {})
        before = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = os.pathsep.join([folder, *map(str, Path(folder).glob("*/_own"))])
        try:
            return command_rows(commands, jobs)
        finally:
            os.environ.pop("PYTHONPATH") if before is None else os.environ.__setitem__("PYTHONPATH", before)


def numbers(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def published(project: str, version: str, cache: Path) -> list[Path]:
    """The files PyPI serves for one version, held to their sums; a file already in ``cache`` is not fetched again."""
    with urllib.request.urlopen(f"https://pypi.org/pypi/{project}/{version}/json", timeout=60) as answer:
        rows = json.load(answer)["urls"]
    files = []
    for row in rows:
        path = cache / row["filename"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row["digests"]["sha256"]:
            cache.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(row["url"], timeout=600) as answer:
                data = answer.read()
            if hashlib.sha256(data).hexdigest() != row["digests"]["sha256"]:
                raise SystemExit(f"compare: {row['filename']} arrived with another sum than PyPI states")
            path.write_bytes(data)
        files.append(path)
    return sorted(files, key=lambda path: (not path.name.endswith("-none-any.whl"), path.name))


def last_public(project: str, below: str, cache: Path) -> list[Path]:
    """The newest public release before ``below``: its files and those of the companions it pins (``project-*==``)."""
    with urllib.request.urlopen(f"https://pypi.org/pypi/{project}/json", timeout=60) as answer:
        releases = json.load(answer)["releases"]
    ready = [version for version, rows in releases.items() if re.fullmatch(r"\d+(\.\d+)+", version)
             and numbers(version) < numbers(below) and any(not row.get("yanked") for row in rows)]
    if not ready:
        return []
    files = published(project, max(ready, key=numbers), cache)
    wheel = next(path for path in files if path.suffix == ".whl")
    with zipfile.ZipFile(wheel) as archive:
        text = archive.read(next(name for name in archive.namelist() if name.endswith(".dist-info/METADATA"))).decode()
    pins = re.findall(rf"^Requires-Dist: ({re.escape(project)}-[a-z0-9-]+)==([0-9.]+)\s*$", text, re.M)
    return files + [path for name, version in pins for path in published(name, version, cache)]


def gone(old: Surface, new: Surface) -> list[tuple[str, str, str]]:
    rows = []
    for kind, items in old.items.items():
        now = new.items.get(kind, {})
        for item, where in items.items():
            if item in now:
                continue
            if kind in ("word", "program word") and item in new.words:
                continue
            if kind == "name" and item in new.items["imported"] or kind == "imported" and item in new.items["name"]:
                continue
            rows.append((kind, item, where))
    # What lies inside a thing that is gone is not named again.
    missing = {kind: {item for k, item, _ in rows if k == kind} for kind in ("module", "name")}
    named = {(kind, item) for kind, item, _ in rows}
    def inside(kind, item):
        if kind in ("name", "imported"):
            return item.rsplit(".", 1)[0] in missing["module"]
        if kind in ("member", "parameter"):
            head = re.split(r"\(", item)[0]
            pieces = head.split(".")
            return any(".".join(pieces[:n]) in missing["module"] or ".".join(pieces[:n]) in missing["name"]
                       or (kind == "parameter" and n == len(pieces) and head in {i for k, i, _ in rows if k == "member"})
                       for n in range(1, len(pieces) + 1))
        if kind in ("option", "subcommand"):
            return item.split(" ")[0] in missing["module"]
        if kind == "taken":  # an option or choice of a command, or of a choice, that is gone itself
            pieces = item.split(" ")
            return any(("taken", " ".join(pieces[:n])) in named for n in range(1, len(pieces)))
        return False
    return sorted(row for row in rows if not inside(row[0], row[1]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    side = parser.add_mutually_exclusive_group(required=True)
    side.add_argument("--old", nargs="+", type=Path, help="the last public release's files, engine first")
    side.add_argument("--project", help="fetch the last public release of this package from PyPI instead")
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "public-releases", help="where fetched files are kept")
    parser.add_argument("--new", nargs="+", type=Path, required=True, help="the new release's files, engine first")
    parser.add_argument("--resolve", action="store_true", help="also compare what pip brings for every extra")
    parser.add_argument("--commands", type=int, default=0, metavar="N",
                        help="start the commands of both releases, N at a time, with this Python (it needs their dependencies)")
    parser.add_argument("--python", default="3.13")
    parser.add_argument("--allow", type=Path, default=Path(__file__).with_name("dropped_names.tsv"),
                        help="kind<TAB>item<TAB>reason for each thing agreed to go")
    parser.add_argument("--out", type=Path, help="write every row here as kind<TAB>item<TAB>where")
    args = parser.parse_args(argv)
    allowed = {}
    if args.allow and args.allow.is_file():
        for number, line in enumerate(args.allow.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip() and not line.startswith("#"):
                parts = line.split("\t")
                if len(parts) != 3 or not parts[2].strip():
                    raise SystemExit(f"compare: {args.allow}:{number} is not kind<TAB>item<TAB>reason")
                allowed[parts[0], parts[1]] = parts[2]
    if args.project:
        args.old = last_public(args.project, args.new[0].name.split("-")[1], args.cache)
        if not args.old:
            print(f"compare: {args.project} has no public release before this one")
            return 0
        print("compare: against " + ", ".join(path.name for path in args.old))
    rows = gone(surface(args.old, args.resolve, args.python, args.commands),
                surface(args.new, args.resolve, args.python, args.commands))
    if args.out:
        args.out.write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
    open_rows = [row for row in rows if row[:2] not in allowed]
    counts = defaultdict(int)
    for kind, _, _ in open_rows:
        counts[kind] += 1
    for kind, item, where in open_rows if not args.out else ():
        print(f"GONE  {kind}: {item}   ({where})")
    print(f"compare: {len(open_rows)} gone without a yes" + "".join(f", {n} {kind}" for kind, n in sorted(counts.items()))
          + f"; {len(rows) - len(open_rows)} agreed")
    return 1 if open_rows else 0


if __name__ == "__main__":
    raise SystemExit(main())
