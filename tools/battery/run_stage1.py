"""Run the declared release Stage 1 and public publication controls.

The public snapshot excludes private campaign inputs. Collecting directories
there therefore runs suites whose inputs are absent. The release's maintained
Stage 1 manifest defines the public CPU leg, with its existing census guards.
Linux runs that complete list with its native artifacts. Windows partitions
only the annotated native-dependent files into Linux, while retaining the
publication workflow's parsed files and these selection controls. The separate
Windows native Rust job still runs. No scientific suite list is copied into
the workflow, and no native-dependent file loses its Linux selection.

Paths are passed directly to pytest, avoiding Windows CRLF shell translation.
A missing or duplicate entry refuses before collection, naming lost coverage.

Windows refuses a command line longer than 32,767 characters (CreateProcess),
and the selected list is longer than that: the public Windows CPU job of 3.0.8
and 3.0.9 stopped with ``[WinError 206] The filename or extension is too long``
before pytest started, so it ran no test at all and reported only the launch
failure. A list whose command line would pass COMMAND_LINE_BUDGET characters is
written to a file and collected by folder: pytest gets the folders that hold
the files, and the plugin tools/battery/stage1_select.py ignores every test
module the list does not name and stops the run if a named one was not
collected. On Windows the tests named in KNOWN_WINDOWS, each with the reason it fails there, run as strict
expected failures (see stage1_select). (Handing pytest the 1,131 paths in an ``@FILE`` was tried first: on
Windows pytest 9.2 compares every file argument with every sibling through
samefile(), and each worker was still collecting after 24 minutes.)
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile

if __package__ in (None, ""):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools.battery import stage1_select  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
KNOWN_WINDOWS = "tools/battery/stage1_windows_known.txt"
MANIFEST = "tools/battery/stage1_files.txt"
NATIVE_MANIFEST = "tools/battery/stage1_native_files.txt"
# These controls keep the public job coupled to the maintained release list.
CONTRACT_FILES = ("tests/test_ci_workflow.py", "tests/test_public_ci_contract.py",
                  # CPU-only SASE budgeting must never import the CuPy launcher.
                  "tests/test_sase_preflight_no_cupy.py")
#: Characters a pytest command line may take before the file list moves into an
#: argument file. Windows caps a whole command line at 32,767; this leaves room
#: for the interpreter path and the passthrough options.
COMMAND_LINE_BUDGET = 30_000


def listed_files(root: pathlib.Path = ROOT, manifest: str = MANIFEST) -> list[str]:
    manifest_path = pathlib.PurePosixPath(manifest)
    if manifest_path.is_absolute() or ".." in manifest_path.parts:
        raise ValueError("Stage 1 manifest must be inside the selected checkout: " + manifest)
    text = (root / manifest).read_text(encoding="utf-8")
    files = [line.strip() for line in text.splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    duplicates = sorted({name for name in files if files.count(name) > 1})
    if duplicates:
        raise ValueError("Stage 1 duplicates coverage entries: " + ", ".join(duplicates))
    for name in files:
        path = pathlib.PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not name.endswith(".py"):
            raise ValueError("Stage 1 names a non-repository test path: " + name)
    return files


def publication_files(root: pathlib.Path = ROOT) -> list[str]:
    # Import only the existing workflow parser. Its replay entry point, which
    # provisions a checkout, is never called by this selection runner.
    import importlib.util
    spec = importlib.util.spec_from_file_location("stage1_publication_parser", ROOT / "tools/ci_test_replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Tag-time smoke is deliberately narrower. Keep R5 and the CI CPU lanes
    # on the full contract list, including carried-packet and native-input
    # guards that are not in stage1_files.txt.
    import yaml
    ci = yaml.safe_load((root / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    nightly = ci["jobs"]["publication_contracts"]
    script = "\n".join(step.get("run", "") for step in nightly["steps"])
    _marker, files = module.parse_test_job(script)
    return files


def native_files(root: pathlib.Path = ROOT, manifest: str = NATIVE_MANIFEST) -> dict[str, str]:
    """The explicit platform partition and each native artifact dependency."""
    path = pathlib.PurePosixPath(manifest)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("native partition must be inside the selected checkout: " + manifest)
    entries = {}
    for raw in (root / manifest).read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        filename, separator, reason = raw.partition("#")
        filename, reason = filename.strip(), reason.strip()
        path = pathlib.PurePosixPath(filename)
        if not separator or not reason:
            raise ValueError("native partition entry names no required artifact: " + filename)
        if path.is_absolute() or ".." in path.parts or not filename.endswith(".py"):
            raise ValueError("native partition names a non-repository test path: " + filename)
        if filename in entries:
            raise ValueError("native partition duplicates coverage entry: " + filename)
        entries[filename] = reason
    return entries


def selected_files(root: pathlib.Path = ROOT, manifest: str = MANIFEST,
                   native_manifest: str = NATIVE_MANIFEST, platform: str = "linux") -> list[str]:
    stage1 = listed_files(root, manifest)
    native = native_files(root, native_manifest)
    outside = set(native) - set(stage1)
    if outside:
        raise ValueError("native partition removes files that have no maintained Linux Stage 1 coverage: "
                         + ", ".join(sorted(outside)))
    if platform not in ("linux", "windows"):
        raise ValueError("unknown Stage 1 platform: " + platform)
    selected = stage1 if platform == "linux" else [name for name in stage1 if name not in native]
    return list(dict.fromkeys([*selected, *publication_files(root), *CONTRACT_FILES]))


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        split = argv.index("--")
        argv, passthrough = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    parser.add_argument("--manifest", default=MANIFEST, help="repository-relative release Stage 1 manifest")
    parser.add_argument("--native-manifest", default=NATIVE_MANIFEST,
                        help="annotated Stage 1 native dependency partition")
    parser.add_argument("--platform", choices=("linux", "windows"), default="linux", type=str.lower)
    parser.add_argument("--minimum", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        stage1 = listed_files(args.root, args.manifest)
        files = selected_files(args.root, args.manifest, args.native_manifest, args.platform)
        if len(stage1) < args.minimum:
            raise ValueError(f"Stage 1 lists {len(stage1)} files, fewer than the {args.minimum} this leg requires")
        missing = [name for name in files if not (args.root / name).is_file()]
        if missing:
            raise ValueError("Stage 1/publication coverage would run zero tests because files are missing: "
                             + ", ".join(missing))
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 2
    print(f"Stage 1: {len(stage1)} declared files; {len(files)} selected on {args.platform} "
          "with publication and CI controls", flush=True)
    environment = dict(os.environ)
    plugin = []
    known = pathlib.Path(args.root) / KNOWN_WINDOWS
    if args.platform == "windows" and known.is_file():
        count = len(stage1_select.known_failures(known))
        environment[stage1_select.KNOWN_VARIABLE] = str(known.resolve())
        plugin = ["-p", stage1_select.PLUGIN]
        print(f"Stage 1: {count} tests named in {KNOWN_WINDOWS} fail on Windows for the reason given there; they run "
              "and are reported as expected failures, and one that passes fails the run", flush=True)
    command = [sys.executable, "-m", "pytest", *plugin, *passthrough, *files]
    if len(subprocess.list2cmdline(command)) <= COMMAND_LINE_BUDGET:
        if plugin:
            return subprocess.call(command, cwd=args.root, env=environment)
        return subprocess.call(command, cwd=args.root)
    folders = sorted({str(pathlib.PurePosixPath(name).parent) for name in files})
    with tempfile.TemporaryDirectory(prefix="stage1-files-") as folder:
        listing = pathlib.Path(folder) / "stage1-files.txt"
        listing.write_text("".join(name + "\n" for name in files), encoding="utf-8")
        print(f"Stage 1: the {len(files)} selected paths are collected from {', '.join(folders)} through {listing} "
              f"(as arguments the command line would pass {COMMAND_LINE_BUDGET:,} characters)", flush=True)
        environment.update({stage1_select.LIST_VARIABLE: str(listing),
                            stage1_select.ROOT_VARIABLE: str(pathlib.Path(args.root).resolve())})
        return subprocess.call([sys.executable, "-m", "pytest", "-p", stage1_select.PLUGIN, *passthrough, *folders],
                               cwd=args.root, env=environment)

if __name__ == "__main__":
    raise SystemExit(main())
