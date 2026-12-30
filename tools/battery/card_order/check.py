"""Every window of a run in tiles reads what was written for it: ``python -m tools.battery.card_order.check``.

A run in tiles steps two windows at once, each on its own stream.  Small tables are kept for the whole card, the pool
hands memory from one window to the next, and rows of a ring go from stream to stream.  Where an event or a wait is
missing, a window reads a table before it is there, once in many runs, and the forecast is wrong without a message.
The words of one run cannot show that; the order of its driver calls can.

Once a release: this builds the recorder, tries it on launches with known faults, then runs each suite (suites.py) for
a few steps and reads its record (reader.py).  It exits 1, naming file, function and store, when

- a store is filled on one stream and read on another with nothing between, or with only a stop of the host that is
  there for another purpose;
- a block is given on, written over or read while another stream may use it;
- a suite reports a graph recording that CUDA refused, does not finish, or makes a value that is not finite;
- the recorder misses one of the known faults, or a driver call that touches card memory is not in the record.

It needs a CUDA card with 9 GB free, a C++ compiler, and the CUPTI library and headers of the card's CUDA version: a
toolkit under ``--toolkit``, or the packages nvidia-cuda-cupti, nvidia-cuda-runtime and nvidia-cuda-crt.  Not part of
any wheel.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFUSED = re.compile(r"graph capture refused|cudaErrorStreamCapture\w*")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"card_order_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


reader = _load("reader")


def _assigned(path, name):
    """A literal of a file that must not be imported here (it opens the card)."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise LookupError(f"{path} has no {name}")


def suites():
    named = _load("suites")
    return [(name, False) for name in named.SUITES] + [(name, True) for name in named.RESTARTED]


def _places(toolkit):
    site = Path(sysconfig.get_paths()["purelib"])
    roots = [Path(toolkit)] if toolkit else [*sorted((site / "nvidia").glob("cu*")), Path("/usr/local/cuda")]
    include = [path for root in roots for path in (root / "include", root / "extras/CUPTI/include") if path.is_dir()]
    library = [path for root in roots for path in (root / "lib", root / "lib64", root / "extras/CUPTI/lib64")
               if any(path.glob("libcupti.so*"))]
    return include, library


def build(folder, toolkit=None):
    """The recorder, compiled for this card's driver; its path."""
    include, library = _places(toolkit)
    if not library or not any((path / "cupti.h").is_file() for path in include):
        raise SystemExit("CUPTI was not found: give --toolkit, or install nvidia-cuda-cupti, nvidia-cuda-runtime and "
                         "nvidia-cuda-crt in this environment")
    cupti = sorted(library[0].glob("libcupti.so*"))[0]
    driver = next((path for path in ("/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/lib64/libcuda.so.1",
                                     "/usr/lib/wsl/lib/libcuda.so.1") if os.path.exists(path)), "-lcuda")
    out = Path(folder) / "librecorder.so"
    subprocess.run([os.environ.get("CXX", "g++"), "-O2", "-shared", "-fPIC", "-std=c++17",
                    *(f"-I{path}" for path in include), str(HERE / "recorder.cpp"), "-o", str(out), str(cupti), driver,
                    f"-Wl,-rpath,{cupti.parent}"], check=True)
    return out


def exceptions(path=HERE / "exceptions.txt"):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            key, _, reason = line.partition(" -- ")
            if not reason.strip():
                raise SystemExit(f"{path.name}: {key} gives no reason")
            rows[key.strip()] = reason.strip()
    return rows


def judge(result, allowed, used):
    """What is wrong with one record: a list of sentences."""
    wrong = [f"the driver call {row} touches card memory and is not in the record" for row in result.unseen]
    for found in result.findings:
        if found.key() in allowed:
            used.add(found.key())
            continue
        first, second = (f"{what} on {stream}, {reader.where(place)}"
                         for what, stream, place in (found.first, found.second))
        wrong.append(f"{found.kind}: {reader.FINDINGS[found.kind]}\n"
                     f"      block of {found.block.size} bytes made at {' < '.join(found.stack[:3])}\n"
                     f"      store: {', '.join(found.stores) or 'none'}\n"
                     f"      first {first}; then {second}; {found.times} times in {len(found.places)} places\n"
                     f"      exception key: {found.key()}")
    for store in result.stores:
        if store.order in (reader.OTHER_STOP, reader.NONE):
            if f"store {store.name}" in allowed:
                used.add(f"store {store.name}")
                continue
            wrong.append(f"store {store.name}, made at {store.made_at}: filled by {store.filled_by} on "
                         f"{store.filled_on}, {reader.where(store.filled_at)}; read by {store.read_by} on {store.read_on}, "
                         f"{reader.where(store.read_at)}; order between the two: {store.order}")
    return wrong


def _child(script, arguments, record, library, log, timeout):
    environment = {**os.environ, "CARD_ORDER_RECORD": str(record), "CARD_ORDER_RECORDER": str(library),
                   "PYTHONPATH": os.pathsep.join([str(ROOT), str(HERE), os.environ.get("PYTHONPATH", "")])}
    with open(log, "w", encoding="utf-8") as out:
        try:
            return subprocess.run([sys.executable, str(HERE / script), *arguments], env=environment, cwd=ROOT,
                                  stdout=out, stderr=subprocess.STDOUT, timeout=timeout, check=False).returncode
        except subprocess.TimeoutExpired:
            return f"no end after {timeout} s"


def self_check(library, folder, timeout):
    """The recorder and the reader on launches with known answers."""
    record, log = folder / "known", folder / "known.log"
    answer = _child("known_faults.py", [], record, library, log, timeout)
    if answer:
        return [f"known_faults.py ended with {answer}; see {log}"]
    result, wrong = reader.read(record), []
    for name, kinds in _assigned(HERE / "known_faults.py", "EXPECTED").items():
        got = {found.kind for found in result.findings
               if any(row == name or row.rsplit(":", 1)[-1] == name for row in found.stack)}
        if got != set(kinds):
            wrong.append(f"known fault {name}: expected {sorted(kinds) or 'nothing'}, read {sorted(got) or 'nothing'}")
    orders = {store.name.rsplit(".", 1)[-1]: store.order for store in result.stores}
    for name, order in _assigned(HERE / "known_faults.py", "EXPECTED_ORDERS").items():
        if orders.get(name) != order:
            wrong.append(f"known store {name}: expected order {order!r}, read {orders.get(name)!r}")
    return wrong + [f"unrecorded driver call: {row}" for row in result.unseen]


def one(name, restart, library, folder, options, allowed, used):
    label = f"{name} from a checkpoint" if restart else name
    record, log = folder / label.replace(" ", "-"), folder / f"{label.replace(' ', '-')}.log"
    shared = ["--steps", str(options.steps), "--shape", options.shape, "--levels", str(options.levels),
              *(part for row in options.replace for part in ("--replace", row))]
    start, wrong = time.monotonic(), []
    if restart:
        checkpoint, saving = folder / f"{name}.npz", folder / "saving"
        answer = _child("suites.py", [name, *shared, "--save", str(checkpoint)], saving, library, log, options.timeout)
        shutil.rmtree(saving, ignore_errors=True)
        if answer:
            return label, [f"writing the checkpoint ended with {answer}; see {log}"], None, 0.0
        shared += ["--load", str(checkpoint)]
    answer = _child("suites.py", [name, *shared], record, library, log, options.timeout)
    if answer:
        wrong.append(f"the run ended with {answer}; see {log}")
    refused = sorted(set(REFUSED.findall(log.read_text(encoding="utf-8", errors="replace"))))
    if refused:
        wrong.append(f"a graph recording was refused ({', '.join(refused)}); see {log}")
    result = None
    if (record / "blocks.json").is_file():
        result = reader.read(record)
        wrong += judge(result, allowed, used)
        if not options.keep:
            shutil.rmtree(record, ignore_errors=True)
    elif not answer:
        wrong.append("the run left no record")
    return label, wrong, result, time.monotonic() - start


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", nargs="*", help="suites of suites.py or templates of the physics registry, a name "
                                                 "with + also from a checkpoint; default: every suite of suites.py")
    parser.add_argument("--work", help="folder for the recorder, the logs and the records (default: a temporary one)")
    parser.add_argument("--toolkit", help="a CUDA toolkit with CUPTI")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--shape", default="120,96,36")
    parser.add_argument("--levels", type=int, default=49)
    parser.add_argument("--timeout", type=int, default=600, help="seconds one run may take")
    parser.add_argument("--keep", action="store_true", help="keep the records, some 100 MB a suite")
    parser.add_argument("--stores", action="store_true", help="also list the stores that were read in order")
    parser.add_argument("--replace", action="append", default=[], metavar="MODULE=FILE",
                        help="run with another file for one module, to see a known fault found")
    parser.add_argument("--known-faults-only", action="store_true")
    options = parser.parse_args(argv)
    folder = Path(options.work or tempfile.mkdtemp(prefix="card-order-")).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    allowed, used, bad = exceptions(), set(), 0
    library = build(folder, options.toolkit)
    wrong = self_check(library, folder, options.timeout)
    print("known faults:", "\n    ".join(["NOT AS EXPECTED", *wrong]) if wrong else "found, and nothing else", flush=True)
    if wrong or options.known_faults_only:
        return bool(wrong)
    everything = suites()
    chosen = ([(name.rstrip("+"), restart) for name in options.suite for restart in ((False, True) if name.endswith("+")
              else (False,))] or everything)
    for name, restart in chosen:
        label, wrong, result, seconds = one(name, restart, library, folder, options, allowed, used)
        bad += bool(wrong)
        crossing = [store for store in result.stores if store.order] if result else []
        print(f"{'FAILED' if wrong else 'passed'}  {label}: {len(crossing)} stores read on another stream than the one "
              f"that filled them, {seconds:.0f} s", flush=True)
        for row in wrong:
            print(f"    {row}", flush=True)
        for store in crossing if options.stores else ():
            print(f"    {store.order}: {store.name}; filled {reader.where(store.filled_at)}, read "
                  f"{reader.where(store.read_at)} by {store.read_by}", flush=True)
    if not options.suite and not bad:
        for key in sorted(set(allowed) - used):
            print(f"exceptions.txt: no suite needs this row any more: {key}")
    print(f"card order: {len(chosen) - bad} of {len(chosen)} runs passed; logs in {folder}")
    return bool(bad)


if __name__ == "__main__":
    raise SystemExit(main())
