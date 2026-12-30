"""The step records of the default suites, which come with the program (tilestream/step_records).

    python -m tilestream.packed_records --check          # name every default suite without a valid record; no card
    python -m tilestream.packed_records                  # make each missing or old one; a card, about 30 s a suite
    python -m tilestream.packed_records --add FILE ..    # and the suites of these experiment files or records of a run
    python -m tilestream.packed_records --list           # the default suites

THE BREAKAGE THIS PREVENTS
--------------------------
A run in tiles without a record moves every field in every step: 401 ms a step against 35 whole was measured for one
nest.  A run records its suite where that pays, but a short one does not, and every first run waits for it.

Which form of a kernel runs depends on the card's generation and compiler (gpuwm/core/storm_platform.py).  Each suite is
recorded twice on the card at hand, with every fast part that a card can open and with none, and a list leaves out only
what neither touches: such a record holds for every card, and --check asks for each generation by name.

The default suites are asked from ``gpuwm domain`` itself, main domains and nests at the spacings where its defaults
change, and from ``gpuwm downscale`` for the child of each of its 3 km domains, so a changed default is red here until
its record is made.  A record holds the configuration it was made of:
--check also names those in the folder that another version of the engine made, and a plain call makes them anew.  Any
change under gpuwm/core makes them old, so they are made once, after the last join.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from pathlib import Path

#: The grids: one main domain where the defaults change with the spacing, then nests down to large-eddy spacing.
LADDERS = (("--root-dx", "12"), ("--root-dx", "4"), ("--root-dx", "3"), ("--root-dx", "1"),
           ("--root-dx", "12", "--chain", "4,3"), ("--root-dx", "3", "--chain", "3,5"))
#: The default physics, and the same with the other two storm schemes.
SCHEMES = (None, "thompson-mp8", "nssl2-mp18")
#: Sources whose defaults differ, with a cycle each has.
SOURCES = (("gfs", "2026-06-01T12"), ("hrrr", "2026-06-01T12"), ("era5", "2024-05-21T12"))
CLOCKS = ("auto", "fixed")
#: What ``gpuwm downscale`` makes of a main domain: the ratio (from 3 km a storm nest and a large-eddy nest; every other
#: ratio on the same side of 250 m has the same suite) and what is asked beside it.
CHILDREN = tuple((ratio, own) for ratio in (3, 30) for own in ({}, {"enable_severe_diagnostics": True}))


def _wizard(folder, *words):
    """The configurations that ``gpuwm domain`` writes for ``words``."""
    from gpuwm import cli
    from tilestream import step_record

    path, said = Path(folder) / "suite.toml", io.StringIO()
    path.unlink(missing_ok=True)
    with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
        cli.main(["domain", "--vram-gib", "31", "--point", "37,-92", "--hours", "6", *words, "--out", str(path)])
    if not path.exists():        # a check that cannot decide for every card of the size ends with 2 and leaves the file
        raise RuntimeError(f"gpuwm domain {' '.join(words)}: {said.getvalue().strip()[-400:]}")
    with contextlib.redirect_stderr(said):
        return step_record.configs(path)


def _asked(words):
    """``[(suite, name, configuration, the steps its run settles on)]`` of one call of the wizard, and of the children
    that ``gpuwm downscale`` makes of its 3 km domain."""
    from tilestream import step_record

    with tempfile.TemporaryDirectory(prefix="gpuwm-suites-") as folder:
        found, name = _wizard(folder, *words), " ".join(words)
        rows = [(_which(cfg), f"{name}, d{cfg.grid_id:02d}", cfg, step_record.held()) for cfg in found]
    if len(found) == 1 and float(found[0].dx) == 3000.0:
        for (ratio, own), cfg in zip(CHILDREN, _children(found[0])):
            step_record.hold((None, ()))        # a child settles for itself, in a process of its own
            rows.append((_which(cfg, "child"), f"downscale --ratio {ratio}{' --severe-diagnostics' if own else ''} of {name}", cfg, step_record.held()))
    return rows


def _children(parent):
    """The configurations that ``gpuwm downscale`` derives from the run of ``parent``, as its door does (tests/test_packed_records.py)."""
    from gpuwm import downscale
    from gpuwm.config import RunConfig
    from gpuwm.domain_wizard import DEFAULT_LES_BELOW_M

    given = {f.name: getattr(parent, f.name) for f in dataclasses.fields(parent)}
    for ratio, own in CHILDREN:
        suite, _, _ = downscale.child_physics_config(given, child_dx_m=parent.dx / ratio, requested=None, les_below_m=DEFAULT_LES_BELOW_M)
        yield RunConfig(**downscale._derive_child_run_config(
            {**suite, **own}, parent={"dx": parent.dx, "dy": parent.dy}, ratio=ratio, child_nx=60 * ratio, child_ny=60 * ratio,
            run_seconds=3600.0, output_interval_s=900.0, clock_seconds=(60.0, 900.0)))


@contextlib.contextmanager
def _as(role, cfg):
    """This process as the door of a run of ``cfg`` in this ``role`` leaves it: the child of ``gpuwm downscale`` settles
    which fused steps it takes for itself, and it launches other forms of some steps than a main domain."""
    from gpuwm.core import arwen_plus

    if role != "child":
        yield
        return
    with arwen_plus.offline_child_scope():
        arwen_plus.settle_child(cfg)
        yield


def _which(cfg, role=None):
    """The suite with the steps this process holds, and whether it is a main domain's, a nest's or a downscale child's:
    they launch other forms of some steps."""
    from tilestream import step_record

    with _as(role, cfg):
        return step_record._digest(step_record.suite_key(cfg)), step_record.role(cfg)


def _row(which, cfg):
    """The record of this suite that came with the program, whatever cards it is for, or None."""
    from tilestream import step_record

    with _as(which[1], cfg):
        return step_record._in_folder(step_record.PACKED, cfg, which[0], anywhere=True)[0]


def defaults(jobs=1):
    """``{suite: (name, configuration, the steps its run settles on)}`` of every default suite, each once."""
    calls = [[*ladder, "--source", source, "--cycle", cycle, "--clock", clock,
              *(["--physics-choices", json.dumps({"microphysics": scheme})] if scheme else [])]
             for ladder in LADDERS for scheme in SCHEMES for source, cycle in SOURCES for clock in CLOCKS]
    found = {}
    if jobs > 1:
        import multiprocessing
        with multiprocessing.get_context("spawn").Pool(jobs) as pool:
            rows = pool.map(_asked, calls, chunksize=4)
    else:
        rows = map(_asked, calls)
    for which, *suite in (row for call in rows for row in call):
        found.setdefault(which, tuple(suite))
    return found


def _rebuilt(row):
    """The configuration that a record was made of, and the roles it was made for.  This process holds the steps of its
    run from here on."""
    from gpuwm.config import RunConfig
    from tilestream import step_record

    step_record.hold(row["held"])

    known = {f.name for f in dataclasses.fields(RunConfig)}
    cfg = RunConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in row["config"].items() if k in known})
    return cfg, sorted({form.split(",")[0] for form in row["forms"]})


def cards():
    """``{"RTX 40 13.4.92": "cuda 89/13.4.92", ..}``: every generation and compiler the engine has fast parts for, and one it does not know."""
    from gpuwm.core.storm_platform import AUDITED_PLATFORMS

    names = {"120": "RTX 50", "89": "RTX 40", "86": "RTX 30"}
    return {**{f"{names.get(sm, sm)} with NVRTC {build}": f"cuda {sm}/{build}" for sm, build in AUDITED_PLATFORMS},
            "any other card": "cuda other/other"}


def state(suites):
    """``(missing, stale)``: ``{suite: (name, configuration, held steps, the cards without a valid record)}``, and the
    files of the folder that no run can use."""
    from tilestream import step_record

    missing = {}
    for which, (name, cfg, steps) in suites.items():
        row = _row(which, cfg)
        with _as(which[1], cfg):
            without = [card for card, form in cards().items() if row is None or not step_record.serves(row, cfg, form)]
        if without:
            missing[which] = (name, cfg, steps, without)
    stale = {}
    for path in sorted(step_record.PACKED.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        cfg, roles = _rebuilt(row)
        for role in roles:
            which = _which(cfg, role)
            if which not in suites and _row(which, cfg) is None:
                stale[path, role] = (row["name"], cfg, row["held"], which)
    return missing, stale


def _declare(half, platform=None):
    """This process records as a card that opens every fast part, or as one that opens none (or as ``platform``)."""
    import cupy as cp
    from gpuwm.core import preflight
    from gpuwm.core.storm_platform import AUDITED_PLATFORMS
    from tilestream import step_record

    platform = platform or (("89", "none"), max(AUDITED_PLATFORMS, key=lambda one: len(AUDITED_PLATFORMS[one])))[half == step_record.EVERY_CARD[0]]
    real = preflight.live_device_local_memory_profile()
    if real is None or real.backend != "cuda":
        raise SystemExit("the records of the program are made on an NVIDIA card")
    preflight._LIVE_DEVICE_PROFILE[:] = [dataclasses.replace(real, compile_platform=platform)]
    step_record._declared = half

    class Declared(cp.cuda.Device):
        """The card asked for without a number: the engine's question which launches to take.  A compiler names the card."""

        def __init__(self, device=None):
            super().__init__(*(() if device is None else (device,)))
            self.named = device is not None

        @property
        def compute_capability(self):
            return super().compute_capability if self.named else platform[0]

    cp.cuda.Device = Declared


def make(half, todo, until):
    """Record each ``(name, configuration, held steps, role)`` for one half of the cards.  0 made, 1 some failed, 3 time was up."""
    from tilestream import step_record

    _declare(half)
    red = 0
    for number, (name, cfg, steps, role) in enumerate(todo, 1):
        if until and time.time() > until:
            print(f"{len(todo) - number + 1} still to make with {half}: the same call goes on", flush=True)
            return 3
        at = time.monotonic()
        step_record.hold(steps)
        try:
            with _as(role, cfg):
                row = {**step_record.record(cfg, say=lambda *a, **k: None), "name": name}
            if row.get("ordinary"):
                raise RuntimeError("its steps ran ordinary kernels where a forecast takes the fused ones: " + "; ".join(row["ordinary"]))
            print(f"{number}/{len(todo)} {step_record.save(row, step_record.PACKED).name} {time.monotonic() - at:.0f} s  {half}: {name}", flush=True)
        except Exception as error:  # noqa: BLE001 - the others are made; the end is red
            red = 1
            print(f"{number}/{len(todo)} RED {type(error).__name__}: {str(error)[:300]}  {half}: {name}", flush=True)
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
    return red


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="name what is missing or old and make nothing")
    parser.add_argument("--list", action="store_true", help="print the default suites")
    parser.add_argument("--add", nargs="+", default=[], metavar="FILE", help="experiment files ([NAME=]FILE), or records that a run made for itself, whose suites are packed too")
    parser.add_argument("--minutes", type=float, default=0.0, help="begin no more records after so long; a second call goes on (0: all)")
    parser.add_argument("--jobs", type=int, default=4, help="processes that ask gpuwm domain (4)")
    parser.add_argument("--part", default="1/1", metavar="K/N", help="one of N shares of the suites, for N computers at once: copy their records into one folder, then --check")
    parser.add_argument("--make", nargs=2, help=argparse.SUPPRESS)      # one half of the cards, a process of its own
    args = parser.parse_args(argv)
    # A forecast's own modes, whatever this shell has set; and no other computer is asked.
    for name in [name for name in os.environ if name.startswith("ARWEN_PLUS")]:
        del os.environ[name]
    os.environ.update(GPUWM_FAST_DEFAULTS="1", GPUWM_NUMERICS="fast", GPUWM_OFFLINE="1")
    from tilestream import step_record

    if args.make:
        with open(args.make[1], "rb") as file:
            return make(args.make[0], *pickle.load(file))
    began, suites = time.time(), defaults(args.jobs)
    for file in args.add:
        name, _, path = file.rpartition("=")        # NAME=FILE gives it a name
        found = [_rebuilt(json.loads(Path(path).read_text()))] if path.endswith(".json") else [(cfg, (None,)) for cfg in step_record.configs(path)]
        for cfg, role in ((cfg, role) for cfg, roles in found for role in roles):
            suites.setdefault(_which(cfg, role), (f"{name or Path(path).name}, d{cfg.grid_id:02d}", cfg, step_record.held()))
    share, shares = map(int, args.part.split("/"))
    if not 1 <= share <= shares:
        parser.error("--part takes K/N with K from 1 to N")
    # By the key, so that a second call, which finds some of them made, has the same share.
    suites = {which: suite for which, suite in suites.items() if int(which[0][:8], 16) % shares == share - 1}
    if args.list:
        for (key, role), (name, *_) in suites.items():
            print(key[:20], role, name)
        return 0
    missing, stale = state(suites)
    if shares > 1:          # the records of the other shares are not old ones
        stale = {}
    if args.check:
        for name, _, _, without in missing.values():
            print("NO RECORD", name, "| for", "every card" if len(without) == len(cards()) else ", ".join(without))
        for (path, _), (name, *_) in stale.items():
            print("OLD RECORD", path.name, name)
        for card in cards():
            print(f"{len(suites) - sum(card in without for *_, without in missing.values())} of {len(suites)} records found on {card}")
        print(f"{'RED' if missing or stale else 'GREEN'}: {len(suites)} default suites, {len(missing)} without a record for every card; "
              f"{len(stale)} old records of other suites; {time.time() - began:.0f} s")
        return 1 if missing or stale else 0
    step_record.PACKED.mkdir(exist_ok=True)
    until = began + 60 * args.minutes if args.minutes else 0.0
    code = 0
    for half in step_record.EVERY_CARD:
        todo = []
        for (key, role), (name, cfg, steps) in [*((which, suite[:3]) for which, suite in missing.items()),
                                                *((which, suite) for *suite, which in stale.values())]:
            row = _row((key, role), cfg)
            if row is None or f"{role}, {half}" not in row["forms"]:
                todo.append((name, cfg, steps, role))
        if todo:
            with tempfile.TemporaryDirectory(prefix="gpuwm-suites-") as folder:
                (Path(folder) / "todo").write_bytes(pickle.dumps((todo, until)))
                done = subprocess.run([sys.executable, "-m", "tilestream.packed_records", "--make", half, str(Path(folder) / "todo")]).returncode
            if done == 3:
                return 3
            code = code or done
    for (path, _), (*_, (key, _)) in stale.items():        # made anew under another name: the old file serves no run any more
        if path.name[:20] != key[:20]:
            path.unlink(missing_ok=True)
    left = len(state(suites)[0])
    print(f"{'RED' if code or left else 'GREEN'}: {len(suites) - left} of {len(suites)} suites have a record for every card; {(time.time() - began) / 60:.1f} minutes")
    return 1 if code or left else 0


if __name__ == "__main__":
    raise SystemExit(main())
