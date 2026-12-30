"""The proof set of a release, once on its final wheel: every fast part on against off, and tiles against whole.

    python tools/battery/release_proof.py INPUTS.toml --out FOLDER [--gpuwm PATH] [--case mp8 ...] [--list]

:data:`CASES` is the table: one row a forecast, with the settings that make it that case and the parts its log has to
name.  Each row runs three times: whole, whole with every part switched off, and in tiles.  Every array of every history
file and of every checkpoint has to be equal, and what only one of two runs has is a difference (run_words.py).  A row with a restart in it is started once more, whole and
in tiles, stopped after its first checkpoint, and has to write the same words when it goes on from there.  A row with several window
counts runs in each of them, because a window is asked with its own size what the whole domain is asked with its.  The
set stops at the first run that fails, at the first log that does not name the parts of its row
(tools/battery/parts_ran.py), and at the first word that differs.  A row "as written" is
what the program derives for a user by itself: it has no parts to name, the set prints those it took, and leaves out the
switched-off run when there are none.  The output ends with the table of all of them.

INPUTS.toml says where the starts are, one table a row, the arguments its command takes::

    [mp8]
    args = ["parent/wrfout", "--parent-restart", "latest", "--child-config", "mp8.toml", "--ratio", "10",
            "--i-parent-start", "103", "--j-parent-start", "79", "--accept-parent-cadence", "--hours", "0.0166666667"]
    tiles = ["--tiles", "on"]

    [les-hrrr-mp18]                       # a row that names its window counts: one list each, the later option counts
    args = ["parent/wrfout", "--parent-restart", "latest", "--child-config", "les.toml", ...]
    tiles = {4 = ["--tiles", "on", "--child-config", "les-4.toml"], 6 = [...], 9 = [...]}

    [main]
    args = ["start/experiment.toml", "--prepared-root", "start", "--wps-namelist", "start/namelist.wps"]

Paths are read from the folder of INPUTS.toml.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parts_ran  # noqa: E402
from run_words import compare, digests  # noqa: E402

#: Every switch that sends a nest back to the ordinary kernels with the same words.
OFF = {"ARWEN_PLUS": "0", "GPUWM_LES_FAST": "0", "GPUWM_STORM_SCALE_FAST": "0", "GPUWM_STORM_NSSL": "0",
       "GPUWM_STORM_SHINHONG": "0", "GPUWM_DENSE_SCALAR_BANDS": "0"}

_MOIST = ("advection", "mixing", "slow tendencies", "acoustic step", "scalar transport", "RUC land")
_RUC = {"sf_surface_physics": 3, "sf_sfclay_physics": 5}


@dataclass(frozen=True)
class Case:
    name: str
    settings: dict          # the domain as the run resolved it (its last checkpoint) has these
    names: tuple[str, ...]  # what the record of the fast run names, on this domain
    door: str = "downscale"
    as_written: bool = False
    restart: bool = False   # stop in the middle and go on, whole and in the last of its window counts
    windows: tuple[int, ...] = ()   # the counts of tiles it runs in; () is one run in as many as the program takes

    @property
    def grid(self) -> str:
        return "d02" if self.door == "downscale" else "d01"

    def expected(self) -> list[str]:
        return [f"{self.grid} {name}" for name in self.names]


#: The large-eddy closure of an NSSL nest with km_opt = 2, as les_fast.selection_report names it.
_CLOSURE = ("HEAD", "WIND", "TKE_DIFFUSION", "BRICK", "MARCH")
_LES = ("scalar transport", "DIFF6_PACK", "MOMENTUM", "ROUTES", "SCALAR_STRESS", "SCALAR_TILE")
#: What a ten to one nest gets from a 1 km domain that `gpuwm domain --source hrrr` wrote.
_HRRR_NEST = {"bl_pbl_physics": 0, "km_opt": 2, "use_theta_m": 0, "relax_zone": 20, "v_mom_adv_order": 5,
              "v_sca_adv_order": 5, "zadvect_implicit": 1, "ra_physics": 0, "ra_lw_physics": 4, "ra_sw_physics": 4, **_RUC}

CASES = (
    Case("mp8", {"mp_physics": 8, "bl_pbl_physics": 5, "use_theta_m": 1, **_RUC}, _MOIST),
    Case("mp18", {"mp_physics": 18, "bl_pbl_physics": 5, "use_theta_m": 1, **_RUC}, _MOIST),
    Case("mp28", {"mp_physics": 28, "bl_pbl_physics": 5, "use_theta_m": 0, **_RUC},
         ("mixing", "acoustic step", "scalar transport", "longwave", "RUC land")),
    Case("les", {"mp_physics": 18, "bl_pbl_physics": 0, "km_opt": 2, "use_theta_m": 1, **_RUC},
         ("advection", "slow tendencies", "acoustic step", "scalar transport", "DIFF6_PACK", "MOMENTUM", "ROUTES",
          "SCALAR_STRESS", "SCALAR_TILE", *_CLOSURE), restart=True, windows=(6,)),
    Case("les-hrrr-mp18", {"mp_physics": 18, **_HRRR_NEST}, (*_LES, *_CLOSURE), restart=True, windows=(4, 9, 6)),
    Case("les-hrrr-mp8", {"mp_physics": 8, **_HRRR_NEST}, (*_LES, *_CLOSURE), restart=True, windows=(4, 9, 6)),
    # The nest `gpuwm downscale` derives at 250 m or finer from a parent that `gpuwm domain --source hrrr` wrote.
    Case("les-as-written", {"mp_physics": 28, "bl_pbl_physics": 0, "km_opt": 3, "v_mom_adv_order": 5,
                            "v_sca_adv_order": 5, "zadvect_implicit": 1, **_RUC}, (), as_written=True),
    # A 3 km main domain as `gpuwm domain --source hrrr` writes it.  Whether it ran on the storage plan for a whole main
    # domain (gpuwm.core.resident_main) is printed: "d01 whole-domain storage" among its parts, or not.
    Case("main", {"mp_physics": 28, "bl_pbl_physics": 5, **_RUC},
         ("mixing", "acoustic step", "scalar transport", "longwave", "RUC land"), door="go"),
)


class Stop(SystemExit):
    pass


def settings_of(folder: Path) -> dict:
    """The child's configuration as its last checkpoint holds it."""
    import numpy as np
    last = sorted(folder.rglob("gpuwmrst_d*.npz"))[-1]
    with np.load(last, allow_pickle=False) as z:
        header = json.loads(z["__gpuwm_restart_header__"].tobytes())
    found: dict = {}

    def walk(value):
        if isinstance(value, dict):
            for key, inner in value.items():
                if key in _KEYS and not isinstance(inner, (dict, list)):
                    found.setdefault(key, inner)
                walk(inner)
        elif isinstance(value, list):
            for inner in value:
                walk(inner)
    walk(header)
    return found


_KEYS = {key for case in CASES for key in case.settings}


DOORS = {"downscale": ("--render-products", "none", "--out"),
         "go": ("--products", "none", "--no-soundings", "--no-verify-visuals", "--run-stamp", "off", "--outdir")}


def _start(gpuwm: str, door: str, args: list[str], out: Path, off: dict, cwd: Path, log: Path) -> subprocess.Popen:
    """The switches of the caller's shell are not passed on."""
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("ARWEN_PLUS", "GPUWM_LES_", "GPUWM_STORM_", "GPUWM_DENSE_", "GPUWM_DYCORE_"))}
    env.update(off, GPUWM_HISTORY_COMPRESSION="none", GPUWM_RESTART_COMPRESS="0")
    with open(log, "wb") as sink:
        return subprocess.Popen([gpuwm, door, *args, *DOORS[door], str(out)],
                                stdout=sink, stderr=subprocess.STDOUT, env=env, cwd=cwd)


def forecast(gpuwm: str, door: str, args: list[str], out: Path, off: dict, cwd: Path,
             again: bool = False) -> tuple[Path, float]:
    """One forecast; its log beside its folder."""
    log, start = out.with_name(out.name + ("-restart.log" if again else ".log")), time.monotonic()
    if not again:
        shutil.rmtree(out, ignore_errors=True)
    code = _start(gpuwm, door, args, out, off, cwd, log).wait()
    if code:
        tail = [line for line in log.read_text(encoding="utf-8", errors="replace").splitlines() if line[:1] != "{"]
        raise Stop(f"{out.name}: gpuwm {door} ended with {code}: {' '.join(tail[-3:])[:600]} ({log})")
    return log, time.monotonic() - start


def from_the_middle(case: Case, args: list[str], folder: Path, gpuwm: str, cwd: Path) -> tuple[Path, float, str, Path]:
    """Start the run once more, stop it after its first checkpoint, and let it go on from there to the end.

    A run that reached its last frame has nothing left to go on with, so the one in ``folder`` cannot serve."""
    whole = len(list(folder.rglob("gpuwmrst_d*.npz")))
    if whole < 2:
        raise Stop(f"{folder.name}: one checkpoint, none in the middle of the run")
    half = folder.with_name(folder.name + "-stopped")
    shutil.rmtree(half, ignore_errors=True)
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        # A job a shell put in the background ignores the interrupt, and so would the forecast it starts: it could not be stopped.
        signal.signal(signal.SIGINT, signal.default_int_handler)
    run = _start(gpuwm, case.door, args, half, {}, cwd, half.with_name(half.name + ".log"))
    while run.poll() is None and not (half.is_dir() and any(half.rglob("gpuwmrst_d*.npz"))):
        time.sleep(0.01)
    if run.poll() is None:
        run.send_signal(signal.SIGINT)
    code, before = run.wait(), {p: p.stat().st_mtime_ns for p in half.rglob("gpuwmrst_d*.npz")}
    if not before or code == 0 or len(before) >= whole:
        raise Stop(f"{half.name}: " + ("reached its end before it could be stopped, take more --hours" if before
                                       else f"ended with {code} before its first checkpoint"))
    log, seconds = forecast(gpuwm, case.door, [*args, "--restart", "latest"], half, {}, cwd, again=True)
    if any(p.stat().st_mtime_ns != at for p, at in before.items()):
        raise Stop(f"{half.name}: began again from the start, not from {max(before).name}")
    return log, seconds, max(before).name, half


def arms(case: Case, inputs: dict) -> list[tuple[str, list[str], dict]]:
    """Whole, whole with every part off, and one run in tiles or one for each window count of the row."""
    tiles = inputs.get("tiles", ("--tiles", "on"))
    if case.windows:
        given = {str(key): [str(a) for a in value] for key, value in tiles.items()} if isinstance(tiles, dict) else {}
        lost = [str(count) for count in case.windows if str(count) not in given]
        if lost:
            raise Stop(f"{case.name}: tiles has no list for {', '.join(lost)} windows")
        pieces = [(f"tiles-{count}", given[str(count)], {}) for count in case.windows]
    else:
        pieces = [("tiles", [str(a) for a in tiles], {})]
    return [("on", ["--tiles", "off"], {}), ("off", ["--tiles", "off"], OFF), *pieces]


def prove(case: Case, inputs: dict, out: Path, gpuwm: str, cwd: Path, say=print) -> list[str]:
    """Run the row and return its lines of the table."""
    args, rows, whole = [str(a) for a in inputs["args"]], [], None
    runs = arms(case, inputs)       # the whole run with every part on comes first
    if case.restart:
        args += ["--keep-checkpoints", "0"]
    for arm, more, off in runs:
        if arm == "off" and case.as_written and not whole.names:
            rows.append(f"{case.name}, on against off: left out, this forecast takes the ordinary steps")
            say("  " + rows[-1])
            continue
        folder = out / f"{case.name}-{arm}"
        log, seconds = forecast(gpuwm, case.door, args + more, folder, off, cwd)
        ran = parts_ran.read(log if case.door == "downscale" else folder)
        say(f"{case.name} {arm}, {seconds:.0f} s: {parts_ran.words(ran)}")
        said, in_tiles = [], arm.startswith("tiles")
        if arm == "on":
            whole, has = ran, settings_of(folder)
            wrong = [f"{key} = {has.get(key, 0)!r}, not {value!r}" for key, value in case.settings.items()
                     if has.get(key, 0) != value]
            if wrong:
                raise Stop(f"{case.name}: the start is another case: {', '.join(wrong)}")
            if set(case.expected()) - ran.names:
                said = [f"does not name {', '.join(sorted(set(case.expected()) - ran.names))}"]
            elif not ran.finished or ran.tiled:
                said = ["did not run whole to its end"]
            rows.append(f"{case.name}: {parts_ran.words(ran)}")
        elif in_tiles and case.as_written and not whole.names | ran.names:
            said = [] if ran.finished and ran.tiled else ["did not run in tiles to its end"]
        else:
            said = parts_ran.judge(whole, ran, "parts" if arm == "off" else "tiles")
        if in_tiles and case.windows and ran.tiles != int(arm.rpartition("-")[2]):
            said = [*said, f"ran in {ran.tiles or 'no named count of'} windows"]
        if said:
            raise Stop(f"{case.name} {arm} proves nothing: {'; '.join(said)} ({log})")
        found = digests(folder)
        if case.restart and (arm == "on" or arm == runs[-1][0]):
            log, seconds, middle, half = from_the_middle(case, args + more, folder, gpuwm, cwd)
            again = parts_ran.read(log)
            said = parts_ran.judge(ran, again, "same") or ([] if again.tiled == ran.tiled else ["changed its tiles"])
            if said:
                raise Stop(f"{case.name} {arm} from {middle} proves nothing: {'; '.join(said)} ({log})")
            say(f"{case.name} {arm} from {middle}, {seconds:.0f} s")
            rows.append(compare(f"{case.name}, {arm.replace('-', ' ') if in_tiles else 'whole'} from the middle against "
                                "through", found, digests(half)))
            say("  " + rows[-1])
            shutil.rmtree(half)
        shutil.rmtree(folder)
        if arm == "on":
            first = found
        else:
            pair = "on against off" if arm == "off" else f"whole against {arm.replace('-', ' ')}"
            rows.append(compare(f"{case.name}, {pair}", first, found))
            say("  " + rows[-1])
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", type=Path, nargs="?")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--gpuwm", default=shutil.which("gpuwm") or "gpuwm")
    parser.add_argument("--case", action="append", choices=[case.name for case in CASES])
    parser.add_argument("--list", action="store_true", help="print the table and stop")
    args = parser.parse_args(argv)
    if args.list:
        for case in CASES:
            print(f"{case.name}: {', '.join(f'{k} = {v}' for k, v in case.settings.items())}; "
                  + (f"names {', '.join(case.names)}" if case.names else "as the program writes it")
                  + (f"; in {', '.join(map(str, case.windows))} windows" if case.windows else "")
                  + ("; with a restart in the middle" if case.restart else ""))
        return 0
    if args.inputs is None or args.out is None:
        parser.error("INPUTS.toml and --out")
    table = tomllib.loads(args.inputs.read_text(encoding="utf-8"))
    todo = [case for case in CASES if not args.case or case.name in args.case]
    missing = [case.name for case in todo if case.name not in table]
    if missing:
        parser.error(f"{args.inputs} has no table for {', '.join(missing)}")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in todo:
        rows += prove(case, table[case.name], args.out.resolve(), args.gpuwm, args.inputs.resolve().parent)
    print("\n".join(["", *rows, f"PROVEN: {', '.join(case.name for case in todo)}"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
