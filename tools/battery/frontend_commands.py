"""The commands of a front end, run for real in their order, on a short case of one's own.

    python tools/battery/frontend_commands.py COMMANDS --met-em FOLDER --geog FOLDER --out FOLDER
        [--gpuwm PATH] [--case NAME ...] [--no-card] [--downloads] [--tiles-gib N] [--seconds N] [--keep] [--list]

The breakage it catches: a front end starts this program with its own mix of flags, one command after the other, each
reading what the one before left behind (a strip, a plan, a checkpoint).  Tests start one door at a time with files of
their own, so a flag that no longer goes with another, or a file with another name, was found by the front end's users.

COMMANDS holds one folder a case, and in it one numbered folder a command: ``command.sh`` with the full command line, and
beside it the settings files it reads.  A comment line in ``command.sh`` says where each file belongs
(``# /data/run/x.toml: the file x.toml in this folder``).  /data/run is the project, /data/WPS_GEOG the geography.

What is changed in a command, and nothing else:

* the two folders, and the dates: the case's own, with the whole forecast shortened to :data:`MINUTES` and every time in
  a command shortened alike (a start three hours in becomes a start six minutes in);
* history and checkpoints come as often as that needs, and files of a parent are named as they really came out;
* a number of levels in a namelist is the one of the met_em files.

--met-em  one folder a grid, each with its ``namelist.wps`` and its ``met_em.d01.*``; a case takes the folder whose grid is its own
--no-card only the commands that start no forecast and read none
--downloads only the commands that download, and what goes on with their files: from an empty home folder, over a small area.
          Without it they are left out. With --no-card too, only the part of them that needs no card.
--tiles-gib what a forecast in tiles may hold of a card that others use too; by itself it takes what is free
--seconds starts no further command after this long; the next call goes on from there
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from every_door import set_namelist, set_toml  # noqa: E402
from run_words import Differs, compare, digests  # noqa: E402

#: The whole forecast, its checkpoints and its history, in minutes; and what one hour of the front end's times becomes.
MINUTES, RESTART, HISTORY, SHORTER = 12, 6, 3, 30
#: The nests that follow a storm: their times are five times shorter, and they start this long after the run they lie in.
STORM, STORM_AFTER, STORM_MINUTES = 5, 3, 18
FIRST = ("main-3km", "main-highres-1km", "main-3km-legacy-rrtmg", "main-tiles-3km", "nested-9km-3km-delayed", "storm-nests-333m-111m")
#: The run that the storm nests lie in, and the command that starts it.
BASE = ("main-highres-1km-with-storm-nests", "run")
DATE = re.compile(r"(\d{4})-(\d\d)-(\d\d)_(\d\d)[_:](\d\d)[_:](\d\d)")
KEEP_ALL = {"GPUWM_KEEP_CHECKPOINTS": "9"}   # a run is carried on from its middle, and by itself it keeps only its newest checkpoint
NO_CARD = ("help", "import-namelist", "check", "domain", "fetch-geog", "physics-catalog", "doctor")
#: Commands that end with another number than 0 as they should: a domain that does not fit the card in one piece.
ENDS = {("main-tiles-3km", "check"): (1, 2), ("main-tiles-highres-1km", "check"): (1, 2)}


def when(text) -> datetime | None:
    found = DATE.search(str(text))
    return datetime(*map(int, found.groups())) if found else None


def wps_grid(text: str) -> tuple:
    value = {k.lower(): v.strip(" ,'\"") for k, v in re.findall(r"(?m)^\s*(\w+)\s*=\s*(.*?)\s*$", text)}
    return tuple(float(value[k].split(",")[0]) for k in ("e_we", "e_sn", "dx", "ref_lat", "ref_lon"))


class Case:
    """One case: its folder, its met_em files, and how its times become ours."""

    def __init__(self, name, args):
        self.name, self.args, self.source = name, args, args.commands / name
        self.home = args.out / name / "run"
        self.storm = name.startswith("storm-nests")
        self.steps = sorted(p.parent for p in self.source.glob("*/command.sh"))
        self.met = self.start = None
        self.forcing = 3600
        wps = next(iter(sorted((args.commands / BASE[0] if self.storm else self.source).glob("*/check.namelist.wps"))), None)
        if wps is not None:
            grid = wps_grid(wps.read_text())
            for folder in sorted(p.parent for p in args.met_em.glob("*/namelist.wps")):
                if wps_grid((folder / "namelist.wps").read_text()) == grid:
                    self.met = folder
                    self.start = when(min(p.name for p in folder.glob("met_em.d01.*")))
        if self.start is None:
            self.start = datetime.strptime(args.cycle, "%Y-%m-%dT%H")
        # Its own first moment: the start of its run, or for a storm nest the first file it reads.
        dates = [m.group(0) for step in self.steps for m in DATE.finditer((step / "command.sh").read_text())]
        clock = [m.group(0) for f in sorted(self.source.glob("*/*.wps")) for m in DATE.finditer(f.read_text())]
        self.anchor = min(map(when, dates if self.storm else clock or dates), default=None)
        self.shift = (0.0, 0.0)

    def time(self, moment: datetime) -> datetime:
        if self.storm:
            return self.start + timedelta(minutes=STORM_AFTER) + (moment - self.anchor) / STORM
        return self.start + (moment - self.anchor) / SHORTER

    def path(self, text: str) -> str:
        return text.replace("/data/run", str(self.home)).replace("/data/WPS_GEOG", str(self.args.geog))


def command_of(step: Path):
    """``(folder, {name: value}, [arguments], {place: file of this step})`` of one ``command.sh``."""
    text = (step / "command.sh").read_text().replace("\\\n", " ")
    files = {m[1]: step / m[2] for m in re.finditer(r"(?m)^# (/\S+): the file (\S+) in this folder", text)}
    folder, env, line = "/data/run", {}, []
    for row in text.splitlines():
        if row.startswith("cd "):
            folder = row[3:].strip()
        elif row.startswith("export "):
            key, _, value = row[7:].partition("=")
            env[key] = shlex.split(value)[0] if value else ""
        elif row.strip() and not row.startswith("#"):
            line = shlex.split(row)
    return folder, env, line, files


def kind_of(line: list[str]) -> str:
    return "help" if "--help" in line else "plan" if line[1] == "downscale" and "--dry-run" in line else line[1]


def loads(line: list[str]) -> bool:
    return kind_of(line) in ("fetch", "go") or kind_of(line) == "fetch-geog" and "--list" not in line


def needs_loads(case, step) -> bool:
    """A start from files that another command of the case has to load first: ``go`` the analyses, ``fetch --prefetch`` a nest's fine ground."""
    kind = kind_of(command_of(step)[2])
    if case.args.downloads or kind not in ("sim", "downscale"):
        return False
    home = case.args.commands / BASE[0] if case.storm else case.source
    ground = any("--prefetch" in p.read_text() for p in home.glob("*/command.sh"))
    here = Path(os.environ.get("HOME", "/")) / ".cache/gpuwm/highres-cache/copernicus_dem_glo30"
    return kind == "sim" or ground and not here.is_dir()


def smaller(name: str, text: str) -> str:
    """The same settings over a small area, for the commands that download."""
    if name.endswith(".toml"):
        return re.sub(r"(?m)^(n[xy]) = (\d+)$", lambda m: f"{m[1]} = {min(60, int(m[2]))}", text)
    if name.endswith(".wps"):
        return re.sub(r"(?m)^(\s*e_(?:we|sn)\s*=\s*)(\d+)", lambda m: f"{m[1]}{min(61, int(m[2]))}", text)
    if name.endswith(".geojson"):
        shape = json.loads(text)
        ring = shape["geometry"]["coordinates"][0]
        x, y = (sum(p[k] for p in ring[:-1]) / len(ring[:-1]) for k in (0, 1))
        half = min(1.0, max(p[0] for p in ring) - x)
        shape["geometry"]["coordinates"] = [[[x + a * half, y + b * half] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]]
        return json.dumps(shape)
    return text


def own_namelist(text: str, case: Case, storm_base=False) -> str:
    import netCDF4
    minutes = STORM_MINUTES if storm_base else MINUTES
    start, end = case.start, case.start + timedelta(minutes=minutes)
    with netCDF4.Dataset(sorted(case.met.glob("met_em.d01.*"))[0]) as f:
        levels = {"num_metgrid_levels": len(f.dimensions["num_metgrid_levels"]),
                  "num_metgrid_soil_levels": len([n for n in f.variables if re.fullmatch(r"ST\d{6}", n)]) or len(f.dimensions["num_st_layers"])}
    clock = {f"{word}_{part}": getattr(t, part) for word, t in (("start", start), ("end", end)) for part in ("year", "month", "day", "hour", "minute", "second")}
    text = set_namelist(text, "time_control", run_days=0, run_hours=0, run_minutes=minutes, run_seconds=0, **clock, interval_seconds=case.forcing,
                        history_interval=1 if storm_base else HISTORY, restart_interval=RESTART)
    return set_namelist(text, "domains", **levels)


def place_files(case: Case, files: dict, placed: set, storm_base=False) -> None:
    """The settings files of one command, with our dates; one that an earlier command wrote stays as that wrote it."""
    for place, source in files.items():
        target = Path(case.path(place))
        if target.exists() and str(target) not in placed or not source.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        text = case.path(source.read_text())
        if case.args.downloads:
            text = smaller(source.name, text)
        if source.name.endswith("namelist.input"):
            text = own_namelist(text, case, storm_base)
        elif source.name.endswith(".wps") and case.start:
            end = case.start + timedelta(hours=1)
            text = set_namelist(text, "share", start_date=f"'{case.start:%Y-%m-%d_%H:%M:%S}'", end_date=f"'{end:%Y-%m-%d_%H:%M:%S}'", interval_seconds=case.forcing)
        elif source.suffix == ".csv":
            head, *rows = text.splitlines()
            rows = [r.split(",") for r in rows]
            text = "\n".join([head, *(f"{case.time(when(t)):%Y-%m-%d_%H:%M:%S},{float(lat) + case.shift[0]:.5f},{float(lon) + case.shift[1]:.5f}" for t, lat, lon in rows)]) + "\n"
        target.write_text(text)
        placed.add(str(target))


def files_between(pattern: str, folder: Path, first: datetime, last: datetime) -> list[Path]:
    found = {when(p.name): p for p in sorted(folder.glob(pattern)) if p.is_file() and not p.name.endswith((".tmp", ".json"))}
    return [found[t] for t in sorted(found) if first <= t <= last]


def own_arguments(case: Case, line: list[str]) -> list[str]:
    """The command line with our folders, our times and the files that are there."""
    out, i = [], 0
    while i < len(line):
        word = line[i]
        if re.search(r"/wrfout_d0\d_\d{4}", word):
            group = []
            while i < len(line) and re.search(r"/wrfout_d0\d_\d{4}", line[i]):
                group.append(line[i]); i += 1
            folder, domain = Path(case.path(group[0])).parent, re.search(r"wrfout_(d0\d)", group[0])[1]
            last = min(case.time(when(group[-1])), case.start + timedelta(minutes=STORM_MINUTES - 2 if case.storm else MINUTES))
            own = files_between(f"wrfout_{domain}_*", folder, case.time(when(group[0])), last)
            if not own:
                raise LookupError(f"no {domain} files between {case.time(when(group[0]))} and {last} in {folder}")
            out += map(str, own)
            continue
        if re.search(r"/gpuwmrst_d0\d_\d{4}", word):
            folder, domain = Path(case.path(word)).parent, re.search(r"gpuwmrst_(d0\d)", word)[1]
            there = [p for p in folder.glob(f"gpuwmrst_{domain}_*.npz")]
            if not there:
                raise LookupError(f"no checkpoint of {domain} in {folder}")
            word = str(min(there, key=lambda p: abs(when(p.name) - case.time(when(word)))))
        out.append(case.path(word))
        i += 1
    if case.args.tiles_gib and "--tiles" in out and out[out.index("--tiles") + 1] != "off" and kind_of(line) in ("run", "sim", "downscale"):
        out += ["--tiles-vram-gib", str(case.args.tiles_gib)]
    shorter = STORM if case.storm else SHORTER
    for flag, new in {"--strip-start-seconds": lambda v: v // shorter, "--forcing-interval-s": lambda v: case.forcing,
                      "--output-interval-seconds": lambda v: 15 if case.storm else max(60, v // shorter), "--follow-every": lambda v: v // shorter}.items():
        if flag in out:
            out[out.index(flag) + 1] = str(new(int(out[out.index(flag) + 1])))
    if "--cycle" in out:
        out[out.index("--cycle") + 1], out[out.index("--hours") + 1] = f"{case.args.cycle}", "1"
    if "--point" in out:
        lat, lon = map(float, out[out.index("--point") + 1].split(","))
        out[out.index("--point") + 1] = f"{lat + case.shift[0]:.5f},{lon + case.shift[1]:.5f}"
    return out


def tail(log: Path) -> str:
    lines = [l for l in log.read_text(errors="replace").splitlines() if l.strip() and not l.startswith("{")]
    return " / ".join(l.strip() for l in lines[-3:])[:700]


def judge(kind: str, line: list[str], log: Path) -> list[str]:
    """What the front end reads back from this command and does not find."""
    text, missing = log.read_text(errors="replace"), []
    value = lambda flag: line[line.index(flag) + 1]
    if kind == "import-namelist" and not Path(value("--output")).is_file():
        missing.append("no file at --output")
    if kind in ("run", "sim"):
        folder = Path(value("--outdir"))
        if not list(folder.glob("wrfout/wrfout_d01_*")):
            missing.append("no wrfout/wrfout_d01_* in --outdir")
        if not list(folder.glob("gpuwmrst_d01_*.npz")):
            missing.append("no gpuwmrst_d01_*.npz in --outdir")
        report = folder / "report.json"
        if not (report.is_file() and json.loads(report.read_text()).get("status") == "PASS") and '"SUCCESS"' not in "".join(p.read_text() for p in folder.glob("progress.jsonl")):
            missing.append("neither report.json with PASS nor run_end with SUCCESS")
        if "Timing for main: time" not in text:
            missing.append("no line 'Timing for main'")
        if "--child-strip" in line and not list(folder.glob("wrfout/perimeter-*.gstrip")):
            missing.append("no strip")
    if kind == "plan":
        body = text[text.find("{"):]
        missing += [f"no '{word}' in the plan" for word in ("child_grid", "placement", "memory", "disk") if f'"{word}"' not in body]
        if not Path(value("--out") + ".child.toml").is_file():
            missing.append("no .child.toml beside --out")
    if kind == "downscale":
        folder = Path(value("--out"))
        report = folder / "report.json"
        if not (report.is_file() and json.loads(report.read_text()).get("result") == "PASS"):
            missing.append("no report.json with PASS")
        if not list(folder.glob("wrfout_d0[23]_*")):
            missing.append("no wrfout_d02_* or d03 in --out")
        missing += [f"no '{word}' line" for word in ("output_committed", "model_progress") if word not in text]
    if kind == "check" and "--json" in line and not {"phase_verdict"} <= set(re.findall(r'"(\w+)":', text)):
        missing.append("no phase_verdict")
    if kind == "domain" and not Path(value("--out")).is_file():
        missing.append("no file at --out")
    return missing


def went_on(a: Path, b: Path, checkpoint: str) -> str:
    """The run in ``b`` went on from ``checkpoint``; every later file of the one in ``a`` that was not stopped is asked of it."""
    try:
        return compare("every field, file and time", digests(a), digests(b), since=Path(checkpoint).name)
    except Differs as error:
        return str(error)


def run_step(case: Case, step: Path, state: dict, placed: set, storm_base=False, keep_name=None):
    args = case.args
    folder, env, line, files = command_of(step)
    kind = kind_of(line)
    name = f"{case.name}/{step.name}" if keep_name is None else keep_name
    if name in state:
        return state[name]["red"] == ""
    if loads(line) and not args.downloads or needs_loads(case, step):
        state[name] = dict(kind=kind, red="", said="not run: it downloads, or needs what another command downloads", seconds=0)
        return True
    if loads(line):   # several cases load the same files: once is enough
        same = json.dumps([line[1:], [f.read_text() for f in files.values()]])
        first = state.setdefault("loaded", {}).setdefault(same, name)
        if first != name:
            state[name] = dict(kind=kind, red="", said=f"the same command as {first}", seconds=0)
            return True
    met = Path(case.path("/data/run/model_run/met_em"))
    if case.met is not None and not met.exists():
        met.mkdir(parents=True)
        for p in case.met.glob("met_em.d01.*"):
            (met / p.name.replace(":", "_")).symlink_to(p.resolve())
    place_files(case, files, placed, storm_base)
    try:
        own = own_arguments(case, line)
    except LookupError as error:
        state[name] = dict(kind=kind, red=f"not started: {error}", said="", seconds=0)
        return False
    cwd = Path(case.path(folder)); cwd.mkdir(parents=True, exist_ok=True)
    log = args.out / case.name / f"{step.name}.log"; log.parent.mkdir(parents=True, exist_ok=True)
    child_toml = Path(own[own.index("--child-config") + 1]) if "--child-config" in own else None
    if child_toml is not None:   # the front end writes the nest's checkpoint interval into the plan's settings
        text, own_line = child_toml.read_text(), "restart_interval_s = 120.0"
        text = re.sub(r"(?m)^restart_interval_s = .*$", own_line, text) if "restart_interval_s" in text else text.replace("[run]\n", f"[run]\n{own_line}\n", 1)
        child_toml.write_text(text)

    def start(words, stop=False):
        began = time.time()
        with open(log, "wb") as out:
            p = subprocess.Popen([*shlex.split(args.gpuwm), *words[1:]], cwd=cwd, env={**os.environ, **env, **KEEP_ALL, **case.args.environment}, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            while p.poll() is None:
                if stop and list(Path(words[words.index("--out") + 1]).glob("gpuwmrst_d0*.npz")):
                    p.send_signal(signal.SIGINT); p.wait(120)
                elif time.time() - began > args.limit:
                    os.killpg(p.pid, signal.SIGKILL); p.wait()
                time.sleep(.05)
        return p.returncode, time.time() - began

    carried = kind == "downscale" and any("--restart" in command_of(s)[2] for s in case.steps if s.name > step.name)
    said = ""
    rc, seconds = start(own)
    missing = judge(kind, own, log)
    expected = ENDS.get((case.name, kind), (0,)) if "--json" in own else (0,)
    red = "" if rc in expected and not missing else f"ended with {rc}: {'; '.join(missing)} {tail(log)}"
    if kind == "check":
        said = (re.search(r'"phase_verdict": "([^"]*)"', log.read_text(errors="replace")) or ["", ""])[1][:160] or tail(log)[:200]
    if kind in ("run", "sim") and "--restart" in own and not red:
        first = Path(own[own.index("--outdir") + 1]).with_name("seg001")
        said = "against the run that was not stopped: " + went_on(first, Path(own[own.index("--outdir") + 1]), own[own.index("--restart") + 1])
        red = "" if " 0 differ" in said else said
    if kind == "downscale" and "--restart" in own and not red:
        said = "against the nest that was not stopped: " + went_on(Path(own[own.index("--out") + 1] + "-straight"), Path(own[own.index("--out") + 1]), own[own.index("--restart") + 1])
        red = "" if " 0 differ" in said else said
    if carried and not red:
        # The next command goes on with this nest after a stop: it runs a second time and is stopped at its first checkpoint.
        folder = Path(own[own.index("--out") + 1]); shutil.rmtree(str(folder) + "-straight", ignore_errors=True); folder.rename(str(folder) + "-straight")
        log = log.with_name(step.name + "-stopped.log")
        stopped, more = start(own, stop=True); seconds += more
        said = f"run a second time and stopped at its first checkpoint: ended with {stopped}, checkpoints {[p.name[13:32] for p in sorted(folder.glob('gpuwmrst_d0*.npz'))]}"
    if kind == "domain" and not red:   # as short as the others; the front end sets its hours the same way
        toml = Path(own[own.index("--out") + 1])
        toml.write_text(set_toml(toml.read_text(), run_seconds=MINUTES * 60.0, restart_interval_s=RESTART * 60.0, history_interval_s=HISTORY * 60.0))
    state[name] = dict(kind=kind, red=red, said=said, seconds=round(seconds))
    print(f"{'RED  ' if red else 'green'} {name}: {seconds:.0f} s {red or said}", flush=True)
    return not red


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("commands", type=Path)
    for flag in ("--met-em", "--geog", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--gpuwm", default="gpuwm"); parser.add_argument("--case", action="append")
    parser.add_argument("--no-card", action="store_true"); parser.add_argument("--downloads", action="store_true"); parser.add_argument("--keep", action="store_true"); parser.add_argument("--list", action="store_true")
    parser.add_argument("--tiles-gib", type=float); parser.add_argument("--seconds", type=float, default=1e9); parser.add_argument("--limit", type=float, default=900)
    parser.add_argument("--cycle", default="2024-05-21T18")
    args = parser.parse_args(argv)
    args.commands, args.met_em, args.geog, args.out = (p.resolve() for p in (args.commands, args.met_em, args.geog, args.out))
    every = sorted(p.name for p in args.commands.iterdir() if p.is_dir())
    args.environment = {}
    if args.downloads:
        home = args.out / "home"
        args.environment, args.geog = {"HOME": str(home)}, home / ".local/share/gpuwm/WPS_GEOG"
        args.geog.mkdir(parents=True, exist_ok=True)
    names = args.case or [n for n in FIRST if n in every] + [n for n in every if n not in FIRST]
    args.out.mkdir(parents=True, exist_ok=True)
    record = args.out / "state.json"
    state = json.loads(record.read_text()) if record.exists() else {}
    until = time.time() + args.seconds
    for name in names:
        case = Case(name, args)
        if args.list:
            print(name, [s.name for s in case.steps], case.met); continue
        if case.met is None and any(command_of(s)[2][1] == "run" and "--help" not in command_of(s)[2] for s in case.steps):
            state[f"{name}/met_em"] = dict(kind="case", red="no met_em folder with this grid", said="", seconds=0); continue
        placed = set(state.get("placed", {}).get(name, []))
        if case.storm and not (args.no_card or args.downloads):
            base = Case(BASE[0], args); base.home = args.out / "storm-base" / "run"
            step = next(s for s in base.steps if s.name.endswith("-" + BASE[1]))
            if time.time() > until or not run_step(base, step, state, set(), storm_base=True, keep_name="storm-base"):
                break
            seg = base.home / "model_run" / "seg001"
            for link, target in ((case.home / "WRF_run", seg / "wrfout"), (case.home / "nests" / "base", seg)):
                if not link.exists():
                    link.parent.mkdir(parents=True, exist_ok=True); link.symlink_to(target)
            rows = [r.split(",") for f in case.source.glob("*/path-outer.csv") for r in f.read_text().splitlines()[1:]]
            centre = wps_grid((base.met / "namelist.wps").read_text())[3:]
            middle = [sum(float(r[k]) for r in rows) / len(rows) for k in (1, 2)] if rows else centre
            if max(abs(a - b) for a, b in zip(centre, middle)) > 1:
                case.shift = tuple(a - b for a, b in zip(centre, middle))
        for step in case.steps:
            if time.time() > until:
                break
            line = command_of(step)[2]
            if args.no_card and kind_of(line) not in (*NO_CARD, "fetch") or args.downloads and not (loads(line) or any(kind_of(command_of(x)[2]) == "go" for x in case.steps)):
                continue
            run_step(case, step, state, placed)
            state.setdefault("placed", {})[name] = sorted(placed)
            record.write_text(json.dumps(state, indent=1))
        else:
            if not (args.keep or args.no_card or args.downloads) and all(state[f"{name}/{s.name}"]["red"] == "" for s in case.steps):
                shutil.rmtree(case.home, ignore_errors=True)
            continue
        break
    record.write_text(json.dumps(state, indent=1))
    rows = {k: v for k, v in state.items() if k not in ("placed", "loaded")}
    red = {k: v for k, v in rows.items() if v["red"]}
    print()
    for k, v in red.items():
        print(f"RED {k} ({v['kind']}): {v['red']}")
    for kind in sorted({v["kind"] for v in rows.values()}):
        own = [v for v in rows.values() if v["kind"] == kind]
        out = sum(v["said"].startswith(("not run", "the same command")) for v in own)
        print(f"{'RED  ' if any(v['red'] for v in own) else 'green'} {kind}: {len(own) - out} run, {sum(bool(v['red']) for v in own)} red" + (f", {out} left out" if out else ""))
    left = 0 if args.no_card or args.downloads else sum(1 for n in names for s in Case(n, args).steps if f"{n}/{s.name}" not in state)
    print(f"{len(rows)} commands, {len(red)} red, {left} still to run")
    return 3 if left else int(bool(red))


if __name__ == "__main__":
    raise SystemExit(main())
