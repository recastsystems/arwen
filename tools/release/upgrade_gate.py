"""The gate of an upgrade: an installation of an earlier release takes the new wheels by the user's own command, and every door starts.

    python tools/release/upgrade_gate.py --old 3.1.2=DIR --old 3.1.3=DIR --new DIR --python PY312 --data-dir GFS --cycle 2025-07-29T18
        --geog-root WPS_GEOG --assets ~/.gpuwm --wrfinput DIR --met-em DIR --out NEW_FOLDER

Run it on Linux in a lease: a card with 8 GB free.  On a card that is shared through a lock file, ``--lock FILE`` takes the
lock for each forecast by itself.  Each DIR of wheels holds the wheels of one release; pip finds them there
(PIP_FIND_LINKS) and takes every other package as a user gets it.  Nothing is uploaded.  For each old release it

1. makes an environment, installs ``gpuwm[gpu]`` of that release, writes with ``gpuwm domain`` a configuration of one domain,
   one of a domain with a nest and one of a 1 km domain with NSSL's microphysics, whose boundary data 3.1.4 gives numbers of
   drops and flakes, starts ``gpuwm go`` on each, and ``gpuwm run`` on WRF's input files, whole and in
   tiles, and on met_em files; each is stopped at its first checkpoint.  One run goes to its end, and inside it a finer
   domain (``gpuwm downscale``) is stopped at its first checkpoint and one that moves (``--follow``) after its first place;
2. upgrades with ``pip install -U "gpuwm[gpu]"``, holds the installed versions to those of the new wheels and runs
   tools/release/package_gate.py;
3. starts every door (:func:`doors`): every stopped run goes on, one of them in tiles, one whole after tiles and one with an
   earlier end; the starts that the old release prepared run again; the same configuration and both kinds of WRF files
   start anew; and a finer domain starts inside the new run.  Green is a command that ends with 0 and wrote a history file,
   and, for a run that goes on, checkpoints with the settings of its first part (:func:`moved`).

No GPUWM_* variable is set, so the snow analysis and the check of the maps run as a user has them.

THE BREAKAGE THIS PREVENTS (3.1.4 before its release): the upgrade over 3.1.2 kept gpuwm-native 3.1.2, because the engine still
asked for it.  Its reader does not know what 3.1.4 asks, every door stopped at once, and the sentence they printed named the
command that brings the same package back.  Tests in a new environment with the wheels named one by one did not show it.  Then
``run --wrfinput DIR --restart`` refused each checkpoint of 3.1.2 over schemes whose version its user had named nowhere.
Mended, a run went on, but by most doors with the new release's defaults, so its two parts were two different forecasts.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_install_gate import ASSETS, card, clean, run, tail  # noqa: E402

#: The packages of a release whose versions the upgrade must bring.
PACKAGES = ("gpuwm", "gpuwm-native", "gpuwm-kernels", "gpuwm-kernels-startup", "gpuwm-data")
#: The options of ``gpuwm run`` that take a folder of WRF's files.
WRF_DOORS = ("wrfinput", "met-em")
#: What ``gpuwm go`` runs: the end of the names its rows and folders bear, and the size ``gpuwm domain`` is asked for.
CASES = (("", ("--root-dx", "3")), ("-nest", ("--root-dx", "3", "--chain", "3")),
         ("-storm", ("--root-dx", "1", "--cumulus", "grid", "--physics-profile",
                     "nssl2-mp18-ysu-mm5-noah-kf-rrtmg-legacy-wrf-comparison-candidate-v1")))
#: How many times ``--seconds`` a run is long that is stopped at its first checkpoint, so that its restart has something left.
STOPPED_RUN = 4
#: What a checkpoint of 3.1.2 or 3.1.3 means where it does not name a setting that has come since.
MEANT_BY_NOT_NAMING = {"wdm7_version": "wrf_480", "fogdes_version": "wrf_480", "km5_version": "wrf_480", "diff_opt1_version": "wrf_480",
                       "mu_relax_version": "wrf_480", "ruc_hail_melt": False, "sbm_diagnostics": 0}
#: What the user of a run that goes on may change, and a row here does.
MAY_DIFFER = frozenset({"run_seconds"})
#: Where the time step is adaptive, a checkpoint names the step of its moment here; its bounds are settings and are compared.
STEP_OF_THE_MOMENT = frozenset({"dt", "time_step_sound"})


class Door(NamedTuple):
    """One start: its name, its words, of which the last is the folder it writes into, and where the run it goes on from began."""

    name: str
    words: list
    begun: Path | None = None


def versions(folder: Path) -> dict[str, str]:
    """The version of each package of the release in ``folder``; gpuwm-data may be the published one."""
    found: dict[str, set[str]] = {}
    for path in folder.glob("gpuwm*-*.whl"):
        name, version = path.name.split("-")[:2]
        found.setdefault(name.replace("_", "-"), set()).add(version)
    odd = [name for name in PACKAGES if len(found.get(name, ())) != 1 and not (name == "gpuwm-data" and name not in found)]
    if odd:
        raise SystemExit(f"{folder} does not hold one version of " + ", ".join(odd))
    return {name: next(iter(rows)) for name, rows in found.items() if name in PACKAGES}


def installed(python: Path, env: dict) -> dict[str, str]:
    code = f"import importlib.metadata as m\nfor n in {PACKAGES!r}:\n    print(n, m.version(n))"
    said = subprocess.run([python, "-I", "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    return dict(line.split() for line in said.splitlines())


def wrf_words(args, out: Path, door: str, seconds: int) -> list:
    """``gpuwm run`` on the case of ``door``, up to the folder it writes into."""
    return ["run", f"--{door}", out / f"case-{door}", "--run-seconds", str(seconds), "--products", "none"]


def checkpoint(folder: Path, domain: str = "d01") -> Path | None:
    """The first checkpoint of ``domain`` under ``folder``."""
    return min(folder.rglob(f"gpuwmrst_{domain}*.npz"), key=lambda path: path.stat().st_mtime, default=None)


def places(folder: Path) -> int:
    """How many places a domain that moves has begun to run at: each writes its first history file at once."""
    return len({path.parent for path in folder.glob("segments/s*/wrfout_d*") if path.parent.name[1:].isdigit()})


def settings(python: Path, env: dict, folder: Path, since: float | None = None) -> dict[str, dict]:
    """The settings that each domain's first checkpoint under ``folder`` names; with ``since``, its last one after that time."""
    found: dict[str, str] = {}
    for path in sorted(folder.rglob("gpuwmrst_d*.npz"), key=lambda path: path.stat().st_mtime, reverse=since is not None):
        if since is None or path.stat().st_mtime > since:
            found.setdefault(path.name.split("_")[1], str(path))
    code = ("import json, sys\nfrom gpuwm.io.restart import read_restart_header\n"
            "print(json.dumps([read_restart_header(path)['config'] for path in sys.argv[1:]]))")
    said = subprocess.run([str(python), "-I", "-c", code, *found.values()], env=env, capture_output=True, text=True, check=True).stdout
    return dict(zip(found, json.loads(said.splitlines()[-1])))


def moved(first: dict[str, dict], now: dict[str, dict]) -> list[str]:
    """Every setting with which a run that goes on is not the run that began."""
    lines = []
    for domain, old in sorted(first.items()):
        new = now.get(domain)
        if new is None:
            lines.append(f"{domain} wrote no checkpoint after it went on")
            continue
        adaptive = old.get("use_adaptive_time_step") and new.get("use_adaptive_time_step")
        for key in sorted({*old, *new} - MAY_DIFFER - (STEP_OF_THE_MOMENT if adaptive else frozenset())):
            was, runs = (names.get(key, MEANT_BY_NOT_NAMING.get(key, "not named")) for names in (old, new))
            if was != runs:
                lines.append(f"{domain} began with {key} = {was} and goes on with {runs}")
    return lines


def run_folder(folder: Path) -> Path:
    """The newest run ``gpuwm go --outdir FOLDER`` made; the folder itself before one began."""
    return max(folder.glob("run-*"), default=folder)


def finished(folder: Path) -> Path:
    """The folder with the history of the run under ``folder``: 3.1.2 and 3.1.3 refuse the one ``gpuwm go`` names."""
    return next((path.parent for path in folder.rglob("wrfout") if path.is_dir()), folder)


def finer(args, parent: Path, hours: float) -> list:
    """``gpuwm downscale`` inside the run ``parent``, up to the folder it writes into."""
    return ["downscale", parent, "--parent-restart", "latest", "--point", args.point, "--ratio", "3", "--child-size", "60",
            "--hours", str(hours), "--geog-root", args.geog_root, "--render-products", "none"]


def moving(args, out: Path) -> list:
    """The words that make the domain of :func:`finer` move: a new place every ``--seconds``."""
    return ["--follow", "target", "--follow-target", "path", "--follow-path", out / "path.json", "--follow-every", str(args.seconds)]


def write_path(args, out: Path) -> None:
    """The timed points of the domain that moves: a hundredth of a degree north for each place."""
    start = datetime.datetime.fromisoformat(args.cycle)
    north, east = (float(word) for word in args.point.split(","))
    rows = [{"time": f"{start + datetime.timedelta(seconds=args.seconds * number):%Y-%m-%dT%H:%M:%SZ}", "lat": north + 0.01 * number, "lon": east}
            for number in range(STOPPED_RUN + 1)]
    (out / "path.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")


def doors(args, out: Path):
    """Each :class:`Door`, one at a time, since a later one starts in the folder an earlier one made."""
    go = ["--data-dir", args.data_dir, "--geog-root", args.geog_root, "--products", "none"]
    whole = STOPPED_RUN * args.seconds
    for name, _ in CASES:
        stopped = run_folder(out / f"before{name}")
        yield Door(f"resume{name}", ["resume", f"case{name}.toml", "--outdir", stopped], stopped)
        yield Door(f"old start{name}", ["go", f"case{name}.toml", *go, "--prepared-root", stopped / "prepared", "--outdir", out / f"old-start{name}"])
    yield Door("go", ["go", "case.toml", *go, "--outdir", out / "go"])
    for name, door, begun, seconds, more in (
            ("wrfinput on", "wrfinput", "before-wrfinput", whole, ()), ("met-em on", "met-em", "before-met-em", whole, ()),
            ("whole to tiles", "wrfinput", "before-wrfinput", whole, ("--tiles", "on")),
            ("tiles to whole", "wrfinput", "before-tiles", whole, ("--tiles", "off")),
            ("earlier end", "met-em", "before-met-em", 2 * args.seconds, ())):
        yield Door(name, [*wrf_words(args, out, door, seconds), *more, "--restart", checkpoint(out / begun), "--outdir",
                          out / name.replace(" ", "-")], out / begun)
    for door in WRF_DOORS:
        yield Door(door, [*wrf_words(args, out, door, args.seconds), "--outdir", out / door])
    yield Door("downscale", [*finer(args, run_folder(out / "go"), 0.25), "--out", out / "downscale"])
    hours = 3 * args.seconds / 3600
    yield Door("downscale on", [*finer(args, finished(out / "before-parent"), hours), "--restart", "latest", "--out", out / "before-child"], out / "before-child")
    yield Door("follow on", [*finer(args, finished(out / "before-parent"), hours), *moving(args, out), "--carry-on", "--out", out / "before-follow"],
               out / "before-follow")


def with_checkpoints(source: Path, folder: Path, seconds: int) -> None:
    """The WRF case ``source`` as ``folder``: its files, and its namelist with a checkpoint every ``seconds``."""
    folder.mkdir()
    for path in source.iterdir():
        if path.name != "namelist.input":
            (folder / path.name).symlink_to(path)
    text = re.sub(r"(?im)^[ \t]*restart_interval\w*[ \t]*=.*\n", "", (source / "namelist.input").read_text(encoding="utf-8"))
    text, groups = re.subn(r"(?im)^([ \t]*&time_control[ \t]*)$", rf"\1\n restart_interval_s = {seconds},", text)
    if groups != 1:
        raise SystemExit(f"{source}/namelist.input has {groups} &time_control lines")
    (folder / "namelist.input").write_text(text, encoding="utf-8")


def histories(folder: Path, since: float) -> list[Path]:
    """The history files under ``folder`` written after ``since``."""
    return [path for path in folder.rglob("wrfout_d*") if path.is_file() and path.suffix != ".json" and path.stat().st_mtime > since]


def start_and_stop(words, log: Path, reached, limit: float, **options) -> str:
    """Start a forecast and stop it, as Ctrl-C does, once ``reached()`` says so; what went wrong, or nothing."""
    # THE BREAKAGE: a gate started in the background ignores SIGINT, and so did each run it started, which then ran to its end.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    with log.open("w", encoding="utf-8") as said:
        process = subprocess.Popen([str(word) for word in words], stdout=said, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   start_new_session=True, **options)
        end, came = time.monotonic() + limit, False
        while process.poll() is None and time.monotonic() < end and not came:
            time.sleep(0.2)
            came = reached()      # asked before the stop: a domain that moves takes the folder of its unfinished place away
        early = process.poll()
        if early is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(120)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    if not came and not reached():
        return f"the old release did not come to its first checkpoint: {tail(log)}"
    if early == 0:
        return "the old release ended before it could be stopped: a longer run is needed"
    # THE BREAKAGE: 3.1.2 said that it stops and went on to its end, and the row held a finished chain for a stopped one.
    return "the old release went on to its end after Ctrl-C: start this gate again" if process.returncode == 0 else ""


def before(args, wheels: Path, out: Path, env: dict) -> list[str]:
    """The old release in an environment of its own, with a run of each kind that was stopped on its way."""
    (out / "home/.gpuwm").mkdir(parents=True)
    for name in ASSETS:
        if (args.assets / name).is_dir():
            (out / "home/.gpuwm" / name).symlink_to((args.assets / name).resolve())
    place, old = out / "env/bin", versions(wheels)
    if run([args.python, "-m", "venv", out / "env"], out / "venv.txt", env=env):
        return [f"no environment: {tail(out / 'venv.txt')}"]
    if run([place / "pip", "install", f"gpuwm[{args.extra}]=={old['gpuwm']}"], out / "pip-old.txt",
           env={**env, "PIP_FIND_LINKS": str(wheels)}, cwd=out):
        return [f"pip, the old release: {tail(out / 'pip-old.txt')}"]
    red, go = [], ["--data-dir", args.data_dir, "--geog-root", args.geog_root, "--products", "none"]

    def stop(name, words, folder, reached=None):
        with card(args.lock):
            said = start_and_stop([place / "gpuwm", *words], out / f"{folder.name}.txt", reached or (lambda: checkpoint(folder) is not None),
                                  args.limit, env=env, cwd=out)
        return [f"{name}: {said}"] if said else []

    for name, size in CASES:
        case, log = out / f"case{name}.toml", out / f"domain{name}.txt"
        if run([place / "gpuwm", "domain", "--point", args.point, "--source", "gfs", "--cycle", args.cycle, *size, "--hours", "1",
                "--vram-gib", str(args.vram_gib), "--geog-root", args.geog_root, "--out", case.name], log, env=env, cwd=out):
            return [f"gpuwm domain{name} of the old release: {tail(log)}"]
        text, times = re.subn(r"(?m)^restart_interval_s = .*$", f"restart_interval_s = {float(args.seconds)}", case.read_text(encoding="utf-8"))
        text = re.sub(r"(?m)^history_interval_s = .*$", f"history_interval_s = {float(args.seconds)}", text)   # the domain that moves needs them
        case.write_text(text if times else text.replace("[experiment]\n", f"[experiment]\nrestart_interval_s = {float(args.seconds)}\n", 1), encoding="utf-8")
        red += stop(f"go{name}", ["go", case.name, *go, "--outdir", out / f"before{name}"], out / f"before{name}")
    for door in WRF_DOORS:
        with_checkpoints(getattr(args, door.replace("-", "_")), out / f"case-{door}", args.seconds)
    for name, door, more in ((*((door, door, ()) for door in WRF_DOORS), ("tiles", "wrfinput", ("--tiles", "on")))):
        folder = out / f"before-{name}"
        red += stop(f"run --{door} {' '.join(more)}", [*wrf_words(args, out, door, STOPPED_RUN * args.seconds), *more, "--outdir", folder], folder)
    if red:
        return red
    with card(args.lock):
        code = run([place / "gpuwm", "go", "case.toml", *go, "--prepared-root", run_folder(out / "before") / "prepared", "--outdir", out / "before-parent"],
                   out / "before-parent.txt", env=env, cwd=out)
    if code:
        return [f"go to its end: {tail(out / 'before-parent.txt')}"]
    write_path(args, out)
    words = finer(args, finished(out / "before-parent"), 3 * args.seconds / 3600)
    child, follow = out / "before-child", out / "before-follow"
    return [*stop("downscale", [*words, "--out", child], child, lambda: checkpoint(child, "d") is not None),
            *stop("downscale --follow", [*words, *moving(args, out), "--out", follow], follow, lambda: places(follow) > 1)]


def upgrade(args, out: Path, env: dict) -> list[str]:
    """The user's command, and whether it brought the release."""
    place = out / "env/bin"
    if run([place / "pip", "install", "-U", f"gpuwm[{args.extra}]"], out / "pip-new.txt", env={**env, "PIP_FIND_LINKS": str(args.new)}, cwd=out):
        return [f"pip install -U: {tail(out / 'pip-new.txt')}"]
    have = installed(place / "python", env)
    red = [f"after pip install -U, {name} is {have[name]} and the release has {version}"
           for name, version in versions(args.new).items() if have[name] != version]
    gate = Path(__file__).resolve().with_name("package_gate.py")
    if run([place / "python", "-I", gate, "--out", out / "package"], out / "package.txt", env=env, cwd=out):
        red.append(f"package gate: {tail(out / 'package.txt')}")
    return red


def start(args, out: Path, env: dict) -> list[str]:
    red, python = [], out / "env/bin/python"
    for name, words, begun in doors(args, out):
        log = out / f"{name}.txt"
        first = settings(python, env, begun) if begun else {}
        with card(args.lock):
            began, clock = time.time(), time.monotonic()
            code = run([out / "env/bin/gpuwm", *words], log, env=env, cwd=out)
            seconds = time.monotonic() - clock
        # A resumed ``gpuwm go`` writes into a run folder of its own, beside the one that was stopped.
        folder = Path(words[-1]).parent if name.startswith("resume") else Path(words[-1])
        said = f"ends with {code}: {tail(log)}" if code else "" if histories(folder, began) else "wrote no history file"
        if begun and not said:
            said = "; ".join(moved(first, settings(python, env, folder, began)))
        print(f"  {name:14s} {seconds:5.0f} s  {'RED ' + said if said else 'green'}", flush=True)
        if said:
            red.append(f"{name}: {said}")
    return red


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    folder = lambda text: Path(text).resolve()  # noqa: E731
    for name, words in (("new", "the wheels of the new release"), ("data-dir", "the GFS files of --cycle, as gpuwm fetch leaves them"),
                        ("geog-root", "WPS_GEOG"), ("assets", "a .gpuwm folder with the staged tables"),
                        ("wrfinput", "a small case of real.exe: wrfinput_d01, wrfbdy_d01, namelist.input"),
                        ("met-em", "a small case of metgrid: met_em files and namelist.input"), ("out", "a new folder")):
        parser.add_argument(f"--{name}", type=folder, required=True, help=words)
    parser.add_argument("--old", action="append", required=True, metavar="NAME=DIR", help="an earlier release and the folder of its wheels")
    parser.add_argument("--python", required=True, help="the interpreter of the environments")
    parser.add_argument("--cycle", required=True, help="the GFS cycle, YYYY-MM-DDTHH")
    parser.add_argument("--point", default="36.4,-112.0", help="the middle of the domain (%(default)s)")
    parser.add_argument("--vram-gib", type=float, default=7.0, help="the size of the domain (%(default)s GiB)")
    parser.add_argument("--seconds", type=int, default=900, help="how long the short starts run, and the old run to its checkpoint (%(default)s)")
    parser.add_argument("--limit", type=float, default=1800.0, help="seconds the old release has to its first checkpoint (%(default)s)")
    parser.add_argument("--lock", type=folder, metavar="FILE", help="the lock file through which this card is shared")
    parser.add_argument("--extra", default="gpu", help="the extra of gpuwm that is installed (%(default)s)")
    args = parser.parse_args(argv)
    versions(args.new)
    args.out.mkdir(parents=True, exist_ok=True)
    red = []
    for name, _, wheels in (row.partition("=") for row in args.old):
        out = args.out / name
        env = clean(dict(os.environ), out / "home", out / "env/bin")
        print(f"over {name}", flush=True)
        lines = before(args, folder(wheels), out, env)
        if not lines:
            lines = upgrade(args, out, env)
            print("  pip install -U: " + ("RED " + "; ".join(lines) if lines else "green"), flush=True)
            lines += start(args, out, env)
        red += [f"over {name}: {line}" for line in lines]
    for line in red:
        print("RED ", line, flush=True)
    print(f"UPGRADE-GATE {'RED' if red else 'GREEN'} {len(red)}", flush=True)
    return bool(red)


if __name__ == "__main__":
    sys.exit(main())
