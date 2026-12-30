"""The gate of a plain installation: the wheels of a release alone, in a new environment, run five forecasts to their end.

    python tools/release/clean_install_gate.py --wheels DIR --python PY312 --python PY314 --data-dir GFS --cycle 2025-07-29T18
        --geog-root WPS_GEOG --assets ~/.gpuwm --out NEW_FOLDER

Run it on Linux in a lease: a card with 8 GB free.  On a card that is shared through a lock file, ``--lock FILE`` takes the
lock for each forecast by itself.  DIR holds one wheel each of gpuwm, gpuwm-native, gpuwm-kernels and
gpuwm-kernels-startup, and of gpuwm-data where it is not the published one.  Every other package comes from pip as a user
gets it.  For each Python it makes an environment, installs, holds the packages to tools/release/package_gate.py, and
prepares, runs and draws :data:`SETTINGS`.  With ``--install-only`` it stops after the first two, which need no card; the
same call without it then goes on in those environments.  A setting is green when its command ends with 0, every domain has its last
history file and a map was drawn.

THE BREAKAGE THIS PREVENTS (a test form of 3.1.4): the engine wheel asked for gpuwm-native 3.1.2, whose reader does not know
what the engine asks of it, and every forecast stopped before its first step.  All proofs until then had given the engine a
newer reader through GPUWM_RW_NETCDF, so none showed it.  Here no GPUWM_* variable is set, the home folder is new, and of
the staged files of ``--assets`` it links the tables and the aerosol climatology alone, never the programs.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import tomllib

#: Name, the words for ``gpuwm domain``, the words for ``gpuwm go``: the defaults, the two other storm schemes, a nest, tiles.
SETTINGS = (
    ("default", (), ()),
    ("thompson", ("--physics-choices", '{"microphysics": "thompson-mp8"}'), ()),
    ("nssl", ("--physics-choices", '{"microphysics": "nssl2-mp18"}'), ()),
    ("nest", ("--chain", "3"), ()),
    ("tiles", (), ("--tiles", "on")),
)
PACKAGES = ("gpuwm", "gpuwm_native", "gpuwm_kernels", "gpuwm_kernels_startup")
#: What a shell of ours may carry that a user's does not.
OURS = ("GPUWM_", "ARWEN_", "PYTHON", "VIRTUAL_ENV", "CONDA", "LD_LIBRARY_PATH", "LD_PRELOAD")
#: The staged files a home folder may have: downloads that an installation makes on first use.
ASSETS = ("tables", "wif")


def wheels(folder: Path) -> list[Path]:
    """One wheel of each package, and gpuwm-data's where there is one."""
    found = []
    for name in (*PACKAGES, "gpuwm_data"):
        rows = sorted(folder.glob(f"{name}-*.whl"))
        if len(rows) > 1 or (not rows and name in PACKAGES):
            raise SystemExit(f"{folder} holds {len(rows)} wheels of {name}, not one")
        found.extend(rows)
    return found


def clean(environment: dict, home: Path, programs: Path) -> dict:
    """The environment of a user: nothing of :data:`OURS`, a new home folder, and the new installation first on PATH."""
    kept = {name: value for name, value in environment.items() if not name.startswith(OURS)}
    return {**kept, "HOME": str(home), "PATH": os.pathsep.join((str(programs), "/usr/local/bin", "/usr/bin", "/bin"))}


def last_frames(config: Path, folder: Path) -> list[str]:
    """The domains of ``config`` without a history file at the end of their run, each with what there is."""
    table = tomllib.loads(config.read_text(encoding="utf-8"))
    start = datetime.datetime.fromisoformat(str(table["experiment"]["start_time"]).replace("Z", "+00:00"))
    end = (start + datetime.timedelta(seconds=float(table["experiment"]["run_seconds"]))).strftime("%Y%m%d%H%M%S")
    short = []
    for number in range(1, len(table["domain"]) + 1):
        frames = sorted("".join(filter(str.isdigit, path.name.partition(f"wrfout_d{number:02d}_")[2]))[:14]
                        for path in folder.rglob(f"wrfout_d{number:02d}_*") if path.is_file())
        if not frames or max(frames) != end:
            short.append(f"d{number:02d} ends at {max(frames) if frames else 'nothing'}, not {end}")
    return short


def run(words, log: Path, **options) -> int:
    with log.open("w", encoding="utf-8") as said:
        return subprocess.run([str(word) for word in words], stdout=said, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **options).returncode


def tail(log: Path) -> str:
    return " / ".join(line.strip() for line in log.read_text(encoding="utf-8", errors="replace").splitlines()[-4:])[-600:]


@contextlib.contextmanager
def card(lock: Path | None):
    """The card for one forecast: other users of ``lock`` (flock) get their turn between two."""
    if lock is None:
        yield
        return
    with lock.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        yield


def install(python: str, args, out: Path, env: dict) -> list[str]:
    """The environment of one Python with the packages in it, held to each other; every red line."""
    home, place = out / "home", out / "env"
    (home / ".gpuwm").mkdir(parents=True)
    for name in ASSETS:
        if (args.assets / name).is_dir():
            (home / ".gpuwm" / name).symlink_to((args.assets / name).resolve())
    given = [str(path) + (f"[{args.extra}]" if path.name.startswith("gpuwm-") else "") for path in wheels(args.wheels)]
    began = time.monotonic()
    if run([python, "-m", "venv", place], out / "venv.txt", env=env):
        return [f"no environment: {tail(out / 'venv.txt')}"]
    if run([place / "bin/python", "-m", "pip", "install", "--disable-pip-version-check", *given], out / "pip.txt", env=env, cwd=out):
        return [f"pip: {tail(out / 'pip.txt')}"]
    print(f"  installed, {time.monotonic() - began:.0f} s", flush=True)
    gate = Path(__file__).resolve().with_name("package_gate.py")
    if run([place / "bin/python", "-I", gate, "--out", out / "package"], out / "package.txt", env=env, cwd=out):
        return [f"package gate: {tail(out / 'package.txt')}"]
    return []


def forecasts(args, out: Path, env: dict) -> list[str]:
    """Every red line of the settings in one environment."""
    red, place = [], out / "env"
    for name, domain, go in SETTINGS:
        began, config, log = time.monotonic(), out / f"{name}.toml", out / f"{name}.txt"
        said = []
        if run([place / "bin/gpuwm", "domain", "--point", args.point, "--source", "gfs", "--cycle", args.cycle, "--root-dx", "3", "--hours", "1",
                "--vram-gib", str(args.vram_gib), "--geog-root", args.geog_root, *domain, "--out", config], out / f"{name}-domain.txt", env=env, cwd=out):
            said = [f"gpuwm domain: {tail(out / f'{name}-domain.txt')}"]
        else:
            with card(args.lock):
                began = time.monotonic()
                code = run([place / "bin/gpuwm", "go", config, "--data-dir", args.data_dir, "--geog-root", args.geog_root, "--outdir", out / name, *go],
                           log, env=env, cwd=out)
            said = ([f"gpuwm go ends with {code}: {tail(log)}"] if code else
                    [*last_frames(config, out / name), *([] if any((out / name).rglob("*.png")) else ["no map was drawn"])])
        print(f"  {name:9s} {time.monotonic() - began:5.0f} s  {'RED ' + '; '.join(said) if said else 'green'}", flush=True)
        red.extend(f"{name}: {line}" for line in said)
    return red


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, words in (("wheels", "the folder of the wheels"), ("data-dir", "the GFS files of --cycle, as gpuwm fetch leaves them"),
                        ("geog-root", "WPS_GEOG"), ("assets", "a .gpuwm folder with the staged tables"), ("out", "a new folder")):
        parser.add_argument(f"--{name}", type=lambda text: Path(text).resolve(), required=True, help=words)
    parser.add_argument("--python", action="append", required=True, help="an interpreter; once for each Python of the release")
    parser.add_argument("--cycle", required=True, help="the GFS cycle, YYYY-MM-DDTHH")
    parser.add_argument("--point", default="36.4,-112.0", help="the middle of the domain (%(default)s)")
    parser.add_argument("--vram-gib", type=float, default=7.0, help="the size of the domains (%(default)s GiB)")
    parser.add_argument("--install-only", action="store_true", help="make the environments and run no forecast")
    parser.add_argument("--lock", type=lambda text: Path(text).resolve(), metavar="FILE", help="the lock file through which this card is shared")
    parser.add_argument("--extra", default="all-cu13", help="the extra of gpuwm that is installed (%(default)s)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    red = []
    for number, python in enumerate(args.python, 1):
        said = subprocess.run([python, "-c", "import sys; print(sys.version.split()[0])"], capture_output=True, text=True, check=True).stdout.strip()
        print(f"Python {said}", flush=True)
        folder = args.out / f"{number}-{said}"
        env, lines = clean(dict(os.environ), folder / "home", folder / "env/bin"), []
        if not folder.exists():
            lines = install(python, args, folder, env)
            (folder / "installed.txt").write_text("\n".join(lines), encoding="utf-8")
        elif (folder / "installed.txt").is_file():
            lines = [line for line in (folder / "installed.txt").read_text(encoding="utf-8").splitlines() if line]
        else:
            lines = [f"{folder} is half made: name a new --out"]
        if not args.install_only and (folder / "env/bin/gpuwm").is_file():
            lines = [*lines, *forecasts(args, folder, env)]
        red += [f"Python {said}: {line}" for line in lines]
    for line in red:
        print("RED ", line, flush=True)
    print(f"CLEAN-INSTALL-GATE {'RED' if red else 'GREEN'} {len(red)}", flush=True)
    return bool(red)


if __name__ == "__main__":
    sys.exit(main())
