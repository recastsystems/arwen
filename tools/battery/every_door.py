"""One plain main domain through every door of the program, started for real on a card.

    python tools/battery/every_door.py --wrf FOLDER --case CASE.toml --gfs FOLDER --geog FOLDER --out FOLDER
        [--gpuwm PATH] [--door met-em ...] [--radiation rte-rrtmgp ...] [--form whole ...] [--list]

The breakage it catches (3.1.4 before its release): ``gpuwm run --met-em`` with one domain and RTE+RRTMGP stopped before
its first step, because the price of the forecast and the storage this door builds were two different plans.  Every other
door ran, and no test started this one.

A row of :data:`DOORS` is one way to a forecast.  Each runs with both radiation codes, whole and in tiles: a few steps
and the frames at both ends, on a domain small enough for any card.  A cell is red when the command does not end with 0,
when no frame or no checkpoint is there, when the forecast took another form than asked for, or when a frame or a
checkpoint of the tiles differs from that of the whole domain that started from the same files, or is missing.  Where each
start prepares its own files (:data:`PREPARE_THEIR_OWN`), the whole domain runs once more from those of the tiles.  All
cells run; the table at the end names the red ones, and the exit status is 1 if any is.

--wrf     a folder of WRF's own start files: met_em.d01.*, wrfinput_d01, wrfbdy_d01 and their namelist.input
--case    an experiment TOML whose [case_data] is on this machine (the door of ``gpuwm run CONFIG``)
--gfs     a folder for the GFS files of :data:`CYCLE`: the first run fetches them (250 MB), the next ones find them there.
          A folder that holds the files of another cycle says so in its own ``case.json``: cycle, lead (the forecast
          hour of the start), hours, point and area, as they were fetched; then nothing is fetched
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_words import Differs, compare, digests  # noqa: E402

RADIATION, FORMS = ("rte-rrtmgp", "rrtmg_legacy"), ("whole", "tiles")
STEPS, CYCLE, POINT = 3, "2024-05-21T18", "40,-97"
SECONDS = 1500
CASE_SIDES = 120, 96


def set_namelist(text: str, group: str, **values) -> str:
    """``text`` with the keys of one namelist group set, added where the group has none."""
    head = re.search(rf"^\s*&{group}\b.*$", text, re.M | re.I)
    end = re.compile(r"^\s*/\s*$", re.M).search(text, head.end())
    body = text[head.end():end.start()]
    for key, value in values.items():
        line = re.compile(rf"^\s*{key}\s*=.*$", re.M | re.I)
        body = line.sub(f" {key} = {value},", body) if line.search(body) else body.rstrip("\n") + f"\n {key} = {value},\n"
    return text[:head.end()] + body + text[end.start():]


def set_toml(text: str, **values) -> str:
    """``text`` with keys set in place, or added to [shared]."""
    for key, value in values.items():
        value = f'"{value}"' if isinstance(value, str) else value
        line = re.compile(rf"^{key} = .*$", re.M)
        text = line.sub(f"{key} = {value}", text) if line.search(text) else text.replace(
            "[shared]\n", f"[shared]\n{key} = {value}\n", 1)
    return text


class Doors:
    """The commands of each door; ``work`` holds what they start from."""

    def __init__(self, args, work: Path):
        self.args, self.work = args, work
        given = args.gfs / "case.json"
        self.given = json.loads(given.read_text()) if given.is_file() else {}

    def _wrf(self, name: str, radiation: str, **physics) -> Path:
        folder = self.work / f"{name}-{radiation}"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        for path in self.args.wrf.iterdir():
            if path.is_file() and path.name != "namelist.input":
                (folder / path.name).symlink_to(path)
        text = (self.args.wrf / "namelist.input").read_text()
        step = int(re.search(r"^\s*time_step\s*=\s*(\d+)", text, re.M).group(1))
        text = set_namelist(text, "time_control", history_interval=0, history_interval_s=STEPS * step,
                             restart_interval=0, restart_interval_s=STEPS * step)
        self.seconds = STEPS * step
        if physics:
            text = set_namelist(text, "physics", **physics)
        (folder / "namelist.input").write_text(text)
        return folder

    def met_em(self, radiation, form, out):
        folder = self._wrf("met-em", radiation, mp_physics=8, bl_pbl_physics=5, sf_sfclay_physics=5,
                           sf_surface_physics=3, num_soil_layers=9)
        text = (folder / "namelist.input").read_text()
        (folder / "namelist.input").write_text(set_namelist(
            text, "time_control", run_hours=0, run_minutes=0, run_seconds=self.seconds))
        return [["run", "--met-em", folder, "--rrtmg-variant", radiation, "--products", "none"]]

    def wrfinput(self, radiation, form, out):
        folder = self._wrf("wrfinput", radiation)
        return [["run", "--wrfinput", folder, "--rrtmg-variant", radiation, "--run-seconds", self.seconds,
                 "--products", "none"]]

    def case(self, radiation, form, out):
        text = self.args.case.read_text()
        nx, ny = CASE_SIDES                                 # wide enough for windows, whatever the file has
        given = Path(re.search(r'^wps_namelist = "(.+)"', text, re.M).group(1))
        namelist, config = self.work / "case.namelist.wps", self.work / f"case-{radiation}.toml"
        namelist.write_text(set_namelist(given.read_text(), "geogrid", e_we=nx + 1, e_sn=ny + 1))
        config.write_text(set_toml(text, ra_rrtmg_variant=radiation, geog_root=str(self.args.geog), nx=nx, ny=ny,
                                   wps_namelist=str(namelist)))
        return [["run", config]]

    def _config(self, name, radiation, ladder) -> Path:
        config = self.work / f"{name}-{radiation}.toml"
        if not config.exists():
            log = self.work / f"{name}-{radiation}.domain.log"
            given = self.given
            lead = ("--forecast-start-hour", given["lead"]) if given.get("lead") else ()
            if self.args.call(["domain", "--point", given.get("point", POINT), "--source", "gfs",
                               "--cycle", given.get("cycle", CYCLE), *lead, "--hours", "1", *ladder,
                               *self.SUITE[radiation], "--clock", "fixed", "--card", "16gb", "--geog-root", self.args.geog,
                               "--out", config], log):
                raise RuntimeError(f"gpuwm domain failed, work/{log.name}")
            text = config.read_text()
            seconds = STEPS * float(re.search(r"^time_step = ([\d.]+)", text, re.M).group(1))
            files = {key: given[key] for key in ("hours", "area") if key in given}      # the request the files answer
            config.write_text(set_toml(text, run_seconds=seconds, history_interval_s=seconds, restart_interval_s=seconds, **files))
        return config

    def _chain(self, name, radiation, ladder, *more):
        config = self._config(name, radiation, ladder)
        files = self.args.gfs if self.given else self.args.gfs / name
        return ["go", config, "--data-dir", files, "--geog-root", self.args.geog, "--products", "none",
                "--run-stamp", "off", *more]

    ONE = ("--root-dx", "3", "--point-extent-km", "450")
    NEST = ("--ladder", "12-3", "--point-extent-km", "1500")
    #: The suite the wizard picks by itself has the legacy code.
    SUITE = {"rrtmg_legacy": (), "rte-rrtmgp": ("--physics-profile", "thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1", "--cumulus", "grid")}

    def go(self, radiation, form, out):
        return [self._chain("go", radiation, self.ONE)]

    def prepared(self, radiation, form, out):
        root = self.work / f"prepared-{radiation}"
        first = [] if (root / "prepare-only.json").exists() else [
            [*self._chain("go", radiation, self.ONE, "--prepare-only"), "--outdir", root]]
        config = root / "authority/experiment.toml"
        return [*first, ["go", config, "--prepared-root", root / "prepared", "--wps-namelist",
                         root / "authority/namelist.wps", "--geog-root", self.args.geog, "--products", "none",
                         "--run-stamp", "off"]]

    def nest(self, radiation, form, out):
        return [self._chain("nest", radiation, self.NEST)]

    def again(self, out: Path) -> list:
        """The forecast once more from the files that the run in ``out`` prepared for itself: one domain's lie in
        ``authority`` and ``prepared``, nested ones in a folder under ``chain``.  Its experiment file asks for whole
        domains: a tree from prepared files takes its form from there and refuses ``--tiles``."""
        roots = sorted((path.parent for path in (*out.glob("chain/*/experiment.toml"),
                                                 *out.glob("authority/experiment.toml"))),
                       key=lambda root: not root.name.endswith("-hierarchy"))
        if not roots:
            raise RuntimeError("it left no prepared files for the whole domain to start from")
        words, files = roots[0], out / "prepared" if roots[0].name == "authority" else roots[0]
        text = re.sub(r"(?ms)^\[tiles\]\n.*?(?=^\[|\Z)", "", (words / "experiment.toml").read_text())
        whole = self.work / f"{out.name}-whole.toml"
        whole.write_text(text.rstrip() + '\n\n[tiles]\nmode = "off"\n')
        return ["go", whole, "--prepared-root", files, "--wps-namelist",
                words / "namelist.wps", "--geog-root", self.args.geog, "--products", "none", "--run-stamp", "off"]


DOORS = {"met-em": Doors.met_em, "wrfinput": Doors.wrfinput, "case": Doors.case, "go": Doors.go,
         "prepared": Doors.prepared, "nest": Doors.nest}
#: Each start of these prepares its own files, on the processor for tiles and on the card otherwise, equal to rounding.
PREPARE_THEIR_OWN = {"go", "nest"}
#: What says in a run's own record or log that it went in tiles.
IN_TILES = re.compile(r"\b\d+ (?:tiles|windows) (?:at|of)\b|\"mode\": \"tiles\"|\btiles: d01 |\btile by tile\b")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("wrf", "case", "gfs", "geog", "out"):
        parser.add_argument(f"--{name}", type=lambda s: Path(s).resolve())
    parser.add_argument("--gpuwm", default="gpuwm")
    parser.add_argument("--door", nargs="+", choices=DOORS, default=list(DOORS))
    parser.add_argument("--radiation", nargs="+", choices=RADIATION, default=RADIATION)
    parser.add_argument("--form", nargs="+", choices=FORMS, default=FORMS)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(f"{d} {r} {f}" for d in args.door for r in args.radiation for f in args.form))
        return 0
    missing = [name for name in ("wrf", "case", "gfs", "geog", "out") if getattr(args, name) is None]
    if missing:
        parser.error("needs " + ", ".join(f"--{name}" for name in missing))
    work = args.out / "work"
    work.mkdir(parents=True, exist_ok=True)

    def call(command, log: Path) -> int:
        with open(log, "w") as stream:
            return subprocess.run([args.gpuwm, *map(str, command)], stdout=stream, stderr=subprocess.STDOUT, cwd=work,
                                  stdin=subprocess.DEVNULL, timeout=SECONDS).returncode
    args.call = call
    doors, rows, red = Doors(args, work), [], 0
    for door in args.door:
        for radiation in args.radiation:
            kept = {}
            for form in args.form:
                name, began, why = f"{door}-{radiation}-{form}", time.time(), ""
                out, log = args.out / name, args.out / f"{name}.log"
                shutil.rmtree(out, ignore_errors=True)
                try:
                    *before, last = DOORS[door](doors, radiation, form, out)
                    for command in before:
                        if call(command, args.out / f"{name}.before.log"):
                            raise RuntimeError(f"the step before it failed, {name}.before.log")
                    code = call([*last, "--outdir", out, "--tiles", "on" if form == "tiles" else "off"], log)
                    said = log.read_text(errors="replace") + "".join(
                        p.read_text(errors="replace") for p in sorted(out.rglob("*.log"))[:20])
                    if code:
                        lines = [l for l in log.read_text(errors="replace").splitlines() if l.strip() and l[0] != "{"]
                        why = f"rc {code}: " + " / ".join(lines[-3:])[:600]
                    else:
                        kept[form] = digests(out)
                    if not code and bool(IN_TILES.search(said)) != (form == "tiles"):
                        why = "ran whole" if form == "tiles" else "ran in tiles"
                    elif form == "tiles" and not code and door in PREPARE_THEIR_OWN:
                        whole = args.out / f"{name}-again-whole"
                        shutil.rmtree(whole, ignore_errors=True)
                        if ended := call([*doors.again(out), "--outdir", whole], whole.with_suffix(".log")):
                            raise RuntimeError(f"the whole domain from its files ended with {ended}, {whole.name}.log")
                        compare("in tiles against the whole domain from its files", digests(whole), kept["tiles"])
                        shutil.rmtree(whole, ignore_errors=True)
                    elif form == "tiles" and kept.get("tiles") and kept.get("whole"):
                        compare("in tiles against the whole domain", kept["whole"], kept["tiles"])
                except Differs as error:
                    why = str(error)[:600]
                except (OSError, RuntimeError, subprocess.TimeoutExpired, AttributeError, ValueError) as error:
                    why = f"{type(error).__name__}: {error}"[:600]
                red += bool(why)
                rows.append((name, "RED" if why else "green", f"{time.time() - began:.0f} s", why or f"{len(kept[form])} arrays"))
                print("\t".join(rows[-1]), flush=True)
                if not why:
                    shutil.rmtree(out, ignore_errors=True)
    (args.out / "doors.tsv").write_text("".join("\t".join(row) + "\n" for row in rows))
    print(f"{'RED' if red else 'GREEN'}: {len(rows) - red} of {len(rows)} starts through {len(args.door)} doors are green")
    return bool(red)


if __name__ == "__main__":
    raise SystemExit(main())
