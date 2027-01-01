"""``gpuwm hunt``: planning, the chain of nests, going on after a stop, and what it says.

The engine is a small program here (``ENGINE``) with the options, lines and files of ``gpuwm downscale``; the storm finder
is a set of functions.  No card, no netCDF, no network.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import hunt, hunt_forecast, hunt_maps, hunt_plan, hunt_run, hunt_storms
from gpuwm.explain import add_explain_flag
from gpuwm.hunt_plan import HuntStop, stamp, when

START = datetime(2024, 5, 25, 21)

ENGINE = r'''
import csv, json, os, re, signal, sys, time, zlib
from datetime import datetime, timedelta
F = "%Y-%m-%d_%H_%M_%S"
args = sys.argv[2:]
files = []
while args and not args[0].startswith("--"):
    files.append(args.pop(0))
one, flags = {}, {"--no-soundings", "--follow-path-again", "--carry-on", "--dry-run", "--auto-vram", "--parent-pressure", "--accept-parent-cadence", "--parent-terrain"}
while args:
    word = args.pop(0)
    one[word] = True if word in flags else args.pop(0)
with open(os.environ["HUNT_CALLS"], "a") as calls:
    calls.write(json.dumps({"do": sys.argv[1], "files": files, **one}) + "\n")
if sys.argv[1] in ("go", "resume"):          # a forecast of as many seconds as its configuration says
    seconds = float(re.search(r"run_seconds = ([0-9.]+)", open(files[0]).read())[1])
    every = float(re.search(r"history_interval_s = ([0-9.]+)", open(files[0]).read())[1])
    folder = one["--outdir"] + "/chain/run/wrfout"; os.makedirs(folder, exist_ok=True)
    for k in range(int(seconds // every) + 1):
        t = datetime(2024, 5, 25, 21) + timedelta(seconds=k * every)
        open(f"{folder}/wrfout_d01_{t.strftime(F)}", "w").write("x")
        if sys.argv[1] == "go" and k == int(os.environ.get("HUNT_GO_FAILS", "-1")): sys.exit(os.environ.get("HUNT_GO_SAYS", "gpuwm go: the power went out"))
        if k == 1: open(one["--outdir"] + "/chain/run/gpuwmrst_d01_made.npz", "w").write("x")
        if os.environ.get("HUNT_GO_PACE"):
            json.dump({"model_elapsed_seconds": k * every}, open(one["--outdir"] + "/new", "w"))
            os.replace(one["--outdir"] + "/new", one["--outdir"] + "/run-progress.json"); time.sleep(float(os.environ["HUNT_GO_PACE"]))
    sys.exit(0)
nx = int(one["--child-size"].split(",")[0]); ratio = int(one["--ratio"]); dt = {1: 5.0}.get(ratio, 5.0 / ratio)
box = nx * 1000.0 / ratio                 # asked straight in a 1 km forecast
need = (1.0 + nx * nx * 64 * 1.2e-6) * 2**30        # 405: 13.6 GiB, 360: 11 GiB
if "--dry-run" in one:
    budget = float(one.get("--vram-gib") or os.environ["HUNT_FREE_GIB"]) * 0.92 * 2**30
    if need > budget and os.environ.get("HUNT_NO_TILES"):
        sys.exit("gpuwm downscale: the child needs more than the card has. The way out is a smaller child")
    streamed = need > budget
    json.dump({"memory": {"peak_envelope_bytes": need, "budget_bytes": budget, "fits": not streamed},
               "streaming": {"mode": "streamed" if streamed else "resident", "budget_bytes": budget, "peak_envelope_bytes": need,
                             "streamed_peak_bytes": 5 * 2**30, "tile": {"nx": 100} if streamed else None},
               "child_grid": {"nx": nx, "nz": 64, "dt": dt}}, open(one["--out"] + ".downscale-plan.json", "w"))
    sys.exit(0)
out = one["--out"]; kind = os.path.basename(out)
def term(*_): sys.exit(143)
signal.signal(signal.SIGTERM, term)
times = [datetime.strptime(os.path.basename(p)[11:], F) for p in files]
every, step, domain = int(one["--follow-every"]), int(one["--output-interval-seconds"]), int(one["--parent-domain"]) + 1
moves = [times[0] + timedelta(seconds=k * every) for k in range(int((times[-1] - times[0]).total_seconds() // every))] + [times[-1]]
if times[-1] == moves[-2]: moves.pop()
record_path, record = out + "/moving-child.json", {"segments": []}
if "--carry-on" in one:
    record = json.load(open(record_path))
    held = lambda row: [f"{out}/segments/s{row['index']:02d}/{n}" for n in os.listdir(f"{out}/segments/s{row['index']:02d}") if n.startswith("gpuwmrst")]
    while record["segments"] and not held(record["segments"][-1]): record["segments"].pop()
    last = held(record["segments"][-1])[0]
    if open(last).read() == "cut": sys.exit(f"gpuwm downscale: {os.path.basename(last)}: File is not a zip file")
    for name in os.listdir(out):
        if name.startswith("wrfout") and datetime.strptime(name[11:], F) > datetime.strptime(record["segments"][-1]["end"], "%Y-%m-%dT%H:%M:%SZ"):
            os.unlink(out + "/" + name)
else:
    if os.path.exists(out): sys.exit("gpuwm downscale: --out " + out + " already holds files")
    os.makedirs(out + "/segments")
    if os.environ.get("HUNT_OOM") and nx > int(os.environ["HUNT_OOM"]):
        sys.exit("gpuwm downscale: OutOfMemoryError: the card is full")
done = len(record["segments"])
def say(**event): print(json.dumps(event), flush=True)
for k in range(done, len(moves) - 1):
    text = open(one["--follow-path"], "rb").read()
    rows = {row["valid_time"]: row for row in csv.DictReader(text.decode().splitlines())}
    here = rows[moves[k].strftime("%Y-%m-%d_%H:%M:%S")]
    say(event="path_read", segment=k + 1, changed=False, child_ij=[0, 0], path_crc32=zlib.crc32(text))
    print(f"gpuwm downscale --follow: segment {k + 1} of {len(moves) - 1}, child at lattice (1, 1)", flush=True)
    piece = f"{out}/segments/s{k:02d}"; os.makedirs(piece, exist_ok=True); os.makedirs(piece + "-parent", exist_ok=True)
    t = moves[k] + timedelta(seconds=0 if k == 0 else step)
    while t <= moves[k + 1]:
        name = f"wrfout_d{domain:02d}_{t.strftime(F)}"
        open(piece + "/" + name, "w").write(here["lat"] + "," + here["lon"]); os.link(piece + "/" + name, out + "/" + name)
        say(event="output_committed", domain=domain, path=os.path.abspath(piece + "/" + name))
        say(event="model_progress", nest_seconds=(t - moves[0]).total_seconds())
        time.sleep(float(os.environ.get("HUNT_PACE", "0.002")))
        if os.path.abspath(out + "/" + name) == os.environ.get("HUNT_HOLD"): time.sleep(60)     # until it is ended
        fail = os.environ.get("HUNT_FAIL", "")
        if fail == kind + str(k) and not os.path.exists(out + "/../failed-once"):
            open(out + "/../failed-once", "w"); sys.exit("gpuwm downscale: the pressure is lost at step 7")
        t += timedelta(seconds=step)
    open(f"{piece}/gpuwmrst_d{domain:02d}_{moves[k + 1].strftime(F)}.npz", "w").write("x")
    record["segments"].append({"index": k, "result": "PASS", "start": moves[k].strftime("%Y-%m-%dT%H:%M:%SZ"),
                               "end": moves[k + 1].strftime("%Y-%m-%dT%H:%M:%SZ"), "lon": here["lon"]})
    json.dump(record, open(record_path + ".new", "w")); os.replace(record_path + ".new", record_path)
json.dump({"result": "PASS"}, open(out + "/report.json", "w"))
'''


CONFIG = """[experiment]
start_time = "2024-05-25T21:00:00"
run_seconds = 21600.0
restart_interval_s = 3600.0
[shared]
nz = 50
[[domain]]
grid_id = 1
nx = 320
ny = 320
dx = 1000.0
history_interval_s = 3600.0
"""


def a_storm(name="S1", first=30, last=150, score=90.0, fit=None, **more):
    """A storm of the finder's answer: it moves east at 13 m/s."""
    place = lambda minute: (33.5, round(-98.8 + 0.0084 * minute, 5))
    path = [[stamp(START + timedelta(minutes=m)), *place(m)] for m in range(max(0, first - 45), last + 46)]
    track = [{"time": stamp(START + timedelta(minutes=m)), "lat": place(m)[0], "lon": place(m)[1], "uh_0_3km_m2s2": 100 + 300 * (80 <= m <= 110)}
             for m in range(first, last + 1, 5)]
    return {"id": name, "score": score, "fit": fit, "asked": None, "sign": 1, "turns": "cyclonic", "first": stamp(START + timedelta(minutes=first)),
            "last": stamp(START + timedelta(minutes=last)), "strong_from": stamp(START + timedelta(minutes=first + 20)), "most": {},
            "strongest_last": stamp(START + timedelta(minutes=110)), "motion": {"speed_ms": 13.0, "towards": "E"}, "radius_km": 6.0,
            "path_error_km": 1.5, "inflow": {"towards_east": 0.82, "towards_north": -0.57, "speed_ms": 20.0, "from": "SE",
                                              "core_reach_km": {"west": 6.8, "east": 6.9, "south": 0.0, "north": 7.8}},
            "track": track, "path": path, **more}


class Bench:
    """A forecast folder, the stand-ins, and the command."""

    def __init__(self, root: Path, patch):
        self.root, self.patch, self.calls_file = root, patch, root / "calls.jsonl"
        self.storms = [a_storm(), a_storm("S2", first=60, last=200, score=60.0), a_storm("S3", fit="it lasts 20 minutes (at least 30)", score=30.0)]
        self.found, self.looked, self.over, self.goes, self.drawn, self.again_says, self.sums = 0, [], None, None, [], {}, []
        self.dx, self.nx, self.checkpoint = 1000.0, 320, root / "gpuwmrst.npz"
        self.card = {"name": "RTX 5070 Ti", "total_gib": 16.0, "free_gib": 15.5, "assumed": False}
        self.forecast = root / "run-x"
        self.frames(range(0, 361, 5))
        engine = root / "engine.py"
        engine.write_text(ENGINE)
        patch.setenv("HUNT_CALLS", str(self.calls_file))
        patch.setenv("HUNT_FREE_GIB", "15.5")
        patch.setattr(hunt_plan, "engine", lambda: [sys.executable, "-I", "-S", str(engine)])
        patch.setattr(hunt_plan, "_look_at", lambda path: {"dx": self.dx, "nx": self.nx, "ny": self.nx, "nz": 50, "mp": 28,
                                                            "corner": (32.0, -100.0), "middle": (33.6, -98.2)})
        self.prepared = root / "run-x" / "chain" / "prep"
        patch.setattr("gpuwm.resume.discover_prepared_roots", lambda place: [self.prepared] if self.prepared.is_dir() else [])
        patch.setattr("gpuwm.downscale._resolve_parent_restart", self.latest)
        patch.setattr(hunt_plan, "card_now", lambda: self.card and dict(self.card))
        patch.setattr(hunt_plan, "fast_steps", lambda config: False)
        usage = type("Usage", (), {"total": 10 ** 13, "used": 10 ** 12, "free": 9 * 10 ** 12})
        patch.setattr("shutil.disk_usage", lambda path: usage)
        for name in ("find", "again", "look", "sum", "say_list"):
            patch.setattr(hunt_storms, name, getattr(self, name), raising=False)
        for name in ("draw", "overview", "results"):
            patch.setattr(hunt_maps, name, getattr(self, name), raising=False)

    def frames(self, minutes):
        folder = self.forecast / "forecast" / "wrfout"
        folder.mkdir(parents=True, exist_ok=True)
        for path in folder.iterdir():
            path.unlink()
        for minute in minutes:
            (folder / f"wrfout_d01_{START + timedelta(minutes=minute):%Y-%m-%d_%H_%M_%S}").write_text("x")

    def latest(self, spec, frames, domain):
        made = list((self.out / "forecast").rglob("gpuwmrst_d01_made.npz"))
        if self.checkpoint is None and not (made and "hunt-" in str(frames[0])):
            raise ValueError("no complete gpuwmrst checkpoint set")
        return made[0] if self.checkpoint is None else self.checkpoint

    # the finder
    def find(self, files, domain, at, out, edge_km=0.0):
        self.found += 1
        self.at = list(at)
        more = [a_storm(f"P{k + 1}", asked=k + 1, asked_all=[k + 1], score=5.0, by_hand=True, peak={"time": row["time"], "lat": row["lat"], "lon": row["lon"]}) for k, row in enumerate(at)]
        return {"schema": "gpuwm.hunt-storms.v1", **({"forecast": {"folder": str(Path(files[0]).parent)}} if files else {}), "settings": {"min_uh": 75}, "storms": [json.loads(json.dumps(s)) for s in self.storms + more]}

    def again(self, request):
        self.again_request = request
        start = when(request["outer_start"]) + timedelta(minutes=30)
        end = stamp(start + timedelta(minutes=request["minutes"])) if request["minutes"] else None
        return {"start": stamp(start), "end": end, "alive_until": stamp(hunt_plan.frame_time(request["files"][-1]) - timedelta(minutes=50)),
                "low_shift": {"east_km": 1.0, "north_km": 0.0}, "off_km": 2.0, "path": request["path"], **self.again_says}

    def look(self, request):
        self.looked.append(request)
        last = stamp(hunt_plan.frame_time(request["files"][-1]))
        over = self.over and self.over.get(request["stage"])
        goes = {"east_km": 3.0, "north_km": 0.0} if self.goes else request["goes"]
        path = [[row[0], row[1], row[2] + (0.03 if self.goes else 0.0)] for row in request["path"]]
        return {"looks": [{"time": stamp(hunt_plan.frame_time(path)), "updrafts": []} for path in request["files"]], "alive": not over, "last_alive": last,
                "over": {"since": over, "at": last} if over and last >= over else None, "goes": goes, "path": path}

    def sum(self, request, behind=False):
        self.sums.append(request)
        return {"stage": request["stage"], "files": len(request["files"])}

    def say_list(self, storms, plan):
        return "LIST " + " ".join(storm["id"] for storm in storms["storms"])

    # the maps
    def draw(self, folder, stage, files):
        self.drawn.append((Path(folder).name, stage, len(files)))
        return {"drawn": len(files), "missing": 0}

    def overview(self, folder):
        pass

    def results(self, folder):
        (Path(folder) / "storm.txt").write_text("text")

    # the command
    def __call__(self, *words, forecast=None):
        parser = argparse.ArgumentParser()
        hunt.register_cli(parser.add_subparsers())
        add_explain_flag(parser._subparsers._group_actions[0].choices["hunt"])
        return hunt.main(parser.parse_args(["hunt", str(forecast or self.forecast), *words]))

    @property
    def out(self):
        return self.root / "hunt-run-x"

    def runs(self):
        """The calls that ran a nest."""
        calls = [json.loads(line) for line in self.calls_file.read_text().splitlines()] if self.calls_file.exists() else []
        return [call for call in calls if "--dry-run" not in call and call["do"] == "downscale"]

    def forecasts(self):
        """The calls that ran a forecast."""
        calls = [json.loads(line) for line in self.calls_file.read_text().splitlines()] if self.calls_file.exists() else []
        return [call for call in calls if call["do"] != "downscale"]

    def input_kept(self):
        self.prepared.mkdir(parents=True)
        (self.prepared / "experiment.toml").write_text(CONFIG)
        (self.prepared / "namelist.wps").write_text("&share\n/\n")

    def segments(self, storm="S1", stage="outer"):
        return json.loads((self.out / storm / stage / "moving-child.json").read_text())["segments"]


@pytest.fixture
def bench(tmp_path, monkeypatch):
    return Bench(tmp_path, monkeypatch)


# --- the plan ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("dx,chain,metres", [(500, (None, 2, 2), 125), (1000, (None, 3, 3), 111.1), (1500, (None, 5, 3), 100), (2000, (2, 3, 3), 111.1),
                                             (3000, (3, 3, 3), 111.1), (4000, (4, 3, 3), 111.1), (4500, (5, 3, 3), 100)])
def test_the_ratios_of_every_forecast(dx, chain, metres):
    assert hunt_plan.chain_of(dx) == chain
    wide, outer, fine = chain
    assert dx / (wide or 1) / outer / fine == pytest.approx(metres, abs=0.1)


def test_the_next_coarser_spacings():
    assert hunt_plan.coarser_chains(3, 3, 1000.0) == [(3, 3), (3, 2), (2, 2)]
    assert hunt_plan.coarser_chains(2, 2, 500.0) == [(2, 2)]
    assert hunt_plan.coarser_chains(5, 3, 1500.0) == [(5, 3), (5, 2), (4, 2), (3, 2)]


def _planned(bench, free, total=None, **choice):
    bench.card.update(free_gib=free, total_gib=total or free)
    bench.patch.setenv("HUNT_FREE_GIB", str(free))
    forecast = hunt_plan.read_forecast(bench.forecast)
    storms = bench.find([], 1, [], None)
    return hunt_plan.make(storms, choice, forecast, card=bench.card, folder=bench.root / "asked")


@pytest.mark.parametrize("free,metres,tiles,least,most", [
    (23.0, 111, False, 45, 45), (15.5, 111, False, 45, 45), (11.0, 167, False, 45, 45), (6.75, 167, False, 40, 45), (5.0, 250, False, 40, 45),
    (2.5, 167, True, 45, 45)])
def test_what_a_card_gets(bench, free, metres, tiles, least, most):
    nest = _planned(bench, free)["nests"][0]
    outer, fine = nest["stages"]
    assert (round(fine["dx_m"]), fine["tiles"]) == (metres, tiles)
    assert least <= fine["box_km"] <= most
    assert outer["nx"] % outer["ratio"] == 0 == fine["nx"] % fine["ratio"]
    # The fine box, the ground of its own around it and both moves have room in the outer one
    assert outer["box_km"] >= fine["box_km"] + 2 * 18 * outer["dx_m"] / 1000 + 13 * 1.2
    assert f"{metres} m" in nest["why_grid"]


def test_a_card_that_holds_nothing_is_told(bench):
    bench.patch.setenv("HUNT_NO_TILES", "1")
    with pytest.raises(HuntStop, match=r"has 2.5 GB free and the smallest nest \(250 m, 40 x 40 km\) needs"):
        _planned(bench, 2.5)


def test_the_times_and_the_place_of_the_boxes(bench):
    nest = _planned(bench, 15.5)["nests"][0]
    outer, fine = nest["stages"]
    # The storm's first point is at 21:30, strong from 21:50, last 23:30
    assert (outer["start"], outer["end"]) == ("2024-05-25T21:20:00Z", "2024-05-26T00:15:00Z")
    assert (fine["start"], fine["end"]) == ("2024-05-25T21:50:00Z", "2024-05-26T00:15:00Z")
    assert (outer["output_s"], outer["move_s"], fine["output_s"], fine["move_s"]) == (60, 900, 60, 300)
    # Both boxes reach farther to the south-east, where the low-level air comes from
    assert 0 < fine["offset"]["east_km"] < outer["offset"]["east_km"]
    assert outer["offset"]["north_km"] < fine["offset"]["north_km"] < 0
    nest = _planned(bench, 15.5, minutes=20)["nests"][0]
    short = nest["stages"]
    # Which 20 minutes it will be the outer nest says; they can be its last ones
    assert nest["ends"].endswith(f"at the latest {when(short[0]['end']):%H:%M} UTC"), nest["ends"]
    assert short[1]["output_s"] == 30 and when(short[1]["end"]) - when(short[1]["start"]) == timedelta(minutes=20)
    assert when(short[0]["end"]) - when(short[1]["end"]) >= timedelta(minutes=30)


def test_missing_maps_are_drawn_by_the_same_command(bench, capsys):
    with bench.patch.context() as patch:
        patch.setattr(hunt_maps, "draw", lambda folder, stage, files: {"drawn": 0, "missing": len(files)})
        assert bench("--minutes", "20", "--delete-files") == 69
    assert "some maps are missing: the same command again draws them" in capsys.readouterr().err
    runs, bench.drawn = len(bench.runs()), []
    assert bench("--minutes", "20", "--delete-files") == 0
    assert len(bench.runs()) == runs and {row[1] for row in bench.drawn} == {"outer", "fine"}
    assert "already" not in capsys.readouterr().err
    assert bench("--minutes", "20") == 0 and re.findall(r"S1 is done[^:]*", capsys.readouterr().err) == ["S1 is done already"]


def test_a_place_without_a_storm_is_hunted_around_its_time(bench):
    bench.storms = [a_storm("P1", by_hand=True, asked=1, score=0.0, peak={"time": "2024-05-25T23:00:00Z", "lat": 33.5, "lon": -98.0})]
    fine = _planned(bench, 15.5, minutes=30)["nests"][0]["stages"][1]
    assert (fine["start"], fine["end"]) == ("2024-05-25T22:45:00Z", "2024-05-25T23:15:00Z")


def test_a_coarse_forecast_gets_a_third_nest(bench):
    bench.dx = 3000.0
    stages = _planned(bench, 15.5)["nests"][0]["stages"]
    assert [(stage["stage"], round(stage["dx_m"]), stage["domain"], stage["parent"]) for stage in stages] == [
        ("wide", 1000, 2, "forecast"), ("outer", 333, 3, "wide"), ("fine", 111, 4, "outer")]


# --- the chain ---------------------------------------------------------------------------------------------------------

def test_a_hunt_from_start_to_end(bench, capsys):
    assert bench() == 0
    outer, fine = bench.runs()
    assert [Path(name).name for name in (outer["files"][0], outer["files"][-1])] == ["wrfout_d01_2024-05-25_21_20_00", "wrfout_d01_2024-05-26_00_15_00"]
    assert outer["--parent-restart"] == str(bench.checkpoint) and outer["--parent-domain"] == "1"
    assert fine["files"][0] == "outer/wrfout_d02_2024-05-25_21_50_00" and fine["--parent-domain"] == "2"
    assert Path(fine["--parent-restart"]).name == "gpuwmrst_d02_2024-05-26_00_15_00.npz"
    assert outer["--follow-path-again"] and outer["--physics-profile"] == "parent" and outer["--les-closure"] == "tke"
    out = bench.out
    assert json.loads((out / "state.json").read_text())["storms"]["S1"]["step"] == "done"
    for name in ("storms.json", "plan.json", "hunt.log", "S1/storm.json", "S1/storm.txt", "S1/again.json", "S1/path-outer.csv", "S1/path-fine.csv"):
        assert (out / name).is_file(), name
    assert [request["stage"] for request in bench.sums] == ["outer", "fine"]
    assert {stage for _, stage, _ in bench.drawn} == {"outer", "fine"}
    # Every second minute was looked at, once
    looks = [json.loads(line)["time"] for line in (out / "S1" / "looks-outer.jsonl").read_text().splitlines()]
    assert len(looks) == len(set(looks)) >= 5
    said = capsys.readouterr().err
    assert "S1 is done" in said and "Traceback" not in said
    # Of the old pieces only the last ones have a checkpoint
    assert 1 <= len(list((out / "S1" / "outer").glob("segments/s*/gpuwmrst*"))) <= 4
    # The forecast's own folder is as it was
    assert {path.name for path in bench.forecast.iterdir()} == {"forecast"}
    # Once more: everything is there
    before = len(bench.runs())
    assert bench() == 0 and len(bench.runs()) == before and bench.found == 1


def test_the_corrected_path_reaches_the_moves_to_come(bench):
    bench.goes = True
    bench.patch.setenv("HUNT_PACE", "0.05")
    assert bench("--minutes", "20") == 0
    segments = bench.segments()
    planned = hunt_plan.moved(*bench.storms[0]["path"][30][1:], *(json.loads((bench.out / "plan.json").read_text())["nests"][0]["stages"][0]["offset"].values()))
    assert float(segments[0]["lon"]) == pytest.approx(planned[1], abs=1e-4)      # 21:30, as planned
    assert float(segments[-1]["lon"]) > float(segments[0]["lon"]) + 0.03
    track = json.loads((bench.out / "S1" / "track-outer.json").read_text())
    assert track["goes"][0][1:] == [0.0, 0.0] and track["goes"][-1][1:] == pytest.approx([2.78, 0.0], abs=0.02)
    # Every move of the record has the row of the path it was placed by
    rows = {row[0]: row[2] for row in track["rows"]}
    assert all(float(segment["lon"]) == rows[segment["start"]] for segment in segments)


@pytest.mark.parametrize("km,first", [(0.4, None), (2.5, 2), (3.5, 1)])
@pytest.mark.parametrize("late", [False, True])
def test_a_small_correction_leaves_what_the_engine_has_ready(bench, tmp_path, km, first, late):
    """The engine makes the next place ready while a move runs: only a large correction is worth throwing that away."""
    stage = {"stage": "outer", "start": "2024-05-25T21:30:00Z", "end": "2024-05-25T22:30:00Z", "move_s": 900, "nx": 360, "dx_m": 333.33,
             "offset": {"east_km": 5.0, "north_km": 0.0}}
    (tmp_path / "S1").mkdir()
    path = bench.storms[0]["path"]
    if late:    # nor is an updraft followed that is there before the storm is
        first = {None: None, 2: None, 1: 3}[first]
    track = hunt_run.Track(argparse.Namespace(dir=lambda name: tmp_path / name), "S1", stage, path, when(stage["start"]), 1,
                           there_from=when("2024-05-25T22:01:00Z") if late else None)
    track.go_on(None)
    for move in range(1, 5):
        track.move_began(move, max(track.written, key=list(track.written).index))
        for _ in range(3):
            request = track.request([])
            track.answered(request, {"looks": [], "path": [[at, *hunt_plan.moved(lat, lon, km, 0.0)] for at, lat, lon in path]})
    assert [row[1] for row in track.goes] == pytest.approx([0.0 if first is None or n < first else km for n in range(4)], abs=0.03)


def _stopped(bench, at: Path, *words, by=hunt_run.Stopped):
    """The command, ended when ``at`` is there."""
    real = hunt_run.Progress.read

    def read(self, line, track):
        real(self, line, track)
        if at.exists():
            raise by

    with bench.patch.context() as patch:
        patch.setattr(hunt_run.Progress, "read", read)
        patch.setenv("HUNT_HOLD", str(at))
        return bench(*words)


@pytest.mark.parametrize("at", ["S1/outer/wrfout_d02_2024-05-25_21_24_00", "S1/outer/wrfout_d02_2024-05-25_22_24_00", "S1/fine/wrfout_d03_2024-05-25_21_53_00",
                                "S1/fine/wrfout_d03_2024-05-25_23_02_00"])
def test_the_same_command_goes_on_after_a_stop(bench, at, capsys):
    assert _stopped(bench, bench.out / at) == 130
    assert "The same command again goes on" in capsys.readouterr().err
    before = len(bench.runs())
    assert bench() == 0
    assert re.search(r"S1 goes on where it stopped, about \d+ (min|h)", capsys.readouterr().err)
    again = bench.runs()[before:]
    first_piece = at.endswith(("21_24_00", "21_53_00"))
    assert again[0]["--out"] == at.split("/")[1] and ("--carry-on" in again[0]) is not first_piece
    assert bench.found == 1 and len(again) == (2 if "outer" in at else 1)
    for stage in ("outer", "fine"):
        times = [json.loads(line)["time"] for line in (bench.out / "S1" / f"looks-{stage}.jsonl").read_text().splitlines()]
        assert times == sorted(set(times))


@pytest.mark.parametrize("module,name,again_run", [(hunt_storms, "again", 1), (hunt_storms, "sum", 0), (hunt_maps, "results", 0)])
def test_a_stop_between_the_nests_costs_no_nest(bench, module, name, again_run):
    def stops(*any, **more):
        raise hunt_run.Stopped

    with bench.patch.context() as patch:
        patch.setattr(module, name, stops)
        assert bench("--minutes", "20") == 130
    before = len(bench.runs())
    assert bench("--minutes", "20") == 0
    assert len(bench.runs()) == before + again_run and (bench.out / "S1" / "storm.txt").is_file()


def test_a_machine_that_went_off_leaves_no_half_file(bench):
    """What a power cut leaves: a file begun and not whole, a record of a finished move, no word of an end."""
    _stopped(bench, bench.out / "S1/outer/wrfout_d02_2024-05-25_22_24_00")
    state = bench.out / "state.json"
    state.with_name(".state.json.new").write_text("{")
    track = bench.out / "S1" / "looks-outer.jsonl"
    track.write_text(track.read_text() + '{"time": "2024-05-25T22:2')
    state.write_text("")
    assert bench() == 0 and "--carry-on" in bench.runs()[1]


def test_what_a_killed_hunt_left_running_is_ended_first(bench, capsys):
    import subprocess

    from gpuwm import proc_identity
    left = subprocess.Popen([sys.executable, "-I", "-S", "-c", "import time; time.sleep(600)"])
    record = bench.out / "log" / "running.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(proc_identity.identify(left.pid)))
    threading.Thread(target=left.wait, daemon=True).start()
    assert bench("--minutes", "20") == 0
    assert left.poll() is not None and not record.exists()
    assert "that one is ended first" in capsys.readouterr().err


def test_a_storm_that_is_over_ends_its_nest_and_the_fine_one_follows(bench, capsys):
    bench.over = {"outer": "2024-05-25T23:00:00Z"}
    bench.patch.setenv("HUNT_PACE", "0.01")
    assert bench() == 0
    ended = json.loads((bench.out / "S1" / "outer" / "storm-over.json").read_text())
    assert ended["at"] < "2024-05-26T00:15:00Z"
    outer, fine = bench.runs()
    assert fine["files"][-1] < "outer/wrfout_d02_2024-05-26_00_15_00"
    assert Path(bench.out / "S1" / fine["files"][-1]).is_file()
    assert "no rotating updraft since 23:00 UTC" in capsys.readouterr().err


def test_nothing_left_in_the_outer_nest_means_no_fine_one(bench, capsys):
    bench.again_says = {"start": None}
    assert bench() == 0
    assert len(bench.runs()) == 1 and "there is no fine nest" in capsys.readouterr().err


def test_a_card_that_fills_up_gets_the_next_box(bench, capsys):
    bench.patch.setenv("HUNT_OOM", "360")
    assert bench() == 0
    runs = [run for run in bench.runs() if run["--out"] == "fine"]
    assert [(run["--ratio"], run["--child-size"]) for run in runs] == [("3", "405,405"), ("2", "270,270")]
    assert "takes 167 m" in capsys.readouterr().err


def test_a_failure_goes_on_from_the_last_finished_move(bench, capsys):
    bench.patch.setenv("HUNT_FAIL", "outer2")
    assert bench() == 0
    assert "--carry-on" in bench.runs()[1]
    assert "the pressure is lost at step 7" in capsys.readouterr().err


def test_a_storm_added_later_leaves_the_first_one(bench):
    assert bench("--minutes", "20") == 0
    plan = json.loads((bench.out / "plan.json").read_text())["nests"][0]
    count = len(bench.runs())
    assert bench("--minutes", "20", "--storms", "2") == 0
    assert json.loads((bench.out / "plan.json").read_text())["nests"][0] == plan
    assert len(bench.runs()) == count + 2 and (bench.out / "S2" / "storm.json").is_file()


def test_the_second_storm_is_not_one_the_first_nest_has_too(bench):
    bench.storms[1]["covered_by"] = "S1"
    bench.storms[2]["fit"] = None
    assert bench("--list", "--storms", "2") == 0
    plan = json.loads((bench.out / "log" / "listed.json").read_text())
    assert [nest["storm"] for nest in plan["nests"]] == ["S1", "S3"]
    assert plan["not_run"] == [{"storm": "S2", "why": "the nest of S1 has it too"}]


def test_a_forecast_that_changed_is_another_hunt(bench, capsys):
    assert bench("--minutes", "20") == 0
    bench.frames(range(0, 301, 5))
    os.utime(bench.forecast / "forecast" / "wrfout" / "wrfout_d01_2024-05-25_21_00_00", (1, 1))
    assert bench("--minutes", "20") == 2 and "have changed since the hunt in" in capsys.readouterr().err


def test_another_spacing_is_refused_once_a_nest_has_begun(bench, capsys):
    _stopped(bench, bench.out / "S1/outer/wrfout_d02_2024-05-25_22_24_00")
    capsys.readouterr()
    assert bench("--dx", "167") == 2
    assert "S1 was begun with 111 m; --outdir another folder for 167 m" in capsys.readouterr().err


def test_files_go_when_asked(bench):
    assert bench("--delete-files") == 0
    assert not list((bench.out / "S1").rglob("wrfout_d*")) and (bench.out / "S1" / "storm.json").is_file()
    count = len(bench.runs())
    assert bench("--delete-files") == 0 and len(bench.runs()) == count


def test_the_disk_that_fills_up_stops_in_order(bench, capsys):
    usage = type("Usage", (), {})
    real = hunt_run.shutil.disk_usage

    def full(path):
        there = usage()
        there.total, there.free = 10 ** 12, 3e9 if (bench.out / "S1/outer/wrfout_d02_2024-05-25_22_24_00").exists() else 9e11
        return there

    bench.patch.setattr(hunt_run, "DISK_EVERY_S", 0.0)
    bench.patch.setattr("shutil.disk_usage", full)
    bench.patch.setenv("HUNT_HOLD", str(bench.out / "S1/outer/wrfout_d02_2024-05-25_22_24_00"))
    assert bench() == 2
    bench.patch.delenv("HUNT_HOLD")
    said = capsys.readouterr().err
    assert "with 3.0 GB left on the disk; nothing is lost" in said
    bench.patch.setattr("shutil.disk_usage", real)
    bench.patch.setattr(hunt, "_room", lambda *any: None)
    assert bench() == 0 and "--carry-on" in bench.runs()[1]


# --- the list and the refusals -----------------------------------------------------------------------------------------

def test_the_list_runs_nothing_and_needs_no_card(bench, capsys):
    bench.card = None
    assert bench("--list", "--storms", "2") == 0
    said = capsys.readouterr().out
    assert "LIST S1 S2 S3" in said and f"Run it:  gpuwm hunt {bench.forecast} --storms 2" in said
    assert bench.runs() == [] and not (bench.out / "S1").exists()
    plan = json.loads((bench.out / "log" / "listed.json").read_text())
    assert not (bench.out / "plan.json").exists()
    assert plan["card"]["assumed"] and [nest["storm"] for nest in plan["nests"]] == ["S1", "S2"]


def test_the_list_comes_also_while_something_else_holds_the_card(bench, capsys):
    bench.patch.setenv("HUNT_NO_TILES", "1")
    bench.patch.setenv("HUNT_FREE_GIB", "2.5")
    bench.card.update(free_gib=2.5)
    assert bench("--list") == 0
    said = capsys.readouterr().out
    assert said.startswith("LIST S1") and said.splitlines()[-1].startswith("Not now: The card has 2.5 GB free and the smallest nest")
    assert json.loads((bench.out / "log" / "listed.json").read_text())["nests"][0]["stages"][1]["dx_m"] == pytest.approx(111.11, abs=0.01)
    assert bench() == 2


@pytest.mark.parametrize("words,change,code,sentence", [
    ((), lambda b: b.storms.clear(), 3, "No storm in this forecast rotates enough"),
    ((), lambda b: b.storms.__delitem__(slice(0, 2)), 3, "The best one is S3: it lasts 20 minutes"),
    (("--storm", "S9"), None, 2, "There is no storm S9; this forecast has S1, S2, S3"),
    (("--storm", "S3"), None, 3, "S3 gets no nest: it lasts 20 minutes"),
    (("--at", "35,97"), None, 2, "is not LAT,LON@TIME"),
    (("--dx", "20"), None, 2, "less than 50 m that holds the storm (45 km) has more than 50 million cells"),
    (("--dx", "300"), None, 2, "coarser than 260 m does not make the vortices"),
    (("--storm", "S9"), lambda b: setattr(b, "card", None), 2, "There is no storm S9"),
    ((), lambda b: setattr(b, "card", None), 2, "no NVIDIA card"),
    ((), lambda b: setattr(b, "dx", 9000.0), 2, "This forecast has 9 km"),
    ((), lambda b: setattr(b, "nx", 90), 3, "grid is 90 km wide"),
])
def test_what_a_user_can_meet_is_one_sentence(bench, capsys, words, change, code, sentence):
    if change:
        change(bench)
    assert bench(*words) == code
    said = capsys.readouterr().err
    assert sentence in said and "Traceback" not in said
    assert bench.runs() == []


def test_a_folder_without_a_forecast(bench, capsys, tmp_path):
    (tmp_path / "empty").mkdir()
    assert bench(forecast=tmp_path / "empty") == 2
    assert "holds no output files (wrfout_d*)" in capsys.readouterr().err
    assert bench(forecast=tmp_path / "nowhere") == 2
    assert not (tmp_path / "hunt-empty").exists() and not (tmp_path / "hunt-nowhere").exists()


def test_a_full_disk_is_told_before_anything_runs(bench, capsys):
    usage = type("Usage", (), {"total": 10 ** 12, "free": 100e9})
    bench.patch.setattr("shutil.disk_usage", lambda path: usage)
    assert bench() == 2
    said = capsys.readouterr().err
    assert "S1 needs" in said and "are free on this disk" in said and " --minutes 30 (" in said and bench.runs() == []


def test_the_reasons_come_with_explain(bench, capsys):
    bench.card["free_gib"] = 11.0
    bench.patch.setenv("HUNT_FREE_GIB", "11.0")
    assert bench("--minutes", "20", "--explain") == 0
    said = capsys.readouterr().err
    assert "111.1 m, 45 km: in tiles, 13.6 GB" in said and "166.7 m, 45 km: in one piece, 6.6 GB" in said
    assert "S2 is not run: S1 has a higher score" in said


def test_one_hunt_in_a_folder(bench, capsys):
    bench.out.mkdir()
    lock = hunt.Lock(bench.out)
    assert bench() == 2
    assert f"already (pid {os.getpid()})" in capsys.readouterr().err
    lock.leave()


def test_a_place_of_ones_own(bench):
    assert hunt.place_and_time("-33.9,151.2@2024-05-06T23:30") == {"time": "2024-05-06T23:30:00Z", "lat": -33.9, "lon": 151.2}
    assert bench("--at", "33.5,-98.0@2024-05-25T22:30Z", "--minutes", "20") == 0
    assert [nest["storm"] for nest in json.loads((bench.out / "plan.json").read_text())["nests"]] == ["P1"]


def _plan(bench) -> dict:
    return {nest["storm"]: nest for nest in json.loads((bench.out / "plan.json").read_text())["nests"]}


def test_a_place_counts_for_its_own_command_and_keeps_its_name(bench, capsys):
    first, second = "33.5,-98.0@2024-05-25T22:30", "33.7,-97.0@2024-05-25T23:30"
    assert bench("--at", first, "--minutes", "20") == 0
    said = capsys.readouterr().err
    assert "No rotating storm is near the place you gave at 22:30 UTC" in said and re.search(r"The nearest is S1, \d+ km away at 22:30: --storm S1", said)
    nest = _plan(bench)["P1"]
    count = len(bench.runs())
    assert bench("--at", second, "--minutes", "20") == 0
    assert bench.at == [hunt.place_and_time(first), hunt.place_and_time(second)]
    assert len(bench.runs()) == count + 2 and (bench.out / "P2" / "outer").is_dir()
    assert _plan(bench)["P1"] == nest and _plan(bench)["P2"] != nest
    # A command without a place takes the best storm, not the places of the commands before.
    assert bench("--minutes", "20") == 0
    assert (bench.out / "S1" / "storm.json").is_file() and list(_plan(bench))[0] == "S1"


def test_a_begun_storm_keeps_its_plan_whatever_else_is_listed_or_hunted(bench, capsys):
    _stopped(bench, bench.out / "S1/outer/wrfout_d02_2024-05-25_22_24_00", "--dx", "167", "--minutes", "20")
    nest = _plan(bench)["S1"]
    assert round(nest["stages"][1]["dx_m"]) == 167
    assert bench("--list", "--storm", "S2") == 0
    assert _plan(bench) == {"S1": nest}
    assert bench("--storm", "S2") == 0
    # What S1 was asked with is not S2's.
    assert _plan(bench)["S1"] == nest and _plan(bench)["S2"]["asked"] == {"dx_m": None, "minutes": None}
    assert round(_plan(bench)["S2"]["stages"][1]["dx_m"]) == 111
    count = len(bench.runs())
    assert bench() == 0
    assert "--carry-on" in bench.runs()[count] and bench.runs()[count]["--child-size"] == "%d,%d" % (nest["stages"][0]["nx"], nest["stages"][0]["ny"])
    capsys.readouterr()
    assert bench() == 0
    said = capsys.readouterr().err
    assert "S1 is done already" in said and "That was 20 min of it. The whole storm: gpuwm hunt" in said


def test_five_minutes_and_sparse_output_have_two_files_for_the_question(bench):
    for every in (5, 15):
        bench.frames(range(0, 361, every))
        assert bench("--minutes", "5", "--outdir", str(bench.root / f"o{every}")) == 0
    calls = [json.loads(line) for line in bench.calls_file.read_text().splitlines()]
    assert min(len(call["files"]) for call in calls if "--dry-run" in call) >= 2


@pytest.mark.parametrize("asked,made", [(250, 250), (222, 250), (200, 167), (150, 167), (120, 111), (100, 111), (90, 83), (60, 67)])
def test_the_spacing_asked_for(bench, asked, made):
    nest = _planned(bench, 24.0, dx_m=float(asked), minutes=20)["nests"][0]
    assert int(nest["stages"][-1]["dx_m"]) in (made, made - 1)
    said = nest["why_grid"]
    assert ("as you asked" in said) is (asked == made) and (f"next to the {asked} m you asked for" in said) is (asked != made)


def test_maps_and_tidying_can_come_later(bench, capsys):
    assert bench("--minutes", "20", "--no-maps") == 0 and bench.drawn == []
    count = len(bench.runs())
    (bench.out / "index.html").write_text("")
    assert bench("--minutes", "20", "--no-maps") == 0 and bench.drawn == []
    said = capsys.readouterr().err
    assert "The page: open" in said and "The maps: open" not in said
    assert bench("--minutes", "20") == 0
    assert {row[1] for row in bench.drawn} == {"outer", "fine"} and len(bench.runs()) == count
    assert "S1 was hunted without maps; they are drawn now" in capsys.readouterr().err
    assert list((bench.out / "S1").rglob("wrfout_d*"))
    assert bench("--minutes", "20", "--delete-files") == 0
    assert not list((bench.out / "S1").rglob("wrfout_d*")) and len(bench.runs()) == count
    assert json.loads((bench.out / "S1" / "storm.json").read_text())["files"]["fine"] == "deleted"


def test_maps_that_can_no_longer_be_drawn_are_told(bench, capsys):
    assert bench("--minutes", "20", "--no-maps", "--delete-files") == 0
    assert bench("--minutes", "20") == 2
    assert "was hunted without maps and its output files are deleted" in capsys.readouterr().err


def test_a_checkpoint_that_cannot_be_read_costs_one_move(bench, capsys):
    _stopped(bench, bench.out / "S1/outer/wrfout_d02_2024-05-25_22_24_00")
    pieces = sorted((bench.out / "S1" / "outer").glob("segments/s*/gpuwmrst*"))
    pieces[-1].write_text("cut")
    count = len(bench.runs())
    assert bench() == 0
    said = capsys.readouterr().err
    assert "cannot be read" in said and "it goes on from the one before" in said
    assert len([run for run in bench.runs()[count:] if run["--out"] == "outer"]) == 2


def test_a_hunts_own_folder_and_one_that_holds_it_are_forecasts_too(bench):
    assert bench("--minutes", "20", "--outdir", str(bench.forecast / "mine")) == 0
    count = len(bench.runs())
    # The forecast's folder again, with the hunt in it; and the hunt's folder, which goes on there.
    assert bench("--minutes", "20", "--outdir", str(bench.forecast / "mine")) == 0
    assert bench("--minutes", "20", forecast=bench.forecast / "mine") == 0
    assert len(bench.runs()) == count


def test_an_outdir_that_is_a_file(bench, capsys):
    (bench.root / "x").write_text("")
    assert bench("--outdir", str(bench.root / "x")) == 2
    assert "is a file; --outdir takes a folder" in capsys.readouterr().err


def test_across_the_date_line_a_step_is_short():
    assert hunt_run._km(["", 52.0, 179.99], ["", 52.0, -179.99]) == pytest.approx((1.37, 0.0), abs=0.01)
    assert hunt_run._km(["", 52.0, -179.99], ["", 52.0, 179.99]) == pytest.approx((-1.37, 0.0), abs=0.01)


# --- the forecast ------------------------------------------------------------------------------------------------------

def test_the_input_of_another_forecast_is_not_taken(bench, capsys):
    bench.frames(range(0, 361, 60))
    bench.input_kept()
    config = bench.prepared / "experiment.toml"
    for wrong in (CONFIG.replace("05-25", "05-24"), CONFIG.replace("nx = 320", "nx = 300"), CONFIG.replace("dx = 1000.0", "dx = 3000.0")):
        config.write_text(wrong)
        assert bench("--minutes", "20") == 2 and bench.forecasts() == []
        assert "Its prepared input is not here either" in capsys.readouterr().err
    config.write_text(CONFIG)
    assert bench("--minutes", "20") == 0 and len(bench.forecasts()) == 1


def test_the_search_for_the_input_stays_in_the_run(tmp_path):
    run = tmp_path / "forecasts" / "run-1"
    files = run / "chain" / "run" / "wrfout"
    files.mkdir(parents=True)
    asks = lambda folder: hunt_forecast._run_folder(argparse.Namespace(files_dir=files, folder=folder))
    assert asks(tmp_path / "forecasts") == tmp_path / "forecasts"
    (run / "run-manifest.json").write_text("{}")
    assert asks(tmp_path / "forecasts") == run and asks(files) == files


def test_a_configuration_that_changed_is_another_hunt(bench, capsys, tmp_path):
    config = tmp_path / "run-x.toml"
    config.write_text(CONFIG)
    assert bench("--minutes", "20", forecast=config) == 0
    config.write_text("# a word\n" + CONFIG)
    assert bench("--minutes", "20", forecast=config) == 0
    capsys.readouterr()
    config.write_text(CONFIG.replace("2024-05-25", "2011-04-27"))
    for words in (("--list",), ("--minutes", "20")):
        assert bench(*words, forecast=config) == 2
        assert "run-x.toml has changed since the hunt in hunt-run-x began. --outdir another folder for the new one" in capsys.readouterr().err
    assert len(bench.forecasts()) == 1


def test_the_disk_is_asked_before_the_forecast(bench, capsys, tmp_path):
    config = tmp_path / "run-x.toml"
    config.write_text(CONFIG)
    assert hunt_forecast.takes_bytes(config) == pytest.approx(73 * 320 * 320 * 50 * 55 + 3.5e9)
    bench.patch.setattr("shutil.disk_usage", lambda path: type("Usage", (), {"total": 10 ** 12, "free": 40e9}))
    assert bench(forecast=config) == 2 and bench.forecasts() == []
    assert "takes about 24 GB and a hunt of it 15 GB or more; 30 GB are free on this disk" in capsys.readouterr().err


def test_the_list_shows_the_storms_when_only_the_checkpoint_is_missing(bench, capsys):
    bench.checkpoint = None
    assert bench("--list") == 0
    said = capsys.readouterr().out
    assert said.startswith("LIST S1") and "there is none here. Its prepared input is not here either" in said.splitlines()[-1]
    bench.input_kept()
    assert bench("--list") == 0 and bench.forecasts() == []
    assert "are run again for one: gpuwm hunt" in capsys.readouterr().out.splitlines()[-1]


def test_a_forecast_with_output_too_far_apart_is_run_again(bench, capsys):
    bench.frames(range(0, 361, 60))
    assert bench("--minutes", "20") == 2
    assert "output every 1 h; nests need 15 min or less. Its prepared input is not here" in capsys.readouterr().err
    bench.input_kept()
    assert bench("--minutes", "20", "--list") == 2 and bench.forecasts() == []
    assert "It is run again with 5 min:" in capsys.readouterr().err
    assert bench("--minutes", "20") == 0
    call, = bench.forecasts()
    assert call["do"] == "go" and call["--prepared-root"] == str(bench.prepared) and call["--outdir"].endswith("hunt-run-x/forecast")
    assert "/hunt-run-x/forecast/" in bench.runs()[0]["files"][0]
    assert bench("--minutes", "20") == 0 and len(bench.forecasts()) == 1


def test_a_missing_checkpoint_costs_ten_minutes_of_forecast(bench, capsys):
    bench.checkpoint = None
    bench.input_kept()
    assert bench("--minutes", "20") == 0
    call, = bench.forecasts()
    assert "run_seconds = 600.0" in Path(call["files"][0]).read_text()
    outer = bench.runs()[0]
    assert "/run-x/forecast/" in outer["files"][0] and outer["--parent-restart"].endswith("gpuwmrst_d01_made.npz")
    assert "Its first 10 min are run again for one now" in capsys.readouterr().err


def test_a_configuration_is_run_first_and_goes_on_after_a_stop(bench, capsys, tmp_path):
    config = tmp_path / "run-x.toml"
    config.write_text(CONFIG)
    bench.checkpoint = None
    assert bench("--list", forecast=config) == 2 and bench.forecasts() == []
    with bench.patch.context() as patch:
        patch.setenv("HUNT_GO_FAILS", "5")
        patch.setattr(hunt_forecast, "TRIES", 1)
        assert bench("--minutes", "20", forecast=config) == 1
    assert "The forecast of run-x.toml failed: the power went out" in capsys.readouterr().err
    assert bench("--minutes", "20", forecast=config) == 0
    assert [call["do"] for call in bench.forecasts()] == ["go", "resume"]
    assert bench("--minutes", "20", forecast=config) == 0 and len(bench.forecasts()) == 2


@pytest.mark.parametrize("below", ["", "\nDetails: x/launch.log", "\nDetails: x/launch.log\n  .. waited 3 s for the kernel pre-warm (9 s in all)"])
def test_a_forecast_that_fails_says_why_and_not_what_stands_below_it(bench, capsys, tmp_path, below):
    """gpuwm go writes its log's place, and how long it waited for its kernels, below the reason. THE BREAKAGE: a hunt whose
    forecast lacked a terrain file ended with "failed: .. waited 3 s for the kernel pre-warm (9 s in all)"."""
    config = tmp_path / "run-x.toml"
    config.write_text(CONFIG)
    bench.patch.setenv("HUNT_GO_FAILS", "5")
    bench.patch.setenv("HUNT_GO_SAYS", "go: prepare\ngo: [static.highres] could not download a tile" + below)
    bench.patch.setattr(hunt_forecast, "TRIES", 1)
    assert bench("--minutes", "20", forecast=config) == 1
    assert "The forecast of run-x.toml failed: [static.highres] could not download a tile (the whole of it: " in capsys.readouterr().err


def test_a_way_out_comes_with_what_is_wrong():
    said = "go: hrrr f000 could not be heard from.\nwhat to do: launch it again once f000 posts.\nDetails: x/launch.log\n"
    assert hunt_plan.last_sentence(said) == "hrrr f000 could not be heard from. what to do: launch it again once f000 posts."
    assert hunt_plan.last_sentence("  .. waited 3 s") == ".. waited 3 s" and hunt_plan.last_sentence('{"event": 1}') == "it said nothing"


def test_it_says_how_far_the_forecast_is(bench, capsys, tmp_path):
    config = tmp_path / "run-x.toml"
    config.write_text(CONFIG)
    bench.patch.setenv("HUNT_GO_PACE", "0.05")
    assert bench("--minutes", "20", forecast=config) == 0
    assert re.search(r"The forecast: \d\d %, about .+ left", capsys.readouterr().err)


def test_a_configuration_gets_output_every_five_minutes(tmp_path):
    config = tmp_path / "a.toml"
    config.write_text("[shared]\nnz = 50\nnwp_diagnostics = 0\n[[domain]]\ngrid_id = 1\nhistory_interval_s = 3600.0\n[[domain]]\ngrid_id = 2\nhistory_interval_s = 60.0\n")
    text = hunt_forecast.prepared_config(config, tmp_path / "b.toml").read_text()
    assert "nwp_diagnostics = 1" in text and "uh_layers = 1" in text
    assert "history_interval_s = 300.0" in text and "history_interval_s = 60.0" in text and "3600" not in text
    config.write_text("[shared]\n[[domain]]\ngrid_id = 1\n")
    assert "history_interval_s = 300" in hunt_forecast.prepared_config(config, tmp_path / "b.toml").read_text()


@pytest.mark.parametrize("cells,steps,ran_s,least,most", [
    (320 * 320 * 50, 1887, 207, 0.9, 1.1),          # an RTX 5070 Ti, 6 h at 1 km
    (200 * 200 * 49, 757, 86, 0.9, 1.1),            # the same card, 6 h at 3 km: more than half of it is the start
    (320 * 320 * 50, 1887, 55 + 3 * 152, 2.5, 3.0),     # a card a third as fast
    (320 * 320 * 50, 1887, 9000, 1.0, 1.0),         # one that waited for something
])
def test_the_forecasts_own_run_says_how_fast_the_card_is(tmp_path, cells, steps, ran_s, least, most):
    began = datetime(2030, 1, 1, tzinfo=timezone.utc)
    (tmp_path / "run-progress.json").write_text(json.dumps({
        "status": "complete", "outer_step": steps, "model_elapsed_seconds": 21600.0,
        "started_at_utc": began.isoformat(), "updated_at_utc": (began + timedelta(seconds=ran_s)).isoformat()}))
    slower, took = hunt_plan._speed(tmp_path, cells)
    assert least <= slower <= most
    assert took is None or took == pytest.approx(ran_s / 21600)


@pytest.mark.parametrize("cells,steps,model_s,clock_s", [(5120000, 1887, 21600, 190.7), (1960000, 757, 21600, 41.4), (4014080, 907, 10800, 73.5)])
def test_downloads_do_not_make_the_card_slow(tmp_path, cells, steps, model_s, clock_s):
    """Three real forecasts of an RTX 5070 Ti, as if each had fetched its input for ten minutes first."""
    began, files = datetime(2030, 1, 1, tzinfo=timezone.utc), tmp_path / "chain" / "run" / "wrfout"
    files.mkdir(parents=True)
    (tmp_path / "run-progress.json").write_text(json.dumps({
        "status": "complete", "outer_step": steps, "model_elapsed_seconds": model_s,
        "started_at_utc": began.isoformat(), "updated_at_utc": (began + timedelta(seconds=600 + clock_s)).isoformat()}))
    (files.parent / "report.json").write_text(json.dumps({"timing_seconds": {"forecast_and_io_inclusive": clock_s}}))
    slower, took = hunt_plan._speed(files, cells)
    assert 0.95 <= slower <= 1.05 and took * model_s < clock_s + 20


def test_the_fine_nest_leaves_out_what_is_near_the_edge_of_the_grid(tmp_path):
    """A storm that comes in over the northern edge: the box could not go with it before it is 34 km inside."""
    at = lambda minute: datetime(2030, 1, 1) + timedelta(minutes=minute)
    frames = [(at(m), tmp_path / f"f{m}") for m in range(0, 185, 5)]
    forecast = hunt_plan.Forecast(folder=tmp_path, files_dir=tmp_path, domain=1, frames=frames, dx_m=1000.0, nx=320, ny=256, nz=50, mp=28, middle=(35.0, -97.0))
    track = [{"time": stamp(at(m)), "uh_0_3km_m2s2": 200.0 - m} for m in range(60, 180, 5)]
    storm = {"id": "S1", "first": stamp(at(60)), "last": stamp(at(178)), "strong_from": stamp(at(60)), "track": track}
    whole = hunt_plan.times_of({**storm, "inside": [stamp(at(60)), stamp(at(178))]}, forecast, None)
    assert whole == hunt_plan.times_of(storm, forecast, None) and whole["fine"][0] == at(60)
    assert hunt_plan.near_edge({**storm, "inside": [stamp(at(60)), stamp(at(178))]}, None) is None
    comes = {**storm, "inside": [stamp(at(100)), stamp(at(178))]}
    assert hunt_plan.times_of(comes, forecast, None) == {"outer": (at(60), at(180)), "fine": (at(100), at(180))}
    assert hunt_plan.times_of(comes, forecast, 20)["fine"][0] == at(100), "its strongest minutes are near the edge"
    assert "before 01:40 UTC" in hunt_plan.near_edge(comes, None)
    goes = {**storm, "inside": [stamp(at(60)), stamp(at(142))]}
    assert hunt_plan.times_of(goes, forecast, None)["fine"] == (at(60), at(142)) and hunt_plan.times_of(goes, forecast, None)["outer"][1] == at(145)
    assert "after 02:22 UTC" in hunt_plan.near_edge(goes, None)


@pytest.mark.parametrize("parent_terrain", [False, True])
@pytest.mark.parametrize("stage", ["wide", "outer", "fine"])
def test_a_nest_on_the_forecasts_ground_is_not_told_a_pressure(tmp_path, stage, parent_terrain):
    """Without a network for the fine terrain the nests run on the forecast's, and an engine may refuse the two together."""
    nest = {"stage": stage, "parent": "forecast", "domain": 2, "move_s": 300, "ratio": 3, "nx": 210, "ny": 210, "output_s": 60}
    hunt = SimpleNamespace(dir=lambda name: tmp_path, forecast=SimpleNamespace(domain=1))
    said = hunt_run.command_of(hunt, "S1", nest, [], "restart.npz", SimpleNamespace(csv=tmp_path / "path.csv"),
                               carry_on=False, parent_terrain=parent_terrain)
    assert ("--parent-terrain" in said, "--parent-pressure" in said) == (parent_terrain, not parent_terrain)
