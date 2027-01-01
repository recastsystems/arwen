"""Time one and two equal cards on a single sealed 3 km HRRR preparation.

Run on two exclusively reserved RTX 5090s, with the tested package installed
in a free-threaded Python interpreter and PYTHON_GIL=0. For a separate preparation run
    python -m gpuwm go CONFIG --prepare-only --outdir PREP --run-stamp off
and pass --prepared-root PREP (or its prepared_root) to this tool.
The output directory must be new. result.json records the tests and timings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


TILES = dict(mode="on", tile_nx=240, tile_ny=240, nbuffers=2, store="host")
DOMAIN = dict(nx=1200, ny=960, nz=49, dx_m=3000, dy_m=3000, dt_seconds=15)
START = "2024-05-21_18:00:00"
END = "2024-05-21_19:00:00"
LIMIT = 0.60


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def authority(config, prepared):
    """Use the published HRRR experiment and WPS files, never regenerate them."""
    for folder in (prepared, *list(prepared.parents)[:2]):
        path = folder / "prepare-only.json"
        if path.is_file():
            stamp = read(path)
            root = Path(stamp["prepared_root"]).resolve()
            if prepared not in (folder, root):
                continue
            require(hashlib.sha256(config.read_bytes()).hexdigest() == stamp["config"]["sha256"],
                    "requested configuration differs from the preparation")
            return (root, Path(stamp.get("experiment_config") or root / "experiment.toml"),
                    Path(stamp.get("wps_namelist") or root / "namelist.wps"))
    # A portable standalone HRRR bundle carries both authority files inside.
    return prepared, prepared / "experiment.toml", prepared / "namelist.wps"


def run(out, name, arguments, result):
    command = [sys.executable, "-m", "gpuwm", *map(str, arguments)]
    log = out / f"{name}.log"
    print(f"Running {name}, see {log}", flush=True)
    row = result["launches"][name] = {"argv": command, "log": str(log)}
    start = time.monotonic()
    with log.open("xb") as stream:
        row["exit_code"] = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT).returncode
    row["wall_seconds"] = time.monotonic() - start
    require(row["exit_code"] == 0, f"{name} failed, see {log}")


def clock(events):
    steps = [row for row in events if row["event"] == "step"]
    require(events[0]["event"] == "run_start" and events[0]["start_time"] == START
            and events[0]["run_seconds"] == 3600, "wrong start or length")
    require(events[-1]["event"] == "run_end" and events[-1]["status"] == "SUCCESS"
            and events[-1]["steps"] == 240, "missing successful run end")
    require(len(steps) == 240 and steps[-1]["valid_time"] == END and all(
        s["step"] == i and s["model_seconds"] == i * 15 and s["domain"] == 1
        for i, s in enumerate(steps, 1)), "expected 240 consecutive 15 s steps on d01")
    seconds = [s["step_wall_seconds"] for s in steps]
    require(all(math.isfinite(t) and t > 0 for t in seconds), "invalid step wall time")
    return {"steps_1_240_s": math.fsum(seconds), "steps_2_240_s": math.fsum(seconds[1:]),
            "step_1_s": seconds[0], "median_step_s": statistics.median(seconds),
            "run_end_wall_s": events[-1]["wall_seconds"]}


def measure(folder, count):
    report = read(folder / "report.json")
    require(report["status"] == "PASS" and report["executor"]["steps"] == 240
            and report["run_seconds"] == 3600 and "step_timing" not in report,
            "incomplete, failed or traced run")
    require(all(report["domain"][key] == value for key, value in DOMAIN.items())
            and int(report["physics"]["resolved"]["mp_physics"]) == 18
            and report["source"] == "hrrr", "wrong grid, source or microphysics")
    require(report["numerics"]["mode"] == "fast", "expected fast numerics")
    if count == 1:
        tile = report["tiles"]["domains"]["1"]
        require("devices" not in report and report["tiles"]["streamed_any"] and tile["streamed"]
                and tile["ntiles"] == 20 and (tile["tile_nx"], tile["tile_ny"], tile["nbuffers"], tile["store"])
                == (240, 240, 2, "host"), "one-card run did not stream the pinned tiles")
        route = tile
    else:
        devices = report["devices"]
        step = devices["step_report"]
        require(devices["road"] == "tiles over cards" and devices["cards"] == [0, 1]
                and devices["tiling"].startswith("tile 240x240 + halo ")
                and step["cards"] == [0, 1] and step["nbuffers"] == 2 and step["tiles"] == 20
                and len(step["tiles_per_card"]) == 2 and min(step["tiles_per_card"]) > 0
                and sum(step["tiles_per_card"]) == 20, "expected both cards to step the pinned tiles")
        require(step["write_mode"] == "ring" and step["second_store_bytes"] == 0
                and step["copy_home_seconds"] == 0 and step["overlap"] == ["on", "on"]
                and step["duplex"] == [True, True], "the shared ring and overlapped transfers were not active")
        route = step
    events = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
    times = clock(events)
    files = {}
    for name, dates in (("output_written", [START, END]), ("restart_written", [END])):
        rows = [r for r in events if r["event"] == name]
        require([r["valid_time"] for r in rows] == dates, f"unexpected {name} times")
        paths = [Path(r["path"]).resolve() for r in rows]
        for p, row in zip(paths, rows):
            require(p.is_relative_to(folder) and p.is_file() and p.stat().st_size == row["size_bytes"] > 0,
                    f"absent or truncated {p}")
        files[name] = paths
    inputs = {key: report["input"][key] for key in
              ("prepared_content_sha256", "proof_sha256", "experiment_config_sha256",
               "wps_namelist_sha256", "source_manifest_sha256")}
    digest = report["final_state_digest"]["sha256"]
    require(all(isinstance(v, str) and len(v) == 64 for v in (*inputs.values(), digest)),
            "missing input or trajectory digest")
    return {**times, "route": route, "inputs": inputs, "final_state_sha256": digest,
            "domain": report["domain"], "mp_physics": 18, "numerics": report["numerics"]["mode"],
            "host_threads": report["host_threads"], "version": report["gpuwm_version"],
            "source_sha256": report["runtime_source_identity"]["source_sha256"],
            "forecast_wall_s": report["wall_seconds"], "memory": report["memory"],
            "peak_memory_per_card": report.get("devices", {}).get("peak_memory_per_card")}, files


def compare_restart(left, right):
    """Read one pair of fields at a time with the engine's native NPZ reader."""
    from gpuwm.io import npfiles

    header = "__gpuwm_restart_header__"
    values = total = 0
    differences = []
    with npfiles.load(left) as a, npfiles.load(right) as b:
        require(set(a.files) == set(b.files) and header in a.files
                and len(set(a.files)) == len(a.files) == len(b.files), "restart member sets differ")
        keys = set(a.files) - {header}
        require(keys, "empty restart")
        for archive in (a, b):
            meta = json.loads(archive[header].tobytes())
            require(meta["elapsed_seconds"] == 3600 and set(meta["array_manifest"]) == keys,
                    "incomplete restart or wrong clock")
        for key in sorted(keys):
            x, y = a[key], b[key]
            if (x.shape != y.shape or x.dtype != y.dtype
                    or npfiles.sha256(x.ravel()) != npfiles.sha256(y.ravel())):
                differences.append(key)
            values += x.size
            total += x.nbytes
            del x, y
    require(values > 0, "restart has no values")
    return {"arrays": len(keys), "values": values, "bytes_per_arm": total,
            "different_arrays": differences}


def compare_frames(left, right):
    from gpuwm.io import npfiles

    require(len(left) == len(right) == 2 and len(set(left + right)) == 4,
            "expected two distinct history frames per run")
    frames = []
    for a, b in zip(left, right):
        require(a.name == b.name and a.name.startswith("wrfout_d01_"), "frame names differ")
        frames.append({"name": a.name, "bytes": a.stat().st_size,
                       "one_sha256": npfiles.sha256_file(a), "two_sha256": npfiles.sha256_file(b)})
    return frames


def benchmark(args, out, result):
    config = args.config.resolve(strict=True)
    prepared = args.prepared_root
    if prepared is None:
        prepared = out / "prep"
        run(out, "prepare", ["go", config, "--prepare-only", "--outdir", prepared,
                             "--run-stamp", "off"], result)
    root, experiment, wps = authority(config, prepared.resolve(strict=True))
    result["prepared_root"] = str(root)
    require(all(p.is_file() for p in (root / "proof.json", experiment, wps)), "missing preparation files")
    # The engine's probe exits before the timed commands, releasing its contexts.
    from gpuwm.core.devices import probe_devices

    probe = result["device_probe"] = probe_devices()
    require(probe and probe["visible_count"] >= 2, "two visible cards required")
    cards = [probe["cards"][str(i)]["profile"]["name"] for i in (0, 1)]
    require(cards[0] == cards[1] and "5090" in cards[0], "expected two equal RTX 5090s")
    files = {}
    for n, name in enumerate(("one", "two"), 1):
        run(out, name, ["sim", root, "--experiment-config", experiment, "--wps-namelist", wps,
                        "--outdir", out / name, "--run-stamp", "off",
                        "--devices-table", json.dumps({"count": 1} if n == 1 else {"count": 2, "ids": [0, 1]}),
                        "--tiles", json.dumps(TILES), "--stream-init", "store",
                        "--no-verify-visuals", "--progress-format", "jsonl"],
            result)
        result[name], files[name] = measure(out / name, n)
    a, b = result["one"], result["two"]
    for key in ("inputs", "version", "source_sha256", "host_threads"):
        require(a[key] == b[key], f"arms differ in {key}")
    require(a["route"]["halo"] == b["route"]["halo"], "halo differs")
    result["ratio"] = b["steps_1_240_s"] / a["steps_1_240_s"]
    result["forecast_wall_ratio"] = b["forecast_wall_s"] / a["forecast_wall_s"]
    result["ratio_steps_2_240"] = b["steps_2_240_s"] / a["steps_2_240_s"]
    result["speed_pass"] = result["ratio"] <= LIMIT
    frames = result["wrfout"] = compare_frames(*(files[k]["output_written"] for k in ("one", "two")))
    restart = result["restart"] = compare_restart(*(files[k]["restart_written"][0] for k in ("one", "two")))
    result["identity_pass"] = (a["final_state_sha256"] == b["final_state_sha256"]
                               and all(f["one_sha256"] == f["two_sha256"] for f in frames)
                               and not restart["different_arrays"])
    result["timing_valid"] = all(
        arm["host_threads"]["free_threaded_build"] and not arm["host_threads"]["gil_enabled"]
        and not arm["memory"].get("card_shared") for arm in (a, b))
    result["pass"] = result["timing_valid"] and result["speed_pass"] and result["identity_pass"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prepared-root", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ["GPUWM_COLUMNS"] = "off"
    result = {"pass": False, "limit": LIMIT, "python": sys.version, "launches": {}, "tiles": TILES}
    try:
        benchmark(args, out, result)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    receipt = out / "result.json"
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result.get(k) for k in ("pass", "ratio", "timing_valid", "identity_pass", "error")}),
          receipt, flush=True)
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
