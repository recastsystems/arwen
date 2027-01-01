"""The forecast a hunt starts from: made first when a CONFIG.toml is given, repeated when it lacks something."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path

from gpuwm import hunt_plan, proc_identity
from gpuwm.hunt_plan import HuntStop, clock, gigabytes, last_sentence, quote, read_json, span

INTERVAL_S = 300                # output this often follows a storm well
CHECKPOINT_RUN_S = 600          # so long a repeat gives a checkpoint; the nests take only its settings
TRIES = 2                       # from its checkpoint, then from the beginning
RECORD = "forecast.json"        # in the hunt's folder: what was made here, and why
BYTES_A_CELL = 55               # of one output time of a forecast, with its share of checkpoints and prepared input
INPUT_BYTES = 3.5e9             # its downloads: six hours of the HRRR
LEAST_HUNT_BYTES = 15e9         # of the shortest hunts that were measured


def prepared_config(config: Path, target: Path, *, seconds: float | None = None) -> Path:
    """A copy of the configuration with output every 5 minutes and the maxima of every step switched on.

    ``seconds``: only so long, with a checkpoint at its end."""
    text = config.read_text(encoding="utf-8")

    def closer(found):
        return found[0] if float(found[2]) <= INTERVAL_S else f"{found[1]}{INTERVAL_S}.0"

    def put(key, value, table, text):
        if re.search(rf"(?m)^\s*{key}\s*=", text):
            return re.sub(rf"(?m)^(\s*{key}\s*=\s*)[^\s#]+", rf"\g<1>{value}", text)
        return re.sub(rf"(?m)^(\[{table}\][^\n]*\n)", rf"\g<1>{key} = {value}\n", text, count=1)

    text, count = re.subn(r"(?m)^(\s*history_interval_s\s*=\s*)([0-9.]+)", closer, text)
    if not count:
        text = re.sub(r"(?m)^(\[\[domain\]\][^\n]*\n)", rf"\g<1>history_interval_s = {INTERVAL_S}.0\n", text)
    for key in ("nwp_diagnostics", "uh_layers"):
        text = put(key, 1, "shared", text)
    if seconds:
        text = put("run_seconds", f"{seconds:.1f}", "experiment", text)
        text = put("restart_interval_s", f"{seconds:.1f}", "experiment", text)
    hunt_plan.write_text(target, text)
    return target


def config_mark(config: Path) -> str:
    """What a configuration says, without its comments and spaces."""
    text = config.read_text(encoding="utf-8")
    try:
        text = json.dumps(tomllib.loads(text), sort_keys=True, default=str)
    except tomllib.TOMLDecodeError:     # gpuwm go says what is wrong with it
        pass
    return hashlib.sha256(text.encode()).hexdigest()


def takes_bytes(config: Path) -> float | None:
    """What the forecast of a configuration takes on the disk, its input included."""
    try:
        told = tomllib.loads(config.read_text(encoding="utf-8"))
        seconds, cells = float(told["experiment"]["run_seconds"]), 0.0
        for domain in told["domain"]:
            every = min(INTERVAL_S, float(domain.get("history_interval_s") or INTERVAL_S))
            cells += (seconds / every + 1) * domain["nx"] * domain["ny"] * told["shared"]["nz"]
        return cells * BYTES_A_CELL + INPUT_BYTES
    except (KeyError, TypeError, ValueError):
        return None


def room_for(config: Path, folder: Path):
    """Whether the disk holds the forecast and a small hunt of it, before either begins."""
    from gpuwm.hunt_run import reserve

    takes, free = takes_bytes(config), shutil.disk_usage(folder).free - reserve(folder)
    if takes and takes + LEAST_HUNT_BYTES > free:
        raise HuntStop(f"The forecast of {config.name} takes about {gigabytes(takes)} and a hunt of it {gigabytes(LEAST_HUNT_BYTES)} or more; "
                       f"{gigabytes(max(0, free))} are free on this disk. Free some room, or --outdir on another disk.")


def made(config: Path, folder: Path, say, only_look: bool = False):
    """The forecast of ``config``, run in ``folder/forecast`` unless it is there."""
    out, record, mark = folder / "forecast", read_json(folder / RECORD) or {}, config_mark(config)
    if record.get("config_mark", mark) != mark:
        raise HuntStop(f"{config.name} has changed since the hunt in {folder.name} began. --outdir another folder for the new one"
                       + (f"; the forecast there is still hunted with: gpuwm hunt {quote(folder)}" if record.get("done") else "") + ".")
    if record.get("done"):
        return hunt_plan.read_forecast(out)
    if only_look:
        raise HuntStop(f"The storms are not known before the forecast of {config.name} has run: gpuwm hunt {quote(config)} runs it and hunts the best one.")
    if not out.exists():
        room_for(config, folder)
    own = prepared_config(config, folder / config.name)
    hunt_plan.write_json(folder / RECORD, {"done": False, "config": str(config), "config_mark": mark, "why": "a CONFIG.toml was given"})
    say(f"The forecast of {config.name} runs first, with output every {INTERVAL_S // 60} min or closer (log/forecast.log)")
    go(folder, own, say, [], f"The forecast of {config.name}")
    hunt_plan.write_json(folder / RECORD, {"done": True, "config": str(config), "config_mark": mark, "why": "a CONFIG.toml was given"})
    return hunt_plan.read_forecast(out)


def go(folder: Path, config: Path, say, options: list, words: str):
    """``gpuwm go`` into ``folder/forecast``; one that was stopped goes on from its checkpoint, else it begins again."""
    from gpuwm.hunt_run import Engine

    out, log = folder / "forecast", folder / "log" / "forecast.log"
    common = ["--products", "none", "--no-soundings", "--outdir", str(out)]
    commands = [[*hunt_plan.engine(), "go", str(config), *options, *common, "--run-stamp", "off"]]
    if out.exists():
        if any(out.rglob("gpuwmrst_d*.npz")):
            commands.insert(0, [*hunt_plan.engine(), "resume", str(config), "--outdir", str(out)])
        else:
            shutil.rmtree(out)
    for number, command in enumerate(commands[:TRIES]):
        if number and out.exists():
            shutil.rmtree(out)
        engine = Engine(command, folder, log)
        try:
            _wait(engine, out, config, say)
            code = engine.process.wait()
        except BaseException:
            engine.end()
            raise
        finally:
            engine.close()
        if code == 0:
            return
    raise HuntStop(f"{words} failed: {last_sentence(engine.text())} (the whole of it: {log})", 1)


def _wait(engine, out: Path, config: Path, say):
    """Until the run has ended; says how far it is."""
    from gpuwm.hunt_run import in_place

    whole = re.search(r"(?m)^\s*run_seconds\s*=\s*([0-9.]+)", config.read_text(encoding="utf-8"))
    terminal, said, first, began, looked = sys.stderr.isatty(), 0.0, None, time.monotonic(), 0.0
    while engine.running():
        time.sleep(0.5)
        ran = read_json(out / "forecast" / "run-progress.json") or read_json(out / "run-progress.json") or {}
        part, now = float(ran.get("model_elapsed_seconds") or 0.0) / float(whole[1] if whole else math.inf), time.monotonic()
        first = first or part and (part, now)
        if not first and now - looked > (5 if terminal else 60):
            looked = now
            there = sum(path.stat().st_size for path in (out / "downloads").rglob("*") if path.is_file()) if (out / "downloads").is_dir() else 0
            line = f"The forecast: its input is fetched and prepared, {gigabytes(there)} so far ({span(now - began)})"
            (in_place if terminal else say)(line)
        if not first or part <= first[0] or part - said < (0.01 if terminal else 0.2) or part >= 1:
            continue
        said = part
        line = f"The forecast: {100 * part:.0f} %, about {span((now - first[1]) * (1 - part) / (part - first[0]))} left"
        (in_place if terminal else say)(line)


def _above(place: Path, levels: int = 5):
    for _ in range(levels):
        yield place
        if place.parent == place:
            return
        place = place.parent


def still_running(forecast) -> bool:
    """Whether the forecast is being computed right now."""
    for place in _above(forecast.files_dir):
        progress = read_json(place / "run-progress.json")
        if progress:
            if progress.get("status") in ("complete", "completed", "failed", "stopped"):
                return False
            if not proc_identity.running(progress.get("pid")):
                return False
            return time.time() - (place / "run-progress.json").stat().st_mtime < 900
    return False


def prepared_input(forecast) -> tuple[Path, Path] | None:
    """``(configuration, prepared input)`` of the run that made this forecast, as its folder keeps them."""
    from gpuwm.resume import discover_prepared_roots

    for root in discover_prepared_roots(_run_folder(forecast)):
        if (root / "experiment.toml").is_file() and (root / "namelist.wps").is_file() and same_forecast(root / "experiment.toml", forecast):
            return root / "experiment.toml", root
    return None


def _run_folder(forecast) -> Path:
    """The folder of the run these files are from: a folder above it holds other forecasts too."""
    for place in _above(forecast.files_dir):
        if (place / "run-manifest.json").is_file() or place == forecast.folder:
            return place
    return forecast.files_dir


def same_forecast(config: Path, forecast) -> bool:
    """Whether a configuration is that of these output files: the same start, grid and spacing."""
    try:
        told = tomllib.loads(config.read_text(encoding="utf-8"))
        start = told["experiment"]["start_time"]
        start = start if isinstance(start, datetime) else datetime.fromisoformat(str(start).replace("Z", "+00:00"))
        # The spacing of a nest is its parent's by their ratio; the outermost grid says its own
        grids = [(domain["nx"], domain["ny"]) for domain in told["domain"]]
        outermost = float(told["domain"][0].get("dx") or 0)
        spacing = not outermost or forecast.domain != 1 or abs(outermost - forecast.dx_m) < 0.01 * forecast.dx_m
        return start.replace(tzinfo=None) == forecast.first and (forecast.nx, forecast.ny) in grids and spacing
    except (KeyError, IndexError, TypeError, ValueError, OSError):
        return False


NO_CHECKPOINT = "The nests take the forecast's physics from its checkpoint (gpuwmrst_*), and there is none here."


def too_sparse(interval: int) -> str:
    return (f"This forecast has output every {span(interval)}; nests need 15 min or less." if interval else
            "This forecast has a single output time; nests need one every 15 min or closer.")


def complete(forecast, folder: Path, say, only_look: bool = False):
    """``forecast`` when it has what the nests need, else the one that was made in ``folder`` for it."""
    if still_running(forecast):
        raise HuntStop(f"This forecast is still running (it is at {clock(forecast.last)} UTC). Give the same command again when it is done.")
    interval = forecast.interval_s
    sparse = not interval or interval > hunt_plan.MOST_INTERVAL_S
    if not sparse and forecast.checkpoint:
        if interval > INTERVAL_S:
            say(f"This forecast has output every {interval // 60} min; 5 min follows a storm better, up to 15 min is used.")
        return forecast
    out = folder / "forecast"
    record = read_json(folder / RECORD) or {}
    if record.get("done") and record.get("of") not in (None, str(forecast.files_dir)):
        raise HuntStop(f"The hunt in {folder} is of another forecast ({record['of']}). --outdir another folder for this one.")
    if record.get("done"):
        return _joined(forecast, hunt_plan.read_forecast(out), sparse)
    source = prepared_input(forecast)
    if source is None and only_look and not sparse:
        forecast.lacks = NO_CHECKPOINT + " Its prepared input is not here either, so it cannot be hunted. Make it with: gpuwm hunt CONFIG.toml"
        return forecast
    if source is None:
        raise HuntStop(
            (too_sparse(interval) if sparse else
             NO_CHECKPOINT)
            + " Its prepared input is not here either. Make it with: gpuwm hunt CONFIG.toml")
    hours = (forecast.last - forecast.first).total_seconds()
    seconds = hours if sparse else CHECKPOINT_RUN_S
    each = forecast.took or forecast.nx * forecast.ny * forecast.nz / (8.0 * forecast.dx_m / 1000) * hunt_plan.FORECAST_CELL_STEP_S
    takes = seconds * each + 40
    what = (f"{too_sparse(interval)} It is run again with {INTERVAL_S // 60} min"
            if sparse else f"{NO_CHECKPOINT} Its first {CHECKPOINT_RUN_S // 60} min are run again for one")
    if only_look:
        told = f"{what}: gpuwm hunt {quote(forecast.folder)} does that and hunts the best storm (about {span(takes)}, nothing is fetched again)."
        if sparse:
            raise HuntStop(told)
        forecast.lacks = told
        return forecast
    if hunt_plan.card_now() is None:
        raise HuntStop(f"{what}, and this machine has no NVIDIA card for that.")
    say(f"{what} now (about {span(takes)}, nothing is fetched again).")
    config, root = source
    own = prepared_config(config, folder / "forecast.toml", seconds=None if sparse else CHECKPOINT_RUN_S)
    go(folder, own, say, ["--prepared-root", str(root), "--wps-namelist", str(root / "namelist.wps"), "--bound-config", str(config)],
       "Repeating the forecast")
    hunt_plan.write_json(folder / RECORD, {"done": True, "config": str(config), "of": str(forecast.files_dir),
                                           "why": "output too far apart" if sparse else "no checkpoint"})
    return _joined(forecast, hunt_plan.read_forecast(out), sparse)


def _joined(forecast, made_again, sparse: bool):
    if sparse:
        return made_again
    forecast.checkpoint = made_again.checkpoint
    return forecast
