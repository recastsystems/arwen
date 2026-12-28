"""What a finished forecast could not draw, why, and the command that draws it later.

A program that only draws never undoes a forecast: the run says at its start which one does not load and why
(:func:`launch_check`), keeps its files, ends with its ``completed`` event, and names what is missing in its last
lines, in that event and in ``<run>/products-missing.json``. The commands named there draw from the files on disk;
the model does not run again. THE BREAKAGE THAT KEEPS (a machine with an older C library, 21 Dec 2026): the sounding
program did not start, every hour's sounding write failed, and each forecast ended as a failure at its last step with
all its model work done.

The exit status still says what the run delivered. A run that asked for maps (any ``--products`` but ``none``) and
drew none of them, because the renderer could not be used or failed, ends with :data:`MAPS_NOT_DRAWN_EXIT` (69, the
sysexits code for a program the command needs that is not usable), not 0. THE BREAKAGE THIS PREVENTS (21 Dec 2026):
`gpuwm go` printed one warning line and exited 0 when the renderer refused its contract check, so lane jobs on the
four-card machine counted map fixes as proven with no map drawn. 69 is not 1: the forecast passed and is kept, and a
caller that repeats failed forecasts (the suite's recovery, a moving child's segments) does not repeat this one. The
any-point sounding store is on by default and nobody asks for it by name, so a soundings row alone keeps the exit 0.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

RECORD = "products-missing.json"
#: The frames the record's `gpuwm render` line draws (``--inputs-from``), when they are many.
FRAMES = "products-missing-frames.json"
SCHEMA = "gpuwm.products-missing/v1"
#: The name of a stopped simulated radar's row.
RADAR = "simulated radar"
#: What a program that cannot start is called, so a door can tell it from one that is not installed.
DOES_NOT_LOAD = "does not load on this machine"
#: The exit status of a finished forecast that asked for maps and drew none (sysexits EX_UNAVAILABLE).
MAPS_NOT_DRAWN_EXIT = 69

_GLIBC = re.compile(r"version [`'\"]?((?:GLIBC|GLIBCXX|CXXABI)_[0-9.]+)[`'\"]? not found")
_LIBRARY = re.compile(r"error while loading shared libraries: ([^:\s]+): ")


def loader_words(text: str | None) -> str | None:
    """The system loader's own reason a program did not start, in plain words; ``None`` when ``text`` is not one."""

    needs = sorted(set(_GLIBC.findall(text or "")), key=lambda name: [int(p) for p in re.findall(r"\d+", name)])
    if needs:
        return f"it needs {needs[-1]}, which is newer than this system's C library"
    library = _LIBRARY.search(text or "")
    if library:
        return f"it needs {library[1]}, which is not on this system"
    return None


def telling_line(said: str | None) -> str | None:
    """The line of a program's last output that says what went wrong: the last that names a failure, else the last."""

    lines = [line.strip() for line in (said or "").splitlines() if line.strip()]
    named = [line for line in lines if re.search(r"FAIL|[Ee]rror|refus|cannot|panicked|Killed", line)]
    return (named or lines or [None])[-1]


def missing_row(products: str, why: str, draw: str | None = None, *, hours=None, said: str | None = None) -> dict:
    """One thing a finished run lacks: its name, the reason in one line, and the command that draws it (``said``: the
    drawing program's own last lines)."""

    row = {"products": products, "why": " ".join(str(why).split("[[explain]]")[0].split()), "draw": draw}
    if hours:
        row["hours"] = list(hours)
    if said and said.strip():
        row["said"] = said.strip()[-4000:]
    return row


def columns_row(summary, run_dir) -> dict | None:
    """The row of a run whose any-point soundings are missing or incomplete, from its store's summary."""

    summary = summary or {}
    why = summary.get("unavailable") or summary.get("missing")
    if not why:
        return None
    from gpuwm.go_cli import printable
    run = Path(run_dir)
    command = ["gpuwm", "soundings", str(run), "--columns", str(summary.get("out") or run / "columns"),
               "--every-minutes", str(summary.get("every_minutes") or 0)]
    return missing_row("soundings", str(why).removeprefix("RendererUnavailable: "), printable(command),
                       hours=[row.get("hour") for row in summary.get("failed") or () if row.get("hour")])


def radar_row(run_dir, config) -> dict | None:
    """The row of a run whose simulated radar stopped before its end, from the reason the radar left in the run folder.

    THE BREAKAGE THIS PREVENTS (28 Dec 2026): the radar ran out of card memory after two scans, the forecast went on as
    it should, and `gpuwm go` closed without a word about the eleven scans that were never made.
    """

    # A route that prepares inside the run folder (HRRR, RRFS) keeps its forecast in chain/run.
    folders = (Path(run_dir), Path(run_dir) / "chain" / "run")
    run_dir = next((folder for folder in folders if (folder / "radar-failure.json").is_file()), folders[0])
    try:
        record = json.loads((run_dir / "radar-failure.json").read_text(encoding="utf-8"))
        why = (str(record["message"]).splitlines() or [""])[0].removeprefix("simulated radar: ")
    except (OSError, ValueError, KeyError, TypeError):
        return None
    from gpuwm.go_cli import printable
    return missing_row(RADAR, f"it stopped after {int(record.get('completedFrames') or 0)} scanned history file(s): {why}",
                       printable(["gpuwm", "simulated-radar", str(run_dir), "--config", str(config),
                                  "--outdir", str(run_dir)]))


def sentence(rows) -> str:
    """The run's one closing sentence about ``rows``, with each command on a line of its own."""

    named = "; ".join(f"{row['products']} ({row['why']})" for row in rows)
    commands = [f"  {row['draw']}" for row in rows if row.get("draw")]
    return (f"the forecast is complete and its files are kept; not drawn: {named}."
            + ("" if not commands else " Draw them from the finished run, without running the model again:\n"
               + "\n".join(commands)))


def exit_code(rows) -> int:
    """The exit status of a finished forecast with ``rows`` missing: :data:`MAPS_NOT_DRAWN_EXIT` when one names maps,
    else 0 (see the module's rule)."""

    return MAPS_NOT_DRAWN_EXIT if any(str(row.get("products") or "").split(" ")[0] == "maps"
                                      for row in rows or ()) else 0


def exit_sentence(door: str, code: int) -> str | None:
    """The last line of a run that ends with ``code``, when that is :data:`MAPS_NOT_DRAWN_EXIT`."""

    if code != MAPS_NOT_DRAWN_EXIT:
        return None
    return (f"{door}: exit {code}: the forecast passed and its files are kept, but the maps it asked for were not "
            "drawn; the line above draws them")


def write(run_dir, rows) -> Path | None:
    """``<run>/products-missing.json`` for a run with ``rows``; without any, an earlier run's record in the folder
    goes. A folder that cannot take it changes nothing."""

    from gpuwm.supervisor import atomic_write_json
    path = Path(run_dir) / RECORD
    try:
        if not rows:
            path.unlink(missing_ok=True)
            path.with_name(FRAMES).unlink(missing_ok=True)
            return None
        atomic_write_json(path, {"schema": SCHEMA, "forecast": "complete", "missing": list(rows)})
    except OSError:
        return None
    return path


def read(run_dir) -> list[dict]:
    try:
        return list(json.loads((Path(run_dir) / RECORD).read_text(encoding="utf-8"))["missing"])
    except (OSError, ValueError, KeyError, TypeError):
        return []


def drawn(folder, *, soundings: bool = False, radar: bool = False) -> None:
    """A later command drew what the record above ``folder`` names: its row goes, and the record with its last row."""

    def kind(row):
        return row.get("products") if row.get("products") in ("soundings", RADAR) else "maps"

    made = "soundings" if soundings else RADAR if radar else "maps"

    folder = Path(folder).resolve()
    for run in (folder, *list(folder.parents)[:3]):
        rows = read(run)
        if not rows:
            continue
        write(run, [row for row in rows if kind(row) != made])
        return


def launch_check(*, render_products) -> list[str]:
    """One line for each program this run draws with that cannot be used here, asked before any model step.

    The sounding program is asked by the store that writes with it (:class:`gpuwm.live_columns.LiveColumns`), which
    may first have to fetch it; it is not named twice here.
    """

    from gpuwm.first_products import early_render_requested
    if not early_render_requested(render_products):
        return []
    from gpuwm.go_cli import render_extra_missing
    why = render_extra_missing()
    return [] if why is None else [
        f"this run will draw no maps: {why}. The forecast runs and its files are kept"]


__all__ = ["DOES_NOT_LOAD", "FRAMES", "MAPS_NOT_DRAWN_EXIT", "RADAR", "RECORD", "SCHEMA", "columns_row", "drawn",
           "exit_code", "exit_sentence", "launch_check", "loader_words", "missing_row", "radar_row", "read", "sentence",
           "telling_line", "write"]
