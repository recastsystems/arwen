"""Continue: carry a forecast that stopped on from its newest whole checkpoint.

A forecast that was stopped, failed or lost its computer leaves its checkpoints
in its folder, and the page offered nothing: the restart line had to be typed by
hand, with the prepared inputs and the WPS namelist it was made from.  Continue
writes the plan ``gpuwm go CONFIG --restart CHECKPOINT`` writes, in a run folder
of its own beside the stopped one, which stays as it is.
"""

from __future__ import annotations

import copy
from datetime import timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import downscale, runs
from .files import read_json
from gpuwm.config_authority import read_config_tables

#: The states a run can be continued from: it is over, and not because it was whole.
STATES = ("stopped", "failed", "stale")
#: What a continued run keeps of the plan it continues.  The rest chose a download, a preparation or a restart.
KEPT_OPTIONS = ("render_products", "render_section", "keep_checkpoints", "devices", "forecast_tiles",
                "forecast_tiles_vram_gib", "grib2", "verify_visuals", "hydro", "publish_cmd")


class CannotContinue(Exception):
    """Why this run cannot go on, in words, and what to do instead."""

    def __init__(self, message: str, fix: str = "") -> None:
        super().__init__(message)
        self.fix = fix


def _folder(rundir: Path) -> Path | None:
    _, checkpoints = downscale.saved_output(rundir)
    if checkpoints is not None:
        return checkpoints
    # Stopped before its first frame: the folders a run's checkpoints lie in.
    from gpuwm.go_handoff import _checkpoint_folder

    try:
        found = _checkpoint_folder(rundir)
    except OSError:
        return None
    return None if found is None else found[1]


def offer(rundir: Path, info: dict[str, Any]) -> dict[str, Any] | None:
    """The checkpoint a run would go on from (``at``, its forecast time), or ``None`` when Continue is not shown."""

    from gpuwm.resume import discover_checkpoint_sets

    if info.get("state") not in STATES or isinstance(read_json(rundir / runs.REMOTE, default=None), dict):
        return None
    if runs.downscale_plan(rundir) is not None:
        return None
    folder = _folder(rundir)
    try:
        sets = [] if folder is None else discover_checkpoint_sets(folder)
    except (OSError, ValueError):
        return None
    if not sets:
        return None
    at = sets[0].valid_time.replace(tzinfo=timezone.utc)
    start, seconds = str(info.get("start_time") or "").removesuffix(" UTC"), info.get("run_seconds")
    if start and seconds and (at - runs._parse_time(start)).total_seconds() >= seconds:
        return None  # it reached its end: what failed came after the forecast
    return {"at": at.strftime("%Y-%m-%dT%H:%M:%SZ")}


def continued_name(name: str, taken: Any) -> str:
    """``storm`` becomes ``storm-continued``, then ``storm-continued-2``; the name keeps within 64 characters."""

    base = name.split("-continued", 1)[0][:50]
    found, n = f"{base}-continued", 2
    while taken(found):
        found, n = f"{base}-continued-{n}", n + 1
    return found


def plan(rundir: Path, output: Path) -> tuple[dict[str, Any], Path]:
    """The run plan that continues ``rundir`` in ``output``, and the checkpoint it goes on from."""

    from gpuwm import go_cli, runplan
    from gpuwm.resume import resolve_resume_checkpoint

    folder = _folder(rundir)
    if folder is None:
        raise CannotContinue("This forecast saved no checkpoint, so there is nothing to continue from.",
                             "Start it again as a new forecast.")
    try:
        checkpoint = resolve_resume_checkpoint(folder).checkpoint.resolve()
    except (OSError, ValueError) as error:
        raise CannotContinue("No checkpoint of this forecast is whole, so there is nothing to continue from.",
                             "Start it again as a new forecast.") from error
    record = go_cli._checkpoint_run_record(checkpoint)
    source = None if record is None else record["plan"].get("config_source")
    if not source or not Path(source).is_file():
        raise CannotContinue("The configuration this forecast ran is no longer where the run recorded it.",
                             "Start it again as a new forecast.")
    ran = record["plan"].get("run_options")
    options = {key: copy.deepcopy(value) for key, value in (ran if isinstance(ran, dict) else {}).items()
               if key in KEPT_OPTIONS and value is not None}
    options["restart"] = str(checkpoint)
    bindings = SimpleNamespace(restart=checkpoint, prepared_root=None, wps_namelist=None, bound_config=None)
    try:
        config = go_cli._checkpoint_go_run_bindings(bindings, Path(source))
    except go_cli.GoRefusal as error:
        raise CannotContinue(str(error).split(" Next: ", 1)[0], str(error).partition(" Next: ")[2]) from error
    if config is not None:
        route = "prepared"
        for key in ("prepared_root", "wps_namelist", "bound_config"):
            if getattr(bindings, key) is not None:
                options[key] = str(Path(getattr(bindings, key)).resolve())
    else:
        route, config = "experiment", Path(source)
        if "case_data" not in read_config_tables(config):
            raise CannotContinue("The prepared inputs this forecast ran on are gone from its folder, and a "
                                 "checkpoint continues only on the inputs it was made from.",
                                 "Start it again as a new forecast.")
    return ({"schema": runplan.PLAN_SCHEMA, "name": output.name, "route": route,
             "config": {"path": str(Path(config).resolve())}, "output_root": str(output),
             "run_options": options}, checkpoint)
