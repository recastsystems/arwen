"""``gpuwm run`` and ``gpuwm resume`` on a configuration that ``gpuwm go`` launches.

``gpuwm domain`` writes a configuration for a forecast source with a ``[fetch]``
table and no ``[case_data]``, and ``gpuwm go`` fetches, prepares and runs it.
``run`` refused that file for its missing table and ``resume`` refused it by
naming another command, while the help page gives ``gpuwm resume CONFIG`` as the
way to continue a forecast.  Both now hand the file to ``go``: ``run`` with the
flags it was given, ``resume`` with the newest checkpoint of the run as well.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from gpuwm.config_authority import config_tables
from gpuwm import run_stamp
from gpuwm.resume import LATEST, discover_checkpoint_sets, resolve_resume_checkpoint

#: Where a ``gpuwm go`` run folder keeps its checkpoints: beside the wrfouts of
#: the prepared chain, of a custom domain's run, and of a forecast made from a
#: ``--prepare-only`` preparation.
_CHECKPOINT_FOLDERS = ("chain/run", "run", "forecast/chain/run", "forecast/run")

#: ``run`` and ``resume`` options with no ``go`` spelling, and what they are for.
#: The defaults pass; a value given by hand is refused by name.
_NOT_GO = "belongs to the supervised declared-input route and has no meaning for a run gpuwm go prepares"


def _prepared_payload(path) -> dict | None:
    """The tables of an experiment that declares no inputs of its own, or None."""

    from gpuwm.config_authority import read_config_authority
    from gpuwm.experiment import is_experiment_toml_bytes

    try:
        # A run of `gpuwm multi` reads the bytes captured for it, never the file as it stands now.
        raw = read_config_authority(path).payload
        if not is_experiment_toml_bytes(raw):
            return None
        payload = config_tables(raw)
    except (OSError, ValueError):
        return None
    return None if "case_data" in payload else payload


def is_go_config(path) -> bool:
    """Whether ``path`` is an experiment that names its download and no prepared inputs."""

    fetch = (_prepared_payload(path) or {}).get("fetch")
    return isinstance(fetch, dict) and bool(fetch.get("source"))


def _checkpoint_folder(run: Path) -> tuple[int, Path] | None:
    """The newest checkpoint's time on disk and folder, under one run folder."""

    held = []
    for leaf in _CHECKPOINT_FOLDERS:
        folder = run / leaf
        if not folder.is_dir():
            continue
        sets = discover_checkpoint_sets(folder)
        if sets:
            held.append((max(path.stat().st_mtime_ns for item in sets for path in item.members.values()),
                         folder))
    return max(held) if held else None


def newest_go_run(config, outdir) -> tuple[Path, Path] | None:
    """``(run folder, checkpoint folder)`` of the newest checkpoint a go run left, or None."""

    return next(iter(go_runs(config, outdir)), None)


def _run_with(folder) -> Path | None:
    """The run folder whose checkpoint folder (:data:`_CHECKPOINT_FOLDERS`) ``folder`` is, or None.

    The run's event log tells it where the names alone do not.  Breakage it prevents: the rest of a run under
    ``--run-stamp off --outdir forecast`` went into the folder above ``forecast``, where a later resume misses it.
    """

    folder = Path(folder).resolve()
    runs = [folder.parents[len(parts) - 1] for parts in
            (Path(leaf).parts for leaf in sorted(_CHECKPOINT_FOLDERS, key=len, reverse=True))
            if folder.parts[-len(parts):] == parts]
    return next((run for run in runs if (run / "events.jsonl").is_file()), next(iter(runs), None))


def go_runs(config, outdir) -> list[tuple[Path, Path]]:
    """``(run folder, checkpoint folder)`` of every go run that left a checkpoint, the newest first.

    ``outdir`` may be the run folder (``run-...``), the case folder that holds the
    run folders, or a folder that holds the case folder; the case folder
    ``gpuwm go CONFIG`` writes by itself, ``<config-stem>-go`` beside the
    configuration, is looked in last.
    """

    config, outdir = Path(config), Path(outdir)
    stem = f"{config.stem}-go"
    # A checkpoint folder named directly answers through the run that owns it.
    run = _run_with(outdir)
    if run is not None and discover_checkpoint_sets(outdir):
        return [(run, outdir)]
    for base in (outdir, outdir / stem, config.parent / stem):
        if not base.is_dir():
            continue
        runs = [base, *(child for child in base.iterdir()
                        if child.is_dir() and run_stamp.is_run_folder(child))]
        held = [(found, run) for run in runs if (found := _checkpoint_folder(run)) is not None]
        if held:
            return [(run, folder) for (_, folder), run in
                    sorted(held, key=lambda item: item[0][0], reverse=True)]
    return []


def _whole_checkpoint(runs):
    """``(run folder, its newest whole checkpoint)`` of the newest of ``runs`` that holds one.

    THE BREAKAGE THIS PREVENTS: a run resumed into a folder of its own and stopped while it wrote its first
    checkpoint left one torn set there.  Resuming again was refused for it, with the whole checkpoint of the run
    before in the folder beside it.  A run of another start is another forecast: it is not looked at.
    """

    def start(run):
        owner = run_stamp.owning_run(run)
        return None if owner is None else (run_stamp.parse_stamp(owner) or {}).get("init")

    runs = [row for row in runs if start(row[0]) == start(runs[0][0])]
    refused = None
    for run, folder in runs:
        try:
            resolution = resolve_resume_checkpoint(folder)
        except ValueError as error:
            refused = refused or error
            print(f"resume: {folder} holds no whole checkpoint, so the run before it is looked at: {error}"
                  if len(runs) > 1 else f"resume: {folder} holds no whole checkpoint", flush=True)
            continue
        for note in resolution.skipped:
            print(f"resume: skipped newer checkpoint {note}", flush=True)
        return run, resolution.checkpoint
    raise refused


def continue_line(config, run) -> str | None:
    """How a run that ended early goes on: its checkpoint's forecast time and the command, or None without one.

    A run stopped while it drew its maps has a checkpoint at its last hour, and
    ``gpuwm resume`` refuses that as finished: what is left is the drawing, into
    the folder the run draws in itself (``png`` beside its forecast folder).
    """

    from gpuwm.go_cli import _checkpoint_run_record, _drawing_line, printable

    try:
        found = _checkpoint_folder(Path(run))
        if found is None:
            return None
        held = resolve_resume_checkpoint(found[1]).checkpoint_set
        elapsed, length = _checkpoint_seconds(held.handle)
    except (OSError, ValueError):
        return None
    if elapsed is not None and length is not None and elapsed >= length:
        frames = next((folder for folder in (found[1] / "wrfout", found[1])
                       if next(folder.glob("wrfout_d*"), None) is not None), None)
        plan = (_checkpoint_run_record(held.handle) or {}).get("plan") or {}
        ran = plan.get("run_options") or {}
        products = str(ran.get("render_products") or "")
        if frames is None or products.strip().lower() == "none":
            return None
        # The line a finished run gives for maps it could not draw: its own products, section, folder and scales.
        return (f"go: the forecast itself is finished, to {held.valid_time:%Y-%m-%d %H:%M} UTC. Draw its maps: "
                + _drawing_line({"run": found[1], "wrfout_dir": frames, "render": found[1].parent / "png",
                                 "render_products": products, "render_section": ran.get("render_section"),
                                 "config": plan.get("config_source") or config}))
    return (f"go: this forecast can go on from its checkpoint at {held.valid_time:%Y-%m-%d %H:%M} UTC: "
            + printable(["gpuwm", "resume", config, "--outdir", run]))


def recorded_config(folder) -> Path | None:
    """The configuration the go run in ``folder`` was launched with, or None.

    The file it was launched from where it is still there, else the copy its
    prepared bundle holds.
    """

    from gpuwm.go_cli import _bundle_authority_candidates, _checkpoint_run_record

    found = newest_go_run(Path(folder) / "run.toml", folder)
    if found is None:
        return None
    record = _checkpoint_run_record(discover_checkpoint_sets(found[1])[0].handle)
    if record is None:
        return None
    plan = record["plan"]
    source = Path(plan.get("config_source") or "")
    if source.is_file():
        return source
    prepared = record["prepared"] or (plan.get("run_options") or {}).get("prepared_root")
    if not prepared:
        return None
    return next((config for config, _ in _bundle_authority_candidates(
        Path(prepared), plan, plan.get("run_options") or {}, record["prepare_only"]) if config.is_file()), None)


def _go_options(args, *, skip=()) -> list[str]:
    """The options of ``args`` that differ from their defaults, in ``go``'s spelling."""

    from gpuwm.cli import build_parser

    commands = next(action for action in build_parser()._actions
                    if isinstance(action, argparse._SubParsersAction)).choices
    taken = {action.dest for action in commands["go"]._actions}
    words, refused = [], []
    for action in commands[args.command]._actions:
        if not action.option_strings or action.dest in {"help", "outdir", "restart", *skip}:
            continue
        value = getattr(args, action.dest, action.default)
        if value is None or value == action.default:
            continue
        flag = action.option_strings[-1]
        if action.dest not in taken:
            refused.append(flag)
        elif action.nargs == 0:
            words.append(flag)
        elif isinstance(value, (list, tuple)):
            repeated = isinstance(action, argparse._AppendAction)
            words += ([word for item in value for word in (flag, str(item))] if repeated
                      else [flag, *map(str, value)])
        else:
            words += [flag, str(value)]
    if refused:
        raise ValueError(
            f"{', '.join(refused)} {_NOT_GO}, and {args.config} is a gpuwm go configuration. "
            f"Next: repeat the command without {'it' if len(refused) == 1 else 'them'}.")
    return words


def run_command(args) -> list[str] | None:
    """The ``go`` command line of ``gpuwm run CONFIG``, or None for ``run``'s own route."""

    from gpuwm.runplan import DEFAULT_OUTPUT_ROOT

    if args.config is None or not is_go_config(args.config):
        return None
    command = ["go", str(args.config), *_go_options(args)]
    if args.outdir is not None and Path(args.outdir) != DEFAULT_OUTPUT_ROOT:
        command += ["--outdir", str(args.outdir)]
    if getattr(args, "restart", None) is not None:
        command += ["--restart", str(args.restart)]
    print(f"run: {args.config} names a download, so gpuwm go fetches, prepares and runs it",
          flush=True)
    return command


#: Where a case folder keeps the preparations of forecasts run longer.
LONGER_FOLDER = "longer"


def _checkpoint_seconds(checkpoint) -> tuple[float | None, float | None]:
    """``(model seconds, the run's length in seconds)`` the checkpoint records."""

    from gpuwm.go_cli import _checkpoint_header
    from gpuwm.io.restart_continuation import stored_run_seconds

    header = _checkpoint_header(Path(checkpoint))
    elapsed = header.get("elapsed_seconds")
    return (float(elapsed) if isinstance(elapsed, (int, float)) else None), stored_run_seconds(header)


def _configured_seconds(config) -> float | None:
    """``[experiment].run_seconds`` of ``config``, or None where it names none."""

    from gpuwm.config_authority import read_config_authority

    try:
        table = config_tables(read_config_authority(config).payload).get("experiment")
        return float(table["run_seconds"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _longer_hours(args, config, checkpoint) -> float | None:
    """How many hours the forecast is to reach, where that is past its run's end or ``config``'s, or None.

    THE BREAKAGE THIS PREVENTS: ``gpuwm resume CONFIG --hours 24`` of a 12 h forecast that stopped at hour 15 left a
    run of 24 h.  The same line again went on under CONFIG, whose end is hour 12, and was refused as finished.
    """

    from gpuwm.go_cli import _checkpoint_run_record, printable

    elapsed, length = _checkpoint_seconds(checkpoint)
    own = _configured_seconds(config)

    # As typed: with the folder this run was found in, the checkpoint it was named by, and a path with a space in quotes.
    named = str(getattr(args, "from_checkpoint", LATEST))
    again = printable(["gpuwm", "resume", config, *([] if named == LATEST else ["--from", named]),
                       *([] if Path(args.outdir) == Path("out/run") else ["--outdir", args.outdir])])

    def finished() -> ValueError:
        return ValueError(
            f"this forecast is finished: {Path(checkpoint).name} is its last hour "
            f"({length / 3600.0:g} h). Next: run it longer with "
            f"{again} --hours N, N past {length / 3600.0:g}.")

    hours = getattr(args, "hours", None)
    if hours is None:
        # A configuration edited to a longer run asks for the same thing.
        asked = ((_prepared_payload(config) or {}).get("experiment") or {}).get("run_seconds")
        hours = float(asked) / 3600.0 if isinstance(asked, (int, float)) else None
        if hours is None or length is None or hours * 3600.0 <= length:
            if elapsed is not None and length is not None and elapsed >= length:
                raise finished()
            if own is None or length is None or own >= length:
                return None
            # The newest run is the one --hours made longer: it goes on to its own end, not to CONFIG's.
            source = ((_checkpoint_run_record(Path(checkpoint)) or {}).get("plan") or {}).get("config_source")
            return length / 3600.0 if source and LONGER_FOLDER in Path(source).parts else None
    if length is None:
        raise ValueError(f"{checkpoint} does not record how long its forecast was, so it cannot be "
                         f"run longer. Next: start a longer forecast with {printable(['gpuwm', 'go', config])}.")
    if hours * 3600.0 < length:
        raise ValueError(f"--hours {hours:g} is before the end of this forecast ({length / 3600.0:g} h). "
                         "Next: leave --hours out to finish it, or give a later hour.")
    if hours * 3600.0 == length:
        if elapsed is not None and elapsed >= length:
            raise finished()
        if own in (None, length):
            return None
    return float(hours)


def _longer_command(args, config, checkpoint, *, case: Path, hours: float) -> list[str] | None:
    """Prepare ``config`` for ``hours`` and give the ``go`` line that goes on from ``checkpoint``.

    The start and the hours already run are not computed again: the longer
    preparation holds the same start and the same first boundary intervals, the
    restore compares them to the byte, and the model steps from the checkpoint.
    """

    from gpuwm.cli import main
    from gpuwm.companion_setups import run_longer
    from gpuwm.go_cli import _checkpoint_run_record, _file_sha256, _read_prepare_only_record

    options = _go_options(args, skip=("from_checkpoint", "hours"))
    folder = case.resolve() / LONGER_FOLDER / f"{hours:g}h"
    longer = Path(run_longer(config, hours, folder / Path(config).name)["config_path"])
    plan = (_checkpoint_run_record(Path(checkpoint)) or {}).get("plan") or {}
    ran = plan.get("run_options") if isinstance(plan.get("run_options"), dict) else {}
    print(f"resume: running this forecast to {hours:g} h from {Path(checkpoint).name}; the hours "
          f"already run are kept in their own folder", flush=True)
    if _prepared_payload(config) is None:
        # Declared inputs: the run prepares them itself.
        return ["go", str(longer), "--restart", str(checkpoint), *options, "--outdir", str(case)]

    def prepared() -> dict | None:
        run = run_stamp.latest(folder / "prepared")
        record = None if run is None else _read_prepare_only_record(run)
        if (record is None or (record.get("config") or {}).get("sha256") != _file_sha256(longer)
                or not Path(record.get("prepared_root") or "").is_dir()):
            return None
        return record

    record = prepared()
    if record is None:
        words = ["go", str(longer), "--prepare-only", "--outdir", str(folder / "prepared")]
        for key, flag in (("data_dir", "--data-dir"), ("geog_root", "--geog-root"),
                          ("initial_inputs", "--initial-inputs")):
            if ran.get(key) and Path(ran[key]).exists():
                words += [flag, str(ran[key])]
        for binding in ran.get("supplement") or ():
            words += ["--supplement", str(binding)]
        code = main(words)
        if code:
            raise SystemExit(code)
        record = prepared()
        if record is None:
            raise ValueError(f"the longer preparation in {folder / 'prepared'} left no record to run from")
    command = ["go", str(record.get("experiment_config") or longer), "--restart", str(checkpoint),
               "--prepared-root", str(record["prepared_root"]), *options, "--outdir", str(case)]
    if record.get("wps_namelist"):
        command += ["--wps-namelist", str(record["wps_namelist"])]
    return command + _runs_own_words(ran, options)


#: The recorded run options a continuation carries on, in ``go``'s spelling, each with
#: the value that is ``go``'s own and needs no word.
_RUNS_OWN_OPTIONS = (("render_products", "--products", None), ("render_section", "--section", None),
                     ("keep_checkpoints", "--keep-checkpoints", 1), ("publish_root", "--publish-root", None),
                     ("publish_cmd", "--publish-cmd", None), ("devices", "--devices", None),
                     ("forecast_tiles", "--tiles", None), ("forecast_tiles_vram_gib", "--tiles-vram-gib", None),
                     ("edge_hold", "--edge-hold", None))


def _runs_own_words(ran: dict, options: list[str]) -> list[str]:
    """What the run was asked to draw, write and keep, for the command that goes on from it.

    THE BREAKAGE THIS PREVENTS: a run started with ``--products refl`` and stopped was
    resumed with every product drawn, because only the resume's own options were passed on.
    One started with an ``xsec:`` product and its ``--section`` could not be resumed at all:
    the product was carried, the line was not, and go refused the product without its line.
    """

    # A resume that says "whole on the card" takes no tile limit along, and one that names a limit runs in tiles.
    if ("--tiles", "off") in zip(options, options[1:]):
        ran = {**ran, "forecast_tiles_vram_gib": None}
    if "--tiles-vram-gib" in options and ran.get("forecast_tiles") == "off":
        ran = {**ran, "forecast_tiles": None}
    words = []
    for key, flag, usual in _RUNS_OWN_OPTIONS:
        value = ran.get(key)
        if value is not None and value != "" and value != usual and flag not in options:
            words.append(f"{flag}={value}")     # joined: a line can begin with a minus sign
    if ran.get("grib2") and "--grib2" not in options:
        words.append("--grib2")
    if ran.get("verify_visuals") is False and "--no-verify-visuals" not in options:
        words.append("--no-verify-visuals")
    return words


def resume_command(args, config) -> list[str] | None:
    """The ``go`` command line that continues ``config``'s newest go run, or None.

    None when ``--outdir`` holds checkpoints of its own and ``config`` declares
    its inputs: ``run --restart`` continues those where they are.
    """

    from gpuwm.go_cli import _checkpoint_run_record, _run_folder_authority, printable

    config, outdir = Path(config), Path(args.outdir)
    prepared_route = _prepared_payload(config) is not None
    named = str(args.from_checkpoint) != LATEST
    if not prepared_route and (named or discover_checkpoint_sets(outdir)):
        return None
    if named:
        checkpoint = resolve_resume_checkpoint(outdir, args.from_checkpoint).checkpoint.resolve()
        # A run of `gpuwm go --run-stamp off` has no stamped folder. Breakage it prevents: its rest was sent into the
        # checkpoint's own folder, which go refuses.
        run = Path(run_stamp.owning_run(checkpoint) or _run_with(checkpoint.parent) or checkpoint.parent)
    else:
        runs = go_runs(config, outdir)
        if not runs:
            if not prepared_route:
                return None
            raise ValueError(
                f"no gpuwmrst_d*.npz checkpoint under {outdir} or "
                f"{config.parent / (config.stem + '-go')}, so there is no forecast to continue. A "
                "run writes them every restart_interval_s. Next: name the run folder with "
                f"--outdir RUN_DIR, or start the forecast with {printable(['gpuwm', 'go', config])}.")
        run, checkpoint = _whole_checkpoint(runs)
        if (not prepared_route and _checkpoint_run_record(checkpoint) is None
                and _run_folder_authority(run) is None):
            return None
    # The forecast of a --prepare-only preparation lies in <run folder>/forecast, the folder a stopped run names.
    # Breakage it prevents: the rest was sent into that folder, over the checkpoint it goes on from, and refused.
    # A run started with --run-stamp off has no such name, but its folder holds the run's manifest, above chain/run.
    # Breakage it prevents: the same refusal for every run without a stamp.
    owner = run_stamp.owning_run(run)
    if owner is None:
        owner = next((folder for folder in [run, *run.parents][:4] if (folder / "run-manifest.json").is_file()), None)
    case = run if owner is None else owner.parent
    longer = _longer_hours(args, config, checkpoint)
    if longer is not None:
        return _longer_command(args, config, checkpoint, case=case, hours=longer)
    options = _go_options(args, skip=("from_checkpoint", "hours"))
    plan = (_checkpoint_run_record(checkpoint) or {}).get("plan") or {}
    ran = plan.get("run_options") if isinstance(plan.get("run_options"), dict) else {}
    command = ["go", str(config), "--restart", str(checkpoint), *options, *_runs_own_words(ran, options)]
    if case.resolve() != (config.parent / f"{config.stem}-go").resolve():
        command += ["--outdir", str(case)]
    print(f"resume: continuing {run} from {checkpoint.name} with gpuwm go; the rest of the "
          "forecast goes to a run folder of its own beside it", flush=True)
    return command
