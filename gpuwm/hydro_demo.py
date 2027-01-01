"""``gpuwm hydro demo``: a forecast over a river basin with its rivers routed.

A demo is a table row, a place and a cycle.  It runs the two commands a user would: ``gpuwm domain`` for the place, then
``gpuwm go --hydro on``, which builds the river network from the public-domain provider that covers it.  The demo through
3.0.19 fetched a prepared case whose river data had no verified licence, and always refused.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import sys
from uuid import uuid4

TABLE = Path(__file__).parent / "data/hydro/demos.v2.json"


def examples():
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    if table["schema"] != "gpuwm-hydro-demos-v2":
        raise ValueError("unsupported river demo table")
    return {row["id"]: row for row in table["examples"]}


def commands(row, run, *, source=None, cycle=None, hours=None, vram_gib=None, prepare_only=False, dry_run=False):
    """The two command lines the demo runs, as argument lists without the leading ``gpuwm``."""
    config = Path(run) / "forecast.toml"
    lat, lon = row["center"]
    domain = ["domain", "--source", source or row["source"], f"--point={lat},{lon}",
              "--point-extent-km", str(row["extent_km"]), "--root-dx", str(row["spacing_km"]),
              "--cycle", cycle or row["cycle"], "--hours", str(hours or row["hours"]), "--out", str(config)]
    if vram_gib is not None:
        domain += ["--vram-gib", str(vram_gib)]
    if prepare_only:
        return domain, ["hydro", "ahead", str(config)]
    go = ["go", str(config), "--hydro", "on", "--outdir", str(Path(run) / "run")]
    return domain, go + (["--dry-run"] if dry_run else [])


def settings_toml(settings):
    """Serialize JSON-compatible setup metadata, including nested stage tables."""
    def key(value):
        return json.dumps(value, ensure_ascii=False)

    def scalar(value):
        if isinstance(value, dict):
            return "{ " + ", ".join(f"{key(k)} = {scalar(v)}" for k, v in value.items()) + " }"
        if isinstance(value, list):
            return "[" + ", ".join(scalar(v) for v in value) + "]"
        if value is None:
            raise ValueError("hydro TOML settings cannot contain null")
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    lines = []

    def table(values, path, *, array=False):
        dotted = ".".join(key(part) for part in path)
        lines.append(f"[[{dotted}]]" if array else f"[{dotted}]")
        nested = []
        for name, value in values.items():
            if isinstance(value, dict) or (isinstance(value, list) and value
                                         and all(isinstance(v, dict) for v in value)):
                nested.append((name, value))
            else:
                lines.append(f"{key(name)} = {scalar(value)}")
        for name, value in nested:
            children = [value] if isinstance(value, dict) else value
            for child in children:
                lines.append("")
                table(child, (*path, name), array=isinstance(value, list))

    table(settings, ("hydro",))
    return "\n".join(lines) + "\n"


def positive_seconds(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("duration must be finite and positive")
    return value


def _run_folder(outdir, name):
    run = Path(outdir) / (f"{name}-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6])
    run.mkdir(parents=True)
    return run


def prepare(name, *, outdir, data_dir, strict_numerics=False):
    """Prepare the selected basin and return its config, run directory and receipt.

    Keep the 3.0.19 call signature. As with ``hydro demo --prepare-only``, the
    configuration is now a forecast TOML. River data uses the managed store,
    so the former download cache argument ``data_dir`` is accepted and unused.
    """
    from gpuwm.cli import main
    row = examples()[name]
    run = _run_folder(Path(outdir).expanduser().resolve(), name)
    config = run / "forecast.toml"
    receipt = {"schema": "gpuwm-hydro-demo-v2", "example": name, "source": row["source"],
               "run_directory": str(run), "strict_numerics": bool(strict_numerics), "stages": []}
    previous = os.environ.get("GPUWM_NUMERICS")
    try:
        if strict_numerics:
            os.environ["GPUWM_NUMERICS"] = "strict"
        for line in commands(row, run, prepare_only=True):
            code = main(line)
            receipt["stages"].append({"stage": line[0], "code": code})
            if code:
                raise RuntimeError(f"gpuwm {line[0]} stopped with code {code}. See {run}")
        receipt.update(status="prepared", settings=str(config))
        return config, run, receipt
    except Exception as error:
        receipt.update(status="preparation failed", error=str(error))
        raise
    finally:
        if strict_numerics:
            if previous is None:
                os.environ.pop("GPUWM_NUMERICS", None)
            else:
                os.environ["GPUWM_NUMERICS"] = previous
        (run / "demo.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def demo_main(args):
    from gpuwm.cli import main
    row = examples()[args.example]
    if args.seconds is not None and args.hours is None:
        args.hours = math.ceil(args.seconds / 3600)
    if args.device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    if args.strict_numerics:
        os.environ["GPUWM_NUMERICS"] = "strict"
    run = _run_folder(args.outdir, args.example)
    print(f"gpuwm hydro demo: {row['title']}", flush=True)
    for line in commands(row, run, source=args.source, cycle=args.cycle, hours=args.hours, vram_gib=args.vram_gib,
                         prepare_only=args.prepare_only, dry_run=args.dry_run):
        print("  gpuwm " + shlex.join(line), flush=True)
        code = main(line)
        if code:
            print(f"gpuwm hydro demo: gpuwm {line[0]} stopped with code {code}; its message is above, and its files are in "
                  f"{run}", file=sys.stderr)
            return code
    return 0


def add_arguments(parser, *, runner=None):
    """The demo's arguments; ``runner`` and the last four options are 3.0.19's."""
    parser.add_argument("example", nargs="?", choices=tuple(examples()), default=next(iter(examples())),
                        help="which demo (default: %(default)s)")
    parser.add_argument("--source", default=None, help="another forecast source than the demo's own")
    parser.add_argument("--cycle", default=None, metavar="YYYY-MM-DDTHH", help="another start than the demo's own")
    parser.add_argument("--hours", type=int, default=None, help="another length than the demo's own")
    parser.add_argument("--outdir", type=Path, default=Path("out/hydro-demo"), help="parent folder; every run gets its own")
    parser.add_argument("--vram-gib", type=float, default=None, help="size the forecast for a card of this memory")
    steps = parser.add_mutually_exclusive_group()
    steps.add_argument("--prepare-only", action="store_true", help="build the river network and stop before the forecast")
    steps.add_argument("--dry-run", action="store_true", help="show the plan; download and run nothing")
    parser.add_argument("--seconds", type=positive_seconds, default=None, help="as --hours, rounded up to whole hours")
    parser.add_argument("--device", type=int, default=None, help="the card to run on, by its CUDA number")
    parser.add_argument("--strict-numerics", action="store_true", help="run in strict numerics; fast is the default")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="accepted and not read: river data lies in gpuwm's own data folder")
    parser.set_defaults(func=demo_main)


def register_demo_cli(subparsers, *, runner=None):
    add_arguments(subparsers.add_parser("demo", help="run a forecast over a river basin with its rivers routed"), runner=runner)


def main(argv=None):
    """``python -m gpuwm.hydro_demo``: the same demo as ``gpuwm hydro demo``."""
    parser = argparse.ArgumentParser(prog="python -m gpuwm.hydro_demo", description="the same demo as `gpuwm hydro demo`")
    add_arguments(parser)
    return demo_main(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
