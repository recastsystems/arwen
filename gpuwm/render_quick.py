"""``gpuwm render FILE --products quick``: the twelve maps of every five-minute time.

The renderer's own quick lane (``rw_wrfbatch --quick``) reads the files, keeps the sums since the start and draws; this
module only starts it, once for each domain named.  The maps go to ``OUT/quick/dNN`` (``OUT/quick/NET`` for a store of
five-minute maps), always the same folder, because the sums and the list of the finished maps (``index.json``) lie there.
"""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys
from pathlib import Path

GROUP = "quick"


def is_store(path) -> bool:
    """A folder that holds a Zarr store of five-minute maps."""

    path = Path(path)
    return any((folder / "zarr.json").is_file() for folder in (path, path / "subh.zarr"))


def asked(products) -> bool:
    names = [name.strip() for name in str(products or "").split(",") if name.strip()]
    if GROUP in names and names != [GROUP]:
        raise ValueError(f"--products {GROUP} stands alone: it is drawn by its own command, so ask for "
                         f"{', '.join(name for name in names if name != GROUP)} in a second render")
    return names == [GROUP]


#: What ``gpuwm render`` takes that the quick set knows too, or that changes none of its pictures.
KNOWN = {"wrfout", "context_wrfout", "inputs_from", "products", "out", "run_stamp", "watch", "until", "again", "net",
         "source_label", "size", "look", "explain"}


def refusal(args) -> str | None:
    """The options given that the quick set does not have, by name.

    Breakage it prevents: ``--units metric`` or ``--timeidx 7`` was dropped, and the maps came out as if it had not been given.
    """

    from gpuwm.render import register_cli

    parser = argparse.ArgumentParser(prog="gpuwm")
    register_cli(parser.add_subparsers())
    (door,) = parser._subparsers._group_actions[0].choices.values()
    strange = []
    for action in door._actions:
        value = getattr(args, action.dest, action.default)
        fine = action.dest in KNOWN or (action.dest, value) in (("units", "us"), ("units", "auto"), ("engine", "rust"))
        if action.option_strings and action.dest != "help" and not fine and value != action.default:
            name = next((a.option_strings[0] for a in door._actions
                         if a.dest == action.dest and getattr(a, "const", None) == value and a.const is not None),
                        action.option_strings[0])
            if name not in strange:
                strange.append(name)
    if not strange:
        return None
    return (f"--products {GROUP} has no {', '.join(strange)}: it draws whole domains at every time, in inches, °F and mph; "
            "leave that out, or ask for the maps by name")


def options(args) -> list[str]:
    """The words of ``gpuwm render`` as the renderer's quick lane spells them."""

    from gpuwm.render import parse_size

    out = []
    size = parse_size(str(getattr(args, "size", None) or "auto"), width_alone=True)
    if size is not None:
        if size[1] is not None:
            raise ValueError(f"--products {GROUP} takes a width alone (--size {size[0]}); the height follows the domain")
        out += ["--width", str(size[0])]
    if getattr(args, "source_label", None):
        out += ["--label", args.source_label]
    if getattr(args, "again", False):
        out.append("--again")
    if getattr(args, "until", None) is not None:
        if not getattr(args, "watch", False):
            raise ValueError("--until goes with --watch")
        out += ["--until", str(args.until)]
    if getattr(args, "watch", False):
        out.append("--watch")
    return out


def commands(renderer, args) -> list[list[str]]:
    """One renderer command for each run and domain."""

    from gpuwm import map_look
    from gpuwm.render_compare import frame_identity
    from gpuwm.render_layout import LOOK_MARK

    # The set of another look lies beside the ordinary one, never in its place.
    term = map_look.active_term()
    dressed = "" if term is None else LOOK_MARK + map_look.look(term)[0]
    more = options(args)
    groups: dict[tuple[str, str], list[Path]] = {}
    for item in args.wrfout:
        path = Path(item)
        if is_store(path):
            groups.setdefault((str(path.resolve()), getattr(args, "net", "") or "all"), []).append(path)
            continue
        identity = frame_identity(path)
        groups.setdefault((str(path.parent.resolve()), identity[0] if identity else path.stem), []).append(path)
    folders = {domain for _, domain in groups}
    out = []
    for number, ((_, domain), members) in enumerate(sorted(groups.items())):
        folder = Path(args.out) / GROUP / ((domain if len(folders) == len(groups) else f"{domain}-{number + 1}") + dressed)
        command = [str(renderer), "--quick", *map(str, members), "--out", str(folder)]
        if is_store(members[0]) and getattr(args, "net", ""):
            command += ["--net", args.net]
        out.append(command + more)
    return out


def run(commands: list[list[str]], env, *, together: bool) -> int:
    """Runs the commands and ends them when this program is told to end (Ctrl-C, or TERM from a service or ``timeout``).

    Breakage it prevents: TERM ended this program alone, and the renderer it had started watched on without end.
    """

    running: list[subprocess.Popen] = []

    def stop(number, frame):
        raise SystemExit(128 + number)

    before = {}
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        try:
            if number is not None and signal.getsignal(number) is not signal.SIG_IGN:
                before[number] = signal.signal(number, stop)
        except ValueError:  # not the main thread: whoever runs it there looks after it
            pass
    codes = []
    try:
        for command in commands:
            running.append(subprocess.Popen(command, env=env))
            if not together:
                codes.append(running[-1].wait())
        if together:
            codes = [process.wait() for process in running]
    except KeyboardInterrupt:
        return 130
    finally:
        left = [process for process in running if process.poll() is None]
        for process in left:
            process.terminate()
        for process in left:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        for number, handler in before.items():
            signal.signal(number, handler)
    return next((code for code in codes if code), 0)


def quick_main(args) -> int:
    from gpuwm import rustwx

    if not args.wrfout:
        print("render: --products quick needs a history file, a run folder or a store of five-minute maps",
              file=sys.stderr)
        return 2
    problem = refusal(args)
    if problem is not None:
        print(f"render: {problem}", file=sys.stderr)
        return 2
    renderer = rustwx.find_renderer()
    if renderer is None:
        print("render: --products quick needs the map renderer; " + rustwx.renderer_remedy(), file=sys.stderr)
        return 2
    return run(commands(renderer, args), rustwx.renderer_env(), together=getattr(args, "watch", False))
