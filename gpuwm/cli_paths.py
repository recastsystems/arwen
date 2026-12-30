"""A path the reader typed that is not there, said as a sentence.

Every door takes files and folders on its command line, and most of
them open the path where the work needs it rather than checking it at
the parser.  A missing or mistyped path then left as a
FileNotFoundError traceback from deep inside the handler: `gpuwm
spectral cross-box` on a receipt that was not there, `gpuwm domain
--forcing` on a file that had not been downloaded yet, and the same on
most of the three hundred path options the CLI carries.

The refusal boundary asks :func:`supplied_path_refusal` about every
FileNotFoundError, NotADirectoryError, IsADirectoryError and
PermissionError that reaches it.  When the path the error names is one
the reader supplied, the answer is one sentence naming the option and
the path, exit 2.  When it is a path the program chose for itself, the
answer is ``None`` and the traceback stands: a file this program expected
to have written and did not is a defect, and dressing it as a usage
error would hide it.
"""

from __future__ import annotations

import argparse
import errno
import os
from pathlib import Path
from typing import Iterable, Sequence

_ERRORS = (FileNotFoundError, NotADirectoryError, IsADirectoryError, PermissionError)


def _key(value) -> str | None:
    try:
        text = os.fsdecode(value)
    except TypeError:
        return None
    if not text or text == "-":
        return None
    # A Windows extended-length spelling (\\?\C:\... or \\?\UNC\host\...),
    # which deep_io_path hands the operating system for a long path, names
    # the same file as the spelling the reader typed.
    if text[:8].lower() == "\\\\?\\unc\\":
        text = "\\\\" + text[8:]
    elif text.startswith("\\\\?\\"):
        text = text[4:]
    return os.path.normcase(os.path.abspath(os.path.expanduser(text)))


def _keys(value) -> set[str]:
    """The spelling as typed and the file it leads to through links."""

    key = _key(value)
    return set() if key is None else {key, os.path.normcase(os.path.realpath(key))}


def _named(error: BaseException) -> list:
    """The paths the error carries.

    ``raise FileNotFoundError(path)`` leaves ``filename`` empty and holds
    the path as its only argument.
    """

    named = [name for name in (getattr(error, "filename", None),
                               getattr(error, "filename2", None)) if name is not None]
    if not named and len(error.args) == 1 and isinstance(error.args[0], (str, os.PathLike)):
        named = [error.args[0]]
    return named


def _values(value) -> Iterable:
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _values(item)
    elif isinstance(value, (str, os.PathLike)):
        yield value


def _all_actions(parser: argparse.ArgumentParser, seen: set[int] | None = None):
    """Every action of ``parser`` and of every subcommand under it."""

    seen = set() if seen is None else seen
    if id(parser) in seen:
        return
    seen.add(id(parser))
    for action in parser._actions:
        yield action
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                yield from _all_actions(sub, seen)


def _invoked_actions(parser: argparse.ArgumentParser, args: argparse.Namespace):
    """The actions of the parsers this invocation passed through, root first.

    Two subcommands may give one ``dest`` to different arguments
    (``receipt`` is a positional of `gpuwm spectral check` and of `gpuwm
    spectral-op check`), so the option is looked for on the chosen path
    before anywhere else.
    """

    current, seen = parser, set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chosen = None
        for action in current._actions:
            yield action
            if (isinstance(action, argparse._SubParsersAction)
                    and action.dest not in (None, argparse.SUPPRESS)):
                name = getattr(args, action.dest, None)
                if isinstance(name, str) and name in action.choices:
                    chosen = action.choices[name]
        current = chosen


def _spelling(parser: argparse.ArgumentParser | None, dest: str,
              args: argparse.Namespace, tokens: Sequence[str]) -> str | None:
    """The option the reader typed for ``dest``, or the argument's name."""

    if parser is None:
        return None
    typed = {token.split("=", 1)[0] for token in tokens}
    for actions in (_invoked_actions(parser, args), _all_actions(parser)):
        named = None
        for action in actions:
            if action.dest != dest:
                continue
            if action.option_strings:
                for option in action.option_strings:
                    if option in typed:
                        return option
                # Not typed: the path is this option's default.
                named = named or max(action.option_strings, key=len)
            elif named is None:
                named = (str(action.metavar) if action.metavar
                         else action.dest.upper())
        if named is not None:
            return named
    return None


def supplied_path_refusal(error: BaseException, args: argparse.Namespace, *,
                          parser: argparse.ArgumentParser | None = None,
                          tokens: Sequence[str] = ()) -> str | None:
    """One sentence for a supplied path the operating system refused.

    ``None`` unless ``error`` is a file-system error whose path is a
    value in ``args``: only a path the reader gave (or a default the
    reader left in place) is the reader's to correct.
    """

    if not isinstance(error, _ERRORS):
        return None
    wanted = {key for name in _named(error) for key in _keys(name)}
    if not wanted:
        return None
    for dest, value in sorted(vars(args).items()):
        if dest.startswith("_"):
            continue
        for item in _values(value):
            if not _keys(item) & wanted:
                continue
            typed = os.fsdecode(item)
            where = Path(typed).expanduser()
            spelling = _spelling(parser, dest, args, tokens)
            if spelling is None:
                label = typed
            elif spelling.startswith("-"):
                label = f"{spelling} {typed}"
            else:
                label = f"{typed} (the {spelling} argument)"
            shown = "" if where.is_absolute() else f" (looked for {where.resolve()})"
            if error.errno is None and where.exists():
                # Raised by a check of our own, not by the system: say what stands there.
                if where.is_dir():
                    return f"{label} is a folder; a file is needed here{shown}"
                if isinstance(error, NotADirectoryError):
                    return f"{label} is a file; a folder is needed here{shown}"
                return None
            if isinstance(error, NotADirectoryError) and error.errno is not None:
                return (f"{label}: part of this path is a file, not a "
                        f"folder{shown}")
            if where.is_dir() and isinstance(error, (IsADirectoryError, PermissionError)):
                return f"{label} is a folder; a file is needed here{shown}"
            if isinstance(error, PermissionError):
                return f"{label}: permission denied{shown}"
            if isinstance(error, IsADirectoryError):
                return f"{label} is a folder; a file is needed here{shown}"
            folder = where.resolve().parent
            if not where.exists() and not folder.is_dir():
                # A path to be written whose folder is missing is the
                # folder's fault, and saying the file is missing sends the
                # reader looking for something they meant to create.
                return f"{label}: the folder {folder} does not exist"
            return f"{label}: no such file or folder{shown}"
    return None


_NO_ROOM = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}
_NO_ACCESS = {errno.EACCES, errno.EPERM}


def existing_folder(path) -> Path:
    """The nearest folder above ``path`` (or ``path`` itself) that is there."""

    folder = os.path.abspath(os.path.expanduser(os.fsdecode(path)))
    while not os.path.isdir(folder) and folder != os.path.dirname(folder):
        folder = os.path.dirname(folder)
    return Path(folder)


def _in_own_home_folder(path) -> bool:
    """Whether ``path`` is one gpuwm keeps under the home (``.gpuwm``, ``.cache``, ``.local``), or a home not there."""

    try:
        home = Path.home()
    except RuntimeError:
        return False
    path = Path(os.path.abspath(os.fsdecode(path)))
    if path.is_relative_to(home) and path != home:
        return path.relative_to(home).parts[0].startswith(".")
    return home.is_relative_to(path) and not path.is_dir()


def home_remedy() -> str:
    """What moves every folder gpuwm keeps for itself (tables, land data, programs, kernels)."""

    if os.name == "nt":
        return "set USERPROFILE=DIR, a folder this account can write; it moves everything gpuwm keeps for itself"
    return "export HOME=DIR, a folder this account can write; it moves everything gpuwm keeps for itself"


def _is_geography(path) -> bool:
    from gpuwm.geog_assets import default_geog_root

    try:
        root = os.path.abspath(default_geog_root())
    except (RuntimeError, OSError, ValueError):
        return False
    text = os.path.abspath(os.fsdecode(path))
    # A folder above the tree that could not be made names itself.
    return Path(text).is_relative_to(root) or (
        Path(root).is_relative_to(text) and not os.path.isdir(text))


def geography_remedy() -> str:
    """What moves the land and terrain data, and what moves the rest with it."""

    setter = "set" if os.name == "nt" else "export"
    return (f"{setter} GPUWM_WPS_GEOG=DIR, a folder this account can write, for the land and terrain data\n"
            f"  or {home_remedy()}")


def storage_refusal(error: BaseException, *, args: argparse.Namespace | None = None,
                    remedy: str | None = None) -> str | None:
    """The folder that could not be written, why, and what names another one.

    For a read-only disk, a folder of another account and a full disk: the
    machine's state, which the reader corrects by naming another folder, and
    never a defect of this program.  ``None`` for every other error, and for
    a permission error in a folder this account can write.
    """

    if not isinstance(error, OSError) or error.errno not in _NO_ROOM | _NO_ACCESS | {errno.EROFS}:
        return None
    named = next((name for name in (getattr(error, "filename2", None), error.filename)
                  if isinstance(name, (str, bytes, os.PathLike))), None)
    if named is None:
        if error.errno not in _NO_ROOM:
            return None
        return ("the disk is full, so a file could not be written; free some space, "
                "or name a folder on another disk")
    folder = existing_folder(named)
    if error.errno in _NO_ACCESS and os.path.exists(named) and not os.access(named, os.R_OK):
        # An input of another account, named in a configuration: its folder is rarely this account's to write either.
        # A folder that may not be listed carries its own name; a write in it names the new file.
        return (f"cannot read {os.path.abspath(os.fsdecode(named))}: this account has no permission to open it\n"
                "  remedy: let its owner make it readable for this account, or name a copy that is")
    if error.errno in _NO_ROOM:
        why = "its disk is full"
    elif error.errno == errno.EROFS:
        why = "its disk is read-only"
    elif os.name == "nt" or os.access(folder, os.W_OK | os.X_OK):
        return None
    else:
        why = "this account has no permission to write there"
    if remedy is None:
        option = next((f"--{name} {value}" for name, value in (("outdir", "DIR"), ("out", "PATH"))
                       if hasattr(args, name)), None)
        remedy = (geography_remedy() if _is_geography(named) else
                  home_remedy() if _in_own_home_folder(named) else
                  "run the command in a folder you can write"
                  + (f", or name one with {option}" if option else ""))
        if error.errno in _NO_ROOM:
            remedy = "free some space there; or " + remedy
    return f"cannot write in {folder}: {why}\n  remedy: {remedy}"


def unwritable_folder(path, *, args: argparse.Namespace | None = None,
                      remedy: str | None = None) -> str | None:
    """The :func:`storage_refusal` a write under ``path`` would meet, asked before anything is spent.

    POSIX only: a folder's read-only flag on Windows does not stop writes into it.
    """

    if os.name == "nt":
        return None
    folder = existing_folder(path)
    if os.access(folder, os.W_OK | os.X_OK):
        return None
    code = errno.EROFS if os.statvfs(folder).f_flag & os.ST_RDONLY else errno.EACCES
    named = os.path.join(path, "file") if os.path.isdir(path) else os.fspath(path)
    return storage_refusal(OSError(code, os.strerror(code), named), args=args, remedy=remedy)


__all__ = ["unwritable_folder", "existing_folder", "home_remedy", "storage_refusal", "supplied_path_refusal"]
