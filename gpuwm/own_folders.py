"""gpuwm's own ``tools``, ``tilestream``, ``configs`` and ``mpas_cycle_bridge``.

A source checkout holds these folders beside ``gpuwm/``.  An installed
gpuwm holds them in ``gpuwm/_own/`` (``setup.py`` moves them there).

THE BREAKAGE THIS PREVENTS: through 3.0.19 the wheel put them straight into
``site-packages``, and so did WOOF's.  The two published wheels
(gpuwm 3.0.19, WOOF 1.2.10) shared 673 file names there and 482 of
the files differed, so whichever was installed last served both, and
``pip uninstall`` of either deleted the other's: ``gpuwm check`` then died
on ``No module named 'tilestream'``.

:func:`put_first` runs when ``gpuwm`` is imported and puts that folder on
``sys.path`` just before the entry gpuwm itself came from.  ``import
tools.X`` inside gpuwm therefore reads gpuwm's own copy, whatever else is
installed beside it, and a caller's own ``tools`` folder earlier on the path
still wins for the caller, as it always did.  ``gpuwm-own.pth`` in the same
wheel puts the folder last on the path of a fresh interpreter, so the
documented ``python -m tools.X`` lines still start.

A program gpuwm starts by module name goes through :func:`command`: a fresh
interpreter resolves ``-m tools.X`` before any gpuwm code runs, and would
find another package's copy.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

#: The folder inside the installed package.
FOLDER = "_own"

#: The top-level folders that live there in an install.
NAMES = ("tools", "tilestream", "configs", "mpas_cycle_bridge")

_PACKAGE = Path(__file__).resolve().parent


def root() -> Path:
    """The directory that holds :data:`NAMES`: ``gpuwm/_own``, or a checkout's root."""

    own = _PACKAGE / FOLDER
    return own if own.is_dir() else _PACKAGE.parent


def path(relative: str | os.PathLike) -> Path:
    """Where a file named by its path in the source tree is on this machine."""

    relative = Path(relative)
    held = relative.parts[:1] and relative.parts[0] in NAMES
    return (root() if held else _PACKAGE.parent) / relative


def put_first() -> None:
    """Put an install's own folder on ``sys.path`` just before gpuwm's entry."""

    here = os.path.dirname(os.path.abspath(__file__))
    own = os.path.join(here, FOLDER)
    if not os.path.isdir(own):
        return
    beside = os.path.normcase(os.path.dirname(here))
    entries = [os.path.normcase(os.path.abspath(entry or os.curdir)) for entry in sys.path]
    mine = os.path.normcase(own)
    at = entries.index(beside) if beside in entries else 0
    if mine in entries and entries.index(mine) <= at:
        return
    sys.path.insert(at, own)


def command(module: str) -> list[str]:
    """The interpreter arguments that run one of these modules as a program."""

    return ["-m", "gpuwm.own_program", module]
