"""Every word that two runs wrote, side by side.

The breakage it catches (3.1.4 before its release): a scheme in tiles left CLOUDNC out of every history file after the
first.  One comparison looked at the arrays of the running state alone, another printed the missing field and did not
count it, and both called the two runs equal.  Here a field, a file or a time that only one of the two has is a
difference, whichever side has it, and two runs without a history file or without a checkpoint are not compared at all.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

HISTORY, CHECKPOINT, HEADER = "wrfout_d", "gpuwmrst_d", "__gpuwm_restart_header__"
#: Domain and time in the name of a history file or a checkpoint; the run's own mark behind them is not part of it.
NAME = re.compile(rf"(?:{HISTORY}|{CHECKPOINT})\d\d_\d{{4}}-\d\d-\d\d_\d\d[_:]\d\d[_:]\d\d")


class Differs(SystemExit):
    """Two runs that are not equal, or nothing to compare them by."""


def time_of(name: str) -> str:
    """``2024-05-21_18_05_00`` in the name of a file, or an empty word."""
    found = re.search(r"\d{4}-\d\d-\d\d_\d\d[_:]\d\d[_:]\d\d", name)
    return found[0].replace(":", "_") if found else ""


def digests(folder: Path, checkpoints: bool = True) -> dict[str, str]:
    """The sha256 of every array of every history file and of every checkpoint of every domain: ``{file/array: word}``."""
    import netCDF4
    import numpy as np

    def one(a):
        return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() + str(a.shape) + a.dtype.str
    out = {}
    frames = sorted(p for p in folder.rglob(f"{HISTORY}*") if p.is_file() and "ready" not in p.parts
                    and p.suffix not in (".json", ".tmp", ".png"))
    marks = sorted(folder.rglob(f"{CHECKPOINT}*.npz"))
    if not frames or checkpoints and not marks:
        raise Differs(f"{folder}: {len(frames)} history files and {len(marks)} checkpoints, nothing to compare")
    for path in frames:
        with netCDF4.Dataset(path) as f:
            f.set_auto_maskandscale(False)
            f.set_auto_chartostring(False)
            out.update({f"{path.name}/{key}": one(v[...]) for key, v in f.variables.items()})
    for path in marks:
        name = NAME.match(path.name)
        with np.load(path, allow_pickle=False) as z:
            out.update({f"{name[0] if name else path.stem}/{key}": one(z[key]) for key in z.files if key != HEADER})
    return out


def compare(what: str, a: dict, b: dict, since: str = "") -> str:
    """One line when every array of both is equal; :class:`Differs` with the first of the others.

    ``since``: ``b`` went on from the checkpoint of this name or time, so of ``a`` only the later files are asked, and
    the earlier ones that ``b`` has as well.  At least one history file and one checkpoint have to be among them."""
    asked = a
    if since:
        begun, here = time_of(since), {key.partition("/")[0] for key in b}
        if not begun:
            raise Differs(f"{what}: no time in '{since}'")
        asked = {key: word for key, word in a.items() if time_of(key) > begun or key.partition("/")[0] in here}
        for kind in (HISTORY, CHECKPOINT):
            if not any(key.startswith(kind) and time_of(key) > begun for key in asked):
                raise Differs(f"{what}: no {kind}* after {begun}, nothing to compare")
    every = sorted(asked.keys() | b.keys())
    bad = [key for key in every if asked.get(key) != b.get(key)]
    if not every:
        raise Differs(f"{what}: nothing to compare")
    if bad:
        only = [f"{len(names)} only in the {side}" for side, names in
                (("first", [k for k in bad if k not in b]), ("second", [k for k in bad if k not in asked])) if names]
        raise Differs(f"{what}: {len(bad)} of {len(every)} arrays differ, the first {', '.join(bad[:6])}"
                      + (f" ({' and '.join(only)})" if only else ""))
    return f"{what}: {len(every)} arrays, 0 differ"
