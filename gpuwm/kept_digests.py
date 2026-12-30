"""SHA-256 of installed files, kept from one run to the next while the files are untouched.

THE COST THIS REMOVES.  A warm start hashed the same 2,520 CuPy header files three times and the 100 MB NVRTC library
six to eight times, before its first step and with the card waiting: about 2.5 of the 12 seconds from the door to the
first step of a small nest (3.1.4, RTX 4090).

THE RULE.  An answer is used again only while every file it was read from is in the state it had then: the same path,
device, inode, size, modification time and change time (to the nanosecond), and no file added or gone.  Any write,
replacement, rename or restored backup moves the change time, which user space cannot set back, so a changed, added,
removed or damaged header is read again and changes the key it changed before.  An answer is not kept when a file
changed within the last :data:`SETTLED_S` seconds (two writes in one tick of the file system's clock look alike) or
while it was being read.  The code that made the answer is one of its files.  A damaged or unreadable record is the
same as none.  On Windows the change time is not to be had (``st_ctime`` is the creation time there), so nothing is
kept and every run reads the bytes, as before.

``GPUWM_KEPT_DIGESTS=off`` reads the bytes every time.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time

ENVIRONMENT = "GPUWM_KEPT_DIGESTS"
SCHEMA = "gpuwm.kept-digests/v1"
#: Seconds a file must have been left alone before an answer read from it is kept.
SETTLED_S = 2.0


def enabled() -> bool:
    return (os.name == "posix"
            and os.environ.get(ENVIRONMENT, "").strip().lower() not in ("off", "0", "no", "false"))


def state(st) -> list[int]:
    """What says a file is the one that was read: an ``os.stat`` answer, links followed."""
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def path_state(path) -> list[int] | None:
    """:func:`state` of ``path``; None where there is no file."""
    try:
        return state(os.stat(path))
    except OSError:
        return None


def tree(root, *, skip=None, linked_folder=None) -> list[tuple[str, list[int]]]:
    """``(name below root with /, state)`` of every file under ``root``, folders behind links not entered.

    ``skip(name, is_folder)`` leaves one out by its own name; ``linked_folder`` is the refusal (ValueError) of a link
    to a folder.  In no particular order.
    """
    found: list[tuple[str, list[int]]] = []

    def walk(directory, prefix):
        with os.scandir(directory) as entries:
            for entry in entries:
                name = entry.name
                if entry.is_dir(follow_symlinks=False):
                    if skip is None or not skip(name, True):
                        walk(entry.path, prefix + name + "/")
                elif entry.is_file() and (skip is None or not skip(name, False)):
                    found.append((prefix + name, state(entry.stat())))
                elif linked_folder is not None and entry.is_dir():
                    raise ValueError(linked_folder)

    walk(root, "")
    return found


def _root() -> Path:
    from gpuwm.kernel_warm_pack import cache_root
    return cache_root() / "digests"


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _record(kind, name) -> Path:
    return _root() / (_sha([SCHEMA, kind, name]) + ".json")


def get(kind: str, name, states):
    """The answer kept for ``(kind, name)`` if it was read from files in exactly ``states``, else None."""
    if not enabled():
        return None
    try:
        row = json.loads(_record(kind, name).read_bytes())
        if (row["states"] == _sha(states)
                and row["sha256"] == _sha([SCHEMA, kind, name, row["states"], row["value"]])):
            return row["value"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def settled(states) -> bool:
    """Whether every file in ``states`` (nested lists of :func:`state`) has been left alone long enough."""
    limit = time.time_ns() - int(SETTLED_S * 1e9)
    return all(row is None or max(row[3], row[4]) < limit for row in states)


def put(kind: str, name, states, value, *, file_states) -> None:
    """Keep ``value`` for ``(kind, name)``; ``file_states`` are the plain states inside ``states``.  Never raises."""
    if not enabled() or not settled(file_states):
        return
    try:
        from gpuwm.compiler_metadata import _atomic
        stamp = _sha(states)
        _atomic(_record(kind, name), json.dumps(dict(
            states=stamp, value=value, sha256=_sha([SCHEMA, kind, name, stamp, value]))).encode())
    except (OSError, TypeError, ValueError):
        pass


def sha256_file(path) -> str:
    """Hex SHA-256 of ``path``'s bytes, read once for as long as the file is untouched, in this run and later ones."""
    from gpuwm.file_digest import sha256_file as read
    name = os.path.realpath(path)
    before = path_state(name)
    if before is None:
        return read(path)
    known = get("file", name, before)
    if isinstance(known, str) and len(known) == 64:
        return known
    digest = read(name)
    if path_state(name) == before:
        put("file", name, before, digest, file_states=[before])
    return digest


__all__ = ["ENVIRONMENT", "enabled", "get", "path_state", "put", "settled", "sha256_file", "state", "tree"]
