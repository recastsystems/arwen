"""Whether a file that a run relies on is still the one it checked.

A run looks at such a file again and again and compares device, inode, size, write time and status time (ctime) with what it
saw when it took the checksum.  Two of these move without a changed byte: a hard link, a chmod or a backup renews the status
time, and a clean-up or a sync tool puts an equal copy in the place of the file (another inode).  Neither may end a run, so
such a file is held against its checksum once more.  A write into the file is a change, whatever its bytes are now: somebody
may still be writing.
"""
from __future__ import annotations

from pathlib import Path

#: A link made and taken away moves the status time twice, so a second look may be needed.  A file that still moves after
#: this many is not read for ever.
ROUNDS = 8


def identity(path) -> tuple[int, int, int, int, int]:
    """Device, inode, size, write time and status time of ``path``."""
    st = Path(path).stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def another_file(held, found) -> bool:
    """Whether ``found`` is not the file ``held`` was, but one in its place."""
    return tuple(found[:2]) != tuple(held[:2])


def still_held(held, look, same_bytes):
    """The identity to hold from now on, or None where the file has changed.

    ``held`` is the :func:`identity` accepted last and ``look()`` gives the present one.  ``same_bytes(found)`` takes the
    checksum; it is asked only where the size is the same and either the status time alone is new or another file lies in the
    place.  The times are read again after it, and if they moved meanwhile it is asked once more.
    """
    for _ in range(ROUNDS):
        found = look()
        if found == held:
            return held
        if found[2] != held[2] or found[3] != held[3] and not another_file(held, found):
            return None
        if not same_bytes(found):
            return None
        if look() == found:
            return found
    return None


def what_moved(held, found) -> str:
    """For the one line in the log."""
    return ("was replaced by an equal copy" if another_file(held, found) else
            "has a new status time (a hard link, a chmod or a backup does that)")
