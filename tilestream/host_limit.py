"""How much of this computer's memory a run may page-lock.

One answer, asked by the planner (``autoplan.Machine.detect``) and by the store
(``hoststore.check_allocatable``), because page-locked memory cannot be swapped
out and a plan the store then refuses costs the whole preparation.

Two kinds of system:

* Windows and WSL2 stop page-locking at HALF of the memory (measured: 46.94 of
  93.91 GiB, with 92 GiB reported free).  They keep :data:`HALF_WALL_FRACTION`.
  So does every system this file does not recognize as plain Linux.
* Plain Linux has no such wall (measured: 84 of 123 GiB page-locked, stopped by
  the probe's own limit).  There the memory that is free NOW decides, less the
  reserve that stays with the system and less what the run holds in ordinary
  memory beside the store.

``GPUWM_PINNED_CEILING_BYTES``, a wall somebody measured, takes the place of the
fraction on both kinds; the memory free now still binds.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys

GIB = 1 << 30

#: Just under the half at which Windows and WSL2 stop, so tile buffers and
#: staging still find page-locked room beside the store.
HALF_WALL_FRACTION = 0.47

#: What a streamed run holds in ordinary memory beside its page-locked part,
#: as a share of that part: history frames on their way to the file, the
#: checkpoint being written, the parent's edges, the process itself.
BESIDE_STORE_SHARE = 0.25


@dataclass(frozen=True)
class HostLimit:
    """``budget_bytes`` may be page-locked of ``total_bytes``; ``words`` says why.

    ``half_wall`` is true when the share of the whole memory decided it."""

    budget_bytes: int
    total_bytes: int
    words: str
    half_wall: bool

    @property
    def fraction(self) -> float:
        return self.budget_bytes / self.total_bytes if self.total_bytes else 0.0


def half_wall_system() -> bool:
    """Whether this system stops page-locking at half of its memory."""
    if not sys.platform.startswith("linux"):
        return True
    release = os.uname().release.lower()
    # A custom WSL2 kernel need not name Microsoft; its card is /dev/dxg.
    return "microsoft" in release or "wsl" in release or os.path.exists("/dev/dxg")


def _own_bytes() -> int:
    """This process's memory, which "free" does not count although it is ours:
    a plan made again during the run must not refuse the run for itself."""
    try:
        with open("/proc/self/statm", encoding="ascii") as handle:
            return int(handle.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0


def host_limit(*, memory=None, own_bytes: int | None = None) -> HostLimit:
    """What may be page-locked on this computer now."""
    from tilestream import hoststore

    memory = hoststore.host_memory() if memory is None else memory
    total, available = int(memory["total"]), int(memory["available"])
    reserve = hoststore.host_reserve_bytes(total)
    measured = (hoststore.pinned_ceiling_bytes()
                if os.environ.get(hoststore.PINNED_CEILING_ENV, "").strip() else None)
    half = half_wall_system()
    if half and measured is None:
        return HostLimit(
            int(total * HALF_WALL_FRACTION), total,
            f"{HALF_WALL_FRACTION:.0%} of {total / GIB:.1f} GiB: Windows and WSL2 "
            "stop page-locking at half of the memory", True)
    own = _own_bytes() if own_bytes is None else int(own_bytes)
    free = min(total, available + own)
    budget = max(0, int((free - reserve) / (1.0 + BESIDE_STORE_SHARE)))
    words = (f"{free / GIB:.1f} GiB of {total / GIB:.1f} GiB is free now; "
             f"{reserve / GIB:.1f} GiB stays with the system and "
             f"{budget * BESIDE_STORE_SHARE / GIB:.1f} GiB is for the run's own "
             "files and buffers")
    if measured is not None and measured < budget:
        budget = measured
        words = (f"{hoststore.PINNED_CEILING_ENV} puts the page-locking limit of "
                 f"this computer at {measured / GIB:.1f} GiB")
    return HostLimit(budget, total, words, False)


def memory_for(pinned_bytes: float) -> int:
    """The smallest memory of a computer of this kind that page-locks this much."""
    pinned = float(pinned_bytes)
    if half_wall_system():
        return int(pinned / HALF_WALL_FRACTION)
    from tilestream import hoststore

    held = pinned * (1.0 + BESIDE_STORE_SHARE)
    # The reserve is an eighth of the memory up to a fixed size.
    small = held / (1.0 - hoststore.RESERVE_TOTAL_FRACTION)
    return int(small if small * hoststore.RESERVE_TOTAL_FRACTION < hoststore.DEFAULT_RESERVE_BYTES
               else held + hoststore.DEFAULT_RESERVE_BYTES)
