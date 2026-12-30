"""Physical RAM and page-lock limits for phased, mixed host runs.

All figures exclude swap. Caller-supplied readings describe one host (e.g.
a forecast target on a different machine). Never mix them with local probes.
"""

from __future__ import annotations

from dataclasses import dataclass

from .hoststore import DEFAULT_MAX_TOTAL_FRACTION, GIB, host_reserve_bytes


@dataclass(frozen=True)
class HostRoom:
    total_bytes: int
    available_bytes: int
    reserve_bytes: int
    budget_bytes: int
    pin_budget_bytes: int

    def refusal(self, *, preparation_bytes: int = 0, forecast_bytes: int = 0,
                persistent_bytes: int = 0) -> str | None:
        """Count shared allocations once, then the larger *concurrent* phase.

        Include a store in persistent_bytes if it overlaps both phases.
        For a live re-check pass only allocations still to come, since the
        OS reading has already deducted the pages in use.
        """
        prep, run, shared = map(int, (preparation_bytes, forecast_bytes,
                                      persistent_bytes))
        if min(prep, run, shared) < 0:
            raise ValueError("host memory requirements cannot be negative")
        need = shared + max(prep, run)
        if need <= self.budget_bytes:
            return None
        phase = "preparation" if prep > run else "forecast"
        return (f"The {phase} needs {need / GIB:.2f} GiB of host RAM at once. "
                f"Of {self.available_bytes / GIB:.2f} GiB available, "
                f"{self.reserve_bytes / GIB:.2f} GiB is reserved for the "
                f"system, leaving a host budget of "
                f"{self.budget_bytes / GIB:.2f} GiB.")


def host_room(*, total_bytes: int | None = None, available_bytes: int | None = None,
              budget_bytes: int | None = None, pin_ceiling_bytes: int | None = None,
              pinned_fraction: float | None = None) -> HostRoom:
    """Plan from live OS/cgroup readings or a declared target.

    A declared total without an available figure describes an idle machine.
    Caller budgets can lower, never raise, the amount safe to use. Page locks
    also obey the smaller CUDA limit. The rest is ordinary physical memory.
    """
    if total_bytes is None:
        from . import hoststore
        mem = hoststore.host_memory()
        if pinned_fraction is None:
            from .host_limit import host_limit
            pinned_fraction = host_limit(memory=mem).fraction
        total_bytes = mem["total"]
        if available_bytes is None:
            available_bytes = mem["available"]
        if pin_ceiling_bytes is None and hoststore.pinned_ceiling_source() == "measured":
            pin_ceiling_bytes = hoststore.pinned_ceiling_bytes()
    total = max(0, int(total_bytes))
    available = (total if available_bytes is None
                 else min(total, max(0, int(available_bytes))))
    reserve = host_reserve_bytes(total)
    usable = max(0, available - reserve)
    if budget_bytes is not None:
        usable = min(usable, max(0, int(budget_bytes)))
    # Explicit targets use the conservative share. A locally measured
    # target carries the platform policy and any measured ceiling.
    fraction = (DEFAULT_MAX_TOTAL_FRACTION if pinned_fraction is None
                else max(0.0, min(1.0, float(pinned_fraction))))
    pins = min(usable, int(fraction * total))
    if pin_ceiling_bytes is not None:
        pins = min(pins, max(0, int(pin_ceiling_bytes)))
    return HostRoom(total, available, reserve, usable, pins)


@dataclass(frozen=True)
class StoreWork:
    """Non-transfer host allocations beside one prepared store.

    These pages compete with the store for physical RAM. They must not be
    counted as transfer pins, or charged to a worker reading MemAvailable
    after it has already established its process and loaded its geography.
    """

    process_bytes: int = 0
    setup_bytes: int = 0
    frame_bytes: int = 0
    staging_bytes: int = 0

    def peak(self, *, store, arena, build, tables, restart=0, live=False) -> int:
        # The released child build precedes the first sweep. Restart decoding
        # precedes frame assembly. Neither coexists with the other's scratch.
        setup = 0 if live else self.process_bytes + self.setup_bytes
        io = max(self.frame_bytes + self.staging_bytes, int(restart))
        return setup + int(store) + int(tables) + max(int(build), int(arena) + io)


def store_work(cfg, *, native: bool) -> StoreWork:
    """Bound the non-overlapped single-domain StoreFrame path.

    StoreFrame borrows ordinary carrier and base fields. Even a selection
    with only T2 needs derived T, THM, P and PSFC work before selection.
    Price a staggered volume for conversion and one for output verification,
    plus bounded codec queues. A whole second copy of every history field
    would charge the borrowed views again.
    """
    nx, ny, nz = int(cfg.nx), int(cfg.ny), int(cfg.nz)
    plane = nx * ny
    face = plane + max(nx, ny)
    # Startup through the first cache read measured 1.17 GiB of private
    # memory. Allow 1.25 GiB for interpreter, libraries and driver state.
    # Native preparation uses this same 320-plane FP32 equivalent for
    # static fields, geometry, land fractions and masks.
    return StoreWork(process_bytes=5 * GIB // 4,
                     setup_bytes=320 * 4 * face if native else 0,
                     frame_bytes=4 * plane * (3 * nz + 3),
                     staging_bytes=8 * face * (nz + 1) + 64 * 2**20)


def history_copy_bytes(cfg, selection=None) -> int:
    """Host RAM of the copy a tiled main domain's history file is written from.

    Taken at the first frame where that much is free and kept for the next
    (``tilestream.output.FrameBuffers``); a second one only while the writer
    is still behind. Without the room the forecast waits for the file, so
    this is memory in use and never a requirement. Unpriced, a 1799x1059x50
    run held 51 GiB against a stated 36 GiB. The base state and the terrain
    are not copied: they do not change between frames.
    """
    from gpuwm.io.child_history import written_beside_the_forecast
    if not written_beside_the_forecast():
        return 0
    from gpuwm.io.history_layout import history_frame_bytes
    fixed = 4 * int(cfg.nx) * int(cfg.ny) * (2 * int(cfg.nz) + 3)  # PB, PHB, MUB, HGT
    return max(0, history_frame_bytes(cfg, selection) - fixed)


def decoded_restart_bytes(path) -> int:
    """Read just the directory of a single-domain NPZ, before store restore.

    The canonical checkpoint reader retains all members together while
    validating and applying them. Include the small header and NPY framing
    too. This calculation never trusts compressed file length as RAM use.
    """
    if path is None:
        return 0
    import zipfile
    with zipfile.ZipFile(path) as archive:
        return sum(info.file_size for info in archive.infolist())
