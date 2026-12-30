"""A split run's 3-D cloud shadows (``cloud_shadow_3d = 1``), over the whole domain.

BREAKAGE PREVENTED.  The slanted path from a cell to a low sun crosses more
columns than any halo holds (a cloud top 10 km up is 115 km away along a sun
5 degrees high), so a slab that read only its own window put the shadow of a
cloud on the other side of the seam nowhere, and ``[devices]`` refused the
switch.

What runs instead.  Each rank computes its window's layer optical depths and
scattering sources, column by column as the one-card run does
(``cloud_shadow3d_layers``).  The ranks then meet once per radiation call:
each puts its own columns of the optical depth, the scattering source, the
interface heights and the four sun planes into one host copy of the whole
domain, and each takes the whole domain back onto its card.  Every rank runs
the slanted-path and side-light kernels over the whole domain and keeps its
window; the flux kernel then runs on the window.  The kernels and their
inputs are the one-card run's, so the surface fluxes are its words.

Cost: each rank holds the whole domain's (2 nz + 1) levels of these three
fields for the call (priced by :func:`gpuwm.core.devices_memory.estimate_devices`)
and runs the two neighbour-reading kernels over the whole domain, once per
radiation call.

The meeting is a host barrier between the rank threads, so it needs the
threads step mode on one machine; :func:`refuse_unmet` refuses the others by
name before a rank is built.
"""
from __future__ import annotations

import threading

import numpy as np

#: How long a rank waits for the others at the meeting.
#: BREAKAGE PREVENTED (as tilestream.radiation_halo.WAIT_SECONDS): a rank
#: that never reaches the call would otherwise hold every other rank's
#: thread, and the run, forever.
WAIT_SECONDS = 900.0


class CloudShadowGatherAborted(RuntimeError):
    """Another rank failed (or never arrived) before this rank's meeting;
    that rank's own error is the one to report."""


def wanted(cfg) -> bool:
    """Whether ``cfg`` asks for the slanted-path shadows."""
    return int(getattr(cfg, "cloud_shadow_3d", 0) or 0) == 1


def refuse_unmet(cfg, options, step_mode) -> None:
    """Refuse a split whose ranks cannot meet at each radiation call."""
    if not wanted(cfg) or len(list(options.device_ids())) < 2:
        return
    if step_mode == "threads" and not getattr(options, "hosts", None):
        return
    from gpuwm.core.devices import DevicesRefused
    how = ("on several machines ([devices] hosts)" if getattr(options, "hosts", None)
           else "one after another (the sequential step mode)")
    raise DevicesRefused(
        f"[devices] grid_id = {int(getattr(cfg, 'grid_id', 1))} sets cloud_shadow_3d = 1, "
        "whose ranks meet at every radiation call to put the whole domain's "
        f"cloud together for the slanted ray to the sun; this run steps its ranks {how}, "
        "so they cannot meet. Step the ranks together on one machine, run this grid "
        "resident (leave it out of [devices] domains), or set cloud_shadow_3d = 0.")


def for_run(run):
    """The meeting for ``run`` (a RankedRun), or ``None`` where the switch is
    off or the run has one rank."""
    if not wanted(run.cfg) or int(run.ngpu) < 2:
        return None
    return CloudShadowGather(run)


def _axis(start, count, size, periodic):
    index = np.arange(int(start), int(start) + int(count), dtype=np.int64)
    return index % int(size) if periodic else index


class RankCloudShadow:
    """One rank's side: where its own columns and its window lie."""

    def __init__(self, gather, rank):
        spec = gather.run.specs[rank]
        self.gather = gather
        self.rank = int(rank)
        self.shape = (int(spec.cny), int(spec.cnx))
        self.own = (slice(int(spec.halo_south), int(spec.halo_south) + int(spec.interior_ny)),
                    slice(int(spec.halo_left), int(spec.halo_left) + int(spec.interior_nx)))
        self.place = (slice(int(spec.j0), int(spec.j1)), slice(int(spec.i0), int(spec.i1)))
        # The window's rows and columns in the domain; a periodic window runs
        # past the domain's edge and wraps.
        self.rows = _axis(spec.cj0, spec.cny, gather.ny, bool(spec.periodic_y))
        self.cols = _axis(spec.ci0, spec.cnx, gather.nx, bool(spec.periodic_x))
        self._index = None

    def owns(self, shadow) -> bool:
        """Whether ``shadow`` is this rank's own driver stage; another
        domain's stage stepped inside the same rank job keeps its own call."""
        physics = getattr(self.gather.run.tiles[self.rank], "physics", None)
        return shadow is getattr(physics, "cloud_shadow3d", None)

    def domain(self, arrays):
        """``arrays`` (name -> this window's device array, horizontal axes
        last) as whole-domain device arrays on this rank's card, with every
        rank's own columns in."""
        return self.gather.meet(self.rank, arrays)

    def window(self, plane):
        """This window's part of a whole-domain ``(ny, nx)`` device plane."""
        import cupy as cp
        if self._index is None:
            self._index = (cp.asarray(self.rows)[:, None], cp.asarray(self.cols)[None, :])
        return cp.ascontiguousarray(plane[self._index])


class CloudShadowGather:
    """The ranks' meeting: one host copy of each whole-domain array, written
    by every rank's own columns, read back whole by every rank."""

    def __init__(self, run):
        self.run = run
        self.ngpu = int(run.ngpu)
        self.ny, self.nx = int(run.ny), int(run.nx)
        self._written = threading.Barrier(self.ngpu)
        self._read = threading.Barrier(self.ngpu)
        self._lock = threading.Lock()
        self._host = {}
        self.ranks = [RankCloudShadow(self, rank) for rank in range(self.ngpu)]
        self.calls = 0

    def reset(self) -> None:
        """Make barriers broken by a failed step usable for the next one."""
        for barrier in (self._written, self._read):
            if barrier.broken:
                barrier.reset()

    def abort(self) -> None:
        """A rank failed: release every rank waiting at the meeting."""
        self._written.abort()
        self._read.abort()

    def _buffer(self, name, value):
        from tilestream import gather
        shape = (*value.shape[:-2], self.ny, self.nx)
        with self._lock:
            held = self._host.get(name)
            if held is None or held.shape != shape or held.dtype != value.dtype:
                held = self._host[name] = gather.pinned_empty(shape, value.dtype)
            return held

    def _wait(self, barrier, rank, what):
        try:
            barrier.wait(WAIT_SECONDS)
        except threading.BrokenBarrierError as exc:
            raise CloudShadowGatherAborted(
                f"rank {rank}'s cloud-shadow meeting ({what}) was abandoned: another "
                "rank failed or did not reach the same radiation call within "
                f"{WAIT_SECONDS:.0f} s") from exc

    def meet(self, rank, arrays):
        import cupy as cp
        side = self.ranks[rank]
        for name, value in arrays.items():
            host = self._buffer(name, value)
            owned = value[(Ellipsis, *side.own)]
            host[(Ellipsis, *side.place)] = cp.asnumpy(cp.ascontiguousarray(owned))
        self._wait(self._written, rank, "write")
        whole = {name: cp.asarray(self._host[name]) for name in arrays}
        cp.cuda.get_current_stream().synchronize()
        # No rank writes the next call's columns before every rank holds its copy.
        self._wait(self._read, rank, "read")
        if rank == 0:
            self.calls += 1
        return whole
