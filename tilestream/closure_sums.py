"""SASE's constants over the whole domain (``bl_pbl_physics = 900``), for a domain that steps in parts.

The scheme solves two closure constants and bounds its partition from sums over every cell of the domain. The sums run
over blocks of 128 cells in the order of the domain's memory, and a different order moves their last digit. A part, a
window of the tiles or a card's slab, holds a few columns of each block. So the parts give what the sums are made of (the
winds, the subgrid energy, the stability, the layer depths, the boundary layer's top) for their own columns, and the same
kernels make the same blocks from the domain's own fields, a few levels at a time (:class:`Domain`): the constants are the
words of the undivided run.

* Windows of one card: a first pass before the step (:class:`tilestream.whole_values.Closure`).
* Windows over several cards: the same pass on each; the cards share the levels.
* A split run ([devices]): the ranks meet in the scheme's call.

The scheme's sideways operators wrap on every domain. With lateral boundaries they read the opposite edge there, and the
outermost columns of the winds and scalars hang on it. A part beside one edge does not hold the other, so the parts give
their columns of the domain's rim on the same occasion, and each borrows those it lacks (:class:`Rim`).

The meetings are between threads of one process; :func:`refuse_unmet` names the runs that have none.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager

import numpy as np

#: How long a part waits for the others. One that never comes would hold every thread, and the run, for ever.
WAIT_SECONDS = 900.0


class ClosureAborted(RuntimeError):
    """Another part failed, or did not come, before this one's meeting; that part's own error is the one to report."""


def wanted(cfg) -> bool:
    from gpuwm.config import SASE_PBL_SCHEME
    return int(getattr(cfg, "bl_pbl_physics", 0) or 0) == SASE_PBL_SCHEME


def far_columns(cfg) -> int:
    """How many columns of the opposite edge a part beside an edge borrows; 0 where nothing reads across an edge.

    A tendency reads two columns away: the stress beside it, made from the wind beside that."""
    from tilestream.spec import is_periodic_x, is_periodic_y
    return 0 if not wanted(cfg) or (is_periodic_x(cfg) and is_periodic_y(cfg)) else 2


def _upload(host):
    """A contiguous host array on the card, in the current queue. The caller keeps ``host`` as it is until that is done."""
    import cupy as cp
    out = cp.empty(host.shape, dtype=host.dtype)
    out.data.copy_from_host_async(host.ctypes.data, host.nbytes, cp.cuda.get_current_stream())
    return out


def _download(array, host):
    import cupy as cp
    array.data.copy_to_host_async(host.ctypes.data, host.nbytes, cp.cuda.get_current_stream())


# -- the constants ------------------------------------------------------------

#: Full fields the solve holds at once, with the five it reads and the parts they come in.
SOLVE_FIELDS = 58
#: Levels beside its own a range of the solve reads: the strain's neighbour on both sides, and the level its first block
#: began in.
SOLVE_BESIDE = 3
#: Bytes a cell of the domain takes in host memory between the parts and the solve.
HOST_BYTES_PER_CELL = 24


def work_bytes(shape, window_cells) -> int:
    """What the solve takes on the card beyond the scheme's own workspace of one window, which stands free then."""
    from gpuwm.core.sase import rim_levels
    nz, ny, nx = shape
    least = max(nz * ny * nx, SOLVE_FIELDS * min(nz, 1 + SOLVE_BESIDE) * ny * nx)
    rim = rim_levels(nz) * 2 * 2 * (ny + nx)
    return 4 * (ny * nx + rim + max(0, least - SOLVE_FIELDS * int(window_cells)))


class _Given:
    """What one part gave, in host memory."""

    def __init__(self, spec, nz):
        from tilestream.gather import pinned_empty
        rows, columns = spec.j1 - spec.j0, spec.i1 - spec.i0
        self.at = slice(spec.j0, spec.j1), slice(spec.i0, spec.i1)
        self.air = pinned_empty((nz, 5, rows, columns), np.float32)
        self.depth = pinned_empty((nz, rows, columns), np.float32)
        self.top = pinned_empty((rows, columns), np.float32)


class Domain:
    """The scheme's constants of one domain, from what its parts gave. One object for all cards of a run."""

    def __init__(self, cfg, cards: int = 1):
        self.shape = int(cfg.nz), int(cfg.ny), int(cfg.nx)
        self.cards = int(cards)
        self.given, self.rims = {}, {}
        self._lock = threading.Lock()
        self._met = threading.Barrier(self.cards)
        self._asked = self._means = self._sums = None

    def give(self, spec, air, depth, top, **asked):
        """The own columns of one part, in the current queue. ``asked``: the scheme's settings, the same in every part."""
        import cupy as cp
        box = spec.j0, spec.j1, spec.i0, spec.i1
        with self._lock:
            if box not in self.given:
                self.given[box] = _Given(spec, self.shape[0])
            self._asked = asked
        mine = self.given[box]
        own = (slice(spec.halo_south, spec.halo_south + spec.j1 - spec.j0),
               slice(spec.halo_left, spec.halo_left + spec.i1 - spec.i0))
        together = cp.empty(mine.air.shape, dtype=cp.float32)
        for n, each in enumerate(air):
            together[:, n] = each[(slice(None), *own)]
        _download(together, mine.air)
        _download(cp.ascontiguousarray(depth[(slice(None), *own)]), mine.depth)
        _download(cp.ascontiguousarray(top[own]), mine.top)

    def wait(self):
        try:
            self._met.wait(WAIT_SECONDS)
        except threading.BrokenBarrierError as exc:
            raise ClosureAborted("the domain's sums for bl_pbl_physics = 900 (SASE) were given up: another card failed or "
                                 f"did not reach the same call within {WAIT_SECONDS:.0f} s") from exc

    def abort(self):
        self._met.abort()

    def reset(self):
        """A failed step leaves nothing for the next one."""
        if self._met.broken:
            self._met.reset()

    def _find_means(self, bw):
        """The mean layer depth and the mean boundary-layer top, by the undivided run's own reductions."""
        import cupy as cp
        from gpuwm.core.sase import _mean_zi
        whole = cp.empty(self.shape, dtype=cp.float32)
        for each in self.given.values():
            whole[(slice(None), *each.at)] = _upload(each.depth)
        depth = float(whole.mean(dtype=cp.float64))
        whole = cp.empty(self.shape[1:], dtype=cp.float32)
        for each in self.given.values():
            whole[each.at] = _upload(each.top)
        return depth, _mean_zi(whole, bw)

    def _add_levels(self, k0, k1, dz, dx, dy, delta, bw):
        """The blocks that begin in the levels ``k0`` to ``k1``, into the sums of all."""
        import cupy as cp
        from gpuwm.core import sase
        nz, ny, nx = self.shape
        columns, size, blocks = ny * nx, sase._TPB, self._sums[0].shape[1]
        b0, b1 = ((blocks if k == nz else k * columns // size) for k in (k0, k1))
        if b0 == b1:
            return
        # The first block may begin in the level below, and the strain reads one more on both sides.
        low, high = max(0, b0 * size // columns - 1), min(nz, k1 + 1)
        air = [cp.empty((high - low, ny, nx), dtype=cp.float32) for _ in range(5)]
        for each in self.given.values():
            part = _upload(each.air[low:high])
            for n, field in enumerate(air):
                field[(slice(None), *each.at)] = part[:, n]
        part = None
        u, v, w, e, n2 = air
        cells = b0 * size - low * columns, min(b1 * size, nz * columns) - low * columns
        found = [*sase._solve_partials(u, v, w, e, dx=dx, dy=dy, dz=dz, delta=delta, bw=bw, cells=cells),
                 sase._w_sensor_partials(w, e, n2, bw=bw, cells=cells)]
        for total, each in zip(self._sums, found):
            total[:, b0:b1] = each

    def solve(self, card, room, rim=None):
        """``(c_nu, f, z_i, d2w, count, e_mean, n_int)`` of the domain, once every part of ``card`` has given and its
        queues are empty. ``room``: the cells of one field that fit :data:`SOLVE_FIELDS` times. ``rim``: the card's, which
        takes the other cards' columns while none of them can be a step ahead."""
        from gpuwm.core import sase
        nz, ny, nx = self.shape
        self.wait()
        if rim is not None:
            rim.fetch(self)
        asked = self._asked
        bw = asked["bw"]
        if card == 0:
            if self._sums is None:
                blocks = (nz * ny * nx + sase._TPB - 1) // sase._TPB
                self._sums = [np.empty((5, blocks), dtype=np.float64) for _ in range(3)]
            self._means = self._find_means(bw)
        self.wait()
        depth, top = self._means
        first, last = nz * card // self.cards, nz * (card + 1) // self.cards
        most = nz if room >= nz * ny * nx else max(1, int(room) // (ny * nx) - SOLVE_BESIDE)
        ranges = -(-(last - first) // most)
        for n in range(ranges):
            self._add_levels(first + (last - first) * n // ranges, first + (last - first) * (n + 1) // ranges, depth, **asked)
        self.wait()
        c_nu, f = sase._solved(self._sums[:2])
        n_int = nz * (ny - 2 * bw) * (nx - 2 * bw)
        return (c_nu, f, top, *sase._sensed(self._sums[2], n_int), n_int)


# -- the edges ----------------------------------------------------------------

class Rim:
    """The outer columns of a domain with lateral boundaries: what its parts lend each other for the scheme's call.

    Each part gives the ones it owns as they stand when the scheme is called. A part whose array ends inside the domain
    on one side, and at the domain's edge on the other, holds the opposite edge in the columns of the first side during
    the call. Its halo has that many columns more (tilestream.harness), so none of its own reads what they displace."""

    def __init__(self, cfg, specs):
        depth, ny, nx = far_columns(cfg), int(cfg.ny), int(cfg.nx)
        outer = np.zeros((ny, nx), dtype=bool)
        for spec in specs[:1] if depth else ():
            if not spec.periodic_y:
                outer[:depth] = outer[-depth:] = True
            if not spec.periodic_x:
                outer[:, :depth] = outer[:, -depth:] = True
        number = np.full((ny, nx), -1, dtype=np.int32)
        number[outer] = np.arange(np.count_nonzero(outer), dtype=np.int32)
        self.columns = int(np.count_nonzero(outer))
        self.gives = [self._own(spec, number) for spec in specs]
        self.takes = [self._far(spec, number, depth) for spec in specs]
        self._names = [(spec.j0, spec.i0) for spec in specs]
        #: Whether any part of the domain lacks an edge: asked of the windows' size, so that every card says the same.
        self.lacking = bool(depth) and any((not spec.periodic_y and spec.cny < ny) or (not spec.periodic_x and spec.cnx < nx)
                                           for spec in specs)
        self.values, self._lists = None, {}

    @staticmethod
    def _own(spec, number):
        own = number[spec.j0:spec.j1, spec.i0:spec.i1]
        j, i = np.nonzero(own >= 0)
        return ((j + spec.halo_south) * spec.cnx + i + spec.halo_left).astype(np.int32), own[j, i]

    @staticmethod
    def _far(spec, number, depth):
        """The columns of this part's array that hold another edge during the call, and which."""
        def axis(first, count, size, wraps):
            at = np.arange(first, first + count) % size
            far = np.zeros(count, dtype=bool)
            if depth and not wraps and count < size:
                if first == 0:
                    far[-depth:], at[-depth:] = True, np.arange(size - depth, size)
                elif first + count == size:
                    far[:depth], at[:depth] = True, np.arange(depth)
            return at, far
        rows, far_rows = axis(spec.cj0, spec.cny, number.shape[0], spec.periodic_y)
        columns, far_columns_ = axis(spec.ci0, spec.cnx, number.shape[1], spec.periodic_x)
        j, i = np.nonzero(far_rows[:, None] | far_columns_[None, :])
        return (j * spec.cnx + i).astype(np.int32), number[rows[j], columns[i]]

    def _on_card(self, table, part):
        import cupy as cp
        key = table is self.gives, part
        if key not in self._lists:
            self._lists[key] = tuple(cp.asarray(each) for each in table[part])
        return self._lists[key]

    def _hold(self, levels):
        import cupy as cp
        if self.values is None:
            self.values = cp.empty((levels, self.columns), dtype=cp.float32)

    def give(self, part, fields, domain):
        """The rim columns ``part`` owns: into the card's own rim, or by the host where several cards hold the domain."""
        import cupy as cp
        from gpuwm.core import sase
        cells, places = self._on_card(self.gives, part)
        levels = sase.rim_levels(fields[1].shape[0])
        self._hold(levels)
        if not cells.size:
            return
        if domain.cards == 1:
            sase.launch_rim(fields, self.values, None, cells, places, sase.RIM_GIVE)
            return
        name = self._names[part]
        if name not in domain.rims:
            from tilestream.gather import pinned_empty
            domain.rims[name] = self.gives[part][1], pinned_empty((levels, cells.size), np.float32)
        mine = cp.empty((levels, cells.size), dtype=cp.float32)
        sase.launch_rim(fields, mine, None, cells, cp.arange(cells.size, dtype=cp.int32), sase.RIM_GIVE)
        _download(mine, domain.rims[name][1])

    def fetch(self, domain):
        """The rim of all cards onto this one, in the current queue; done when this returns."""
        import cupy as cp
        if not self.lacking or domain.cards == 1:
            return
        for places, values in list(domain.rims.values()):
            self.values[:, cp.asarray(places)] = _upload(values)
        cp.cuda.get_current_stream().synchronize()

    @contextmanager
    def lent(self, part, fields):
        """The part's arrays with the opposite edge where its own array ends inside the domain."""
        import cupy as cp
        from gpuwm.core import sase
        cells, places = self._on_card(self.takes, part)
        if not cells.size:
            yield
            return
        kept = cp.empty((self.values.shape[0], cells.size), dtype=cp.float32)
        sase.launch_rim(fields, self.values, kept, cells, places, sase.RIM_TAKE)
        try:
            yield
        finally:
            sase.launch_rim(fields, self.values, kept, cells, places, sase.RIM_BACK)


def outer_rows(cfg, spec, width):
    """``(south, north, west, east)``: how many rows of each side of a part's array are the domain's outer ``width``."""
    ends = []
    for first, count, size in ((int(spec.cj0), int(spec.cny), int(cfg.ny)), (int(spec.ci0), int(spec.cnx), int(cfg.nx))):
        ends += [min(count, max(0, width - first)), min(count, max(0, first + count - (size - width)))]
    return tuple(ends)


# -- a split run --------------------------------------------------------------

class RankShare:
    """One card's slab of a split run."""

    def __init__(self, run, rank, domain):
        self.run, self.rank, self.domain = run, int(rank), domain
        self.spec, self.rim = run.specs[rank], Rim(run.cfg, run.specs)

    def owns(self, driver):
        """Another domain stepped inside the same rank's job takes its own sums."""
        return driver is getattr(self.run.tiles[self.rank], "physics", None)

    def outer_rows(self, width):
        return outer_rows(self.run.cfg, self.spec, width)

    @contextmanager
    def beyond(self, driver, atmosphere):
        """The scheme's call of this rank, with the opposite edge where its slab does not hold it."""
        if not self.rim.lacking:
            yield
            return
        import cupy as cp
        from gpuwm.core.sase import rim_fields
        fields = rim_fields(driver, atmosphere)
        self.rim.give(self.rank, fields, self.domain)
        cp.cuda.get_current_stream().synchronize()
        self.domain.wait()
        self.rim.fetch(self.domain)
        with self.rim.lent(self.rank, fields):
            yield

    def constants(self, u, v, w, theta, e, n2, dz_col, **asked):
        import cupy as cp
        from gpuwm.core.sase import launch_bulk_richardson_zi
        self.domain.give(self.spec, (u, v, w, e, n2), dz_col, launch_bulk_richardson_zi(u, v, theta, dz_col=dz_col), **asked)
        cp.cuda.get_current_stream().synchronize()
        # A sixth of the scheme's workspace is in use at its solve.
        return self.domain.solve(self.rank, u.size * 3 // 4)


class RankSums:
    def __init__(self, run):
        domain = Domain(run.cfg, run.ngpu)
        self.ranks = [RankShare(run, rank, domain) for rank in range(int(run.ngpu))]
        self.abort, self.reset = domain.abort, domain.reset


def for_run(run):
    """The meeting of a split run's ranks, or None where the scheme is off or one card holds the domain."""
    return RankSums(run) if wanted(run.cfg) and int(run.ngpu) > 1 else None


def refuse_unmet(cfg, options, step_mode) -> None:
    """Refuse a split whose ranks cannot meet inside the scheme's call."""
    hosts = getattr(options, "hosts", None)
    if not wanted(cfg) or len(list(options.device_ids())) < 2 or (step_mode == "threads" and not hosts):
        return
    from gpuwm.core.devices import DevicesRefused
    how = ("on several machines ([devices] hosts)" if hosts else "one after another (the sequential step mode)")
    raise DevicesRefused(
        f"[devices] grid_id = {int(getattr(cfg, 'grid_id', 1))} sets bl_pbl_physics = 900 (SASE), whose closure takes sums "
        f"over the whole domain in the middle of a step; this run steps its cards {how}, so they cannot put them together. "
        "Split this grid over the cards of one machine, run it in tiles ([tiles]), or run it on one card (leave it out of "
        "[devices] domains).")
