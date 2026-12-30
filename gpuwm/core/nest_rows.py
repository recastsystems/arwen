"""Copies straight between a nest's two stores and the card, for the forcing and the feedback of domains in tiles.

The stores lie in page-locked memory, so the card reads and writes a window of them by itself.  Nothing is packed in
ordinary memory: the processor issues the copies, and each takes its place in the caller's queue among the kernels that
need it.  Nobody waits for them until somebody takes the store (``TiledRun.copies_behind``).

1 km 300 x 240 with a 333 m nest of 300 x 300 cells, both in tiles (RTX 5090): a window of one field went up through
ordinary memory in 3.9 ms, and takes 0.4 this way.
"""
from __future__ import annotations

import ctypes
import math

import numpy as np

#: Off, every copy goes through ordinary memory (the tests compare the two).
ENABLED = True
_NO_DEVICE = 100                            # cudaErrorNoDevice


def _place(array):
    if isinstance(array, np.ndarray):
        return array.__array_interface__["data"][0]
    return int(array.data.ptr)


def _whole_rows(array) -> bool:
    """Whether every byte between two rows of ``array`` belongs to it, so that rows may be read with their ends."""
    if array.flags.c_contiguous:
        return True
    from tilestream.host_rows import pitched
    return pitched(array)


class Rows:
    """The copies of one transaction, in the order of the caller's queue."""

    def __init__(self, *owners):
        import cupy as cp
        from gpuwm.hip_runtime import memcpy3d_function
        from tilestream.gather import _Memcpy3DParms

        runtime = cp.cuda.runtime
        self._cp, self._runtime = cp, runtime
        self.stream = cp.cuda.get_current_stream()
        self._queue = int(self.stream.ptr)
        self._copy3d = memcpy3d_function(runtime)
        self._parms = _Memcpy3DParms()
        self._parms_at = ctypes.addressof(self._parms)
        self._reached = {}
        self._over(owners)
        #: Copies have been issued that nobody has waited for.
        self.under_way = False
        self.up_bytes = self.down_bytes = 0

    def _over(self, owners) -> None:
        """The domains in tiles whose stores these copies read and write."""
        runs = [getattr(owner, "tiled_run", None) for owner in owners if owner is not None]
        self._told = [run for run in runs if callable(getattr(run, "copies_behind", None))]
        #: A store whose owner cannot be told of copies under way: every group of them is waited for.
        self._waits = len(self._told) < len(runs)

    @classmethod
    def open(cls, *owners):
        """The copies of a new transaction, or None where the card cannot make them (and on a stand-in without one)."""
        if not ENABLED:
            return None
        try:
            return cls(*owners)
        except (ImportError, AttributeError):
            return None
        except RuntimeError as error:
            if getattr(error, "status", None) == _NO_DEVICE:
                return None
            raise

    def reaches(self, array) -> bool:
        """Whether the card reads and writes ``array`` by itself: its own memory, or page-locked memory."""
        held = self._reached.get(id(array))
        if held is None:
            if isinstance(array, np.ndarray):
                from tilestream.gather import is_pinned
                fits = array.dtype.itemsize in (4, 8) and is_pinned(array)
            else:
                fits = isinstance(array, self._cp.ndarray)
            held = self._reached[id(array)] = (array, fits)       # held, so that no other array takes its id
        return held[1]

    # -- one copy -----------------------------------------------------------

    def copy(self, target, source) -> None:
        """``target[...] = source`` between the card and page-locked memory, or on the card; windows of either."""
        if target.shape != source.shape or target.dtype != source.dtype:
            raise ValueError(f"nest copy of {source.shape} {source.dtype} into {target.shape} {target.dtype}")
        if not source.size:
            return
        rt = self._runtime
        down = isinstance(target, np.ndarray)
        if isinstance(source, np.ndarray):
            if down:
                raise ValueError("a nest copy has one end on the card")
            kind = rt.memcpyHostToDevice
            self.up_bytes += int(source.nbytes)
        else:
            kind = rt.memcpyDeviceToHost if down else rt.memcpyDeviceToDevice
            self.down_bytes += int(target.nbytes) if down else 0
        width, axes = source.dtype.itemsize, []
        for n, s, t in zip(reversed(source.shape), reversed(source.strides), reversed(target.strides)):
            if n == 1:
                continue
            if not axes and s == t == width:
                width *= n
            elif axes and s == axes[-1][0] * axes[-1][1] and t == axes[-1][0] * axes[-1][2]:
                axes[-1] = (axes[-1][0] * n, axes[-1][1], axes[-1][2])
            else:
                axes.append((n, s, t))
        if axes and (axes[0][1] < width or axes[0][2] < width):
            raise ValueError("a nest copy takes whole numbers side by side")
        self._issue(_place(target), _place(source), width, axes, kind)

    def _issue(self, target, source, width, axes, kind) -> None:
        rt, queue = self._runtime, self._queue
        self.under_way = True
        for run in self._told:
            if not run._callers_copies:
                run.copies_behind()                 # whoever takes the store from now on waits for them
        if not axes:
            rt.memcpyAsync(target, source, width, kind, queue)
            return
        n, s, t = axes[0]
        if len(axes) == 1:
            rt.memcpy2DAsync(target, t, source, s, width, n, kind, queue)
            return
        levels, over, under = axes[1]
        if len(axes) > 2 or over % s or under % t:
            count, over, under = axes[-1]
            for index in range(count):
                self._issue(target + index * under, source + index * over, width, axes[:-1], kind)
            return
        parms = self._parms
        parms.srcPtr.ptr, parms.dstPtr.ptr = source, target
        parms.srcPtr.pitch = parms.srcPtr.xsize = s
        parms.dstPtr.pitch = parms.dstPtr.xsize = t
        parms.srcPtr.ysize, parms.dstPtr.ysize = over // s, under // t
        parms.extent.width, parms.extent.height, parms.extent.depth = width, n, levels
        parms.kind = kind
        self._copy3d(self._parms_at, queue)

    def whole_rows(self, out, array, rows) -> None:
        """``rows`` of every level of a store's array into ``out`` on the card, each row with its end.

        ``out``: (levels, rows, cells), as many cells as lie between two rows of the store.  A level is one piece of
        memory this way.  Row by row, 294 rows of 300 cells 1,200 bytes apart came up at 5 GB/s, and a level in one
        piece at 45 (RTX 5090).
        """
        pitch, count = array.strides[-2], rows.stop - rows.start
        levels, piece, plane = math.prod(array.shape[:-2]), count * pitch, array.shape[-2] * pitch
        if out.shape != (levels, count, pitch // array.dtype.itemsize) or out.dtype != array.dtype:
            raise ValueError(f"whole rows of {array.shape} do not fit {out.shape}")
        self.up_bytes += levels * piece
        axes = [] if levels == 1 else [(levels, plane, piece)]
        self._issue(_place(out), _place(array) + rows.start * pitch, piece, axes, self._runtime.memcpyHostToDevice)

    def window(self, out, array, window) -> None:
        """``window`` of ``array`` into ``out``: a wide one of a store whose rows lie close together by whole rows."""
        source = array[(...,) + window] if window is not None and array.ndim >= 2 else array
        if isinstance(array, np.ndarray) and source.ndim >= 2:
            pitch, wide = array.strides[-2], source.shape[-1] * source.dtype.itemsize
            if pitch % 64 and 2 * wide > pitch and wide > 512 and wide < pitch and _whole_rows(array):
                y, x = window
                whole = self._cp.empty((math.prod(array.shape[:-2]), y.stop - y.start, pitch // array.dtype.itemsize),
                                       array.dtype)
                self.whole_rows(whole, array, y)
                out[...] = whole[:, :, x].reshape(out.shape)
                return
        self.copy(out, source)

    # -- the end ------------------------------------------------------------

    def finish(self) -> None:
        """Wait for every copy of this transaction."""
        if self.under_way:
            self.stream.synchronize()
            self.under_way = False

    def together(self) -> None:
        """The end of a group of copies: they stay under way where every store's owner knows of them."""
        if self._waits:
            self.finish()


class Room:
    """A piece of card memory handed out from its start, again and again: what follows in the queue may overwrite it."""

    def __init__(self, backing):
        self._bytes = backing.reshape(-1).view(np.uint8)
        self.nbytes, self._used = int(backing.nbytes), 0

    def clear(self) -> None:
        self._used = 0

    def take(self, shape, dtype):
        dtype = np.dtype(dtype)
        start = -(-self._used // 64) * 64
        end = start + math.prod(shape) * dtype.itemsize
        if end > self.nbytes:
            raise RuntimeError(f"nest copies need {end} bytes of a room of {self.nbytes}")
        self._used = end
        return self._bytes[start:end].view(dtype).reshape(shape)


#: The kernel of a field that is averaged, and those of one that takes the word of one cell.
_AVERAGE, _WORDS = "nest_copy_fcn", {"float32": "nest_copy_fcnm", "int32": "nest_copy_fcni", "int64": "nest_copy_fcni64"}


def _kernel_of(average, dtype):
    if average:
        return _AVERAGE if dtype == np.float32 else None
    return _WORDS.get(np.dtype(dtype).name)


def _donor_rows(reg, window, average, spec_zone):
    from gpuwm.core.nest_interp import feedback_child_window, feedback_pick_window
    return (feedback_child_window if average else feedback_pick_window)(reg, window, spec_zone=spec_zone)[0]


def _launch_window(name, result, child, reg, window, first_row, spec_zone):
    from gpuwm.core.nest_interp import _kernel, _launch
    (y, x), (nz, ny, nx) = window, result.shape
    words = (reg.i_parent_start, reg.j_parent_start, reg.nri, reg.nrj, spec_zone, reg.xstag, reg.ystag,
             nz, ny, nx, child.shape[1], child.shape[2], x.start, y.start, 0, first_row, x.start, y.start, nx, ny)
    _launch(_kernel(name), result.size, (result, child, *(np.int32(word) for word in words)))


class Theta:
    """What the restriction of theta adds to the child's words and takes from the parent's (theta - 300 is averaged)."""

    def __init__(self, child_base, parent_base, reference):
        self.child_base, self.parent_base, self.reference = child_base, parent_base, np.float32(reference)


def restrict(rows, reg, fields, *, spec_zone, child_room, parent_room) -> list:
    """Restrict ``fields`` of a child into its parent; those it cannot take come back untouched.

    ``fields``: ``(average, parent array, child array, theta)`` of one registration, whole arrays of either side,
    ``theta`` None or a :class:`Theta`.  The words are :func:`copy_fcn`'s, :func:`copy_fcnm`'s and :func:`copy_fcni`'s.
    Fields that lie alike go up, are worked out and come down together, as many as the two rooms hold.
    """
    from gpuwm.core.nest_interp import feedback_parent_bounds

    ilo, ihi, jlo, jhi = feedback_parent_bounds(reg, spec_zone=spec_zone)
    if ihi < ilo or jhi < jlo:
        return []
    x, height, width = slice(ilo, ihi + 1), jhi + 1 - jlo, ihi + 1 - ilo
    left, groups = [], {}
    for field in fields:
        average, target, child, theta = field
        kernel = _kernel_of(average, child.dtype)
        on_host = isinstance(child, np.ndarray)
        fits = (kernel is not None and target.dtype == child.dtype and target.shape[:-2] == child.shape[:-2]
                and rows.reaches(target) and rows.reaches(child)
                and (_whole_rows(child) if on_host else child.flags.c_contiguous and theta is None)
                and (theta is None or all(base.ndim == 1 or isinstance(base, np.ndarray) and rows.reaches(base)
                                          and _whole_rows(base) for base in (theta.child_base, theta.parent_base))))
        if not fits:
            left.append(field)
            continue
        alone = theta is not None or not on_host             # not stacked with others
        cells = child.strides[-2] // child.dtype.itemsize if on_host else child.shape[-1]
        groups.setdefault((kernel, child.dtype, cells, len(groups) if alone else None), []).append(field)
    for (kernel, dtype, cells, _), members in groups.items():
        item = np.dtype(dtype).itemsize
        plane_up = reg.nrj * cells * item                   # one plane of the child under one row of the parent
        plane_down = width * item

        def most(levels, extra_up=0, extra_down=0):
            """The rows of the parent that ``levels`` planes leave room for at once."""
            return min((child_room.nbytes - 128) // (levels * (plane_up + extra_up)),
                       (parent_room.nbytes - 128) // (levels * (plane_down + extra_down)))

        packs, pack, held = [], [], 0
        for field in members:
            _, target, child, theta = field
            levels, on_host = math.prod(child.shape[:-2]), isinstance(child, np.ndarray)
            if theta is not None or not on_host or most(levels) < height:
                packs.append([field])
                continue
            if pack and most(held + levels) < height:
                packs.append(pack)
                pack, held = [], 0
            pack.append(field)
            held += levels
        if pack:
            packs.append(pack)
        for pack in packs:
            average, _, child, theta = pack[0]
            on_host = isinstance(child, np.ndarray)
            deep = [math.prod(field[2].shape[:-2]) for field in pack]
            levels = sum(deep)
            if on_host:
                bases = (None, None) if theta is None else (theta.child_base, theta.parent_base)
                step = most(levels, 0 if bases[0] is None or bases[0].ndim == 1 else bases[0].strides[-2] * reg.nrj,
                            0 if bases[1] is None or bases[1].ndim == 1 else plane_down)
            else:
                step = (parent_room.nbytes - 128) // (levels * plane_down)
            step = min(step, height)
            if step < 1:
                left.extend(pack)
                continue
            for first in range(jlo, jhi + 1, step):
                window = (slice(first, min(first + step, jhi + 1)), x)
                child_room.clear()
                parent_room.clear()
                result = parent_room.take((levels, window[0].stop - first, width), dtype)
                if on_host:
                    donors = _donor_rows(reg, window, average, spec_zone)
                    operand, top = child_room.take((levels, donors.stop - donors.start, cells), dtype), donors.start
                    at = 0
                    for (_, _, array, _), planes in zip(pack, deep):
                        rows.whole_rows(operand[at:at + planes], array, donors)
                        at += planes
                    if theta is not None:
                        _add_base(rows, operand, theta, donors, child_room)
                else:
                    operand, top = child.reshape((-1,) + child.shape[-2:]), 0
                _launch_window(kernel, result, operand, reg, window, top, spec_zone)
                if theta is not None:
                    _take_base(rows, result, theta, window, parent_room)
                at = 0
                for (_, target, _, _), planes in zip(pack, deep):
                    piece = target[(...,) + window]
                    rows.copy(piece, result[at:at + planes].reshape(piece.shape))
                    at += planes
    rows.together()
    return left


def _column(rows, base):
    return rows._cp.asarray(base)[:, None, None]


def _add_base(rows, operand, theta, donors, room) -> None:
    """theta - 300 of the child: its perturbation, its base state, and off with the reference, in this order."""
    base = theta.child_base
    if base.ndim == 1:
        operand += _column(rows, base)
    else:
        held = room.take(operand.shape[:2] + (base.strides[-2] // base.dtype.itemsize,), base.dtype)
        rows.whole_rows(held, base, donors)
        cells = base.shape[-1]
        operand[:, :, :cells] += held[:, :, :cells]
    operand -= theta.reference


def _take_base(rows, result, theta, window, room) -> None:
    """The parent's perturbation from the averaged theta - 300."""
    result += theta.reference
    base = theta.parent_base
    if base.ndim == 1:
        result -= _column(rows, base)
    else:
        held = room.take(result.shape, base.dtype)
        rows.window(held, base, window)
        result -= held
