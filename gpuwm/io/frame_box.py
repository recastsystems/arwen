# SPDX-License-Identifier: Apache-2.0
"""A frame of the running forecast in shared memory, so that its maps need not wait for its file.

``gpuwm go`` and ``gpuwm downscale`` draw every history frame as it lands. The file costs its compression, its flush
to disk and its read-back check before the first map can start, and the renderer then takes it apart again. A *box* is
the same record beside it: the header the file gets and the values the file is written from, laid down as a classic
NetCDF file in ``/dev/shm`` by the netcdf-writer library, in one call on the history writer's thread. Every reader
opens it like any history file.

- Only the fields the asked maps read are sent. Which those are is learned: the renderer reports what it read from the
  first box. A field that is declared and not sent is refused by name when somebody reads it (never zeros), the frame
  is then drawn from its file, and the field is in the next box.
- There are two boxes. When none is free, when shared memory or main memory is short (the memory limit of a container
  or a batch job counts), or when anything at all goes wrong here, that frame takes the file route as before, and the
  log says so.
- The copy is made by the history writer before it writes the file, so that writer is busy for longer. Where the model's
  step waits until its frame is copied out (a forecast in tiles on one computer, a frame written by the stepping thread
  itself) no box is made (:func:`step_waits`). Elsewhere the step waits only if the writer is still busy when it needs
  it again.

An experimental option, off by default: ``GPUWM_LIVE_MAPS=memory`` turns it on, ``worker`` keeps the warm renderer and
draws from the files, ``file`` (the default) is a new process for every frame.
"""
from __future__ import annotations

import atexit
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import uuid

LIVE_MAPS_ENV = "GPUWM_LIVE_MAPS"
LIVE_MAPS = ("file", "worker", "memory")          # the first is the default
#: How many boxes may be in use at once.
BOXES_ENV = "GPUWM_FRAME_BOXES"
BOXES = 2
#: Where the boxes go; anything but a memory file system only costs time.
FOLDER_ENV = "GPUWM_FRAME_BOX_FOLDER"
#: The header words of a box, read by the Rust readers (``frame_box.rs`` in wrf-core and netcdf-reader).
ID_ATTR = "GPUWM_FRAME_BOX"
LEFT_OUT_ATTR = "GPUWM_FRAME_BOX_LEFT_OUT"
_PREFIX = "gpuwm-frames-"
#: Main memory that stays free beside a box (the renderer's own need is priced by its admission).
_KEEP_FREE = 2 << 30
#: The volumes a first box holds where all of them do not fit: what nearly every set of maps reads.
_FIRST_VOLUMES = frozenset((
    "U", "V", "W", "T", "P", "PB", "PH", "PHB", "QVAPOR", "QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP", "QHAIL",
    "REFL_10CM", "CLDFRA", "SMOIS", "TSLB", "SH2O"))


def live_maps(environ=None) -> str:
    """How the maps of a running forecast are drawn: ``file``, ``worker`` or ``memory``."""
    value = str((os.environ if environ is None else environ).get(LIVE_MAPS_ENV) or LIVE_MAPS[0]).strip().lower()
    if value not in LIVE_MAPS:
        raise ValueError(f"{LIVE_MAPS_ENV}={value!r} is refused: give one of {', '.join(LIVE_MAPS)}")
    return value


class Box:
    """One frame in shared memory: ``path`` is the box, ``frame`` the file it stands for."""

    def __init__(self, path: Path, frame: Path, folder: Path, nbytes: int, seconds: float, left_out: tuple,
                 give_back: Callable[[], None]):
        self.path, self.frame, self.nbytes, self.seconds = path, frame, nbytes, seconds
        self.left_out = left_out
        self._folder = folder
        self._give_back: Callable[[], None] | None = give_back

    def release(self) -> None:
        """Give the memory back; a second call does nothing."""
        give_back, self._give_back = self._give_back, None
        if give_back is None:
            return
        try:
            _keep_sidecars(self.path.parent, self.frame.parent)
            shutil.rmtree(self._folder, ignore_errors=True)
        finally:
            give_back()


class FrameBoxes:
    """The boxes of one run. ``wants(path)`` says which frames; ``ready(box)`` takes each filled one, on the history
    writer's thread, and owns it (:meth:`Box.release`); ``say(text)`` writes a line into the log."""

    def __init__(self, *, wants: Callable[[Path], bool], ready: Callable[[Box], None],
                 say: Callable[[str], None] | None = None, count: int | None = None, folder=None,
                 threads: int | None = None):
        self._wants, self._ready = wants, ready
        self._say = say or (lambda text: print(f"gpuwm: {text}", file=sys.stderr, flush=True))
        self._count = max(1, int(count if count is not None else os.environ.get(BOXES_ENV) or BOXES))
        self._folder = folder or os.environ.get(FOLDER_ENV) or "/dev/shm"
        self._threads = threads
        self._lock = threading.Lock()
        self._in_use = 0
        #: Bytes of the boxes being filled now: memory the next choice must not count as free.
        self._filling = 0
        self._root: Path | None = None
        self._closed = False
        #: The volumes the asked maps read, once a renderer has said so.
        self._read: set[str] | None = None
        self._said: set[str] = set()
        self.record: dict[str, Any] = {"boxes": 0, "bytes": 0, "seconds": 0.0, "from_file": {}}

    # -- the history writer's side ----------------------------------------

    def offer(self, writer, stamp: bytes, arrays, *, waits: bool = False) -> None:
        """Send one frame, or leave it to its file. Never raises. ``waits``: the model's step waits for this frame."""
        frame = Path(writer._final_path)
        try:
            if _ENDED or self._closed or not self._wants(frame):
                return
        except Exception:  # noqa: BLE001 - a map never fails a frame
            return
        if waits:
            return self._to_file("the step waits", frame, "the forecast waits here until the frame is copied out, and a "
                                 "second copy would hold it up")
        folder = None
        taken = False
        claimed = 0
        try:
            with self._lock:
                taken = self._in_use < self._count
                self._in_use += taken
            if not taken:
                return self._to_file("busy", frame, "the maps of the frames before it are still being drawn")
            began = time.perf_counter()
            fields, left_out, need, reason = self._choose(writer, arrays)
            if reason is not None:
                return self._to_file(reason[0], frame, reason[1])
            claimed = need
            folder = Path(tempfile.mkdtemp(dir=self._home()))
            # The folder is called as the frame's own is: a nest's episode and a quick-look frame are told by it.
            home = folder / (frame.parent.name or "wrfout")
            home.mkdir()
            _mirror_history(frame, home)
            attrs = {ID_ATTR: uuid.uuid4().hex}
            if left_out:
                attrs[LEFT_OUT_ATTR] = ",".join(left_out)
            schema = writer.ds.define("cdf2", attrs)
            given = {writer.ds.variables["Times"]._varid: stamp}
            for name, values in arrays.items():
                variable = writer.ds.variables[name]
                if values is not None and name in fields:
                    values = _declared(values, variable._dtype)
                else:
                    values = None
                given[variable._varid] = values
            path = home / frame.name
            schema.write_frame_box(path, given, threads=self._threads or _copy_threads())
            seconds = time.perf_counter() - began
            box = Box(path, frame, folder, need, seconds, left_out, self._freed)
            folder, taken = None, False          # the box owns both from here
            self.record["boxes"] += 1
            self.record["bytes"] += need
            self.record["seconds"] = round(self.record["seconds"] + seconds, 6)
            try:
                self._ready(box)
            except BaseException:
                box.release()
                raise
        except Exception as error:  # noqa: BLE001 - the file is written and drawn as before
            self._to_file("failed", frame, f"{type(error).__name__}: {error}")
        finally:
            with self._lock:
                self._filling -= claimed
            if folder is not None:
                shutil.rmtree(folder, ignore_errors=True)
            if taken:
                self._freed()

    def _choose(self, writer, arrays):
        """``(fields sent, names left out, bytes, reason)``; the reason is why this frame gets no box."""
        volumes = {name for name in arrays if len(writer.ds.variables[name].dimensions) == 4}
        size = {name: int(getattr(values, "nbytes", 0)) for name, values in arrays.items()}
        room = shutil.disk_usage(self._folder).free
        free = _free_memory()
        if free is None:
            return (), (), 0, ("memory", "this computer does not say how much memory is free")
        limit = min(room - (64 << 20), free - _KEEP_FREE)
        with self._lock:
            read = self._read
            limit -= self._filling
        choices = [volumes if read is None else volumes & read]
        if read is None:
            choices.append(volumes & _FIRST_VOLUMES)
        for chosen in choices:
            fields = {name for name in arrays if name not in volumes or name in chosen}
            need = sum(size[name] for name in fields)
            if need <= limit:
                with self._lock:
                    self._filling += need
                return fields, tuple(sorted(volumes - chosen)), need, None
        return (), (), 0, ("memory", f"it needs {need / 1e9:.1f} GB of shared memory and {max(limit, 0) / 1e9:.1f} "
                                     f"GB are to spare in {self._folder}")

    def _home(self) -> Path:
        with self._lock:
            if self._root is None:
                sweep(self._folder)
                self._root = Path(tempfile.mkdtemp(prefix=f"{_PREFIX}{os.getpid()}-", dir=self._folder))
                _ROOTS.add(self._root)
            return self._root

    def _freed(self) -> None:
        with self._lock:
            self._in_use -= 1
            idle = self._closed and not self._in_use
        if idle:
            self._remove_root()

    def _to_file(self, code: str, frame: Path, why: str) -> None:
        if _ENDED:                               # the run was stopped: its boxes are gone, and that is no news
            return
        with self._lock:
            self.record["from_file"][code] = self.record["from_file"].get(code, 0) + 1
            first = code not in self._said
            self._said.add(code)
        if first:
            self._say(f"the maps of {frame.name} are drawn from its file and not from memory: {why}. Later frames "
                      "with the same reason are counted and not named.")

    # -- the renderer's side ----------------------------------------------

    def learned(self, read, not_sent) -> None:
        """What a renderer read from a box, and what it asked for in vain: the next box holds both and no more."""
        with self._lock:
            self._read = (self._read or set()) | set(read) | set(not_sent)

    def drawn_from_file(self, code: str, frame: Path, why: str) -> None:
        """A box was filled and its maps were drawn from the file all the same."""
        self._to_file(code, frame, why)

    def close(self) -> None:
        """No more frames. The memory goes with the last box in use."""
        with self._lock:
            self._closed = True
            idle = not self._in_use
        withdraw(self)
        if idle:
            self._remove_root()

    def _remove_root(self) -> None:
        root, self._root = self._root, None
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)
            _ROOTS.discard(root)


def _declared(values, dtype):
    """The array as the history file stores it (:meth:`gpuwm.io.classic_tape.ClassicTape._write_record`)."""
    import numpy as np

    array = np.asarray(values)
    return array if dtype.kind == "S" or array.dtype == dtype else array.astype(dtype)


def _copy_threads() -> int:
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:
        available = os.cpu_count() or 1
    return max(1, min(4, available // 3))


def _free_memory() -> int | None:
    """Main memory this process can still take. A box counts against the memory limit of the container or the batch
    job it runs in, and past that limit the kernel kills the forecast: the limits are part of the answer."""
    from gpuwm.ingest.host_decode_window import available_host_bytes

    return available_host_bytes()


def _mirror_history(frame: Path, home: Path) -> None:
    """The run's earlier frames beside the box, as links: rain and snow since the start are summed over them.

    The writer of a domain finishes each file before it takes the next frame, so all of them are whole.
    """
    prefix = frame.name[:11]
    try:
        names = os.listdir(frame.parent)
    except OSError:
        return                   # the first frame of a run: its folder is made with its file
    for name in names:
        earlier = name.startswith(prefix) and len(name) == len(frame.name) and name < frame.name
        if earlier or name in _BESIDE:
            os.symlink(frame.parent / name, home / name)


#: What the renderer looks for beside a history file: the ledger of the frames written, and the snow ratios kept.
_BESIDE = (".history-written", "nbm-slr")


def _keep_sidecars(home: Path, real: Path) -> None:
    """Snow ratios the renderer chose while it drew the box stay with the run, as they do beside its files."""
    made, kept = home / "nbm-slr", real / "nbm-slr"
    if made.is_dir() and not made.is_symlink() and not kept.exists() and real.is_dir():
        shutil.copytree(made, kept)


#: The folders of this process's boxes that are still there.
_ROOTS: set[Path] = set()
_ENDED = False


def end_all() -> None:
    """The process ends: its boxes go now, whoever still draws from them.

    THE BREAKAGE: a run stopped by SIGTERM, or by Ctrl-C while a map was being drawn, left its boxes in shared memory
    (1.4 GB for a 600x500 frame) until the next run with boxes swept them. Called by :mod:`gpuwm.signal_report` in the
    signal's handler, so no lock is taken: the interrupted thread may hold it. The folder is renamed first; a thread
    that still fills a box finds no folder to put it in.
    """
    global _ENDED
    _ENDED = True
    for root in list(_ROOTS):
        if root.name[len(_PREFIX):].split("-")[0] != str(os.getpid()):
            continue                             # a forked child ends, not the forecast
        gone = root.with_name(root.name + ".ended")
        try:
            os.rename(root, gone)
        except OSError:
            gone = root
        shutil.rmtree(gone, ignore_errors=True)
        _ROOTS.discard(root)


atexit.register(end_all)


def clear_after(forecast: int, patience: float = 30.0) -> None:
    """The boxes of the forecast this process was started by, once that has ended (its warm renderer calls this as it
    ends itself). A forecast that dies of SIGHUP, SIGKILL or the out-of-memory killer runs nothing any more."""
    left = list(Path(os.environ.get(FOLDER_ENV) or "/dev/shm").glob(f"{_PREFIX}{int(forecast)}-*"))
    until = time.monotonic() + patience
    # Its files close a moment before it is gone, and that moment is long where other programs hold the processors.
    while left and os.getppid() == forecast:
        if time.monotonic() > until:
            return                               # it goes on, and so do its boxes
        time.sleep(0.02)
    for root in left:
        shutil.rmtree(root, ignore_errors=True)


def sweep(folder) -> list[Path]:
    """Remove the boxes of forecasts that were killed: their process number is in the folder's name."""
    removed = []
    for entry in Path(folder).glob(f"{_PREFIX}*"):
        try:
            pid = int(entry.name[len(_PREFIX):].split("-")[0])
            if pid == os.getpid() or entry.stat().st_uid != os.getuid():
                continue
            os.kill(pid, 0)
        except ProcessLookupError:
            shutil.rmtree(entry, ignore_errors=True)
            removed.append(entry)
        except (ValueError, OSError, AttributeError):
            continue
    return removed


# -- the seam in the history writers --------------------------------------

_ACTIVE: tuple[FrameBoxes, ...] = ()
_ACTIVE_LOCK = threading.Lock()


def available() -> str | None:
    """Why no box can be made on this computer, or ``None``."""
    if not sys.platform.startswith("linux"):
        return "shared memory frames need Linux"
    from gpuwm.io import nc_writer_bridge

    try:
        if nc_writer_bridge.frame_box_entry() is None:
            return "the netcdf-writer library was built before them"
    except (OSError, RuntimeError) as error:
        return str(error)
    folder = os.environ.get(FOLDER_ENV) or "/dev/shm"
    return None if os.access(folder, os.W_OK | os.X_OK) else f"{folder} cannot be written"


def arm(boxes: FrameBoxes) -> FrameBoxes:
    """Offer every history frame this process writes to ``boxes`` too."""
    global _ACTIVE
    with _ACTIVE_LOCK:
        _ACTIVE = (*_ACTIVE, boxes)
    return boxes


def withdraw(boxes: FrameBoxes) -> None:
    global _ACTIVE
    with _ACTIVE_LOCK:
        _ACTIVE = tuple(one for one in _ACTIVE if one is not boxes)


_THREAD = threading.local()


@contextmanager
def step_waits(waits: bool = True):
    """The model's step waits for what this thread writes in here, so no box is filled in it."""
    before = getattr(_THREAD, "step_waits", False)
    _THREAD.step_waits = before or bool(waits)
    try:
        yield
    finally:
        _THREAD.step_waits = before


def offer(writer, stamp: bytes, arrays) -> None:
    """Called by :meth:`gpuwm.io.wrfout.WrfoutWriter.write_frame` with the frame's values on their file axes, before
    the first byte of the file. Returns when they are copied; the arrays are the writer's again. Never raises."""
    active = _ACTIVE
    if not active or writer._n or not hasattr(writer.ds, "define"):
        return
    for boxes in active:
        boxes.offer(writer, stamp, arrays, waits=getattr(_THREAD, "step_waits", False))


__all__ = ["Box", "FrameBoxes", "LIVE_MAPS_ENV", "arm", "available", "clear_after", "end_all", "live_maps", "offer", "step_waits",
           "sweep", "withdraw"]
