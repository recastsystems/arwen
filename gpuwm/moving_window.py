"""Prepare one future moving window. Only the solver publishes a segment."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Event

from gpuwm.moving_publication import _current, _stamp, active


_cutting = ContextVar("moving_window_cut_ahead", default=None)

#: Disk a cut ahead leaves free beside its own size: the running child writes there too.
DISK_LEFT_BYTES = 1 << 30


def given_up():
    """Whether the cut under way is one ahead of its turn whose run has ended; asked between two frames."""
    slot = _cutting.get()
    return (lambda: False) if slot is None else slot.stop.is_set


def used():
    """What the segment under way took from the preparation, for the chain's record; None when nothing prepares."""
    slot = _current.get()
    return None if slot is None else dict(slot.used)


def _sources(segment):
    return tuple(_stamp(frame.path) for frame in segment.frames)


def _inputs(ground):
    """Record local WPS tiles and the checked rasters used by the worker."""
    receipt = getattr(ground, "receipt", {})
    paths = set()

    def rasters(item):
        if isinstance(item, dict):
            if item.get("path") and item.get("sha256"):
                path = Path(item["path"])
                paths.update((path, path.with_name(path.name + ".sha256.json")))
            for value in item.values():
                rasters(value)
        elif isinstance(item, (tuple, list)):
            for value in item:
                rasters(value)
    rasters(receipt.get("highres"))
    return tuple((p, _stamp(p)) for p in paths if p.exists())


def _ground_key(path, placement, cfg, policy, valid_time):
    """Inputs read by build_child_geography on the segment's first cut."""
    from gpuwm.static.orographic import required_static_fields_for, gwdo_version_of
    return (_stamp(path), placement, policy, valid_time, cfg.nx, cfg.ny,
            cfg.grid_id, cfg.dx, cfg.dy, required_static_fields_for(cfg),
            gwdo_version_of(cfg), getattr(cfg, "topo_wind", 0), getattr(cfg, "gwd_opt", 0),
            getattr(cfg, "sf_lake_physics", 0), getattr(cfg, "use_lakedepth", 1))


class _Window:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="follow-window")
        self.stop = Event()
        self.pending = self.staging = self.next = self.ground = None
        self.first = self.reading = self.build = None
        self.analysis = self.ready = self.jobs = self.levels = None
        #: The running piece, and the ground the prepared start leaves to the carry.
        self.here = self.kept = None
        self.used = {"cut": False, "start": False}
        self.one_ground = False
        self.closing_columns = None
        #: The rain of the next segment's new ground: ``(first frame, work)`` to be done, and the file made of it.
        self.rain = self.strip = None

    def discard(self):
        if self.staging is not None:
            self.staging.cleanup()
            self.staging = None
        self.pending = None

    def close(self):
        self.stop.set()
        if any(work is not None and not work.done() for work in (self.pending, self.analysis)):
            print("gpuwm downscale --follow: the frame being prepared for the next segment is finished first, "
                  "then the run ends", flush=True)
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.discard()

    def _prepare(self, folder, segment, grid, one_ground, crop, builder, place, cfg, policy, when, rain=None):
        sources = _sources(segment)
        token, whole = _cutting.set(self), False
        try:
            result = crop(segment, folder, grid, **_options(one_ground))
            whole = not self.stop.is_set() and sources == _sources(segment)
        finally:
            _cutting.reset(token)
            if not whole:       # at once: the running child writes to the same disk
                shutil.rmtree(folder, ignore_errors=True)
        if not whole:
            return None
        cuts = tuple(_stamp(folder / f.path.name) for f in segment.frames)
        ready = segment, sources, cuts, result, _rain_ahead(rain, segment, folder)
        if builder is None:
            return ready, None
        # Use the next cut's coordinates, including the stored rounding of
        # its centre. Reusing terrain at a shifted centre changes the run.
        frame = folder / segment.frames[0].path.name
        place = replace(place, parent_nx=segment.window_nx, parent_ny=segment.window_ny,
                        i_parent_start=segment.child_i - segment.window_i + 1,
                        j_parent_start=segment.child_j - segment.window_j + 1)
        valid = when if one_ground else segment.start
        key = _ground_key(frame, place, cfg, policy, valid)
        try:
            from gpuwm.moving_publication import holding
            with holding() as events:
                ground = builder(frame, place, cfg, policy, valid_time=valid, _local_only=True)
            if ground is not None:
                stamps = (*events.sources.items(), *_inputs(ground))
                if all(_stamp(p) == version for p, version in stamps):
                    return ready, (key, ground, stamps, events)
        except Exception:
            pass  # A cold source or any refusal belongs to the actual segment.
        return ready, None

    def submit(self, builder, place, cfg, policy, when):
        if self.next is None or self.pending is not None:
            return
        parent, segment, grid, one_ground, crop = self.next
        self.next = None
        try:
            # A cut is never larger than the frames it is cut from.
            size = sum(Path(frame.path).stat().st_size for frame in segment.frames)
            if shutil.disk_usage(parent).free <= size + DISK_LEFT_BYTES:
                return
            self.staging = TemporaryDirectory(prefix=".follow-", dir=parent, ignore_cleanup_errors=True)
            folder = Path(self.staging.name) / "window"
            self.pending = self.executor.submit(self._prepare, folder, segment, grid, one_ground,
                                                crop, builder, place, cfg, policy, when, self.rain)
        except (OSError, MemoryError, RuntimeError):
            self.discard()  # The normal synchronous path still owns any refusal.

    def take(self, segment, folder):
        self.ground = self.ready = self.strip = None
        if self.pending is None:
            return None
        try:
            prepared = self.pending.result()
            analysis = self.analysis
            ahead = None
            if analysis is not None:
                try:
                    while self.jobs is not None and not analysis.done():
                        self.jobs.service(timeout=0.01)
                    ahead = analysis.result()
                except Exception:
                    pass  # Retry the full analysis under the actual contract.
            if prepared is None:
                return None
            (planned, stamps, cuts, result, strip), ground = prepared
            staged = Path(self.staging.name) / "window"
            if (planned != segment or folder.exists() or _sources(segment) != stamps
                    or tuple(_stamp(staged / f.path.name) for f in segment.frames) != cuts):
                return None
            for row in result["frames"]:
                row["target"] = str(folder / Path(row["target"]).name)
            staged.rename(folder)
            if strip is not None and _stamp(strip[0]) == strip[1]:
                self.strip = folder / strip[2]
            self.ground = ground
            self.ready = ahead
            return result
        except Exception:
            # Nothing from a failed speculative read has been published.
            # Re-read in order to retain the normal diagnostics.
            return None
        finally:
            # A signal may interrupt result() before the worker exits.
            # In that case close() joins it before removing the directory.
            if self.pending.done() and (self.analysis is None or self.analysis.done()):
                self.analysis = self.jobs = self.levels = None
                self.discard()


def after_admission(warm, cfg, before=None):
    """Speculation must not compete with the live memory gate."""
    slot = _current.get()
    if slot is None:
        return
    from gpuwm.moving_restart import start_read
    # A checkpoint whose arrays are still held here is not read for the start.
    held = before is not None and before.holds
    reserve = start_read(warm, cfg) if warm and not held else 0
    if slot.next is None:
        return
    from gpuwm.core.build_spill import available_host_bytes
    from gpuwm.downscale_pricing import analysis_host_bytes
    analysis = analysis_host_bytes(cfg)
    if available_host_bytes() > analysis + max(analysis, 1 << 30) + (reserve or 0):
        slot.submit(*(slot.build or (None, None, cfg, None, None)))


@contextmanager
def window_scope(enabled):
    slot = None
    if enabled:
        try:
            slot = _Window()
        except (OSError, MemoryError, RuntimeError):
            pass
    token = _current.set(slot)
    try:
        yield
    finally:
        # A refusal or stop can prevent the next child ever reaching
        # its first output. The previous column worker still has an owner.
        try:
            if slot is not None and slot.closing_columns is not None:
                import sys
                finish_columns(sys.exc_info()[1])
        finally:
            _current.reset(token)
            if slot is not None:
                slot.close()


def has_successor():
    """Only a continuous following child with another planned segment."""
    slot = _current.get()
    return bool(slot is not None and slot.one_ground
                and (slot.next is not None or slot.pending is not None))


def defer_columns(progress, report, *, following=False):
    """The previous segment has durable history, restart and report.

    Only the continuous child has no new analysis publication. Leave its
    predecessor's existing LiveColumns thread reading the committed files
    during the move and the first solves. No borrowed fields cross the seam.
    ``following``: the caller is the successor itself.
    """
    slot = _current.get()
    if slot is None or not (following or has_successor()) or slot.closing_columns is not None:
        return False
    slot.closing_columns = (progress, report)
    return True


def finish_columns(error=None):
    """Settle the prior child's terminal events before any new publication."""
    slot = _current.get()
    if slot is None or slot.closing_columns is None:
        return
    from gpuwm import offline_child_run as runner
    progress, report = slot.closing_columns
    slot.closing_columns = None
    if error is not None and runner._stopped_by_user(error):
        with runner._stop_signals_held():
            runner._record_stop(progress, error, report=report)
        return
    runner._finish_child_receipts(progress, report)


def _options(one_ground):
    # Older crop implementations take just the three positional arguments.
    return {} if one_ground is None else {"one_ground": one_ground}


#: The rain of a segment's new ground, in the folder of its cut frames.
STRIP_FILE = "strip-accumulations.npz"


def _rain_ahead(rain, segment, folder):
    """The rain of ``segment``'s new ground, written beside its cut frames: ``(first frame, its version, name)``.

    None when there is nothing to do or it cannot be had now: the segment then reads it itself.
    """
    if rain is None:
        return None
    first, work = rain
    try:
        version = _stamp(first)
        made = work(segment, target=folder / STRIP_FILE)
        if made is not None and _stamp(first) == version:
            return first, version, Path(made).name
    except Exception:
        pass
    (folder / STRIP_FILE).unlink(missing_ok=True)
    return None


def strip(folder):
    """The rain of this segment's new ground, read while the segment before ran; None when it is still to be read."""
    slot = _current.get()
    return slot.strip if slot is not None and slot.strip is not None and slot.strip.parent == folder else None


def cut(crop, segment, folder, grid, following, *, one_ground=None, rain=None):
    """``rain``: the parent's first frame and the work that writes the next segment's strip rain from it."""
    slot = _current.get()
    if slot is not None:
        slot.build = None
        slot.used = {"cut": False, "start": False}
        slot.one_ground = bool(one_ground)
        slot.first = (folder / segment.frames[0].path.name).resolve()
        slot.reading = None
        slot.rain = rain
        slot.next = ((folder.parent, following, grid, one_ground, crop)
                     if following is not None else None)
        ready = slot.take(segment, folder)
        slot.here = segment     # until here the work ahead read the place before
        if ready is not None:
            slot.used["cut"] = True
            return ready
    return crop(segment, folder, grid, **_options(one_ground))


def geography(builder, frame, placement, cfg, policy, *, valid_time):
    """The runner has already checked the current inputs and memory."""
    slot = _current.get()
    ground = None
    if slot is not None and slot.ground is not None:
        key, prepared, stamps, events = slot.ground
        slot.ground = None
        try:
            if (key == _ground_key(frame, placement, cfg, policy, valid_time)
                    and all(_stamp(p) == stamp for p, stamp in stamps)):
                ground = prepared
        except OSError:
            pass
        if ground is not None:
            for publish in events:
                publish()
    if ground is None:
        ground = builder(frame, placement, cfg, policy, valid_time=valid_time)
    if slot is not None:
        slot.build = (builder, placement, cfg, policy, valid_time)
    return ground


# The door, runner and boundary builder each ask for these same planes.
# Keep just the repeated fields from the first crop. The three-dimensional
# fields are already batched and read only once in each cut.
_MAP_FIELDS = ("XLAT", "XLONG", "HGT", "P_TOP", "MAPFAC_U", "MAPFAC_V")


def share_map_planes(dataset):
    """Prime the standard CF reader on each open of the current first frame."""
    slot = _current.get()
    if slot is None or slot.first is None:
        return
    try:
        from gpuwm.ingest.host_arrays import duplicate

        if dataset.path.name != slot.first.name or dataset.path.resolve() != slot.first:
            return
        version = _stamp(dataset.path)
        names = [name for name in _MAP_FIELDS if name in dataset.variables]
        if not names:
            return
        if slot.reading is None or slot.reading[0] != version:
            values = dataset._decode(names)
            if _stamp(dataset.path) != version:
                return
            slot.reading = version, values
        # Same policy as Dataset.prefetch. A caller changing the mask
        # or scale policy will have the variable drop these values. Give
        # every reader its own copy, as a normal open does.
        for name, (values, times) in slot.reading[1].items():
            variable = dataset.variables[name]
            variable._values, variable._times = duplicate(values), times
    except Exception:
        # If a batch fails, leave the original individual field reads
        # in charge of errors, including the name of any damaged field.
        slot.reading = None
