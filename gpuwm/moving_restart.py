"""Overlap one published checkpoint read with host and device initialization."""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


_pending = ContextVar("moving_checkpoint_read", default=None)


@contextmanager
def checkpoint_scope(enabled):
    token = _pending.set([] if enabled else None)
    try:
        yield
    finally:
        _pending.reset(token)


def _version(path):
    st = path.stat()
    return path.resolve(), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _has_room(path, cfg):
    from zipfile import ZipFile
    from gpuwm.core.build_spill import available_host_bytes
    from gpuwm.downscale_pricing import analysis_host_bytes

    with ZipFile(path) as archive:
        uncompressed = sum(member.file_size for member in archive.infolist())
    reserve = uncompressed + path.stat().st_size
    return reserve if available_host_bytes() > analysis_host_bytes(cfg) + reserve else 0


def start_read(warm, cfg):
    """Called after admission. The segment's regular input pool owns the I/O."""
    pending = _pending.get()
    if pending is None:
        return
    pending.clear()
    from gpuwm.child_inputs import read_beside

    if warm.get("whole"):
        dx, dy = warm["shift"]
        if abs(dx) >= cfg.nx or abs(dy) >= cfg.ny:
            return  # Disjoint whole-state moves never consume the archive.
        from gpuwm.io.restart import _load_restart as load
        options = {"with_arrays": True}
    else:
        from gpuwm.offline_child_warm import _load as load
        options = {}
    path = Path(warm["checkpoint"])
    try:
        identity = _version(path)
        reserve = _has_room(path, cfg)
        if not reserve:
            return
        future = read_beside(lambda: load(path, **options))
        if future is not None:
            pending.append((identity, load, options, future))
            return reserve
    except Exception:
        # An unreadable archive is diagnosed at the normal restore point.
        return


def load_at_seam(load, path, **options):
    """Hand off once, with all header and physics checks still in the caller."""
    pending = _pending.get()
    if pending:
        identity, planned, args, future = pending.pop()
        if planned is load and args == options:
            try:
                result = future.result()
                if _version(Path(path)) == identity:
                    return result
            except Exception:
                pass  # Including a resource refusal while interpolation was running.
    return load(path, **options)
