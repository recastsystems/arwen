"""Carry the exact checkpoint arrays checked on admission to child restore."""

from contextlib import contextmanager
import math
from pathlib import Path

from gpuwm.child_inputs import _settled, _stamp, start_digest
from gpuwm.io import npfiles
from gpuwm.io.restart_prefetch import RestartPayload, restart_payload_scope


def _read(path):
    from gpuwm.core.build_spill import available_host_bytes
    from gpuwm.io.restart import read_restart_header
    from gpuwm.offline_child_resume import _sha256

    info = path.stat()
    if not _settled(info):
        return None
    before = _stamp(info)
    header = read_restart_header(path)
    manifest = header["array_manifest"]
    with npfiles.load(path, allow_pickle=False) as archive:
        names = [key for key in archive.files if key != "__gpuwm_restart_header__"]
        if len(names) != len(manifest) or set(names) != set(manifest):
            return None
        size = sum(archive.dtype(name).itemsize * math.prod(archive.shape(name)) for name in names)
        # Retaining the payload through the build is optional. Leave room
        # for the build itself and the eventual host store on small hosts.
        if size > available_host_bytes() // 3:
            return None
        # Every member at once in the Rust reader, checksums included.
        arrays = archive.read_many(names)
        for array in arrays.values():
            array.flags.writeable = False
    sha = _sha256(path)
    if _stamp(path.stat()) != before:
        return None
    return before, RestartPayload(path, before[:4], header, arrays, sha)


class ChildCheckpointRead:
    """At most one candidate. Never retain a failed or replaced checkpoint."""

    def __init__(self):
        self._read = None

    def _current(self, path):
        try:
            if self._read is not None:
                stamp, payload = self._read
                if payload.path == Path(path).resolve() and _stamp(path.stat()) == stamp:
                    return payload
        except OSError:
            pass
        self._read = None
        return None

    def validate(self, path):
        from gpuwm.supervisor import validate_manifest_checkpoint

        self._read = None
        start_digest(path)
        try:
            self._read = _read(Path(path).resolve())
        except Exception as exc:
            # The ordinary reader owns all diagnostics and the order in
            # which malformed members are reported by --restart latest.
            from gpuwm.child_inputs import resource_refusal
            resource_refusal(exc)
        payload = self._current(path)
        if payload is None:
            return validate_manifest_checkpoint(path)
        with restart_payload_scope((payload,)):
            return validate_manifest_checkpoint(path)

    def digest(self, path):
        from gpuwm.offline_child_resume import _sha256

        payload = self._current(path)
        return payload.sha256 if payload is not None else _sha256(path)

    @contextmanager
    def restoring(self, path):
        payload = self._current(path)
        self._read = None
        if payload is None:
            yield
        else:
            with restart_payload_scope((payload,)):
                yield
