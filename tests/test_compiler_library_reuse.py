"""The fast planner and certification inspect one measured compiler identity."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os

from gpuwm import file_digest, kept_digests
from gpuwm.certify import compile_platform as platform


def test_compiler_identity_is_shared_only_for_unchanged_bytes(tmp_path, monkeypatch):
    source = tmp_path / "compiler"
    source.write_bytes(b"one")
    monkeypatch.setattr(platform, "_loaded_library_path", lambda: str(source))
    real = file_digest._hash
    reads = []

    def count(*args, **kw):
        reads.append(1)
        return real(*args, **kw)

    monkeypatch.setattr(file_digest, "_hash", count)
    with ThreadPoolExecutor(max_workers=2) as executor:
        calls = list(executor.map(lambda _: platform.nvrtc_library(), range(8)))
    assert reads == [1]
    calls[0]["sha256"] = "user mutation"
    assert platform.nvrtc_library()["sha256"] == hashlib.sha256(b"one").hexdigest()
    assert reads == [1]
    before = source.stat()
    newer = tmp_path / "other"
    newer.write_bytes(b"two")
    os.utime(newer, ns=(before.st_atime_ns, before.st_mtime_ns))
    newer.replace(source)
    assert platform.nvrtc_library()["sha256"] == hashlib.sha256(b"two").hexdigest()
    source.write_bytes(b"expanded")
    assert platform.nvrtc_library()["sha256"] == hashlib.sha256(b"expanded").hexdigest()
    assert len(reads) == 3
    source.unlink()
    assert platform.nvrtc_library()["sha256"] == platform.UNRESOLVED
    source.write_bytes(b"again")
    assert platform.nvrtc_library()["sha256"] == hashlib.sha256(b"again").hexdigest()
    assert len(reads) == 4


def test_the_change_time_by_path_may_be_the_creation_time(tmp_path, monkeypatch):
    """Windows: every install said that its compiler could not be named, and took no prebuilt kernel."""
    source = tmp_path / "compiler"
    source.write_bytes(b"one")
    monkeypatch.setattr(platform, "_loaded_library_path", lambda: str(source))
    real = kept_digests.path_state
    monkeypatch.setattr(kept_digests, "path_state",
                        lambda path: (state := real(path)) and [*state[:4], state[4] - 1_000_000_000])
    assert platform.nvrtc_library()["sha256"] == hashlib.sha256(b"one").hexdigest()


def test_failed_measurement_does_not_bind_a_build(tmp_path, monkeypatch):
    source = tmp_path / "compiler"
    source.write_bytes(b"sample")
    monkeypatch.setattr(platform, "_loaded_library_path", lambda: str(source))
    real = file_digest._hash

    def changing(*args):
        digest = real(*args)
        with source.open("ab") as f:
            f.write(b"2")
        return digest

    monkeypatch.setattr(file_digest, "_hash", changing)
    assert platform.nvrtc_library()["status"] == platform.STATUS_UNAVAILABLE
    monkeypatch.setattr(file_digest, "_hash", real)
    assert platform.nvrtc_library()["sha256"] == hashlib.sha256(b"sample2").hexdigest()
