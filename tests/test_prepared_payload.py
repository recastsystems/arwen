"""Built Rust mapping verification keeps prepared bytes and corruption checks."""
from __future__ import annotations

import ctypes
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest import prepared_cache, prepared_store, prepared_writer


@pytest.fixture
def native_hasher():
    try:
        entry = prepared_writer.native_hasher()
    except (OSError, RuntimeError) as error:
        pytest.skip(str(error))
    if entry is None:
        pytest.skip("built CPU bridge lacks native prepared-array hashing")
    return entry


def _reader(directory, arrays):
    directory.mkdir()
    rows = {}
    for index, array in enumerate(arrays):
        key = f"field/{index}"
        filename = f"a{index:05d}.npy"
        np.save(directory / filename, array, allow_pickle=False)
        rows[key] = {"file": filename, "shape": list(array.shape),
                     "dtype": str(array.dtype), "nbytes": array.nbytes,
                     "sha256": prepared_cache._array_sha256(array)}
    reader = SimpleNamespace(path=directory, arrays=rows,
                             payload_bytes=sum(a.nbytes for a in arrays))
    reader.read_array = lambda key: prepared_cache.read_manifest_array(
        directory, key, rows[key])
    return reader


def _arrays():
    return [np.arange(192, dtype=np.float32).reshape(3, 8, 8),
            np.asarray([-0.0, np.nan, np.inf, -np.inf], dtype=np.float64),
            np.asarray(17, dtype=np.int32), np.empty((0, 3), dtype=np.float32),
            np.arange(32, dtype=">i4"),
            np.zeros(5, dtype=[("label", "U2"), ("value", ">f4")])]


@pytest.mark.parametrize("workers", [1, 8, 32])
def test_built_native_hash_matches_manifest_bytes(native_hasher, tmp_path, workers):
    arrays = _arrays()
    reader = _reader(tmp_path / "arrays", arrays)
    maps = [np.load(reader.path / spec["file"], mmap_mode="r", allow_pickle=False)
            for spec in reader.arrays.values()]
    hashes = prepared_writer.hash_arrays(native_hasher, maps, workers=workers)
    assert hashes == [spec["sha256"] for spec in reader.arrays.values()]
    assert all(not item.flags.writeable for item in maps)


def test_native_verification_reuses_mapping_without_full_array_read(
        native_hasher, tmp_path, monkeypatch):
    arrays = _arrays()
    reader = _reader(tmp_path / "cache", arrays)
    reader.read_array = lambda _: pytest.fail("native verification materialized a full array")
    monkeypatch.setattr(prepared_writer, "batch_budget", lambda: (2, 512))
    payload = prepared_store._CachePayload(reader, log=lambda _: None)
    for key, expected in zip(reader.arrays, arrays):
        first = payload.verified_array(key)
        assert first is payload[key]
        assert isinstance(first, np.ndarray)
        assert not first.flags.writeable
        with pytest.raises(ValueError):
            first.setflags(write=True)
        assert first.tobytes() == expected.tobytes()


def test_older_bridge_keeps_whole_array_integrity_checks(tmp_path, monkeypatch):
    reader = _reader(tmp_path / "legacy", _arrays())
    monkeypatch.setattr(prepared_writer, "native_hasher", lambda: None)
    original = reader.read_array
    checked = []
    def read(key):
        checked.append(key)
        return original(key)
    reader.read_array = read
    payload = prepared_store._CachePayload(reader, verify=False)
    payload.verified_array("field/0")
    payload.verify_all(log=lambda _: None)
    payload.verified_array("field/0")
    assert sorted(checked) == sorted(reader.arrays)


def test_fortran_order_legacy_payload_preserves_digest_interpretation(
        native_hasher, tmp_path):
    array = np.asfortranarray(np.arange(24, dtype=np.float32).reshape(4, 6))
    reader = _reader(tmp_path / "fortran", [array])
    payload = prepared_store._CachePayload(reader, log=lambda _: None)
    assert payload["field/0"].tobytes() == array.tobytes()


def test_native_verification_refuses_corrupt_payload(native_hasher, tmp_path):
    reader = _reader(tmp_path / "corrupt", [np.arange(64, dtype=np.float32)])
    path = reader.path / "a00000.npy"
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([byte[0] ^ 1]))
    with pytest.raises(prepared_cache.PreparedCacheCorruptError, match="fails its manifest"):
        prepared_store._CachePayload(reader, log=lambda _: None)


@pytest.mark.parametrize("field,value", [
    ("shape", [4, 16]), ("dtype", "float64"), ("nbytes", 255)])
def test_mapped_metadata_must_match_manifest(native_hasher, tmp_path, field, value):
    reader = _reader(tmp_path / "metadata", [np.arange(64, dtype=np.float32)])
    reader.arrays["field/0"][field] = value
    with pytest.raises(prepared_cache.PreparedCacheCorruptError, match="against a manifest"):
        prepared_store._CachePayload(reader, log=lambda _: None)


def test_missing_payload_is_refused(native_hasher, tmp_path):
    reader = _reader(tmp_path / "missing", [np.arange(64, dtype=np.float32)])
    (reader.path / "a00000.npy").unlink()
    with pytest.raises(prepared_cache.PreparedCacheCorruptError, match="unreadable"):
        prepared_store._CachePayload(reader, log=lambda _: None)


def test_replaced_verified_file_is_refused(native_hasher, tmp_path):
    reader = _reader(tmp_path / "replace", [np.arange(64, dtype=np.float32)])
    payload = prepared_store._CachePayload(reader, log=lambda _: None)
    replacement = reader.path / "replacement.npy"
    np.save(replacement, np.zeros(64, dtype=np.float32), allow_pickle=False)
    if os.name == "nt":
        pytest.skip("Windows does not replace a file that is mapped")
    replacement.replace(reader.path / "a00000.npy")
    with pytest.raises(prepared_cache.PreparedCacheCorruptError, match="changed during mapped use"):
        payload["field/0"]


def test_change_during_verification_is_refused(native_hasher, tmp_path, monkeypatch):
    reader = _reader(tmp_path / "changed", [np.arange(64, dtype=np.float32)])
    original = prepared_writer.hash_arrays
    def changed(entry, arrays, *, workers):
        digests = original(entry, arrays, workers=workers)
        with (reader.path / "a00000.npy").open("r+b") as stream:
            stream.seek(-1, 2)
            stream.write(b"\xff")
        return digests
    monkeypatch.setattr(prepared_writer, "hash_arrays", changed)
    with pytest.raises(prepared_cache.PreparedCacheCorruptError, match="changed during mapped use"):
        prepared_store._CachePayload(reader, log=lambda _: None)


def test_native_hash_abi_rejects_zero_workers(native_hasher):
    array = np.arange(8, dtype=np.float32)
    prefix = ctypes.create_string_buffer(b"<f4;[8];")
    jobs = (prepared_writer._ArrayHash * 1)(prepared_writer._ArrayHash(
        array.ctypes.data, array.nbytes, ctypes.addressof(prefix), 8))
    digests = (ctypes.c_ubyte * 32)()
    assert native_hasher(jobs, 1, 0, digests) == 2


# ------------------------- a file that was touched or replaced, with the bytes as they were (gpuwm.held_file)


def _hard_link(path):
    os.link(path, path.with_suffix(".link"))


def _link_come_and_gone(path):
    _hard_link(path)
    path.with_suffix(".link").unlink()


def _read_only(path):
    path.chmod(0o440)


def _access_time(path):
    now = path.stat()
    os.utime(path, ns=(now.st_atime_ns + 10**9, now.st_mtime_ns))


def _equal_copy(path):
    copy = path.with_suffix(".copy")
    copy.write_bytes(path.read_bytes())
    if os.name == "nt":
        pytest.skip("Windows does not replace a file that is mapped")
    copy.replace(path)


def _flip_last_byte(path):
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([byte[0] ^ 1]))


def _flip_behind_the_old_write_time(path):
    was = path.stat()
    _flip_last_byte(path)
    os.utime(path, ns=(was.st_atime_ns, was.st_mtime_ns))


def _status_time_alone(path, change):
    """Runs ``change`` and holds that the status time of ``path``, and it alone, is new."""
    before = path.stat()
    time.sleep(0.05)            # the clock of the file system moves in steps
    change(path)
    after = path.stat()
    for name in ("st_dev", "st_ino", "st_size", "st_mtime_ns"):
        assert getattr(before, name) == getattr(after, name)
    assert after.st_ctime_ns != before.st_ctime_ns


_posix = pytest.mark.skipif(os.name == "nt", reason="Windows reports the creation time as the status time")


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("change", [pytest.param(_hard_link, marks=_posix), pytest.param(_link_come_and_gone, marks=_posix),
                                    pytest.param(_read_only, marks=_posix), pytest.param(_access_time, marks=_posix),
                                    _equal_copy])
def test_a_touched_or_replaced_file_with_the_same_bytes_goes_on(native_hasher, tmp_path, monkeypatch, capsys, change, order):
    arrays = [np.asarray(np.arange(48, dtype=np.float32).reshape(6, 8) + n, order=order) for n in range(3)]
    reader = _reader(tmp_path / "touched", arrays)
    payload = prepared_store._CachePayload(reader, log=lambda _: None)      # silent, as the preflight builds it
    capsys.readouterr()
    held = payload["field/0"]
    for index in (0, 1):
        path = reader.path / f"a{index:05d}.npy"
        change(path) if change is _equal_copy else _status_time_alone(path, change)
    assert payload["field/0"].tobytes() == held.tobytes() == arrays[0].tobytes()
    assert payload.verified_array("field/1").tobytes() == arrays[1].tobytes()
    assert payload.copying_reader().read_array("field/2").tobytes() == arrays[2].tobytes()
    said = capsys.readouterr().out.splitlines()
    assert len(said) == 1 and "a00000.npy" in said[0] and "goes on" in said[0]
    # The checksum was taken once for each touched file: from here on only the identity is looked at.
    monkeypatch.setattr(payload, "_holds_its_digest", lambda *_: pytest.fail("read again"))
    for key in reader.arrays:
        payload.verified_array(key)


def test_a_copy_in_the_place_of_a_file_is_the_one_watched_from_then_on(native_hasher, tmp_path):
    reader = _reader(tmp_path / "followed", [np.arange(48, dtype=np.float32)])
    payload = prepared_store._CachePayload(reader, log=lambda _: None)
    path = reader.path / "a00000.npy"
    _equal_copy(path)
    first = payload["field/0"]
    assert payload["field/0"] is first
    time.sleep(0.05)
    _flip_last_byte(path)
    with pytest.raises(prepared_cache.PreparedCacheCorruptError, match="changed during mapped use"):
        payload["field/0"]


def test_an_equal_copy_does_not_hide_a_change_of_the_mapped_file(native_hasher, tmp_path):
    reader = _reader(tmp_path / "covered", [np.arange(48, dtype=np.float32)])
    payload = prepared_store._CachePayload(reader, log=lambda _: None)
    path = reader.path / "a00000.npy"
    good = path.read_bytes()
    _flip_last_byte(path)               # the bytes the run has mapped
    copy = path.with_suffix(".copy")
    copy.write_bytes(good)
    if os.name == "nt":
        pytest.skip("Windows does not replace a file that is mapped")
    copy.replace(path)
    with pytest.raises(prepared_cache.PreparedCacheCorruptError, match="changed during mapped use"):
        payload["field/0"]


@_posix
@pytest.mark.parametrize("order", ["C", "F"])
def test_a_changed_byte_behind_an_old_write_time_is_refused(native_hasher, tmp_path, capsys, order):
    array = np.asarray(np.arange(48, dtype=np.float32).reshape(6, 8), order=order)
    reader = _reader(tmp_path / "hidden", [array])
    payload = prepared_store._CachePayload(reader, log=lambda _: None)
    capsys.readouterr()
    _status_time_alone(reader.path / "a00000.npy", _flip_behind_the_old_write_time)
    for _ in range(2):          # and it stays refused
        with pytest.raises(prepared_cache.PreparedCacheCorruptError, match="changed during mapped use"):
            payload["field/0"]
    assert not capsys.readouterr().out


def test_a_new_write_time_is_refused_without_reading_the_file(native_hasher, tmp_path, monkeypatch):
    reader = _reader(tmp_path / "written", [np.arange(48, dtype=np.float32)])
    payload = prepared_store._CachePayload(reader, log=lambda _: None)
    time.sleep(0.05)
    _flip_last_byte(reader.path / "a00000.npy")
    monkeypatch.setattr(payload, "_holds_its_digest", lambda *_: pytest.fail("a new write time needs no reading"))
    with pytest.raises(prepared_cache.PreparedCacheCorruptError, match="changed during mapped use"):
        payload["field/0"]


@_posix
def test_a_file_touched_without_end_is_refused(native_hasher, tmp_path, monkeypatch):
    """Every look meets another new status time: refused after a few, not read for ever."""
    from gpuwm import held_file
    reader, rounds = _reader(tmp_path / "restless", [np.arange(48, dtype=np.float32)]), []
    payload = prepared_store._CachePayload(reader, log=lambda _: None)
    holds, path = payload._holds_its_digest, reader.path / "a00000.npy"

    def touched_again(key, found):
        rounds.append(key)
        _status_time_alone(path, _link_come_and_gone)
        return holds(key, found)

    monkeypatch.setattr(payload, "_holds_its_digest", touched_again)
    _status_time_alone(path, _read_only)
    with pytest.raises(prepared_cache.PreparedCacheCorruptError, match="changed during mapped use"):
        payload["field/0"]
    assert len(rounds) == held_file.ROUNDS
