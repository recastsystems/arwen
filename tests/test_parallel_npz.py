"""gpuwm.io.parallel_npz writes the archive np.savez writes, byte for byte, from many threads."""
from __future__ import annotations

import sys
import zipfile

import numpy as np
import pytest

from gpuwm.io import npfiles, parallel_npz


def _payload():
    rng = np.random.default_rng(7)
    big = rng.standard_normal((5, 1100, 1700), dtype=np.float32)       # 37 MB: crosses a piece
    return {
        "__header__": np.frombuffer(b'{"format_version": 9}', dtype=np.uint8),
        "acoustic/ww_pp": big,
        "driver/scalar": np.float64(3.25),
        "state/empty": np.zeros((0, 4), np.float32),
        "state/fortran": np.asfortranarray(rng.standard_normal((40, 30))),
        "state/strided": rng.standard_normal((50, 60))[::2, ::3],
        "state/ints": np.arange(1000, dtype=np.int64).reshape(10, 100),
        "state/bool": rng.standard_normal(999) > 0,
        "state/nan": np.array([np.nan, -0.0, np.inf, 1e-45], np.float32),
    }


@pytest.mark.parametrize("workers", [1, 6])
def test_archive_is_np_savez_byte_for_byte(tmp_path, workers):
    payload = _payload()
    reference = tmp_path / "savez.npz"
    with reference.open("wb") as stream:
        np.savez(stream, **payload)
    written = tmp_path / "parallel.npz"
    size = parallel_npz.write_npz(written, payload, workers=workers)
    assert size == written.stat().st_size
    assert written.read_bytes() == reference.read_bytes()
    with zipfile.ZipFile(written) as archive:
        assert archive.testzip() is None
    with np.load(written, allow_pickle=False) as data:
        assert data.files == list(payload)
        for key, value in payload.items():
            stored = data[key]
            assert stored.dtype == np.asarray(value).dtype and stored.shape == np.shape(value)
            assert stored.tobytes() == np.ascontiguousarray(value).tobytes()


def test_zip64_end_records_match_np_savez(tmp_path, monkeypatch):
    """Archives past 2 GiB (a 3 km member restart is ~3.5 GB) take zipfile's ZIP64 branches:
    offsets in the central directory's extra field, the ZIP64 end record and its locator.
    Lowering the limit in both writers exercises those branches on a small archive."""
    limit = 1 << 20
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", limit)
    monkeypatch.setattr(npfiles, "ZIP64_FROM", limit)
    rng = np.random.default_rng(11)
    payload = {f"state/f{i}": rng.standard_normal((300, 400)).astype(np.float32) for i in range(12)}
    payload["state/big"] = rng.standard_normal((3, 700, 700))          # one member past the limit
    reference = tmp_path / "savez.npz"
    np.savez(reference, **payload)
    written = tmp_path / "parallel.npz"
    parallel_npz.write_npz(written, payload, workers=4)
    assert b"PK\x06\x06" in reference.read_bytes()[-200:]               # the branch really ran
    assert written.read_bytes() == reference.read_bytes()
    with npfiles.load(reference) as back:
        assert all(np.array_equal(back[name], value) for name, value in payload.items())


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("limit", [None, 1 << 20])
def test_an_archive_written_in_turns_is_the_same_and_holds_one_turn(tmp_path, monkeypatch, packed, limit):
    """The checkpoint of a run in tiles copied every field of its store at once, and ended a 16 GB computer."""
    from gpuwm.core import optional_pinned
    if limit:
        monkeypatch.setattr(zipfile, "ZIP64_LIMIT", limit)
        monkeypatch.setattr(npfiles, "ZIP64_FROM", limit)
    rng = np.random.default_rng(5)
    store = [rng.standard_normal((6, 200, 256)).astype(np.float32) for _ in range(9)] + [np.zeros((6, 200, 256), np.float32)]
    payload = {**_payload(), **{f"state/rows{i}": field[..., :225] for i, field in enumerate(store)}, "state/last": np.arange(9)}
    write = parallel_npz.write_compressed_npz if packed else parallel_npz.write_npz
    whole, turns = tmp_path / "whole.npz", tmp_path / "turns.npz"
    monkeypatch.setattr(npfiles, "_TURN", 3 << 20)              # two such fields
    monkeypatch.setattr(optional_pinned, "room", lambda: sys.maxsize)
    write(whole, payload, workers=4)

    held, call = [], npfiles.write_archive
    monkeypatch.setattr(npfiles, "write_archive", lambda file, arrays, **how: (
        held.append(sum(a.nbytes for a in arrays.values() if hasattr(a, "strides") and not (
            a.flags.c_contiguous or a.flags.f_contiguous))), call(file, arrays, **how))[1])
    monkeypatch.setattr(optional_pinned, "room", lambda: 1 << 20)
    size = write(turns, payload, workers=4)
    assert len(held) > 4 and max(held[1:]) <= 3 << 20 < held[0]
    assert size == turns.stat().st_size and turns.read_bytes() == whole.read_bytes()
    with npfiles.load(turns) as back:
        assert back.files == list(payload)
        assert all(np.asarray(value).tobytes() == back[name].tobytes() for name, value in payload.items())


@pytest.mark.skipif(getattr(sys, "_is_gil_enabled", lambda: True)(), reason="the race needs a free-threaded Python")
def test_a_compressed_archive_written_on_many_threads_keeps_its_buffers(tmp_path, monkeypatch):
    """The Python writer lost 27 of 300 archives on a free-threaded 3.14 with 16 threads (21 Dec 2026)."""
    monkeypatch.setenv("GPUWM_NPZ_WRITE_THREADS", "16")
    rng = np.random.default_rng(7)
    arrays = {f"state/a{i:03d}": (rng.standard_normal((200, 200)).astype(np.float32) if i % 3
                                  else np.zeros((200, 200), np.float32)) for i in range(90)}
    path = tmp_path / "race.npz"
    for _ in range(100):
        parallel_npz.write_compressed_npz(path, arrays)
    with np.load(path) as back:
        assert all(np.array_equal(back[key], value) for key, value in arrays.items())
