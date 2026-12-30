"""gpuwm.io.npfiles reads and writes NumPy's own files in Rust; NumPy is the witness."""
from __future__ import annotations

import gzip
import hashlib
import io
import zipfile

import numpy as np
import pytest

from gpuwm.io import npfiles
from gpuwm.io.ncdata import NcFileError

RNG = np.random.default_rng(3)
ARRAYS = {
    "f4": RNG.standard_normal((40, 130, 90)).astype("f4"), "f8": RNG.standard_normal((7, 9)), "be": np.arange(30, dtype=">i4"),
    "fortran": np.asfortranarray(RNG.standard_normal((30, 20))), "scalar": np.float32(2.5), "empty": np.zeros((0, 3)),
    "text": np.array(["hail", "wind", "a longer one"]), "bytes": np.array([b"ab", b"c"]), "bool": RNG.random(77) > 0.5,
    "dates": np.array(["2024-05-21T18", "NaT"], dtype="datetime64[h]"), "zeros": np.zeros((50, 400, 300), "f4"),
    "record": np.array([(1, 2.5), (3, 4.5)], dtype=[("n", "i4"), ("x", "f8")]), "half": np.arange(9, dtype="f2"),
    "c16": np.array([1 + 2j, -0.0j]), "nested/name": np.arange(3),
}


def same(got, want):
    want = np.asarray(want)
    return got.dtype == want.dtype and got.shape == want.shape and got.tobytes() == want.tobytes()


@pytest.mark.parametrize("write", [np.savez, np.savez_compressed, npfiles.savez, npfiles.savez_compressed])
def test_archives_of_both_writers_read_the_same_in_both_readers(tmp_path, write):
    path = tmp_path / "a.npz"
    write(path, **ARRAYS)
    with npfiles.load(path) as ours, np.load(path) as theirs:
        assert ours.files == theirs.files == list(ARRAYS)
        many = ours.read_many()
        for name, value in ARRAYS.items():
            assert same(ours[name], value) and same(theirs[name], value) and same(many[name], value), name
            assert ours[name].flags.f_contiguous == theirs[name].flags.f_contiguous, name
            assert ours.shape(name) == np.shape(value) and ours.dtype(name) == np.asarray(value).dtype
        assert "f4" in ours and "f4.npy" in ours and "nothing" not in ours and len(ours) == len(ARRAYS)
        with pytest.raises(KeyError):
            ours["nothing"]
    assert same(npfiles.load(io.BytesIO(path.read_bytes()))["f4"], ARRAYS["f4"])
    with path.open("rb") as stream:
        assert same(npfiles.load(stream)["f8"], ARRAYS["f8"])


def test_unnamed_arrays_and_added_suffixes(tmp_path):
    npfiles.savez(tmp_path / "x", np.arange(3), np.arange(4.0), named=np.arange(2))
    np.savez(tmp_path / "y", np.arange(3), np.arange(4.0), named=np.arange(2))
    assert (tmp_path / "x.npz").read_bytes() == (tmp_path / "y.npz").read_bytes()
    memory = io.BytesIO()
    npfiles.savez(memory, a=np.arange(5))
    assert np.load(io.BytesIO(memory.getvalue()))["a"].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("name", sorted(ARRAYS))
def test_single_arrays(tmp_path, name):
    ours, theirs = tmp_path / "ours.npy", tmp_path / "theirs.npy"
    npfiles.save(ours, ARRAYS[name])
    np.save(theirs, ARRAYS[name])
    assert ours.read_bytes() == theirs.read_bytes()
    assert same(npfiles.load(theirs), ARRAYS[name])
    if np.size(ARRAYS[name]) and np.ndim(ARRAYS[name]):
        assert same(np.asarray(npfiles.load(theirs, mmap_mode="r")), ARRAYS[name])


def test_plain_and_gzip_files(tmp_path):
    raw = RNG.integers(0, 255, 5_000_003, dtype="u1").tobytes()
    (tmp_path / "raw").write_bytes(raw)
    for args in ({}, {"offset": 12}, {"count": 1000, "offset": 3}, {"count": 10**9}):
        assert np.array_equal(npfiles.fromfile(tmp_path / "raw", ">f4", **args), np.fromfile(tmp_path / "raw", ">f4", **args),
                              equal_nan=True)
    with open(tmp_path / "raw", "rb") as ours, open(tmp_path / "raw", "rb") as theirs:
        for n in (7, 100, -1):
            assert np.array_equal(npfiles.fromfile(ours, "<i2", n), np.fromfile(theirs, "<i2", n))
            assert ours.tell() == theirs.tell()
    with gzip.open(tmp_path / "raw.gz", "wb") as stream:
        stream.write(raw)
    with open(tmp_path / "raw.gz", "ab") as stream:                    # a second member, as `cat a.gz b.gz` leaves it
        stream.write(gzip.compress(b"and more"))
    assert npfiles.read_gzip(tmp_path / "raw.gz") == raw + b"and more"
    (tmp_path / "cut.gz").write_bytes((tmp_path / "raw.gz").read_bytes()[:-5000])
    with pytest.raises(NcFileError):
        npfiles.read_gzip(tmp_path / "cut.gz")


@pytest.mark.parametrize("write", [np.savez, np.savez_compressed, npfiles.savez_compressed])
def test_a_damaged_archive_is_refused_or_reads_right(tmp_path, write):
    """Never wrong numbers: with one byte changed or the end cut off, every array that comes back is the right one."""
    names = ("f8", "be", "fortran", "text", "nested/name")
    write(tmp_path / "a.npz", **{name: ARRAYS[name] for name in names})
    whole = (tmp_path / "a.npz").read_bytes()
    spots, refused = RNG.choice(len(whole), min(700, len(whole)), replace=False), 0
    damaged = [whole[:i] + bytes([whole[i] ^ (1 << int(RNG.integers(8)))]) + whole[i + 1:] for i in spots]
    damaged += [whole[:int(n)] for n in RNG.integers(0, len(whole), 200)]
    for data in damaged:
        try:
            with npfiles.load(data) as archive:
                got = {name: archive[name] for name in archive.files}
        except (NcFileError, ValueError, EOFError):
            refused += 1
            continue
        for name, value in got.items():
            if name in ARRAYS:                                         # (a damaged name is another name)
                assert same(value, ARRAYS[name]), name
    assert refused > 0.8 * len(damaged) * 0.5


def test_pickled_objects_are_refused(tmp_path):
    np.savez(tmp_path / "o.npz", a=np.array([{}, None], dtype=object))
    with npfiles.load(tmp_path / "o.npz") as archive, pytest.raises(ValueError):
        archive["a"]
    with pytest.raises(ValueError):
        npfiles.savez(tmp_path / "p.npz", a=np.array([None], dtype=object))


def test_a_member_name_beyond_ascii_reads(tmp_path):
    with zipfile.ZipFile(tmp_path / "u.npz", "w") as archive:
        body = io.BytesIO()
        np.save(body, np.arange(4))
        archive.writestr("vitesse_é.npy", body.getvalue())
    assert npfiles.load(tmp_path / "u.npz")["vitesse_é"].tolist() == [0, 1, 2, 3]


def test_memory_that_is_given_is_filled(tmp_path):
    npfiles.savez_compressed(tmp_path / "a.npz", zeros=ARRAYS["zeros"], f4=ARRAYS["f4"])
    into = {"f4": np.empty((40, 130, 90), "f4")}
    with npfiles.load(tmp_path / "a.npz") as archive:
        got = archive.read_many(["f4", "zeros"], into=into)
        assert got["f4"] is into["f4"] and same(got["f4"], ARRAYS["f4"]) and not got["zeros"].any()
        with pytest.raises(ValueError):
            archive.read_many(["f4"], into={"f4": np.empty((40, 130, 90), "f8")})


def test_a_system_limit_is_not_a_damaged_file(tmp_path):
    """Too many open files keeps its number, so that callers name the limit and not the file."""
    import errno
    import os

    resource = pytest.importorskip("resource")
    np.savez(tmp_path / "a.npz", a=np.arange(3))
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    held = []
    npfiles._library()
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(soft, 128), hard))
    try:
        with pytest.raises(OSError) as caught:
            while True:
                held.append(npfiles.NpzFile(tmp_path / "a.npz"))
        assert caught.value.errno == errno.EMFILE and not getattr(caught.value, "damaged", False)
    finally:
        for archive in held:
            archive.close()
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert os.path.exists(tmp_path / "a.npz")


def test_a_pickle_of_arrays_is_the_same_file_and_comes_back(tmp_path):
    import hashlib
    import pickle

    rng = np.random.default_rng(5)
    payload = {"step": 7, "small": np.arange(5), "state": [rng.random((40, 3000)), rng.random(3_000_000).astype("f4")],
               "columns": np.asfortranarray(rng.random((300, 700))), "strided": rng.random((400, 400))[:, ::3],
               "frozen": rng.integers(0, 9, 200_000), "words": b"x" * 100_000, "none": np.empty((0, 4))}
    payload["frozen"].setflags(write=False)
    held = npfiles.Pieces()
    pickle.dump(payload, held, protocol=5)
    digest = held.save(tmp_path / "a.pkl", durable=True)
    plain = pickle.dumps(payload, protocol=5)
    assert (tmp_path / "a.pkl").read_bytes() == plain and digest == hashlib.sha256(plain).hexdigest()
    with npfiles.Slabs(tmp_path / "a.pkl") as stream:
        back = pickle.load(stream)
        assert stream.tell() == len(plain)
    assert back["step"] == 7 and back["words"] == payload["words"]
    for name in ("small", "columns", "strided", "frozen", "none"):
        assert np.array_equal(back[name], payload[name]) and back[name].flags.writeable == payload[name].flags.writeable
    assert all(np.array_equal(a, b) for a, b in zip(back["state"], payload["state"]))
    size = 1 << 20
    assert held.save(tmp_path / "b.pkl", block_bytes=size) == (
        digest, [hashlib.sha256(plain[at:at + size]).hexdigest() for at in range(0, len(plain), size)])
    assert npfiles.sha256(np.frombuffer(plain, "u1")) == digest
    assert npfiles.sha256_blocks(np.frombuffer(plain, "u1"), 1000)[-1] == hashlib.sha256(plain[len(plain) // 1000 * 1000:]).hexdigest()
    with pytest.raises(OSError):
        held.save(tmp_path / "a.pkl")                     # a file that is there is never written over
    with open(tmp_path / "cut.pkl", "wb") as stream:
        stream.write(plain[:-1000])
    with npfiles.Slabs(tmp_path / "cut.pkl") as stream, pytest.raises((EOFError, pickle.UnpicklingError)):
        pickle.load(stream)


def test_the_running_sha256_is_hashlibs_whatever_the_pieces(monkeypatch):
    import hashlib
    words = np.random.default_rng(3).normal(size=(70, 211, 53)).astype(np.float32)
    pieces = [b"name", words, b"", np.arange(9), words[3], np.empty(0, np.float32), words[:, 0].copy(), b"x" * 70000, b"end"]
    for gather in (64 << 20, 1):                # held until the end; counted as they come
        monkeypatch.setattr(npfiles.Sha256, "GATHER", gather)
        ours, theirs = npfiles.Sha256(), hashlib.sha256()
        for piece in pieces:
            data = piece if isinstance(piece, bytes) else memoryview(piece.reshape(-1).view(np.uint8))
            ours.update(data)
            theirs.update(data)
            assert ours.digest() == theirs.digest()         # as it stands, and it is counted on
        assert ours.hexdigest() == theirs.hexdigest()
    assert npfiles.Sha256().hexdigest() == hashlib.sha256().hexdigest()


@pytest.mark.parametrize("array", [
    np.arange(90000, dtype=np.float32).reshape(300, 300), np.arange(90000, dtype=">f4").reshape(300, 300),
    np.arange(90000.).reshape(300, 300)[:, ::2], np.asfortranarray(np.arange(90000.).reshape(300, 300)),
    np.arange(200000) % 3 == 0, np.float64(3.5), np.arange(5, dtype=np.int16), np.empty((0, 4)), np.array(["a", "bcd"]),
], ids=lambda array: f"{array.dtype}{array.shape}")
def test_an_array_is_counted_as_its_words_in_c_order(array):
    import hashlib
    ours = npfiles.Sha256()
    ours.update(b"head;")
    ours.update(np.asarray(array))
    assert ours.hexdigest() == hashlib.sha256(b"head;" + np.asarray(array).tobytes(order="C")).hexdigest()


def test_an_open_file_is_hashed_from_where_it_stands_to_its_end(tmp_path, monkeypatch):
    data = np.random.default_rng(4).bytes(9_000_001)
    path = tmp_path / "file"
    path.write_bytes(data)
    calls = []
    for stretch in (128 << 20, 1 << 20, 3_000_000, len(data)):
        monkeypatch.setattr(npfiles, "_STRETCH", stretch)
        with path.open("rb") as stream:
            assert stream.read(5) == data[:5]
            got = npfiles.sha256_stream(stream, lambda: calls.append(stream.closed))
            assert got == (len(data) - 5, hashlib.sha256(data[5:]).hexdigest())
            assert stream.read() == b"" and stream.tell() == len(data)
            stream.seek(0)
            assert npfiles.sha256_stream(stream) == (len(data), hashlib.sha256(data).hexdigest())
    assert len(calls) == 2 + 10 + 4 + 2 and not any(calls)      # before, after, and between the stretches

    def stop():
        raise InterruptedError("cancelled")
    with path.open("rb") as stream, pytest.raises(InterruptedError):
        npfiles.sha256_stream(stream, stop)
    (tmp_path / "empty").touch()
    with (tmp_path / "empty").open("rb") as stream:
        assert npfiles.sha256_stream(stream) == (0, hashlib.sha256(b"").hexdigest())
