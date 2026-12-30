"""History fields that arrive as the file's own compressed chunks."""
from itertools import product
import zlib

import numpy as np
import pytest

from gpuwm.io import ncdata, nc_writer_bridge
from gpuwm.io.history_deflate import chunk_extents
from gpuwm.io.stored_field import StoredField
from gpuwm.io.wrfout import WrfoutWriter

NX, NY, NZ = 300, 210, 5


def stored(array, extents=None):
    """The streams the card would give, made with zlib."""
    extents = chunk_extents(array.shape, 4) if extents is None else extents
    parts = []
    for origin in product(*(range(0, n, c) for n, c in zip(array.shape, extents))):
        chunk = np.zeros(extents, array.dtype)
        part = array[tuple(slice(o, o + c) for o, c in zip(origin, extents))]
        chunk[tuple(map(slice, part.shape))] = part
        parts.append(zlib.compress(chunk.view(np.uint8).reshape(-1, 4).T.tobytes(), 1))
    sizes = np.array([len(part) for part in parts])
    data = np.frombuffer(b"".join(parts), np.uint8)
    return StoredField(array.shape, array.dtype, extents, data, np.cumsum(sizes) - sizes, sizes)


def fields():
    rng = np.random.default_rng(3)
    t = rng.normal(300., 9., (NZ, NY, NX)).astype(np.float32)
    t[1, 5, 7:11] = np.array([np.nan, -np.inf, -0.0, 1e-42], np.float32)
    return {"T": t, "T2": t[0] * 0.5, "U": rng.normal(size=(NZ, NY, NX + 1)).astype(np.float32),
            "IVGTYP": rng.integers(0, 40, (NY, NX), dtype=np.int32)}


@pytest.mark.parametrize("shape, extents", [
    ((3, 5), None), ((5, 210, 300), None), ((700, 1100), None), ((4, 33, 65), (3, 16, 32))])
def test_reads_back_word_for_word(shape, extents):
    words = np.random.default_rng(1).integers(0, 1 << 32, shape, dtype=np.uint32)
    field = stored(words.view(np.float32), extents)
    assert np.array_equal(np.asarray(field).view(np.uint32), words)
    assert field.nbytes == words.nbytes and field.ndim == len(shape) and field.held_bytes == field.data.size


def write(path, values, **options):
    with WrfoutWriter(path, nx=NX, ny=NY, nz=NZ, dx=3000., dy=3000., field_schema=values, **options) as writer:
        writer.write_frame("2024-05-06_18:00:00", values)
    with ncdata.Dataset(path) as ds:
        return {name: np.array(ds.variables[name][0]) for name in values}


@pytest.mark.parametrize("takes", [True, False])
@pytest.mark.parametrize("compression", ["deflate", "none"])
def test_file_holds_the_same_words(tmp_path, monkeypatch, takes, compression):
    if takes and not nc_writer_bridge.takes_stored_chunks():
        pytest.skip("this native library has no gpuwm_ncwrite_nc4_write_stored")
    monkeypatch.setattr(nc_writer_bridge, "_STORED_BOUND", takes)
    plain = fields()
    mixed = {name: value if name == "U" else stored(value) for name, value in plain.items()}
    seen = []
    append = nc_writer_bridge.Netcdf4Writer.write_stored

    def spy(self, recno, varid, field):
        seen.append(append(self, recno, varid, field))
        return seen[-1]
    monkeypatch.setattr(nc_writer_bridge.Netcdf4Writer, "write_stored", spy)
    got = write(tmp_path / "stored", mixed, compression=compression)
    want = write(tmp_path / "plain", plain, compression=compression)
    for name, value in plain.items():
        assert got[name].dtype == want[name].dtype
        assert np.array_equal(got[name].view(np.uint32), value.view(np.uint32)), name
        assert np.array_equal(want[name].view(np.uint32), value.view(np.uint32)), name
    assert seen == ([takes] * 3 if compression == "deflate" else [])


def test_other_chunks_are_not_appended(tmp_path):
    plain = fields()
    got = write(tmp_path / "f", {**plain, "T": stored(plain["T"], (NZ, 64, 64))})
    assert np.array_equal(got["T"].view(np.uint32), plain["T"].view(np.uint32))


def test_extents_are_the_native_ones(tmp_path):
    if not nc_writer_bridge.takes_stored_chunks():
        pytest.skip("this native library has no gpuwm_ncwrite_nc4_stored_extents")
    import ctypes
    for shape in [(49, 369, 450), (50, 369, 451), (369, 450), (9, 1500, 1800), (2000, 2300), (1, 1), (3, 5), (80, 40, 40)]:
        schema = nc_writer_bridge.ClassicSchema("cdf5")
        dims = [schema.def_dim("Time", unlimited=True)] + [schema.def_dim(f"d{i}", n) for i, n in enumerate(shape)]
        var = schema.def_var("T", "f4", dims)
        writer = schema.create_netcdf4(tmp_path / "x")
        room = (ctypes.c_uint64 * 8)()
        count = writer._library.gpuwm_ncwrite_nc4_stored_extents(writer._live(), var, room, 8)
        writer.abort()
        assert tuple(room[:count]) == chunk_extents(shape, 4), shape


class NoCard:
    """The CuPy names the card route asks for, on a machine whose card or compiler refuses."""

    ndarray, uint8 = np.ndarray, np.uint8

    class cuda:
        class memory:
            class OutOfMemoryError(MemoryError):
                pass

        class runtime:
            CUDARuntimeError = type("CUDARuntimeError", (RuntimeError,), {})

            @staticmethod
            def memGetInfo():
                return 300 << 20, 16 << 30


def late_writer(monkeypatch, budget):
    from types import SimpleNamespace
    import sys
    from gpuwm.io import wrfout
    monkeypatch.setitem(sys.modules, "cupy", NoCard)
    monkeypatch.setattr(wrfout, "_history_snapshot_budget", lambda: budget)
    monkeypatch.setattr(wrfout, "resolve_wrfout_engine", lambda: "rust")
    monkeypatch.setattr(wrfout, "resolve_history_compression", lambda: "deflate")
    monkeypatch.setattr(nc_writer_bridge, "takes_stored_chunks", lambda: True)
    writer = object.__new__(wrfout.AsyncDomainWrfoutWriter)
    vars(writer).update(_capacity_wait_s=1.0, _pace=SimpleNamespace(late=True, stopping=False), frame_sink=None,
                        write_files=True, stream=None)
    return writer


def test_a_card_without_the_kernel_leaves_the_frames_to_the_processor(monkeypatch, capsys):
    """A container without the compiler, and a kernel no image holds: the forecast goes on, and the log says why."""
    from gpuwm.io import history_deflate
    asked = []

    def refuse(*_args, **_options):
        asked.append(1)
        raise OSError("libnvrtc.so.13: cannot open shared object file")

    monkeypatch.setattr(NoCard, "RawModule", refuse, raising=False)
    monkeypatch.setattr(history_deflate, "_UNITS", {})
    monkeypatch.setattr(history_deflate, "deflate_frame", lambda arrays, **memory: history_deflate._unit(NoCard, 0))
    writer, frame = late_writer(monkeypatch, 8 << 30), {"T": fields()["T"]}
    for _ in range(3):
        assert writer._store_on_card(object(), frame, {"T"}) == ({}, ())
    said = capsys.readouterr().err
    assert len(asked) == 1 and said.count("the processor compresses the history frames") == 1
    assert "could not be built here (libnvrtc.so.13: cannot open shared object file)" in said


def test_a_frame_without_room_on_the_card_goes_to_the_processor(monkeypatch, capsys):
    from gpuwm.io import history_deflate
    frame, asked = {"T": fields()["T"]}, []

    def full(arrays, allocate, work_memory=None):
        asked.append(work_memory is None)
        if refusal is not None:
            raise refusal
    monkeypatch.setattr(history_deflate, "deflate_frame", full)
    # No room beside the steps: only the memory of the moment between two steps is asked for.
    writer, refusal = late_writer(monkeypatch, 100 << 20), None
    assert writer._store_on_card(object(), frame, {"T"}) == ({}, ())
    assert writer._store_on_card(object(), frame, {"T"}) == ({}, ())
    said = capsys.readouterr().err
    assert asked == [False, False] and said.count("\n") == 1
    assert "the card has 44 MiB for a frame between two steps, too little for the work (256 MiB) and the packed" in said

    # Room beside the steps, but the card refuses: the same question again between two steps.
    asked.clear()
    writer, refusal = late_writer(monkeypatch, 8 << 30), NoCard.cuda.memory.OutOfMemoryError()
    assert writer._store_on_card(object(), frame, {"T"}) == ({}, ())
    assert asked == [True, False] and "too little for the work" in capsys.readouterr().err
    assert writer._store_on_card(object(), frame, {"T"}) == ({}, ())
    assert writer._on_card and capsys.readouterr().err == ""        # said already; the next frame asks again


@pytest.mark.parametrize("cap_mib, asked_of_the_card", [(5700, False), (5800, True), (None, True)])
def test_a_users_cap_holds_between_two_steps_too(monkeypatch, capsys, cap_mib, asked_of_the_card):
    """The card has 12 GiB free and the pool holds 5,500 MiB: 256 MiB are borrowed only where the cap leaves them."""
    from types import SimpleNamespace
    from gpuwm.core import resident_main
    from gpuwm.io import history_deflate
    asked = []

    def memory(size):
        asked.append(size)
        raise NoCard.cuda.memory.OutOfMemoryError()
    monkeypatch.setattr(NoCard.cuda.runtime, "memGetInfo", staticmethod(lambda: (12 << 30, 16 << 30)))
    monkeypatch.setattr(NoCard.cuda, "Memory", memory, raising=False)
    monkeypatch.setattr(NoCard.cuda, "MemoryPointer", lambda memory, offset: memory, raising=False)
    monkeypatch.setattr(NoCard, "get_default_memory_pool",
                        staticmethod(lambda: SimpleNamespace(total_bytes=lambda: 5500 << 20)), raising=False)
    monkeypatch.setattr(resident_main, "cap_on_the_pool", lambda state: None if cap_mib is None else cap_mib << 20)
    monkeypatch.setattr(history_deflate, "deflate_frame", lambda arrays, allocate, work_memory: work_memory(256 << 20))
    writer = late_writer(monkeypatch, 100 << 20)
    assert writer._store_on_card(object(), {"T": fields()["T"]}, {"T"}) == ({}, ())
    assert asked == [256 << 20] * asked_of_the_card
    assert ("the memory cap of this run leaves 200 MiB" in capsys.readouterr().err) == (cap_mib == 5700)
