"""A second stream that asks for a table while its upload is held back reads it only after the upload (needs a card)."""
import functools
import importlib
import threading
import time

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    CARD = int(cp.cuda.Device().id)
    cp.zeros(1)
except Exception:
    pytest.skip("no card", allow_module_level=True)

from gpuwm.core.device_cache import cuda_cache  # noqa: E402

WORDS = np.arange(1, 65537, dtype=np.float32)


@functools.lru_cache(maxsize=None)
def plain(device):
    return cp.asarray(WORDS)


@cuda_cache(maxsize=None, ready=True)
def waited_for(device):
    return cp.asarray(WORDS)


def _fog(fog, table):
    data = fog.load_fogdes_table()
    return table(sorted(data)[0], "test", CARD)


ONE = (lambda module, table: table(CARD))
#: Without rcon.tables and thompson_column.tables: their loaders wait for the upload themselves.
TABLES = [("chem_optics", "_device_tables", ONE), ("fast_sbm_cuda", "tables", ONE), ("fast_sbm_radar", "tables", ONE),
          ("fog_settling", "_device_table", _fog), ("gfs_sice_ocean", "_table", lambda m, t: t("float32", CARD)),
          ("mskf", "_device_table_on", ONE), ("ntu", "_pointer_table", lambda m, t: t(CARD, tuple(range(1, 97)))),
          ("snow_papers", "_device_spectrum", lambda m, t: t(CARD, 0, 2)),
          ("snow_papers", "_lap_five_band", lambda m, t: t(CARD, 0)), ("snow_papers", "_device_table", ONE),
          ("snow_papers", "_lap_device", ONE), ("udm", "tables", ONE), ("wsm_family", "_device_words", lambda m, t: t(24, CARD))]


def _arrays(x):
    if isinstance(x, cp.ndarray):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _arrays(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _arrays(v)
    elif hasattr(x, "__dict__"):
        yield from _arrays(vars(x))
    elif hasattr(x, "__slots__"):
        yield from _arrays([getattr(x, k, None) for k in x.__slots__])


#: A window reads a table with a kernel.  A copy would not do here: it can queue behind the held upload in the copy engine.
READ = cp.RawKernel('''extern "C" __global__ void read_bytes(const unsigned char* a, unsigned char* out, long long n) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] = a[i]; }''', "read_bytes")


def _read(a):
    """The bytes of ``a`` as a kernel on the current stream finds them."""
    assert a.flags.forc
    raw, out = cp.ndarray((a.nbytes,), cp.uint8, memptr=a.data), cp.zeros(a.nbytes, cp.uint8)
    READ(((a.nbytes + 255)//256,), (256,), (raw, out, np.int64(a.nbytes)))
    return out


def _read_early(ask, forget, limit=20.0):
    """``(early, held)``: whether a second stream had read ``ask()`` while the stream that uploads it was held, and whether
    that one was still held when it had asked.  The held stream stands behind a host function that waits for a word from
    here.  All is done once before, because the loading of a kernel waits for the card."""
    uploading, reading = cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)
    with uploading:
        for a in _arrays(ask()):
            _read(a)
    cp.cuda.Device().synchronize()
    forget()
    go = threading.Event()
    try:
        with uploading:
            uploading.launch_host_func(lambda _: go.wait(limit), None)
            first = ask()
        held = not uploading.done
        with reading:
            found = [_read(a) for a in _arrays(ask())]
        assert found, "no array found in the table"
        until = time.monotonic() + 1.0
        while not reading.done and time.monotonic() < until:
            time.sleep(0.005)
        early = reading.done and not uploading.done
    finally:
        go.set()
    reading.synchronize()
    uploading.synchronize()
    if not early:
        with reading:
            assert all(bool((f == _read(a)).all()) for f, a in zip(found, _arrays(first)))
    return early, held


def test_the_test_sees_an_early_read():
    assert _read_early(lambda: plain(CARD), plain.cache_clear) == (True, True)
    assert _read_early(lambda: waited_for(CARD), waited_for.cache_clear) == (False, True)


@pytest.mark.parametrize("module,name,ask", TABLES, ids=[f"{m}.{n}" for m, n, _ in TABLES])
def test_table(module, name, ask):
    owner = importlib.import_module(f"gpuwm.core.{module}")

    def forget():       # one table is made from another: from empty caches, all of it is new
        for m, n, _ in TABLES:
            if m == module:
                getattr(owner, n).cache_clear()

    early, held = _read_early(lambda: ask(owner, getattr(owner, name)), forget)
    assert held, "the uploading stream was not held: this run shows nothing"
    assert not early, "a second stream read the table before its upload had run"
