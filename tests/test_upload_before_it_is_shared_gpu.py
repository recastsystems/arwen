"""Two streams of one card: a table asked for on the first is whole when the second reads it."""
import importlib

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

BUSY = """extern "C" __global__ void busy(unsigned* x, unsigned n)
{ unsigned v = threadIdx.x; for (unsigned i = 0; i < n; ++i) v = v * 1664525u + 1013904223u; x[threadIdx.x] = v; }"""


def _ask(module, function, *args, **kwargs):
    return lambda: getattr(importlib.import_module(module), function)(*args, **kwargs)


def _wsm5(which):
    def ask():
        from gpuwm.core import microphysics
        from gpuwm.core.column_schemes import COLUMN_SCHEMES
        return microphysics._column_words(COLUMN_SCHEMES[4], which)
    return ask


TABLES = [
    ("gpuwm.core.sfclay", "_DX_PLANES", _ask("gpuwm.core.sfclay", "_dx_plane", (300, 300), 1000.0)),
    ("gpuwm.core.microphysics", "_COLUMN_WORDS", _wsm5("init")),
    ("gpuwm.core.microphysics", "_COLUMN_WORDS", _wsm5("radar")),
    ("gpuwm.core.wsm3", "_INIT_WORDS", _ask("gpuwm.core.wsm3", "_init_words_on_device")),
    ("gpuwm.core.wsm6", "_INIT_WORDS", _ask("gpuwm.core.wsm6", "_init_words_on_device", 0)),
    ("gpuwm.core.wsm6", "_INIT_WORDS", _ask("gpuwm.core.wsm6", "wsm6_radar_words_on_device", 0)),
    ("gpuwm.core.sas", "_TABLES", _ask("gpuwm.core.sas", "tables")),
    ("gpuwm.core.sas", "_TABLES_F32", _ask("gpuwm.core.sas", "_tables_for_mode", True)),
    ("gpuwm.core.gfs_surface_f32", "_FPVS_F32_CACHE", _ask("gpuwm.core.gfs_surface_f32", "fpvs_table_f32")),
]


@pytest.mark.parametrize("module,store,ask", TABLES, ids=[f"{m.rsplit('.', 1)[1]}-{n}" for n, (m, _, _) in enumerate(TABLES)])
def test_the_second_stream_reads_the_whole_table(module, store, ask, monkeypatch):
    def words(value):
        parts = value if isinstance(value, tuple) else (value,)
        return b"".join(cp.asnumpy(part.copy()).tobytes() for part in parts)

    module = importlib.import_module(module)
    whole = words(ask())                          # compiles what it needs, and says what is right
    held = cp.cuda.Device()
    held.synchronize()
    monkeypatch.setattr(module, store, {})
    busy = cp.RawKernel(BUSY, "busy")
    first, second = cp.cuda.Stream(), cp.cuda.Stream()
    with first:
        out = cp.zeros(64, cp.uint32)
        # What the pool hands out next holds other words than the table.
        for size in (4, 1 << 10, 1 << 14, 1 << 17, 1 << 20, 1 << 23):
            cp.full(size, 0xA5, cp.uint8)
        first.synchronize()
        busy((64,), (64,), (out, np.uint32(200_000_000)))
        ask()
        waiting = not first.done
    with second:
        got = words(ask())
    held.synchronize()
    assert waiting, "the first stream was idle: this run shows nothing"
    assert got == whole
