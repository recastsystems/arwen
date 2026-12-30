"""A table kept for the whole card, first read on a stream that is recording a graph.

CUDA ends the recording of a thread that asks for an event (cudaErrorStreamCaptureInvalidated, also when the event is
long past) or waits for one from outside the recording (cudaErrorStreamCaptureIsolation).  An upload made inside the
recording runs only when the graph does, so another stream that takes the table before then reads what the memory held
before.  The breakages prevented: a physics call that runs without its graph, and a table read before it is there.
"""
import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]

WORDS = np.arange(4096, dtype=np.float32) + 0.5
MODES = ("ThreadLocal", "Relaxed")


def _stores(cp, monkeypatch):
    """``(name, read(n))`` for each form of the helper: ``read(n)`` is the kept table ``WORDS + n``."""
    from gpuwm.core import device_cache

    def make(n):
        return cp.asarray(WORDS + n)

    held = {}
    return {
        "cached_ready": lambda n=0: device_cache.cached_ready(cp, held, n, lambda: make(n)),
        "cuda_cache": device_cache.cuda_cache(maxsize=None, ready=True)(make),
        "bounded cuda_cache": device_cache.cuda_cache(maxsize=2, ready=True)(make),
    }


@pytest.fixture(params=("cached_ready", "cuda_cache", "bounded cuda_cache"))
def card(request, monkeypatch):
    cp = pytest.importorskip("cupy")
    from types import SimpleNamespace

    copy = cp.RawKernel("""extern "C" __global__ void table_copy(const float* a, float* o, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) o[i] = a[i]; }""", "table_copy")
    spin = cp.RawKernel("""extern "C" __global__ void spin(long long n, double* o) {
        double x = o[0]; for (long long i = 0; i < n; ++i) x = x * 0.999999999 + 1e-9; o[0] = x; }""", "spin")
    a, b = (cp.cuda.Stream(non_blocking=True) for _ in range(2))
    work, out = cp.ones(1), cp.zeros(WORDS.size, cp.float32)
    launch = lambda table: copy((WORDS.size // 128,), (128,), (table, out, np.int32(WORDS.size)))
    launch(out)
    spin((1,), (1,), (np.int64(1000), work))
    cp.cuda.Device().synchronize()

    def record(mode, body):
        with b:
            b.begin_capture(mode=getattr(cp.cuda.runtime, "streamCaptureMode" + mode))
            try:
                body()
            finally:
                graph = b.end_capture()
        return graph

    def replay(graph):
        with b:
            out.fill(-1.0)
            graph.launch(b)
            b.synchronize()
            return out.get()

    yield SimpleNamespace(cp=cp, a=a, b=b, out=out, launch=launch, record=record, replay=replay,
                          busy=lambda: spin((1,), (1,), (np.int64(20_000_000), work)),
                          read=_stores(cp, monkeypatch)[request.param])
    cp.cuda.Device().synchronize()


def _other_words(card):
    """Blocks of the current stream that a new table will take, holding other words."""
    held = [card.cp.full(WORDS.size, -7.0, card.cp.float32) for _ in range(6)]
    del held


@pytest.mark.parametrize("mode", MODES)
def test_a_table_filled_on_another_stream_is_read_inside_a_recording(card, mode):
    with card.a:
        _other_words(card)
        card.busy()
        card.read(0)
    np.testing.assert_array_equal(card.replay(card.record(mode, lambda: card.launch(card.read(0)))), WORDS)


@pytest.mark.parametrize("mode", MODES)
def test_a_table_first_asked_for_inside_a_recording_is_there_for_every_stream(card, mode):
    with card.b:
        _other_words(card)
    graph = card.record(mode, lambda: card.launch(card.read(0)))
    with card.a:
        got = card.read(0).copy()                       # before the graph has run once
        card.a.synchronize()
        np.testing.assert_array_equal(got.get(), WORDS)
    np.testing.assert_array_equal(card.replay(graph), WORDS)


@pytest.mark.parametrize("mode", MODES)
def test_a_settled_table_costs_a_recording_nothing(card, mode, monkeypatch):
    from gpuwm.core import device_cache
    with card.a:
        card.read(0)
        card.a.synchronize()
    with card.b:
        card.read(0)
    monkeypatch.setattr(device_cache, "_beside_the_recording", None)
    np.testing.assert_array_equal(card.replay(card.record(mode, lambda: card.launch(card.read(0)))), WORDS)


def test_a_recorded_table_outlives_the_entries_that_push_it_out(card):
    graph = card.record("ThreadLocal", lambda: card.launch(card.read(0)))
    for n in range(1, 6):
        card.read(n)
    others = [card.cp.full(WORDS.size, -7.0, card.cp.float32) for _ in range(6)]
    np.testing.assert_array_equal(card.replay(graph), WORDS)
    del others


def test_a_table_that_cannot_be_made_leaves_the_recording_whole():
    cp = pytest.importorskip("cupy")
    from gpuwm.core import device_cache

    def broken():
        raise ValueError("no table")

    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        stream.begin_capture(mode=cp.cuda.runtime.streamCaptureModeThreadLocal)
        with pytest.raises(ValueError, match="no table"):
            device_cache.cached_ready(cp, {}, 0, broken)
        stream.end_capture()
