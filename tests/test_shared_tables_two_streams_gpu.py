"""A table kept for the whole card is read only after its fill, however late the filling stream is.

A run in tiles steps two windows at once, each on its own stream, and some column schemes keep small device tables for
the whole card.  The stream that asked first uploads them; the breakage prevented here is another stream launching on
a table that has not arrived.
"""
import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [pytest.mark.gpu, requires_gpu]
WRONG = 0xA5


class _Late:
    """Two streams of a run in tiles; what the first one fills arrives some 100 ms after the call returned."""

    def __init__(self, cp):
        self.cp = cp
        self.first, self.second = (cp.cuda.Stream(non_blocking=True) for _ in range(2))
        self.spin = cp.RawKernel("""extern "C" __global__ void spin(long long n, double* o) {
            double x = o[0]; for (long long i = 0; i < n; ++i) x = x * 0.999999999 + 1e-9; o[0] = x; }""", "spin")
        self.look = cp.RawKernel("""extern "C" __global__ void look(const unsigned char* a, unsigned char* o, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) o[i] = a[i]; }""", "look")
        self.work, self.seen = cp.ones(1), cp.zeros(1 << 22, cp.uint8)
        self.look((1,), (1,), (self.seen, self.seen, np.int32(1)))
        self.wait()

    def wait(self):
        self.cp.cuda.Device().synchronize()

    def _wrong_words_in_free_memory(self):
        for size in (4, 64, 512, 1024, 4096, 16384, 65536, 262144, 1 << 20):
            held = [self.cp.full(size, WRONG, self.cp.uint8) for _ in range(4)]
            del held

    def __call__(self, fill, arrays, forget=lambda: None):
        """``fill()`` twice on the first stream: once to load modules and take memory, which hold the host and would
        let the upload end, then, with the words wiped and ``forget()`` called, behind work that takes its time."""
        with self.first:
            self.spin((1,), (1,), (np.int64(1000), self.work))
            made = fill()
            self.wait()
            for array in arrays(made):
                array.data.memset(WRONG, array.nbytes)
            made = array = None
            forget()
            self._wrong_words_in_free_memory()
            self.wait()
            self.spin((1,), (1,), (np.int64(40_000_000), self.work))
            made = fill()
            assert not self.first.done, "the fill waited for the card, so this shows nothing"
            return made

    def read(self, arrays):
        """What a launch on the second stream finds in the arrays now: nothing here takes memory or holds the host."""
        ends = np.cumsum([0, *((array.nbytes + 255) // 256 * 256 for array in arrays)])
        with self.second:
            for array, start in zip(arrays, ends):
                self.look((-(-array.nbytes // 256),), (256,), (array, self.seen[int(start):], np.int32(array.nbytes)))
            print("filling stream still busy:", not self.first.done)
            self.second.synchronize()
            seen = self.seen.get()
        return [np.frombuffer(seen[start:start + array.nbytes].tobytes(), array.dtype).reshape(array.shape)
                for array, start in zip(arrays, ends)]


@pytest.fixture
def late():
    made = _Late(pytest.importorskip("cupy"))
    yield made
    made.wait()


def _words_of(module, names):
    cp = pytest.importorskip("cupy")
    return [cp.ndarray(shape, kind, memptr=module.get_global(name)) for name, (shape, kind) in names.items()]


def test_the_ozone_climatology(late, monkeypatch):
    from gpuwm.ingest import wrf_ozone
    climo = wrf_ozone.load_ozone_climatology()
    if wrf_ozone._native_climatology(climo) is None:
        pytest.skip("the native ozone route does not run here")
    kept = {}
    monkeypatch.setattr(wrf_ozone, "_DEVICE_TABLES", kept)
    late(lambda: wrf_ozone._device_climatology(climo), lambda made: made[1:], kept.clear)
    with late.second:
        held, latitude, table = wrf_ozone._device_climatology(climo)
    want_latitude, ozone = wrf_ozone._native_climatology(climo)
    latitude, table = late.read([latitude, table])
    assert held is climo
    np.testing.assert_array_equal(latitude, want_latitude)
    np.testing.assert_array_equal(table, np.transpose(ozone, (2, 1, 0)))


def test_the_ntu_aerosol_constants(late):
    import json
    from pathlib import Path

    from gpuwm.core import ntu
    bank = json.loads((Path(ntu.__file__).parents[1] / "data" / "ntu_aero_v471.json").read_text(encoding="utf-8"))
    ntu.aero_constants.cache_clear()
    late(lambda: ntu.aero_constants(0, ntu.CCNTY_DEFAULT), lambda table: [table], ntu.aero_constants.cache_clear)
    with late.second:
        table = ntu.aero_constants(0, ntu.CCNTY_DEFAULT)
    want = bytes.fromhex(bank["ccnty"][str(ntu.CCNTY_DEFAULT)]["bytes_hex"])
    assert late.read([table])[0].tobytes() == want
    ntu.aero_constants.cache_clear()


def test_the_noahmp_canopy_constants(late, monkeypatch):
    from gpuwm.core import noahmp_vegeflux_gpu as canopy
    canopy._module_on.cache_clear()
    loaded = canopy._module()
    monkeypatch.setattr(canopy, "compile_runtime_unit", lambda *_args, **_options: loaded)
    canopy._module_on.cache_clear()
    want = canopy._constant_tables()

    def constants(module):
        return _words_of(module, {name: (words.shape, words.dtype) for name, words in want.items()})

    late(canopy._module, constants, canopy._module_on.cache_clear)
    with late.second:
        module = canopy._module()
    for name, got in zip(want, late.read(constants(module))):
        np.testing.assert_array_equal(got, want[name], err_msg=name)
    canopy._module_on.cache_clear()


def test_an_increment_spread_over_the_windows(late):
    from types import SimpleNamespace

    from gpuwm.da.iau import IncrementalUpdate
    words = np.arange(40 * 30, dtype=np.float64).reshape(40, 30) + 0.25
    domain = SimpleNamespace(mup=np.zeros((40, 30), np.float32))
    updates = []

    def fill():
        updates.append(IncrementalUpdate({"mup": words}, start_seconds=0.0, window_seconds=600.0))
        return updates[-1]._upload(domain, on_the_card=True)

    late(fill, lambda made: list(made.values()), updates.clear)
    with late.second:
        there = updates[-1]._upload(domain, on_the_card=True)["mup"]
    np.testing.assert_array_equal(late.read([there])[0], words)


def test_the_mixed_precision_constants_are_copied_behind_their_upload(late):
    from gpuwm.core import tempo_mixed
    count = 40
    module = late.cp.RawModule(code=f"""__constant__ float tempo_kf[{count}]; __constant__ double tempo_kd[{count}];
        extern "C" __global__ void tempo_words(double* o) {{
            int i = threadIdx.x; o[i] = tempo_kd[i] + tempo_kf[i]; }}""")
    words = np.arange(count, dtype=np.float64) + 0.5
    names = {"tempo_kf": ((count,), np.float32), "tempo_kd": ((count,), np.float64)}
    late(lambda: tempo_mixed.upload_constant_banks(module, words, [(f"word_{n}", 1) for n in range(count)]),
         lambda _made: _words_of(module, names))
    late.wait()
    for (name, (_shape, kind)), got in zip(names.items(), late.read(_words_of(module, names))):
        np.testing.assert_array_equal(got, words.astype(kind), err_msg=name)
