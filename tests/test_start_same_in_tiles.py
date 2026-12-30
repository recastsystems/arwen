"""A domain in tiles starts from the words the whole domain starts from: the first frame, with no card.

A whole domain on the card builds its first state there, a domain in tiles in host memory, so a start has two roads.
Here the card's road runs on the processor: the text a default run compiles, through the host's C++ compiler, launched by
the shipped closure over arrays that only look like the card's.
"""
import ctypes
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tests.ruc_on_processor import PRELUDE

UNIT = "thompson_cold_start"
BESIDE = """#define __host__
static inline double __int2double_rn(int a) { return a; }
static inline int __double2int_rz(double a) { return (int)a; }
static inline unsigned long long atomicCAS(unsigned long long* p, unsigned long long seen, unsigned long long v) {
    unsigned long long was = *p; if (was == seen) *p = v; return was; }
"""
_LAND = (np.arange(12 * 13).reshape(12, 13) % 3 > 0).astype(np.float32)


class _Card(np.ndarray):
    def get(self):
        return np.array(self)


class _Cupy:
    """NumPy under CuPy's name: what it returns has ``get``, as an array on the card has."""

    __name__ = "cupy"
    cuda = SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: None, CUDARuntimeError=RuntimeError))

    @staticmethod
    def get_default_memory_pool():
        return SimpleNamespace(free_all_blocks=lambda: None)

    @staticmethod
    def get_array_module(*values):
        return sys.modules["cupy"] if any(isinstance(value, _Card) for value in values) else np

    @staticmethod
    def asnumpy(value):
        return np.array(value)

    def __getattr__(self, name):
        given = getattr(np, name)
        if isinstance(given, type) or not callable(given):
            return given

        def call(*args, **kwargs):
            out = given(*args, **kwargs)
            return out.view(_Card) if isinstance(out, np.ndarray) else out
        return call


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    """``get_kernel`` over the unit as a default run compiles it, one loop a kernel."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    from gpuwm import fp32, numerics
    from gpuwm.core import kernels
    with pytest.MonkeyPatch.context() as default:       # the battery names strict numerics; a user's run is fast
        default.setattr(numerics, "_mode", "fast")
        for name, value in (("GPUWM_NUMERICS", "fast"), ("GPUWM_FAST_DEFAULTS", "1")):
            default.setenv(name, value)
        for name in ("GPUWM_WRF_EXACT", fp32.ENV):
            default.delenv(name, raising=False)
        default.setattr(fp32, "_HELD", [])
        assert fp32.active()
        options = numerics.effective_options(kernels.module_options(UNIT))
        text = fp32.source_for(kernels.module_source(UNIT), options)
    loops = []
    for name, arguments in re.findall(r"__global__\s+void\s+(\w+)\s*\((.*?)\)\s*\{", text, re.S):
        names = [re.search(r"(\w+)\s*$", a)[1] for a in arguments.split(",")]
        loops.append(f'extern "C" void over_{name}(int cells, {arguments}) '
                     f"{{ for (int at = 0; at < cells; ++at) {{ blockIdx.x = at; {name}({', '.join(names)}); }} }}\n")
    folder = tmp_path_factory.mktemp("cold_start")
    (folder / "unit.cpp").write_text(PRELUDE + BESIDE + text + "".join(loops), encoding="utf-8")
    contraction = "-ffp-contract=off" if any("fmad=false" in o for o in options) else "-ffp-contract=fast"
    done = subprocess.run([compiler, "-std=c++17", "-O1", "-w", "-fPIC", "-shared", contraction,
                           str(folder / "unit.cpp"), "-o", str(folder / "unit.so")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    library = ctypes.CDLL(str(folder / "unit.so"))
    scalar = {np.int32: ctypes.c_int, np.float64: ctypes.c_double, np.float32: ctypes.c_float}

    def get_kernel(unit, name):
        assert unit == UNIT

        def launch(grid, block, arguments):
            held = [np.ascontiguousarray(a) if isinstance(a, np.ndarray) else a for a in arguments]
            getattr(library, "over_" + name)(grid[0] * block[0], *(
                ctypes.c_void_p(a.ctypes.data) if isinstance(a, np.ndarray) else scalar[type(a)](a) for a in held))
        return launch
    return get_kernel


@pytest.mark.parametrize("mp", [8, 10, 11, 28, 29, 38, 40, 50, 51, 52, 53, 55, 900])
def test_a_domain_in_tiles_starts_from_the_words_of_the_whole_domain(kernel, monkeypatch, mp):
    """THE BREAKAGE THIS PREVENTS (3.1.2): the whole domain's first ice, rain and droplet numbers came from the card, in
    binary32, and those of the same domain in tiles from the processors, in binary64.  Half the ice cells started up to
    8e-6 of their number apart, and after half an hour the two were two forecasts."""
    from gpuwm.core.model import _nest_start_backends
    from gpuwm.ingest import closure_device, handover_numbers
    from gpuwm.ingest import real
    from tests.test_real_init import _analyzed_hrrr_real_init
    cp = _Cupy()
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr("gpuwm.core.state.cp", cp)
    monkeypatch.setattr(real, "validate_run_preparation", lambda cfg: None)
    monkeypatch.setattr(closure_device, "get_kernel", kernel)
    monkeypatch.setattr(closure_device, "card_of_this_run", lambda: True, raising=False)
    monkeypatch.setattr(handover_numbers, "_xp", cp.get_array_module)
    kept = {"mp28_aerosol_source": "synthetic"} if mp in (28, 29, 38) else {}

    def start(place):
        state = _analyzed_hrrr_real_init(mp, state_backend=place, shape=(12, 13), landmask=_LAND, **kept)[0].state
        return {name: np.asarray(value) for name, value in vars(state).items() if isinstance(value, np.ndarray)}
    whole, tiles = start("cuda"), start(_nest_start_backends(None, split=True)["state_backend"])
    numbers = [name for name in ("nc", "nr", "ni", "ns", "ng", "volg", "qvolg") if name in tiles and tiles[name].any()]
    assert numbers, f"mp_physics={mp} starts no number"
    assert set(whole) == set(tiles)
    for name, there in whole.items():
        here = tiles[name]
        off = np.count_nonzero(here != there)
        assert not off, f"{name}: {off} of {np.count_nonzero(there)} cells differ, by up to {np.max(np.abs(here - there)):.1e}"
