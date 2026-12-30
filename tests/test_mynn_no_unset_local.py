"""No kernel of the MYNN columns reads a variable of its own before it is set.  No card.

THE BREAKAGE THIS PREVENTS: WRF 4.7.1 and 4.8.0 set ``k50``, the highest level within 50 m of the ground, only where the
middle of a layer lies that low, and read it after the loop.  With a lowest layer thicker than 100 m nothing sets it: the
number of levels the plumes' stability test walks was then whatever the register held.  Columns got a plume or lost one by
what else ran on the card, and one run stopped on an address outside its arrays."""
import re
import shutil
import subprocess

import pytest

VERSIONS = ("gsd_41", "wrf_461", "wrf_471", "wrf_480")

#: What the units take from CUDA, as plain C++: enough to compile them, not to run them.
CUDA = r"""
#include <cmath>
#include <cstring>
#include <cstddef>
#define __device__
#define __global__
#define __constant__ static const
#define __shared__ static
#define __forceinline__ inline __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __launch_bounds__(...)
struct Place { int x, y, z; };
extern Place threadIdx, blockIdx, blockDim, gridDim;
template<class A, class B> static inline A bits_of(B b) { A a; memcpy(&a, &b, sizeof a); return a; }
static inline float __uint_as_float(unsigned u) { return bits_of<float>(u); }
static inline float __int_as_float(int u) { return bits_of<float>(u); }
static inline unsigned __float_as_uint(float f) { return bits_of<unsigned>(f); }
static inline int __float_as_int(float f) { return bits_of<int>(f); }
static inline double __longlong_as_double(long long u) { return bits_of<double>(u); }
static inline long long __double_as_longlong(double d) { return bits_of<long long>(d); }
static inline float __double2float_rn(double d) { return (float)d; }
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fsub_rn(float a, float b) { return a - b; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __fsqrt_rn(float a) { return sqrtf(a); }
static inline float __fmaf_rn(float a, float b, float c) { return a * b + c; }
static inline double __fma_rn(double a, double b, double c) { return a * b + c; }
static inline double __dadd_rn(double a, double b) { return a + b; }
static inline double __dsub_rn(double a, double b) { return a - b; }
static inline double __dmul_rn(double a, double b) { return a * b; }
static inline double __ddiv_rn(double a, double b) { return a / b; }
template<class T, class U> static inline T atomicOr(T *p, U v) { T o = *p; *p |= (T)v; return o; }
template<class T, class U> static inline T atomicMax(T *p, U v) { T o = *p; if ((T)v > o) *p = (T)v; return o; }
template<class T, class U> static inline T atomicMin(T *p, U v) { T o = *p; if ((T)v < o) *p = (T)v; return o; }
template<class A, class B> static inline auto max(A a, B b) -> decltype(a + b) { return a > b ? a : b; }
template<class A, class B> static inline auto min(A a, B b) -> decltype(a + b) { return a < b ? a : b; }
"""


def _text(version):
    if version in ("gsd_41", "wrf_461"):
        from gpuwm.core.kernels import module_source
        from gpuwm.core.mynn_pbl_gpu import mynn_pbl_defines
        return "".join(f"#define {name} {value}\n" for name, value in mynn_pbl_defines(version)) + module_source(
            "mynn_pbl", fast_libm=False)
    from gpuwm.core import mynn471_gpu, mynn480_gpu
    return (mynn471_gpu if version == "wrf_471" else mynn480_gpu).source(50)


def _unset(text, folder):
    """The variables gcc finds read before they are set in ``text``."""
    for word, sign in (("add", "+"), ("sub", "-"), ("mul", "*"), ("div", "/")):
        text = re.sub(rf'asm\("{word}\.rn[^;]*;"[^;]*;', f"r = a {sign} b;", text)
    unit = folder / "unit.cc"
    unit.write_text(CUDA + text)
    run = subprocess.run(["g++", "-std=c++17", "-O1", "-fpermissive", "-Wmaybe-uninitialized", "-Wuninitialized", "-S",
                          str(unit), "-o", str(folder / "unit.s")], capture_output=True, text=True,
                         env={"PATH": "/usr/local/bin:/usr/bin:/bin", "LC_ALL": "C"})
    assert run.returncode == 0, run.stderr[-2000:]
    return set(re.findall(r"warning: '([^']+)' (?:may be|is) used uninitialized", run.stderr))


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
@pytest.mark.parametrize("version", VERSIONS)
def test_no_version_reads_a_variable_it_has_not_set(version, tmp_path):
    assert _unset(_text(version), tmp_path) == set()


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_the_check_finds_one_that_is_not_set(tmp_path):
    text = _text("wrf_471")
    assert text.count("k50 = 1;") == 1
    assert _unset(text.replace("k50 = 1;", "k50;"), tmp_path) == {"k50"}


@pytest.mark.parametrize("version", ("wrf_471", "wrf_480"))
def test_the_level_count_has_a_start(version):
    assert _text(version).count("integer overshoot, ic, k50 = 1;") == 1


def test_the_images_of_471_are_of_the_text_a_run_takes(monkeypatch):
    """Four images of 7 MB went out for several versions without one run that could load them: their text had moved on."""
    import hashlib
    import json

    from gpuwm import numerics
    from gpuwm.cold_saturation import cold_saturation
    from gpuwm.core.mynn471_gpu import DATA, source
    from gpuwm.core.mynn_plume_heat import repaired
    monkeypatch.setattr(numerics, "is_strict", lambda *a, **k: False)
    receipts = sorted((DATA / "images").glob("*.json"))
    assert {r.name.split("-")[0] for r in receipts} == {"sm_89", "sm_120"}
    for receipt in receipts:
        held = json.loads(receipt.read_text())
        text = source(held["nz"])
        if held["mode"] == "fast":
            text = repaired("mynn471", cold_saturation(text))
        assert held["source_sha256"] == hashlib.sha256(text.encode()).hexdigest(), receipt.name
        assert held["image_sha256"] == hashlib.sha256(receipt.with_suffix(".cubin").read_bytes()).hexdigest()
        assert "/" not in "".join(held["command"]), "a receipt names no folder of the machine that built it"
