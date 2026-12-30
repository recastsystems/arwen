"""The surface layer's table readers are real calls on sm_120 alone, where their words were compared; every other chip keeps the copies."""
import re

import pytest

from gpuwm.core import kernels
from gpuwm.nvrtc_cache_key import compile_program

SWITCH = "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200\n"
UNITS = ("sfclay", "sfclay_dx2d", "sfclay_tofd")
COPIES = "".join(f"__device__ __forceinline__ real sf_psi{x}_{side}(real z) {{ return sf_rev_table(z, {n}); }}\n"
                 for n, (side, x) in enumerate((s, x) for s in ("stable", "unstable") for x in "mh"))


def _forms(text):
    """(what sm_120 compiles, what every other chip compiles) of the switched piece."""
    assert text.count(SWITCH) == 1
    calls, rest = text.split(SWITCH)[1].split("#else\n", 1)
    return calls, rest.split("#endif\n", 1)[0]


@pytest.mark.parametrize("unit", UNITS)
def test_only_sm_120_calls_the_table_readers(unit):
    calls, copies = _forms(kernels.module_source(unit))
    assert calls.count("__noinline__") == 4 and copies == COPIES


@pytest.mark.parametrize("arch,functions", (("120", 4), ("89", 0), ("86", 0), ("100", 0)))
def test_the_compiler_takes_the_form_of_its_chip(arch, functions):
    nvrtc = pytest.importorskip("cupy_backends.cuda.libs.nvrtc")
    calls, copies = _forms(kernels.module_source("sfclay"))
    full = "".join(f"__device__ __forceinline__ real sf_psi{x}_stable_full(real z) {{ return -6.1f * z; }}\n" for x in "mh")
    text = ("typedef float real;\n__device__ __forceinline__ real sf_rev_table(real z, int which) { return z * which + 1.0f; }\n"
            + full + SWITCH + calls + "#else\n" + copies + "#endif\n"
            "__global__ void k(real *x) { x[0] = sf_psim_stable(x[1]) + sf_psih_stable(x[2]) + sf_psim_unstable(x[3]) + sf_psih_unstable(x[4]); }\n")
    try:
        ptx = compile_program(text, (f"-arch=compute_{arch}",), name="chip.cu", nvrtc=nvrtc)
    except (RuntimeError, OSError) as error:
        pytest.skip(f"no NVRTC here: {error}")
    ptx = ptx if isinstance(ptx, str) else ptx.decode()
    assert len({name.split("_param_")[0] for name in re.findall(r"_Z\w*sf_psi[mh]_\w+", ptx)}) == functions
