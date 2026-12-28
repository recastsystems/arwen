"""Ice that melts above 0 C takes the heat the same water gives when it freezes at that temperature (processor only).

Breakage this prevents: TEMPO freezes with lsub - lvap(T) and melted with the heat of 0 C at every temperature, 3 percent
too little at 5 C and 6 at 10, so water that froze aloft and melted below warmed the column out of nothing: 2.9 W/m2 in
storm columns over Iowa.  The closed form (the default outside strict numerics) melts with lsub - lvap(T) in both versions
of TEMPO, its fast GFS form and the opt-in w30 form; strict numerics keeps the words of the release.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

from gpuwm.core import micro_w30
from gpuwm.core import tempo_runtime as trt

CHECK = Path(__file__).resolve().parents[1] / "tools" / "tempo_ref" / "fusion_heat_check.cpp"
CXX = shutil.which("g++") or shutil.which("clang++")

pytestmark = pytest.mark.skipif(CXX is None, reason="needs a C++ compiler (g++ or clang++)")


@pytest.fixture(scope="module", params=("v3.2.5", "v3.0.3", "w30"))
def check(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("fusion")
    out, version = folder / "check", request.param.replace("w30", "v3.2.5")
    kernels = trt.kernel_dir(version).resolve()
    if request.param == "w30":
        for shared in micro_w30.SHARED_HEADERS:
            shutil.copy(kernels.parent / shared, folder)
        (folder / "w30").mkdir()
        for header in kernels.glob("*.cuh"):
            (folder / "w30" / header.name).write_text(micro_w30.patched(header.name, header.read_text(encoding="utf-8")))
        kernels = folder / "w30"
    subprocess.run([CXX, "-std=c++17", "-O1", "-w", f'-DHDR_COMMON="{kernels / "tempo_common.cuh"}"',
                    f'-DHDR_COLUMN="{kernels / "tempo_column.cuh"}"', *["-DHAIL"][:version == "v3.2.5"], str(CHECK),
                    "-o", str(out)], check=True, capture_output=True, text=True, timeout=300)

    def run(flag):
        text = subprocess.run([str(out), str(flag)], check=True, capture_output=True, text=True, timeout=60).stdout
        return {(kind, int(c)): float(value) for kind, c, value in map(str.split, text.splitlines())}

    return run


@pytest.mark.parametrize("flag", (1, 2))
def test_melting_takes_what_freezing_gives(check, flag):
    taken = check(flag)
    assert len(taken) == 9 and all(abs(value - 1) < 1e-9 for value in taken.values()), taken


def test_upstreams_words_take_too_little(request, check):
    if "w30" in request.node.name:
        pytest.skip("w30 sums snow and graupel with one heat at every temperature")
    taken = check(0)
    assert all(taken[kind, 5] == pytest.approx(0.9693, abs=1e-3) for kind in ("snow", "graupel", "ice")), taken
    assert all(taken[kind, 10] < 0.945 for kind in ("snow", "graupel", "ice")), taken


def test_the_fast_forms_have_it_too():
    from gpuwm.core import tempo_gfs_fast
    text = Path(tempo_gfs_fast.__file__).read_text(encoding="utf-8")
    assert "(closed ? lfus2 : PS(lfus)) * ocp_k * (-prr_sml" in text and "tten_k -= melt * ocp_k * xri * odt_" in text
    # w30 sums the collected cloud water with the rest at every temperature: added again it froze twice above 0 C
    kernels = trt.kernel_dir("v3.2.5")
    column = micro_w30.patched("tempo_column.cuh", (kernels / "tempo_column.cuh").read_text(encoding="utf-8"))
    assert "lfus2*freeze" in column and "collected_cloud_fusion_heat(P," not in column
