"""WRF 4.8.1 Shin-Hong (shinhong_version = "wrf_481") against WRF's own Fortran.

tests/data/oracles/shinhong480_columns/corpus481.bin.gz: 1,890 columns
(tools/shinhong480_oracle/columns.py corpus481: the regime columns at 1 km
with a cloud layer, under five option pairs) and the words WRF 4.8.1's
bl_shinhong.F90 (MMM d524bc9b) and module_bl_shinhong.F give for them, both
unmodified (tools/shinhong480_oracle/build_columns.sh, GNU 15.2 -O2
-fno-fast-math -ffp-contract=off -fno-tree-vectorize).  The same build of the
4.8.0 sources gives the kept 4.8.0 words on the first corpus, but for the
columns without wind, where WRF divides nought by nought.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from conftest import requires_gpu

from gpuwm.config import RunConfig, validate_shinhong_generation
from gpuwm.core.shinhong_generations import SHINHONG_SOURCES

DATA = Path(__file__).resolve().parent / "data/oracles/shinhong480_columns"


def _cfg(**kw):
    return RunConfig(**(dict(nx=4, ny=3, nz=10, dx=3000.0, dy=3000.0, ztop=20000.0,
                             dt=15.0, run_seconds=60.0, bl_pbl_physics=11,
                             sf_sfclay_physics=1) | kw))


def test_it_is_selected_by_name_and_has_its_own_identity():
    from gpuwm.core.preflight import shinhong_output_transient_shapes
    from gpuwm.io.restart import _shinhong_algorithm
    old, new = _cfg(shinhong_version="wrf_480"), _cfg(shinhong_scu_mixing=True)
    assert new.shinhong_version == "wrf_481"
    validate_shinhong_generation(new)
    assert _shinhong_algorithm(old) == "shinhong-wrf-v4.8.0-v1-n"
    assert _shinhong_algorithm(new) == "shinhong-wrf-v4.8.1-v1-ns"
    assert shinhong_output_transient_shapes(new) == shinhong_output_transient_shapes(old)
    assert SHINHONG_SOURCES["wrf_481"]["kernel_module"] == "shinhong_480"


def test_the_text_is_composed_and_the_480_unit_stays():
    from gpuwm.core.kernels import module_source
    from gpuwm.core.shinhong import shinhong481_module_source
    old, new = module_source("shinhong_480"), shinhong481_module_source()
    assert "bool definebrup" in old and "bool definebrup" not in new
    head = old.index("#define SH8_THLIX")
    assert new[:head] == old[:head]                  # the 4.6.1 text in front
    assert "sh8_minc(wm3 / wstar3, 2.0f)" in old and "sh8_minc(wm3 / wstar3, 2.0f)" not in new


@pytest.mark.gpu
@requires_gpu
def test_481_is_wrf_481_and_480_is_not():
    from gpuwm.numerics import is_strict
    from tools.shinhong480_oracle.columns import compare, read_v2, read_wrf_out, run_port
    if not is_strict():
        pytest.skip("the word comparison needs GPUWM_NUMERICS=strict")
    recs = read_v2(DATA / "corpus481.bin.gz")
    wrf = read_wrf_out(DATA / "corpus481.wrf-481-out.bin.gz", recs)
    new = compare(recs, wrf, run_port(recs, generation="wrf_481"))
    assert new["words"] == 883590
    assert new["different"] == 0, {k: v for k, v in new["fields"].items() if v["different"]}
    assert compare(recs, wrf, run_port(recs))["different"] > 100000
