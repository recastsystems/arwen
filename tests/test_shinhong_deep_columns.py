"""Shin-Hong above 128 levels (bl_pbl_physics = 11).

``SHINHONG_KMAX`` never sized an array: the kernel's column lives in a
workspace of the run's own level count, and the number only made the kernel
return.  A deeper column compiles its own number, in all three generations;
at 128 levels and below the compiled text is the one it always was.
"""
from __future__ import annotations

import numpy as np
import pytest

GENERATIONS = ("wrf_461", "wrf_480", "wrf_481")


def test_only_a_deep_column_compiles_its_own_limit():
    from gpuwm.core import shinhong
    assert shinhong.VERTICAL_LEVEL_BOUNDS == (4, None)
    assert shinhong.shinhong_level_defines(128) == ()
    assert shinhong.shinhong_level_defines(150) == (("SHINHONG_KMAX", 150),)


def test_the_deep_text_is_the_shipped_text_with_another_limit():
    from gpuwm.core import shinhong
    from gpuwm.core.kernels import module_source, module_source_int_defines
    old = "#define SHINHONG_KMAX 128\n"
    for generation, shipped in (("wrf_480", module_source("shinhong_480")),
                                ("wrf_481", shinhong.shinhong481_module_source())):
        assert shipped.count("#define SHINHONG_KMAX ") == 1 and old in shipped
        deep = shinhong.deep_shinhong480_source(200, generation)
        assert deep.replace("#define SHINHONG_KMAX 200\n", old) == shipped
    deep = module_source_int_defines("shinhong", shinhong.shinhong_level_defines(200))
    assert deep.count("#define SHINHONG_KMAX") == 1 and "#define SHINHONG_KMAX 200\n" in deep


def test_the_check_before_a_run_takes_a_deep_column():
    from gpuwm.physics_compat import validate_resolved_physics_vertical_levels
    receipt = validate_resolved_physics_vertical_levels({
        "nz": 200, "cu_physics": 0, "sf_surface_physics": 0, "mp_physics": 8,
        "bl_pbl_physics": 11, "ra_lw_physics": 0, "ra_sw_physics": 0,
        "sf_sfclay_physics": 0, "ra_rrtmg_variant": "rte-rrtmgp"})
    assert any(row["component"] == "Shin-Hong PBL" for row in receipt["checks"])


def _records(grids, families=None):
    from tools.shinhong_column_oracle import make_columns
    from tools.shinhong480_oracle import columns
    before = make_columns.GRIDS
    make_columns.GRIDS = (grids * 3)[:3]      # the edge columns name three
    try:
        records = columns.corpus()
    finally:
        make_columns.GRIDS = before
    return columns, records


def _words(out):
    return {name: np.asarray(value).tobytes() for name, value in out.items()}


@pytest.mark.gpu
@pytest.mark.parametrize("generation", GENERATIONS)
def test_the_limit_moves_no_word(generation, monkeypatch):
    """35 to 60 levels: the shipped unit and the unit a deep column compiles."""
    pytest.importorskip("cupy")
    from gpuwm.core import shinhong
    columns, records = _records(((35, 50.0, 1.10, 900.0), (60, 12.0, 1.07, 500.0)))
    shipped = columns.run_port(records, generation=generation)
    monkeypatch.setattr(shinhong, "_KMAX", 1)
    deep = columns.run_port(records, generation=generation)
    assert [_words(a) for a in deep] == [_words(b) for b in shipped]


@pytest.mark.gpu
@pytest.mark.parametrize("nz, growth, cap", ((150, 1.03, 140.0), (200, 1.02, 105.0)))
def test_a_deep_column_is_what_the_reference_computes(nz, growth, cap):
    """The WRF 4.6.1 scheme against its float32 reference, which holds any depth."""
    pytest.importorskip("cupy")
    from gpuwm.verify.shinhong_ref import np_shinhong_column
    columns, records = _records(((nz, 20.0, growth, cap),))
    records = [r for r in records if not r["topo"] and r["flags"] == 1][::29]
    port = columns.run_port(records, generation="wrf_461")
    for rec, got in zip(records, port):
        s = rec["scalars"]
        want = np_shinhong_column(
            rec["u"], rec["v"], rec["t"], rec["qv"], rec["qc"], rec["qi"], rec["p"], rec["pi"],
            rec["p_interface"], rec["dz"], rec["tke"],
            **{k: s[k] for k in ("psfc", "znt", "ust", "hfx", "qfx", "wspd", "br", "psim", "psih",
                                 "xland", "corf", "u10", "v10", "dt", "dx")},
            dy=s["dx"], tke_diag=1)
        assert int(got["kpbl"]) == int(want["kpbl"]) and int(got["kpbl"]) >= 1
        for name, other in (("du", "rublten"), ("dv", "rvblten"), ("dtheta", "rthblten"),
                            ("dqv", "rqvblten"), ("exch_h", "exch_h"), ("hpbl", "hpbl")):
            a, b = np.asarray(got[name]), np.asarray(want[other])
            scale = max(float(np.nanmax(np.abs(b))), 1e-30)
            np.testing.assert_allclose(a, b, rtol=0, atol=2e-4 * scale, err_msg=f"{name} {rec['family']}")
