"""GPUWM_RRTMG_FAST's 3.0.12 reach: RRTMGP's fast form (kernels/fast/rrtmgp_*.diff) is composed
by its define, never by fast libm.

THE BREAKAGE THIS PREVENTS
--------------------------
* A GPUWM_FWD_SPEED or GPUWM_REGIONAL_FAST_LIBM run getting new RRTMGP fluxes (that group leaves
  RRTMGP alone, tests/test_regional_fwd_speed.py), or a GPUWM_RRTMG_FAST run compiling RRTMGP's
  ordinary words under the fast key.
"""
from __future__ import annotations

from test_regional_fast_physics import FAST_MARKERS, _clear

from gpuwm.core import kernels, physics_fast
from gpuwm.core import regional_speed as rs


def test_rrtmgp_fast_form_follows_its_define_not_fast_libm(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    for unit in ("rrtmgp_rte", "rrtmgp_mcica"):
        assert unit not in rs.FAST_LIBM_MODULES
        assert physics_fast.FAST_UNITS[unit][1] == "rrtmg_fast"
        plain = kernels.module_source_int_defines(unit, (("RRTMGP_MAX_LAYERS", 50),))
        fast = physics_fast.unit_source(
            unit, (("RRTMGP_MAX_LAYERS", 50), ("RRTMGP_FAST_MATH", 1)))
        assert FAST_MARKERS[unit] not in plain and FAST_MARKERS[unit] in fast, unit


def test_rrtmgp_fused_table_cache_is_table_owned_and_counters_exist():
    from gpuwm.core import rrtmgp
    assert not hasattr(rrtmgp, "_FUSED_TABLE_CACHE")
    assert rrtmgp.FUSED_FAST_COLUMN_CHUNK == 50000
    rrtmgp.reset_fused_path_counters()
    c = rrtmgp.fused_path_counters()
    assert c["fused_lw_launches"] == 0 and c["fused_sw_launches"] == 0


def test_minor_stride_is_checked_within_each_gpoint():
    import numpy as np
    from gpuwm.core.rrtmgp import _pack_fused_minor

    # Empty, two terms, one term. The next row may restart at slot 0.
    offsets = np.array([0, 0, 2, 3])
    limits = np.zeros((3, 2), dtype=np.int32)

    def pack(seq, starts=(0, 16, 32)):
        return _pack_fused_minor(3, offsets, np.array(seq), np.array(starts), limits)

    words, regular = pack([1, 2, 0])
    assert regular and words.tolist() == [(1 << 16) | 17, (2 << 16) | 33, 2]
    assert not pack([2, 1, 0])[1]
    assert not pack([0, 2, 0], starts=(0, 8, 16))[1]
    assert not pack([1, 2, 0], starts=(0, 16, 33))[1]


def test_longwave_uses_regular_minor_maps_in_both_regions():
    from gpuwm.core.rrtmgp import _pack_fused_minor, load_gas_tables

    t = load_gas_tables("lw")
    for region in ("lower", "upper"):
        _, regular = _pack_fused_minor(
            t.ngpt, getattr(t, f"minor_gpt_start_{region}"),
            getattr(t, f"minor_gpt_list_{region}"),
            getattr(t, f"kminor_start_{region}"),
            getattr(t, f"minor_limits_gpt_{region}"))
        assert regular
