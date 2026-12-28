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

def test_tile_exchange_allocates_bounded_strips_and_restores_corners(monkeypatch):
    """Measure all three restore allocations against a global field, including both seams."""
    import sys
    from types import SimpleNamespace as NS
    import numpy as np

    from gpuwm.core import rrtmgp, ruc_fused
    from gpuwm.core.physics import RadiationResult

    nz, ny, nx = 5, 18, 24
    table = np.arange(nz * ny * nx, dtype=np.float32).reshape(nz, ny, nx)
    allocations = []
    solves = []
    waits = []
    event = object()

    def empty(shape, dtype):
        allocations.append((shape, dtype))
        return np.empty(shape, dtype)

    stream = NS(ptr=1, wait_event=waits.append, record=lambda: event)
    cuda = NS(runtime=NS(getDevice=lambda: 0), get_current_stream=lambda: stream)
    monkeypatch.setitem(sys.modules, "cupy", NS(cuda=cuda, empty=empty))
    monkeypatch.delenv("GPUWM_RRTMGP_COLUMN_CHUNK", raising=False)
    monkeypatch.setattr(rrtmgp, "_RAD_FRONTIER", NS(previous=None))
    scope = NS()
    monkeypatch.setattr(ruc_fused, "_TILE_SCOPE", scope)

    class Scheme:
        column_chunk = rrtmgp.FUSED_FAST_COLUMN_CHUNK
        longwave = True
        staged_solvers = False
        update_count = 0
        trace_vmr = {}
        latitude_deg = longitude_deg = None
        lw_tables, sw_tables, lw_cloud_tables, sw_cloud_tables = (object() for _ in range(4))

        def __call__(self, *, atmosphere, fields, state, cfg):
            a = atmosphere["pressure"]
            solves.append(a.size)
            return RadiationResult(a, a + 1, a[0], a[-1], cldfra=a + 2,
                                   flux_diagnostics={"test_flux": a[-1] + 3})

    scheme = Scheme()
    cfg = NS(mp_physics=18, bl_pbl_physics=5, icloud=1, icloud_bl=1,
             cu_physics=0, shcu_physics=0, cu_rad_feedback=0, aer_ra_feedback=0,
             oz_phys_2015=0, solar_generation=1)
    spec = NS(periodic_x=False, periodic_y=False, cny=12, cnx=12, nx=nx, ny=ny,
              tile_nx=8, tile_ny=9)
    state = NS(lateral_boundaries=NS(intervals=NS(_spec=spec)),
               physics=NS(call_counts={"radiation": 1}), p_top=5000., elapsed_seconds=60.)
    for i in range(6):
        spec.ty, spec.tx = divmod(i, 3)
        scope.key = (1, i)
        x = spec.ci0 = spec.tx * 6
        y = spec.cj0 = spec.ty * 6
        v = table[:, y:y+12, x:x+12]
        frame = (60, 1, v[0], v[0], True, 144)
        air = dict.fromkeys(("pressure", "p_interface", "temperature", "exner", "qv", "qc", "qi"), v)
        out = rrtmgp._tile_exchange(scheme, air, {}, state, cfg, frame)
        for actual, expected in ((out.rthratenlw, v), (out.rthratensw, v + 1),
                                 (out.swdown, v[0]), (out.glw, v[-1]), (out.cldfra, v + 2),
                                 (out.flux_diagnostics["test_flux"], v[-1] + 3)):
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        assert len(allocations) == 12 + (i + 1) * 6
    assert sum(solves) == table.size
    assert scheme.update_count == 6 and waits == [event] * 5
    assert rrtmgp._RAD_FRONTIER.previous is None
    strips = [(s, d) for s, d in allocations if s[-2:] != (12, 12)]
    assert len(strips) == 12
    assert sum(np.prod(s) * d.itemsize for s, d in strips) == (12 * 6 + 6 * nx) * (3 * nz + 3) * 4
    # An otherwise regular layout with excessive retained storage must decline
    # before touching a field, even on the first tile.
    scope.key = (2, 0)
    spec.tx = spec.ty = spec.ci0 = spec.cj0 = 0
    spec.nx, spec.ny, spec.cnx, spec.cny = 3000, 1700, 1200, 1000
    spec.tile_nx, spec.tile_ny = 1000, 850
    assert (1000 * 300 + 300 * 3000) * (3 * 49 + 24) * 4 > 44 * 2**20
    air = {"pressure": NS(shape=(49, 1000, 1200))}
    assert rrtmgp._tile_exchange(scheme, air, {}, state, cfg, (1, 1, None, None, True, 0)) is None
    assert len(allocations) == 48 and len(solves) == 6
