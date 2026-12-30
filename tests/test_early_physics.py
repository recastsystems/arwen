"""CPU-only checks against the selectors used by the windowed forecast."""
from types import SimpleNamespace

import pytest

from gpuwm import early_physics as ep


def test_tile_width_uses_the_budget_without_probing_or_pinning(monkeypatch):
    from gpuwm.core import mynn_pbl_scratch as scratch

    monkeypatch.setattr(scratch, "_PINNED", None)
    monkeypatch.setattr(scratch, "_RESOLVED", {})
    monkeypatch.delenv(scratch.MYNN_PBL_COLUMN_CHUNK_ENV, raising=False)
    monkeypatch.setattr(scratch, "choose_mynn_column_chunk",
                        lambda *a, **kw: pytest.fail("preflight must not measure the card"))
    assert ep.mynn_pieces(49, 199 * 274) == (7790, 7786)
    assert ep.mynn_pieces(49, 199 * 274, pitched=True) == (7808, 7678)
    assert ep.mynn_pieces(49, 327 * 358) == (7805, 7796)
    assert ep.mynn_pieces(49, 327 * 358, pitched=True) == (7808, 7754)
    assert ep.mynn_pieces(49, 1234) == (1234,)
    monkeypatch.setenv(scratch.MYNN_PBL_COLUMN_CHUNK_ENV, "100")
    assert ep.mynn_pieces(49, 248, pitched=True) == (96, 56)
    assert ep.mynn_pieces(49, 735, pitched=True) == (96, 63)
    assert ep.mynn_pieces(49, 703, pitched=True) == (88, 87)
    monkeypatch.setattr(scratch, "_PINNED", 60)
    assert ep.mynn_pieces(49, 270) == (54,)
    assert not scratch._RESOLVED


@pytest.mark.parametrize("scheme", ["wrf_461", "gsd_41"])
@pytest.mark.parametrize("corrections", [False, True])
def test_mynn_matches_real_kernel_tiers(monkeypatch, scheme, corrections):
    from gpuwm.core import (arwen_plus, joined_planes, kernel_shape, mynn_pbl_gpu as pbl,
                            mynn_pbl_v61, mynn_sfclay, mynn_w30, physics_graph, regional_speed)

    def named(name, func, defines, shape=()):
        return name, tuple(defines) + kernel_shape.shape_defines(name, func, shape)

    def plain(name, func, shape=()):
        return named(name, func, (), shape)

    for mod in (pbl, mynn_sfclay):
        monkeypatch.setattr(mod, "get_kernel_int_defines", named)
        monkeypatch.setattr(mod, "get_kernel", plain)
    monkeypatch.setattr(arwen_plus, "on", lambda *a: True)
    monkeypatch.setattr(arwen_plus, "_word", lambda *a: True)
    monkeypatch.setattr(mynn_w30, "enabled", lambda: False)
    monkeypatch.setattr(physics_graph, "graphs_allowed", lambda: True)
    monkeypatch.setattr(joined_planes, "allowed", lambda: True)
    monkeypatch.setattr(regional_speed, "fast_libm_enabled", lambda: True)
    monkeypatch.setattr(ep, "_mynn_unit", lambda label, name, d: (label, (name, d)))

    cfg = SimpleNamespace(
        sf_sfclay_physics=5, mynn_sfclay_variant="gsl_wrf39" if corrections else "wrf_461",
        bl_pbl_physics=5, bl_mynn_version=scheme, bl_mynn_mixscalars=0,
        mynn_fixes_v61=corrections, mynn_boulac_down_sign=corrections,
        mynn_column_mass=corrections, mynn_fill_heat_once=corrections,
        scalar_pblmix=0, bl_mynn_tkeadvect=False)
    nz, n = 49, 199 * 274
    actual = dict(ep._mynn(cfg, nz, n))
    assert actual["mynn_surface"] == mynn_sfclay.mynn_surface_kernel(
        cfg.mynn_sfclay_variant, (1, 1, n))
    assert actual["mynn_exchange"] == pbl.mynn_pbl_kernel(
        "mynn_driver_exchange_columns", "wrf_461")
    fix = mynn_pbl_v61.pbl_fixes_active(cfg)
    if fix:
        assert actual["mynn_v61"] == pbl.mynn_pbl_kernel(
            "mynn_pblh_scale_columns", scheme, mynn_fixes_v61=True)
    if corrections:
        assert actual["mynn_length"] == pbl.mynn_pbl_kernel(
            "mynn_mixlength_default_columns", scheme, mynn_boulac_down_sign=True)
    mass = scheme == "gsd_41" and corrections
    if scheme == "gsd_41":
        assert actual["mynn_gsd41_tendencies_fast"] == pbl.mynn_pbl_kernel(
            "mynn_gsd41_tendencies_fast", scheme,
            mynn_column_mass=mass, mynn_fill_heat_once=corrections)
    assert ("mynn_pitched" in actual) == (scheme == "wrf_461")
    for pitched in ((False, True) if scheme == "wrf_461" else (False,)):
        for width in ep.mynn_pieces(nz, n, pitched=pitched):
            tag = ("replay" if pitched else "initial") + "_" + str(width)
            shape = (nz, 1, width)
            options = dict(mynn_column_mass=mass, _output_pitch=n if pitched else 0)
            assert actual["mynn_dmp_" + tag] == pbl.mynn_pbl_kernel(
                "mynn_dmp_mf_columns", scheme, shape, **options)
            assert actual["mynn_tend_" + tag] == pbl.mynn_pbl_kernel(
                "mynn_tendencies_columns", scheme, shape, mynn_fixes_v61=fix,
                mynn_fill_heat_once=corrections, **options)


def test_rrtmgp_reads_combined_selection_and_layer_counts(monkeypatch):
    from gpuwm.core import physics_fast, rrtmg_fast

    monkeypatch.setattr(rrtmg_fast, "enabled", lambda **kw: True)
    monkeypatch.setattr(physics_fast, "unit_source", lambda name, defines: (name, defines))
    monkeypatch.setattr(ep, "final_request", lambda label, source, *a: (label, source))
    exp = SimpleNamespace(vertical=SimpleNamespace(p_top=10000.))
    cfg = SimpleNamespace(ra_rrtmg_variant="rte-rrtmgp",
                          ra_physics=4, ra_sw_physics=-1, ra_lw_physics=-1)
    both = dict(ep._radiation(exp, cfg, 49))
    assert both == {
        "rrtmgp_lw": ("rrtmgp_rte", (("RRTMGP_MAX_LAYERS", 74), ("RRTMGP_FAST_MATH", 1))),
        "rrtmgp_sw": ("rrtmgp_rte", (("RRTMGP_MAX_LAYERS", 50), ("RRTMGP_FAST_MATH", 1)))}
    cfg.ra_physics, cfg.ra_lw_physics, cfg.ra_sw_physics = 0, 4, 0
    assert dict(ep._radiation(exp, cfg, 49)) == {"rrtmgp_lw": both["rrtmgp_lw"]}
    assert not list(ep._radiation(exp, cfg, 39))


def test_cupy_header_order_and_program_name(monkeypatch):
    import hashlib
    cp = pytest.importorskip("cupy")
    from gpuwm import kernel_aot

    if not kernel_aot.cupy_header_route() or cp.cuda.runtime.is_hip:
        pytest.skip("comparison needs the CuPy grouped-header CUDA route")
    from cupy._core import core
    for key in ("CUPY_CUDA_COMPILE_WITH_DEBUG", "CUPY_CACHE_IN_MEMORY", "CUPY_COMPILE_WITH_PTX"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cp.cuda, "Device", lambda *a, **k: pytest.fail("device was consulted"))
    options = ("-std=c++17", "--maxrregcount=128")
    expected = core.add_cupy_include_dirs(tuple(core.add_runtime_include_dirs(options)) + ("-ftz=true",))
    assert ep.cupy_options(options) == tuple(expected)
    _, final, _, name, route = ep.final_request("raw", "extern int x;", options, None, "cupy")
    assert name == "gpuwm-" + hashlib.sha256(final.encode()).hexdigest() + ".cu"
    assert route == "cupy"
    assert ep.final_request("direct", "extern int x;", options, "test.cu", "direct")[3] == "test.cu"
    monkeypatch.setenv("CUPY_CACHE_IN_MEMORY", "1")
    with pytest.raises(ValueError):
        ep.cupy_options(options)


def test_no_speculative_work_on_protected_routes(monkeypatch):
    from gpuwm.core import regional_speed

    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: False)
    assert not list(ep.requests(None, None, None))
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "strict_requested", lambda: True)
    assert not list(ep.requests(None, None, None))
    monkeypatch.setattr(regional_speed, "strict_requested", lambda: False)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert not list(ep.requests(None, None, None))
