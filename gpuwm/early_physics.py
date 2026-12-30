"""CPU descriptions of selected windowed MP8 and MP18 physics compiler requests.

Emit only input to the regular compiler funnel. A prediction cannot satisfy
any request except by its complete, ordinary compiler and dependency key.
No device or NVRTC program is created here. Call in the forecast's settings
scope, with the admitted compute shape (halos included).
"""
from __future__ import annotations

import hashlib
import os


def cupy_options(options):
    """CuPy 14.3 NVRTC disk-cache route for plain RawModule requests."""
    from cupy._core import core
    from gpuwm import kernel_aot

    if (not kernel_aot.cupy_header_route()
            or not hasattr(core, "add_runtime_include_dirs")
            or not hasattr(core, "add_cupy_include_dirs")
            or os.environ.get("CUPY_CACHE_IN_MEMORY", "0") == "1"
            or os.environ.get("CUPY_CUDA_COMPILE_WITH_DEBUG", "0") == "1"
            or os.environ.get("CUPY_COMPILE_WITH_PTX", "0") == "1"):
        raise ValueError("unhandled CuPy compiler route")
    # Match _compile_with_cache_cuda's order, including CCCL at the front.
    options = tuple(core.add_runtime_include_dirs(tuple(options)))
    return tuple(core.add_cupy_include_dirs(options + ("-ftz=true",)))


def final_request(label, source, options, filename, route):
    """Return (label, source, options, filename, route) after loader transforms.

    Only non-Jitify, no-alias, disk-cache programs are supported. Direct
    callers supply their actual program name. CuPy's cache-derived name
    is normalized exactly as kernel_warm_pack.program_name normalizes it.
    """
    from gpuwm import fp32, kernel_plan, numerics

    source = fp32.source_for(source, options)
    options = numerics.effective_options(options)
    if route == "cupy":
        options = cupy_options(options)
        filename = "gpuwm-" + hashlib.sha256(source.encode()).hexdigest() + ".cu"
    elif route != "direct" or not filename:
        raise ValueError("expected a CuPy request or a named direct NVRTC program")
    options = kernel_plan._retain_subnormals(source, numerics.effective_options(options))
    return label, source, tuple(options), filename, route


def mynn_pieces(nz, ncol, *, pitched=False):
    """Distinct cold or replay piece sizes without resolving free device RAM."""
    from gpuwm.core import mynn_pbl_scratch as scratch

    # resolve_mynn_tile_column_chunk may query a device and memoize its
    # capacity. Here only read already-selected widths or the tile default.
    if (scratch._PRICING_RANK_CHUNK.get() is not None or scratch._PINNED is not None
            or scratch._PRICING_RESIDENT_CHUNK.get() is not None
            or scratch._PRICING_MEMORY.get() is not None or nz in scratch._RESOLVED):
        width = scratch.resolve_mynn_tile_column_chunk(nz)
    else:
        width = scratch.mynn_column_chunk_override() or scratch.MYNN_PBL_COLUMN_CHUNK_MINIMUM
    width = min(ncol, width)
    piece = scratch.mynn_column_pieces(ncol, width)
    if pitched:
        # mynn_pbl_runtime's split, warm wrf_461 walk.
        aligned = (piece + 31) // 32 * 32
        tail = ncol - ((ncol - 1) // piece) * aligned
        if aligned <= width and tail >= piece // 2:
            piece = aligned
    return tuple(dict.fromkeys((piece, ncol % piece or piece)))


def _mynn_unit(label, name, defines):
    from gpuwm.core import kernels, kernel_shape
    defines = kernel_shape.mynn_tier(name, defines)
    source = (kernels.module_source_int_defines(name, defines) if defines
              else kernels.module_source(name))
    return final_request(label, kernels._strict_words(name, source),
                         kernels.module_options(name), name + ".cu", "direct")


def _mynn(cfg, nz, ncol):
    from gpuwm.core import kernel_shape, mynn_pbl_gpu as pbl, mynn_pbl_v61
    from gpuwm.core import mynn_sfclay, mynn_w30, regional_speed
    if cfg.sf_sfclay_physics == 5 and cfg.mynn_sfclay_variant in mynn_sfclay.MYNN_SFCLAY_DEFINES:
        defines = mynn_sfclay.MYNN_SFCLAY_DEFINES[cfg.mynn_sfclay_variant]
        defines += kernel_shape.shape_defines(
            "mynn_surface", "mynn_surface_column", (1, 1, ncol))
        yield _mynn_unit("mynn_surface", "mynn_surface", defines)
    if (cfg.bl_pbl_physics != 5 or cfg.bl_mynn_version not in ("wrf_461", "gsd_41")
            or cfg.bl_mynn_mixscalars or mynn_w30.enabled()):
        return
    version = cfg.bl_mynn_version
    defines = pbl.mynn_pbl_defines(version)
    fix = mynn_pbl_v61.pbl_fixes_active(cfg)
    transport = defines
    if version == "gsd_41" and cfg.mynn_column_mass:
        transport += pbl.MYNN_COLUMN_MASS_DEFINE
    tendency_unit = "mynn_pbl_v61" if fix else "mynn_pbl"
    v61 = (("MYNN_FAST_MATH", 1),) if regional_speed.fast_libm_enabled() else ()
    tendencies = v61 if fix else transport
    if cfg.mynn_fill_heat_once:
        tendencies += pbl.MYNN_FILL_HEAT_ONCE_DEFINE

    def shaped(pitched):
        pitch = (("MYNN_PITCHED", 1),) if pitched else ()
        phase = "replay" if pitched else "initial"
        for width in mynn_pieces(nz, ncol, pitched=pitched):
            shape = (nz, 1, width)
            dmp = transport + pitch + kernel_shape.shape_defines(
                "mynn_pbl", "mynn_dmp_mf_columns", shape)
            tend = tendencies + pitch + kernel_shape.shape_defines(
                tendency_unit, "mynn_tendencies_columns", shape)
            yield _mynn_unit(f"mynn_dmp_{phase}_{width}", "mynn_pbl", dmp)
            yield _mynn_unit(f"mynn_tend_{phase}_{width}", tendency_unit, tend)

    if fix:
        yield _mynn_unit("mynn_v61", "mynn_pbl_v61", v61)
    yield from shaped(False)
    # mynn_pbl_runtime.walk also calls the unqualified wrapper directly.
    yield _mynn_unit("mynn_wrapper", "mynn_pbl", ())
    # The exchange symbol uses the WRF unit even in a split GSD driver.
    yield _mynn_unit("mynn_exchange", "mynn_pbl", pbl.mynn_pbl_defines("wrf_461"))
    if version == "gsd_41":
        yield _mynn_unit("mynn_gsd41", "mynn_pbl", defines)
        if ("ARWEN_PLUS_MYNN", 1) in defines and not getattr(cfg, "spp_pbl", 0):
            # The warm fused tendencies kernel has no shape argument.
            yield _mynn_unit("mynn_gsd41_tendencies_fast", "mynn_pbl", tendencies)
    if cfg.mynn_boulac_down_sign:
        yield _mynn_unit("mynn_length", "mynn_pbl", defines + pbl.MYNN_BOULAC_DOWN_SIGN_DEFINE)
    if version == "gsd_41" and transport != defines:
        yield _mynn_unit("mynn_mass", "mynn_pbl", transport)
    if (version == "wrf_461" and nz * ncol >= 65536 and not cfg.bl_mynn_tkeadvect
            and not cfg.scalar_pblmix and not getattr(cfg, "spp_pbl", 0)
            and regional_speed.fast_libm_enabled()):
        from gpuwm.core import arwen_plus, physics_graph, joined_planes
        if (arwen_plus._word("ARWEN_PLUS") is not False
                and arwen_plus._word("ARWEN_PLUS_MYNN") is not False
                and joined_planes.allowed() and physics_graph.graphs_allowed()):
            yield _mynn_unit("mynn_pitched", "mynn_pbl",
                             defines + (("MYNN_PITCHED", 1),))
            yield from shaped(True)


def _radiation(experiment, cfg, nz):
    from gpuwm.config import radiation_scheme_ids
    from gpuwm.core import physics_fast, rrtmg_fast, rrtmgp
    if cfg.ra_rrtmg_variant != "rte-rrtmgp" or not rrtmg_fast.enabled(rrtmgp=True):
        return
    levels = rrtmgp.rrtmgp_above_model_layer_counts(experiment.vertical.p_top)
    for band, scheme, count in zip(("lw", "sw"), radiation_scheme_ids(cfg), levels):
        if scheme != 4:
            continue
        layers = nz + count
        # The regular LW specialization also depends on the actual gas
        # tables and card. Never inspect them or assume its predicate here.
        if band == "lw" and layers in (62, 64):
            continue
        # A deeper column takes the ordinary unit, which the kernel pre-warm holds.
        if not rrtmgp.paired_solver_fits(layers):
            continue
        defines = (("RRTMGP_MAX_LAYERS", layers), ("RRTMGP_FAST_MATH", 1))
        yield final_request("rrtmgp_" + band, physics_fast.unit_source("rrtmgp_rte", defines),
                            physics_fast._options("rrtmgp_rte"), None, "cupy")


def _ruc(cfg):
    from gpuwm.config import soil_layer_count
    from gpuwm.core import arwen_plus, regional_speed, ruc_tier
    if cfg.sf_surface_physics != 3 or getattr(cfg, "spp_lsm", 0):
        return
    options = ("-std=c++17",)
    if arwen_plus.on("ARWEN_PLUS_LAND"):
        options += ("--maxrregcount=128",)
    with (ruc_tier.ruc_snow_closure_scope(cfg.ruc_snow_closure or ruc_tier.ruc_snow_closure_active()),
          ruc_tier.ruc_hail_melt_scope(cfg.ruc_hail_melt or ruc_tier.ruc_hail_melt_active())):
        source = ruc_tier.ruc_fused_source(
            soil_layer_count(cfg), soilprop=cfg.ruc_soilprop, snow=cfg.ruc_snow,
            fast_libm=regional_speed.fast_libm_enabled())
    yield final_request("ruc_fused", source, options, None, "cupy")


def _thompson(cfg):
    from gpuwm import fp32
    from gpuwm.core import kernels, thompson_f32, thompson_fast_pow as powers
    if not powers.reads(cfg) or not powers.enabled() or not thompson_f32.enabled():
        return
    unit = powers.F32_UNIT
    source = powers.unit_source(unit)
    source = thompson_f32._moist_entry(fp32.source_for(source, powers.OPTIONS))
    yield final_request(unit, source, powers.OPTIONS, unit + ".cu", "direct")
    if cfg.use_theta_m:
        source = kernels.module_source_int_defines("thompson", (("GPUWM_USE_THETA_M", 1),))
        yield final_request("thompson_theta_m", kernels._strict_words("thompson", source),
                            ("-std=c++17",), None, "cupy")


def requests(experiment, cfg, shape):
    """Forecast physics modules for one admitted (nz, ny, nx) tile.

    Unsupported configurations stay on the normal loader. The actual
    driver may additionally request variants only known at first use.
    """
    from gpuwm import hip_backend
    from gpuwm.core import regional_speed
    if (hip_backend.active() or not regional_speed.fast_defaults_active()
            or regional_speed.strict_requested()
            or regional_speed._adjoint_attached() or cfg.mp_physics not in (8, 18)
            or (cfg.mp_physics == 8 and cfg.thompson_version != "wrf_461")):
        return
    nz, ny, nx = map(int, shape)
    if nz != cfg.nz or min(nz, ny, nx) < 1 or (nz + 1) * (ny + 1) * (nx + 1) >= 2**31:
        return
    seen = set()
    local = ((_thompson, (cfg,)), (_ruc, (cfg,))) if cfg.mp_physics == 8 else ()
    for factory, args in (*local, (_radiation, (experiment, cfg, nz)),
                          (_mynn, (cfg, nz, ny * nx))):
        for request in factory(*args):
            _, source, options, filename, _ = request
            key = (filename, options, hashlib.sha256(source.encode()).digest())
            if key not in seen:
                seen.add(key)
                yield request
