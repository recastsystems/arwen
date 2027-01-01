"""Device allocation inventory for a single, fast, offline child.

The general experiment prices named slots. Here several slots have the
same physical owner, and radiation is a succession of column batches.
This module reads the same manifests as the allocators. Unknown retained
items are charged, and an unsupported execution plan keeps the general
estimate. All sizes are bytes, including CUDA pool rounding.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
import os

from gpuwm.core.preflight import ExperimentMemoryEstimate

_MIB = 1 << 20
# Retained phase high waters are rounded outwards, separately from the
# driver's resident-thread reservation and the external desktop margin.
_POOL_BIN = 32 * _MIB
_OTHER_TOOLCHAIN_MARGIN = 256 * _MIB
# What a card holds beside the pool, its context and the largest stack: loaded
# modules and graphs. A card of 84 processors held 42 MiB (566 in all). On one
# of 70 the bound of the 5070 Ti census, 576 in all, leaves 107.
_LOADED_MODULES = 108 * _MIB
# The same for a nest with NSSL and MYNN, whose clock and boundary layer load more of them: 161 MiB at most.
_MYNN_NEST_MODULES = 200 * _MIB


def _up(size, unit=512):
    return -(-int(size) // unit) * unit


@dataclass(frozen=True, kw_only=True)
class ChildWorkspaceEstimate(ExperimentMemoryEstimate):
    """Whole-grid measurements and the terms of the offline admission."""

    offline_workspace = True
    initialization: int
    ordinary: int
    radiation: int
    history: int
    checkpoint: int
    reserve: int
    shared_block_bytes: int
    forcing_bytes: int
    backing_bytes: int
    solver_bytes: int
    toolchain_margin: int
    pbl_workspace_bytes: int = 0
    private_rate_bytes: int = 0
    shin_epilogue: tuple = ()
    shin_air_bytes: int = 0
    shin_nssl: tuple = ()
    shin_scalars: tuple = ()
    aerosol_layout: object | None = None
    mynn_layout: object | None = None
    whole_beside_bytes: int = 0

    @property
    def alloc_estimate_bytes(self):
        return max(self.initialization, self.ordinary, self.radiation,
                   self.history, self.checkpoint) + self.reserve

    @property
    def peak_envelope_bytes(self):
        return self.alloc_estimate_bytes + self.non_pool_device_bytes + self.whole_beside_bytes

    @property
    def envelope_basis(self):
        return ("Fast offline moist child. Count each physical "
                "allocation once and take the largest live phase, including "
                "pooled blocks, radiation columns, CUDA context and local memory.")

    def peak_envelope_terms(self):
        return (f"max(build {self.initialization}, step {self.ordinary}, "
                f"radiation {self.radiation}, history {self.history}, "
                f"checkpoint {self.checkpoint}) + allocator reserve {self.reserve} "
                f"+ outside pool {self.non_pool_device_bytes + self.whole_beside_bytes} "
                f"(includes platform allowance {self.toolchain_margin}) "
                f"= {self.peak_envelope_bytes} bytes")


def private_rate_bytes(cfg):
    """Two short staggered and five mass volumes beyond the two owners."""
    x, y, z = cfg.nx, cfg.ny, cfg.nz
    return 2 * _up(4 * z * (x * y + min(x, y))) + 5 * _up(4 * z * x * y)


def held_rate_shapes(nx, ny, nz):
    """Read-only zero components for the selected no-convection child."""
    for stack in ("cumulus_tendencies", "radiation_tendencies"):
        for name in ("ru", "rv", "rqv", "rqc", "rtheta"):
            if stack == "radiation_tendencies" and name == "rtheta":
                continue
            yield stack, name, (nz, ny + (name == "rv"), nx + (name == "ru"))


def rejoin_held_rates(driver, cfg, xp):
    """Recreate cold-start storage only after a second bitwise device check."""
    from tilestream.device_window import _rejoin_zeros
    if cfg.cu_physics or cfg.shcu_physics or not _shin_noah(cfg):
        return False
    members = tuple(held_rate_shapes(cfg.nx, cfg.ny, cfg.nz))
    for stack, name, shape in members:
        a = getattr(getattr(driver, stack), name, None)
        if (not isinstance(a, xp.ndarray) or a.shape != shape
                or a.dtype != xp.float32 or not a.flags.c_contiguous):
            return False
    # This helper rejects even a negative zero, treating the inputs as
    # uint32 words. Every later radiation call replaces its own stack.
    _rejoin_zeros(driver, cfg, xp)
    return all(xp.shares_memory(driver.cumulus_tendencies.ru,
                                getattr(getattr(driver, stack), name))
               for stack, name, _ in members)


def _shin_noah(cfg):
    """WRF 4.8 Shin-Hong, revised MM5 surface layer and four-layer Noah."""
    return (cfg.mp_physics == 18 and cfg.bl_pbl_physics == 11
            and cfg.shinhong_version in ("wrf_481", "wrf_480")
            and cfg.sf_sfclay_physics == 1 and cfg.sf_surface_physics == 2
            and cfg.num_soil_layers == 4 and cfg.sf_surface_mosaic in (0, 1)
            and not cfg.shinhong_scu_mixing and not cfg.fractional_seaice
            and not cfg.ua_phys and not cfg.kim_tofd and not cfg.grav_settling)


def _aerosol_supported(exp, estimate, profile, *, main=False):
    """Specified Thompson aerosol-aware child configurations."""
    from gpuwm.core import aerosol_resident
    from gpuwm.core import regional_speed
    from gpuwm.config import DEFAULT_COLUMN_CHUNK

    cfg = exp.domains[0].run
    from gpuwm.core.resident_workspace import _cumulus
    cumulus = main and _cumulus(cfg)
    if (profile is None or profile.backend != "cuda"
            or estimate.envelope_family != "linux"
            or len(estimate.domains) != 1 or estimate.hydro_memory
            or (not main and estimate.retained_forcing_intervals != 1)
            or estimate.uses_shared_scratch_arena
            or estimate.uses_shared_dycore_state_workspace
            or not estimate.uses_legacy_radiation
            or (estimate.column_workspace_bytes and not cumulus)
            or estimate.column_chunk != DEFAULT_COLUMN_CHUNK
            or not cfg.specified or cfg.nested or cfg.dfi_opt or cfg.chem_sets
            or cfg.mp_physics != 28 or cfg.thompson_version != "wrf_39_noaa"
            or cfg.bl_pbl_physics != 5 or cfg.bl_mynn_version != "gsd_41"
            or cfg.sf_sfclay_physics != 5 or cfg.sf_surface_physics != 3
            or cfg.mynn_sfclay_variant != "gsl_wrf39" or cfg.scalar_pblmix != 1
            or cfg.bl_mynn_mixscalars or cfg.bl_mynn_tkeadvect
            or cfg.ra_physics or cfg.ra_lw_physics != 4 or cfg.ra_sw_physics != 4
            or cfg.ra_rrtmg_variant != "rrtmg_legacy"
            or (cfg.use_theta_m, cfg.diff_opt, cfg.km_opt) not in ((0, 2, 4), (1, 1, 4))
            or (not main and cfg.use_adaptive_time_step) or (cfg.cu_physics and not cumulus) or cfg.shcu_physics
            or cfg.obs_nudge_opt or not cfg.moist or not cfg.moist_cq
            or cfg.moist_adv_opt != 1 or cfg.scalar_adv_opt != 1 or cfg.momentum_adv_opt != 1
            or (cfg.h_sca_adv_order, cfg.h_mom_adv_order) != (5, 5)
            or (cfg.v_sca_adv_order, cfg.v_mom_adv_order) not in ((3, 3), (5, 5))
            or (cfg.v_sca_adv_order == 3 and not aerosol_resident.supported(cfg))
            or cfg.zadvect_implicit not in (0, 1) or cfg.zadvect_implicit_variant != "wrf_471"
            or not regional_speed.fast_defaults_active()
            or regional_speed._mode_now() != "fast"
            or regional_speed.wrf_exact_requested()
            or regional_speed._adjoint_attached()
            or not regional_speed.fast_libm_enabled("fast")
            or not regional_speed.phy_prep_reuse_enabled("fast")
            or (cfg.nz != 49 and not main) or (cfg.mix_full_fields and not main) or cfg.sf_urban_physics
            or cfg.num_soil_layers != 9 or cfg.sf_surface_mosaic
            or cfg.aer_opt not in (0, 3) or cfg.sf_lake_physics not in (0, 1)
            or cfg.aer_ra_feedback or cfg.oz_phys_2015 or cfg.cu_rad_feedback
            or cfg.slope_rad or cfg.gsd_diagnostics or cfg.hmix_k_diag
            or cfg.m_opt or getattr(cfg, "ifire", 0)
            or cfg.wind_farm_scheme != "off" or cfg.physics_order != "wrf"
            or (cfg.nz + 1) * (cfg.ny + 1) * (cfg.nx + 1) >= 2**30
            or any(os.environ.get(k, "").strip() for k in (
                "GPUWM_MYNN_COLUMN_CHUNK", "GPUWM_MYNN_RADIATION_CLOUD"))):
        return False
    return True


def _dry_main(cfg, main):
    """A main domain in the dry-theta form of the plan. A child keeps its own contract."""
    from gpuwm.core.resident_workspace import dry_form
    return bool(main and not cfg.use_theta_m and dry_form(cfg))


def listed_child(cfg):
    """A nest whose blocks are listed one by one here: a planned one, and NSSL with the MYNN of the HRRR recipes (gsd_41).

    THE BREAKAGE: only the MYNN of WRF 4.6.1 was listed. The NSSL suite that ``gpuwm domain`` writes has gsd_41, so its
    nests got the general price, which counts the borrowed arrays beside the blocks they lie in: 648 x 516 x 49 at 1 km
    was priced at 21.0 GiB on a card of 16 GB where it takes 11.0, and the size chosen for that card was 390 x 390.
    Between steps the run holds 9,148 MiB; this list says 9,146 (tests/test_child_prices_as_read.py).
    """
    from gpuwm.core import arwen_plus

    if arwen_plus.planned_child(cfg):
        return True
    if cfg.mp_physics != 18 or cfg.bl_pbl_physics != 5 or cfg.bl_mynn_version != "gsd_41":
        return False
    twin = replace(cfg, bl_mynn_version="wrf_461")
    if not arwen_plus.planned_child(twin):
        return False
    row = arwen_plus._child_set(twin)
    return row is not None and all(arwen_plus.holds(part, cfg) for part in row[0])


def _supported(exp, estimate, profile, *, main=False):
    from gpuwm.config import DEFAULT_COLUMN_CHUNK, radiation_scheme_ids
    from gpuwm.core import arwen_plus, regional_speed, rrtmg_fast
    from gpuwm.core.physics_inventory import physics_reuses_pbl_composition
    from gpuwm.core.preflight import shinhong_column_workspace_bytes

    cfg = exp.domains[0].run
    if cfg.mp_physics == 28:
        return _aerosol_supported(exp, estimate, profile, main=main)
    shin = _shin_noah(cfg)
    dry = _dry_main(cfg, main)
    # The mapped child uses the scalar pack, fused relaxation and
    # coordinate diffusion. Other schemes retain the general inventory.
    if (profile is None or profile.backend != "cuda"
            or estimate.envelope_family != "linux"
            or len(estimate.domains) != 1 or estimate.hydro_memory
            or (not main and estimate.retained_forcing_intervals != 1)
            or estimate.uses_shared_scratch_arena
            or estimate.uses_shared_dycore_state_workspace
            or estimate.uses_legacy_radiation
            or estimate.column_workspace_bytes != (
                shinhong_column_workspace_bytes(exp, profile=profile) if shin else 0)
            or estimate.column_chunk != DEFAULT_COLUMN_CHUNK
            or not (dry or listed_child(cfg))
            or not regional_speed.fast_defaults_active()
            or regional_speed._mode_now() != "fast"
            or regional_speed.wrf_exact_requested()
            or regional_speed._adjoint_attached()
            or not regional_speed.fast_libm_enabled("fast")
            or not regional_speed.phy_prep_reuse_enabled("fast")
            or not (dry or arwen_plus.moist_part("ARWEN_PLUS_SCALARS", cfg))
            or not (dry or arwen_plus.moist_part("ARWEN_PLUS_MIXING", cfg))
            or not rrtmg_fast.enabled(rrtmgp=True)
            or radiation_scheme_ids(cfg) != (4, 4)
            or any(os.environ.get(k, "").strip() for k in (
                "GPUWM_RRTMGP_COLUMN_CHUNK", "GPUWM_MYNN_COLUMN_CHUNK",
                "GPUWM_MYNN_RADIATION_CLOUD"))):
        return False
    # These options add work arrays, keep an extra tendency stack alive,
    # change the radiation column layout, or select a different binding.
    if (cfg.momentum_adv_opt != 1 or cfg.mix_full_fields
            or cfg.sf_urban_physics
            or (not shin and (cfg.bl_pbl_physics != 5 or cfg.sf_sfclay_physics != 5
                              or cfg.sf_surface_physics != 3 or cfg.num_soil_layers != 9
                              or cfg.sf_surface_mosaic or cfg.bl_mynn_mixscalars
                              or cfg.bl_mynn_tkeadvect))
            or not physics_reuses_pbl_composition(cfg)
            or getattr(cfg, "physics_order", "wrf") != "wrf"
            or cfg.icloud != 1 or cfg.icloud_bl != 1 or cfg.use_mp_re != 1
            or cfg.aer_opt or cfg.aer_ra_feedback or cfg.oz_phys_2015 or cfg.cu_rad_feedback
            or cfg.slope_rad or cfg.gsd_diagnostics or cfg.hmix_k_diag
            or cfg.m_opt or getattr(cfg, "ifire", 0)
            or cfg.wind_farm_scheme != "off"
            or any(getattr(cfg, k, 0) for k in (
                "afwa_diag_opt", "lightning_option", "pbl3d_opt", "solar_diagnostics",
                "spp_pbl", "spp_lsm", "sst_update", "mosaic_lu", "mosaic_soil"))
            or (cfg.nz + 1) * cfg.ny * cfg.nx >= 2**31):
        return False
    if cfg.mp_physics == 18:
        from gpuwm.core import nssl2_contract, nssl2_shape
        from gpuwm.core.step_scratch import fixed_ccn_workspace
        if fixed_ccn_workspace(cfg) is not None:
            return True
        return (nssl2_contract.resolve_nssl2_mode_for_config(cfg) == nssl2_contract.DEFAULT_MODE
                and nssl2_shape.resolved_shapes(cfg.nssl_alphah, cfg.nssl_alphahl,
                                               cfg.nssl_icdx, cfg.nssl_icdxhl)
                == nssl2_shape.DEFAULT_SHAPES)
    return cfg.mp_physics == 8 and cfg.thompson_version == "wrf_461"


def child_side_words(cfg):
    """Value and tendency for one W/E and one S/N side, staggered."""
    from gpuwm.core import preflight
    dims = [preflight._kind_dims(k, cfg.nz, cfg.ny, cfg.nx)
            for k in preflight.nest_field_kinds(cfg)]
    scale = 2 * cfg.spec_bdy_width
    return (scale * sum(z * y for z, y, x in dims),
            scale * sum(z * x for z, y, x in dims))


def child_forcing_words(cfg):
    """Four sides, value and tendency, for ALL transported child species."""
    return 2 * sum(child_side_words(cfg))


def _forcing(cfg):
    from gpuwm.ingest.lateral_outflow import storage_shapes
    words = child_forcing_words(cfg)
    outflow = storage_shapes(cfg, words)
    return (_up(4 * words) + sum(_up(4 * prod(s)) for s in outflow.values()),
            {"lbc_forcing_tables", *outflow})


def _shared_block(cfg, items):
    from gpuwm.core import mynn_pbl_scratch as mynn, ruc_memory as ruc
    from gpuwm.core.transient_block import GROW_QUANTUM

    # Recover the exact width chosen by the target-card inventory. A
    # second device probe here could choose the host's width instead.
    width = items[mynn.SLOT_ZERO_FACE].shape[0] // (cfg.nz + 1)
    shapes = mynn.mynn_pbl_scratch_shapes(width, cfg.nz, bl_mynn_version=cfg.bl_mynn_version)
    _, turbulence = mynn.mynn_pbl_borrowed_bytes(
        width, cfg.nz, bl_mynn_version=cfg.bl_mynn_version)
    # RUC's integer flags, pointers and live mask remain private. Only
    # the named scratch slab and outputs share the block with MYNN.
    _, words = ruc.sfctmp_scratch_layout(cfg.nx * cfg.ny, cfg.num_soil_layers)
    scratch = _up(4 * words)
    land = scratch + items["ruc/sfctmp_outputs"].nbytes
    return (_up(max(land, turbulence), GROW_QUANTUM), scratch,
            set(shapes) - {mynn.SLOT_ZERO_FACE})


def _loans(cfg, items, block, pitch):
    """Mirror the capacity and lifetime tests in step_scratch.py."""
    from gpuwm.core import step_scratch as step
    from gpuwm.core.transient_block import ALIGN

    def fits(slot, owner):
        return (slot in items and owner in items
                and items[slot].nbytes <= items[owner].nbytes)

    # The early view binding succeeds as a unit. HAILCAST's fixed-width
    # workspace, for example, can veto it on a small horizontal grid.
    nssl = cfg.mp_physics == 18
    # prepare_resident_nssl only pre-binds the MYNN/RUC driver.
    bound = nssl and cfg.bl_pbl_physics == 5 and all(
        name not in items or fits(name, owner)
        for group in step._RESIDENT_PHASES for name, owner in group.items())
    aliases = {name for group in (step._SCALARS, step._MICROPHYSICS)
               for name, owner in group.items() if fits(name, owner)}
    if nssl:
        aliases.update(step._NSSL_TENDENCIES)
        aliases.update(step._NSSL_PBL)
        aliases.update(name for name, owner in step._OUTSIDE_RK.items()
                       if fits(name, owner) and (bound or not name.startswith("hail_")))
    else:
        aliases.update(name for name, owner in step._MIXING.items() if fits(name, owner))
        # The analysis reflectivity call precedes allocation of smag_rqs.
        aliases.discard("mp_thompson_graupel_number_shadow")
    if cfg.bl_pbl_physics == 11:
        # Coordinate theta mixing takes pd_scale before the first
        # acoustic coefficients. The fused step may skip th_pp_old.
        aliases.difference_update(("pd_scale", "pd_divlow"))
    if bound:
        for group in step._RESIDENT_PHASES:
            aliases.update(group)
        aliases.add("hail_zero")
    # These are actual 50-plane offsets in the 223-plane RUC allocation.
    # Other vertical grids do not get this credit.
    ruc_rows = (bound and cfg.nz == 49 and cfg.km_opt == 4 and cfg.diff_opt == 1
                and cfg.num_soil_layers == 9 and not cfg.m_opt and not cfg.hmix_k_diag)
    if ruc_rows:
        aliases.update(("smag_km", "smag_kh", "diff1_theta_work",
                        "moist_rq_t", "pd_scale", "pd_divlow"))
    plane = 4 * cfg.ny * cfg.nx
    for name, index in step._AFTER_PHYSICS.items():
        if name not in items:
            continue
        size = items[name].nbytes
        if index * pitch + size <= block:
            aliases.add(name)
        elif ruc_rows and index in step._RUC_DRIVER_ROWS:
            row = step._RUC_DRIVER_ROWS[index]
            base = 123 if row >= 123 else 0
            stride = _up(50 * plane, ALIGN)
            start = _up(base * plane, ALIGN) + (stride if row != base else 0)
            if size <= stride and start + size <= (base + 100) * plane:
                aliases.add(name)
    return aliases, bound


def _radiation(cfg, top_pa, *, blocked=False, allow_loan=True):
    """Peak of the paired fast LW/SW solves, beyond the atmosphere.

    RRTMGPRadiation._blocked_call lends NSSL volumes 0:3 to the outputs,
    3:8 to one VMR cube, 8:15 to packed inputs and masks, 15 to surfaces.
    Each failed take allocates the *whole* request, leaving the cursor
    unchanged. Thompson has no concentration slab.
    """
    from gpuwm.core.rrtmgp import FUSED_FAST_COLUMN_CHUNK, rrtmgp_above_model_layer_counts

    n, nz = cfg.nx * cfg.ny, cfg.nz
    upper_lw, upper_sw = rrtmgp_above_model_layer_counts(top_pa)
    batch = min(n, FUSED_FAST_COLUMN_CHUNK)
    loan = allow_loan and cfg.mp_physics == 18 and n > batch
    width = batch if loan or blocked else n
    cursor = 0

    def take(words):
        nonlocal cursor
        if not loan or cursor + words > 7 * n * nz:
            return _up(4 * words)
        cursor = _up(cursor + words, 128)
        return 0

    def gas(layers):
        # 19 gases plus the dry column. The spectra use the same range.
        words = 20 * batch * layers
        return 0 if loan and words <= 5 * n * nz else _up(4 * words)

    # Pressure, p_interface, temperature, Exner, humidity, condensates,
    # effective radii and three MYNN inputs. Extra intermediate profiles
    # and paths are full-width on the non-blocked path.
    inputs = sum(take(width * (nz + (i == 1))) for i in range(15))
    mass = _up(4 * width * nz)
    face = _up(4 * width * (nz + 1))
    thermo = 2 * mass + face
    clouds = mass + 2 * _up(width * nz)  # cloud fraction and predicates
    radii_paths = (3 + 4) * mass
    surface = 2 * _up(16 * 4 * width) + 6 * _up(4 * width)
    common = inputs + thermo + clouds + radii_paths + surface

    # Four LW fluxes plus layer/face thermodynamics including both
    # FP64 temperature profiles, cloud paths and interpolation indices.
    lw = nz + upper_lw
    layer, edge = _up(4 * batch * lw), _up(4 * batch * (lw + 1))
    longwave = (2 * face + 15 * layer + 4 * edge + 4 * edge
                + gas(lw) + _up(4 * batch * 256) + take(8 * batch * lw))
    # The solar phase retains the model-level LW fluxes. Its layer
    # work includes compact daylit columns, masks and scatter outputs.
    sw = nz + upper_sw
    layer, edge = _up(4 * batch * sw), _up(4 * batch * (sw + 1))
    shortwave = (4 * face + 13 * layer + 2 * edge + 9 * edge
                 + gas(sw) + 2 * _up(4 * batch * 224) + layer + take(7 * batch * sw))
    # Preflight and extraction views survive the inner block.
    outputs = 0
    if loan or (blocked and n > batch):
        # _blocked_call also allocates one full plane per boundary
        # flux in the result dictionary. The batch-width planes above
        # are still live when these destinations are filled.
        from gpuwm.core.physics_inventory import RADIATION_BOUNDARY_FLUXES
        planes = 7 + len(RADIATION_BOUNDARY_FLUXES)
        # The 16th NSSL slab has one plane per model layer. The
        # allocator falls back to private planes after the last row.
        if loan:
            outputs = max(0, planes - nz) * _up(4 * n)
        else:
            outputs = 3 * _up(4 * n * nz) + planes * _up(4 * n)
    return common + max(longwave, shortwave) + 2 * _up(4 * batch * (lw + 1)) + outputs


def _outside_pool(exp, profile, *, main=False):
    """Use the actual launch tier, not the largest entry in a CUDA file."""
    from gpuwm.core import preflight
    from gpuwm.core.child_price_terms import (
        SHALLOW_NSSL_LEVELS, launched_nssl, paired_radiation_stack, price_checked, shallow_nssl_checked)

    cfg = exp.domains[0].run
    frames = preflight.kernel_local_frame_bytes(exp, profile=profile)
    if cfg.mp_physics == 28 and cfg.zadvect_implicit:
        # The three-RHS IEVA solve has four columns at the level
        # tier. Binary32 fits the ordinary two-double stack.
        from gpuwm import fp32
        if not fp32.takes("ieva_solve_s"):
            from gpuwm.core.ieva_constants import level_tier as ieva_level_tier
            frames = dict(frames, ieva=max(frames.get("ieva", 0), 32 * ieva_level_tier(cfg.nz)))
    shallow = (cfg.mp_physics == 18 and cfg.nz <= SHALLOW_NSSL_LEVELS
               and shallow_nssl_checked(profile))
    frames = launched_nssl(frames, (cfg,), profile)
    measured = (price_checked(profile.compile_platform, "child_pool")
                and profile.multiprocessor_count == 70
                and profile.max_threads_per_multiprocessor == 1536
                and profile.default_stack_limit_bytes == 1024
                and profile.bare_context_bytes is None)
    # A main domain and the card of the census keep the full column: their
    # prices were measured with it.
    radiation = None if main or measured else paired_radiation_stack(profile, cfg.nz)
    if radiation is not None and "rrtmgp_rte" in frames:
        frames = dict(frames, rrtmgp_rte=min(frames["rrtmgp_rte"], radiation))
    if measured and shallow and cfg.bl_pbl_physics == 5 and cfg.nz <= 49:
        # Context, loaded modules, graph and local high-water bound from
        # the 5070 Ti census for paired shallow radiation.
        return 576 * _MIB, 0
    if radiation is not None and price_checked(profile.compile_platform, "rte_levels"):
        margin = _LOADED_MODULES
    else:
        margin = 0 if measured else _OTHER_TOOLCHAIN_MARGIN
    outside = profile.cuda_context_bytes + profile.reservation_bytes(max(frames.values()))
    if cfg.cu_physics == 3:
        # The scheme's module brings its code, its stack and the heap a
        # deep column spills into (root_tile_price.card_terms).
        from gpuwm.core.gfl_lanes import SPILL_HEAP_BYTES, stack_bytes
        from gpuwm.core.root_tile_price import CODE_BYTES
        outside = (profile.cuda_context_bytes + profile.reservation_bytes(max(*frames.values(), stack_bytes(profile)))
                   + SPILL_HEAP_BYTES + CODE_BYTES)
    return _up(outside, _MIB) + margin, margin


def _whole_beside_the_pool(exp, profile, outside):
    """What a whole nest with NSSL and MYNN holds beside the pool above ``outside``, which its tiles were read with.

    THE BREAKAGE: nests of 390 x 390 to 759 x 606 points held 628 to 853 MiB there on a 5070 Ti, and 576 were charged: a
    nest of 700 x 630 lay 278 MiB above its price. The stack of the solver unit of 128 layers (264 MiB) is there from
    before the first step to the end, and the loaded modules take the rest. A card of 84 processors held 566 in all with
    the MYNN of WRF 4.6.1, so its price stays.
    """
    from gpuwm.core import preflight
    from gpuwm.core.child_price_terms import price_checked

    cfg = exp.domains[0].run
    if cfg.mp_physics != 18 or cfg.bl_pbl_physics != 5 or not (
            cfg.bl_mynn_version == "gsd_41"
            or price_checked(profile.compile_platform, "child_pool") and profile.multiprocessor_count == 70):
        return 0
    stack = preflight.kernel_local_frame_bytes(exp, profile=profile).get("rrtmgp_rte", 0)
    return max(0, _up(profile.cuda_context_bytes + profile.reservation_bytes(stack), _MIB) + _MYNN_NEST_MODULES - outside)


def cumulus_block_bytes(cfg, profile):
    """What the physics block of a whole main domain must hold for Grell-Freitas: its level fields and as many launch
    blocks a processor as the plan has room for, one at least (gpuwm.core.resident_main.LAUNCH_BLOCKS)."""
    from gpuwm.core.gfl_lanes import block_bytes
    from gpuwm.core.resident_main import LAUNCH_BLOCKS
    return block_bytes(cfg.nz, cfg.nx * cfg.ny, profile.multiprocessor_count, LAUNCH_BLOCKS.get())


def cumulus_phase_bytes(items, mass):
    """What cumulus holds beside the block, by the live blocks of a card: three outputs it keeps, four closed-column
    rates, six sums and copies of the rates, and the coupled tendencies that replace the held ones."""
    return 13 * mass + sum(_up(i.nbytes) for k, i in items.items() if k.startswith("cumulus_tendencies/"))


def _aerosol_workspace(exp, estimate, profile, top_pa, restoring, items, *, main=False):
    """Price both ordinary and packed child runs from their actual slot lists."""
    from gpuwm.core import mynn_pbl_scratch as mynn, rrtmg_legacy as legacy
    from gpuwm.core.transient_block import GROW_QUANTUM

    cfg = exp.domains[0].run
    x, y, z = cfg.nx, cfg.ny, cfg.nz
    n = x * y
    plane, mass = _up(4 * n), _up(4 * n * z)
    pitch = _up(4 * (n * z + max(n, x * z, y * z)))
    block, land_slab, shared = _shared_block(cfg, items)
    # MYNN exports the GSD diagnostics after returning the lease. The
    # zero inputs are persistent and never enter that lease.
    shared.difference_update(mynn.MYNN_PBL_CONSTANT_ZERO_SLOTS)
    shared.discard(mynn.SLOT_GSD41_DIAGNOSTICS)
    # A borrowing legacy call keeps one saturation width. Never charge
    # more borrowed space than all of the engine's workspace.
    take = legacy.legacy_borrowed_take_bytes(
        ncol=n, nz=z, p_top=top_pa, resident_threads=profile.resident_thread_capacity)
    radiation_work = _up(estimate.workspace_bytes)
    block = max(block, _up(min(take, radiation_work), GROW_QUANTUM))
    plan = None
    if main:
        # A main domain is priced here only with the plan. Its forcing is
        # the native tables, all retained intervals of them.
        from gpuwm.core import resident_workspace
        if cfg.cu_physics:
            block = max(block, _up(cumulus_block_bytes(cfg, profile), GROW_QUANTUM))
        plan = resident_workspace.layout(cfg, items, capacity=block)
        if plan is None:
            return None
        shared |= plan.released()
        replaced = {k for k in items if k == "lbc_forcing_tables" or k.startswith("lbc_outflow_")}
        forcing = sum(_up(items[k].nbytes) for k in replaced)
    else:
        forcing, replaced = _forcing(cfg)
    tables = estimate.physics_tables_bytes + estimate.k_tables_bytes
    held = block + forcing + tables - land_slab
    initial = forcing + tables
    air = pbl = drag = other = 0
    for name, item in items.items():
        if name in replaced or name in shared:
            continue
        size = _up(item.nbytes)
        if item.category == "transient":
            if name.startswith("atmosphere/"):
                air += size
            elif name == "mynn_scalar/local_diffusion_peak":
                pbl += size
            elif name.startswith("terrain_drag/"):
                drag += size
            elif name != "ruc/sfctmp_outputs":
                other += size
            continue
        if item.category != "scratch" and not name.startswith("ruc/"):
            initial += size
        # adv_* belong to standalone advection diagnostics. The
        # specified forward solver accumulates into ru_t, rv_t and rw_t.
        if name not in ("adv_ru", "adv_rv", "adv_rw"):
            held += size

    reserve = _up(max(3 * pitch + 2 * plane, 160 * _MIB), _POOL_BIN)
    # Four coupled scalar rates survive the PBL call. They are
    # already in the local diffusion peak during replacement.
    cumulus = cumulus_phase_bytes(items, mass) if plan is not None and cfg.cu_physics else 0
    if cumulus:
        # The pool keeps what cumulus made it grow to, in pieces of a level field at most. The next radiation call
        # finds no piece for its wider arrays and takes them on top. What the reserve has above its own rule is
        # there for arrays like these.
        wide = sum(b for b in legacy.legacy_wide_blocks(
            ncol=n, nz=z, p_top=top_pa, resident_threads=profile.resident_thread_capacity) if b > pitch)
        cumulus += max(0, wide - (reserve - _up(3 * pitch + 2 * plane, _POOL_BIN)))
    step = held + air + other + mass + plane + max(pbl, drag + 4 * mass, cumulus)
    radiation = held + air + other + 5 * mass + plane + radiation_work
    if plan is not None:
        # The block above holds a whole call, so the cloud slabs that
        # every window borrows from it are not charged a second time.
        fresh = legacy.legacy_fresh_call_bytes(
            ncol=n, nz=z, p_top=top_pa, resident_threads=profile.resident_thread_capacity,
            aer_opt=cfg.aer_opt, o3input=cfg.o3input, fast=None)
        radiation += min(0, _up(fresh) - radiation_work)
    history = held + 7 * mass + 2 * plane
    checkpoint = held + 4 * mass
    if restoring and not main:
        # A loaded checkpoint can split the two structural zero stacks.
        # The 5/3 plan can price all seven independent owners at
        # their exact shapes. There are no vertical-face rates.
        extra = private_rate_bytes(cfg) if cfg.v_sca_adv_order == 3 else 7 * pitch
        step += extra
        radiation += extra
        history += extra
        checkpoint += extra
    # A main domain that can start must be able to go on from a checkpoint,
    # so its load counts always. After it the first step joins those rates
    # again (gpuwm.core.resident_main.wrap).
    build = initial + (18 * pitch if restoring or main else 5 * pitch)
    outside, margin = _outside_pool(exp, profile)
    adjusted = replace(estimate, history_snapshot_bytes=0, non_pool_device_bytes=outside)
    return ChildWorkspaceEstimate(
        **vars(adjusted), initialization=build, ordinary=step, radiation=radiation,
        history=history, checkpoint=checkpoint, reserve=reserve,
        shared_block_bytes=block, forcing_bytes=forcing, backing_bytes=held,
        solver_bytes=radiation_work, toolchain_margin=margin,
        pbl_workspace_bytes=pbl, mynn_layout=plan)


def estimate_workspace(exp, estimate, profile, *, top_pa, restoring=False, main=False):
    """Price one fast domain, using the actual source tables on the root."""
    from gpuwm.core.mynn_pbl_scratch import SLOT_ZERO_FACE
    cfg = exp.domains[0].run
    if (top_pa is None or not 0 < top_pa <= 100000
            or not _supported(exp, estimate, profile, main=main)):
        return None
    from gpuwm.core.rrtmgp import paired_radiation
    if not paired_radiation(cfg.nz, top_pa):
        return None  # the radiation below is the paired solver's
    items = {i.name: i for i in estimate.domains[0].items}
    shin = _shin_noah(cfg)
    required = ({"shinhong_output/du", "shinhong_output/tke", "fields/tslb"}
                if shin else {"ruc/sfctmp_outputs", "ruc/sfctmp_workspace", SLOT_ZERO_FACE})
    if (len(items) != len(estimate.domains[0].items)
            or "lbc_forcing_tables" not in items or not required.issubset(items)):
        return None
    if cfg.mp_physics == 28:
        workspace = _aerosol_workspace(exp, estimate, profile, top_pa, restoring, items, main=main)
        if cfg.v_sca_adv_order == 3 and not main:
            from gpuwm.core import aerosol_resident
            return aerosol_resident.estimate(cfg, workspace, items)
        return workspace
    x, y, z = cfg.nx, cfg.ny, cfg.nz
    n = x * y
    plane, mass = _up(4 * n), _up(4 * n * z)
    pitch = _up(4 * (n * z + max(n, x * z, y * z)))
    if cfg.mp_physics == 18 and (
            "nssl2_driver_state" not in items
            or items["nssl2_driver_state"].shape != (16, z, y, x)):
        return None
    # Noah updates its own fields in place. No RUC or MYNN block
    # exists to lend space to _AFTER_PHYSICS or _RUC_DRIVER_ROWS.
    block, land_slab, shared = (0, 0, set()) if shin else _shared_block(cfg, items)
    plan = None
    if cfg.mp_physics == 8 or main:
        from gpuwm.core import resident_workspace
        plan = resident_workspace.layout(cfg, items)
        if plan is None:
            return None
        aliases, rebound = plan.released(), False
    else:
        aliases, rebound = _loans(cfg, items, block, pitch)
    if main:
        # Native forcing already includes all retained intervals and the
        # actual species. Charge the outflow arrays at construction too.
        replaced = {k for k in items if k == "lbc_forcing_tables"
                    or k.startswith("lbc_outflow_")}
        forcing = sum(_up(items[k].nbytes) for k in replaced)
    else:
        forcing, replaced = _forcing(cfg)
    # Advection-only diagnostic calls, the unfused LBC, ordinary PD and
    # diff6 work planes are alternatives to this mapped scalar ledger.
    omitted = {"adv_ru", "adv_rv", "adv_rw", "moist_pd_q0", "physics_prep_layer",
               "diff6_x", "diff6_y", "diff6_z", "diff6_m", "lbc_qv_held"}
    omitted.update(k for k in items if k.startswith("lbc_relax_"))
    dry = _dry_main(cfg, main)
    if dry:
        # The dry form does run the filter's rows, the physics profile's
        # layer weights and the ordinary relaxation. Where the plan lends
        # them they are released above; what it could not lend is held.
        omitted = {"adv_ru", "adv_rv", "adv_rw", "moist_pd_q0"}
        # MYNN hands the GSD diagnostics out after its lease has ended, and
        # its zero inputs are never part of that lease.
        from gpuwm.core import mynn_pbl_scratch as mynn
        shared = set(shared) - set(mynn.MYNN_PBL_CONSTANT_ZERO_SLOTS) - {mynn.SLOT_GSD41_DIAGNOSTICS}
    if shin:
        # dycore._theta_mixing_workspace uses pd_scale, counted above.
        omitted.add("diff1_theta_work")
        # The offline resident child discards DA's density and temperature
        # once the analysis frame has its own reflectivity. They are never
        # read by step diagnostics. Keep the analysis charge separately.
        omitted.update(("da_nssl_rho", "da_nssl_t"))
    # These are late bindings only. Charge the original arrays to
    # construction, and do not grant the MYNN/RUC early binding credits.
    from gpuwm.core.step_scratch import (
        shin_epilogue_layout, shin_nssl_layout, shin_scalar_layout)
    epilogue = shin_epilogue_layout(cfg, items) if shin else ()
    shin_nssl = shin_nssl_layout(items) if epilogue else ()
    scalars = shin_scalar_layout(cfg, items) if epilogue else ()
    omitted.update(slot for slot, _, _ in epilogue + shin_nssl + scalars)
    held = block + forcing - land_slab
    air = fresh = extra = shin_output = 0
    from gpuwm.core import output_diagnostics, level_output, hail
    eager = (set(output_diagnostics.scratch_shapes(cfg))
             | set(level_output.scratch_shapes(cfg)) | set(hail.scratch_shapes(cfg))
             | {"uh_spawn_window", "uh_follow_window", "mp_sr"})
    constructor = forcing
    for name, item in items.items():
        size = _up(item.nbytes)
        if name in replaced:
            continue
        if item.category == "transient":
            if name.startswith("atmosphere/"):
                air += size
            elif shin and name.startswith("shinhong_output/"):
                shin_output += size
            elif not name.startswith("columns/") and name != "ruc/sfctmp_outputs":
                extra += size
            continue
        if ((item.category in ("state", "physics", "diagnostic")
             and not name.startswith("ruc/"))
                or name in eager or name.startswith(("nssl2_", "mp_rain", "mp_hail",
                                                     "mp_graupel", "mp_snow"))):
            constructor += size
        if name not in omitted and name not in shared and name not in aliases:
            held += size
        if name.startswith("pbl_tendencies/"):
            fresh += size

    if dry:
        # The staggered rates are formed from a fresh pair of mass-grid
        # winds. Only the moist route lends the acoustic winds to them.
        fresh += 2 * mass
    # A restore writes every component of the two structural zero stacks
    # separately. The initializer can only rejoin these after restore.
    zeros = private_rate_bytes(cfg)
    # A verified child restart rejoins the inactive components after
    # upload. Unknown payloads still pay for all seven extra owners.
    # The build charge below always includes the full restore peak.
    private = zeros if not rebound and (not shin or restoring) else 0
    held += private
    # Fused gas tables are transposed copies beside the original tables.
    tables = 2 * estimate.k_tables_bytes + estimate.physics_tables_bytes
    if shin:
        from gpuwm.core import noah
        # Cached vegetation, soil and general coefficients plus DZS.
        # Bound both packaged tables at their maximum category counts.
        tables += sum(_up(4 * nwords) for nwords in (
            40 * len(noah.VEG_COLS), 19 * len(noah.SOIL_COLS),
            len(noah.GEN), noah.NUM_SOIL_LAYERS))
    held += tables
    # One previous physics theta and one current coupled column mass.
    atmosphere = air + mass + plane + extra
    rte = (_radiation(cfg, top_pa) if plan is None
           else resident_workspace.radiation_bytes(cfg, top_pa))
    column = _up(estimate.column_workspace_bytes)
    if shin:
        # The driver borrows planes 3:11 for the six rates and two
        # exchange coefficients. TKE, length and six surface outputs
        # still need storage. The workspace must fit in 11:16 in full.
        shin_output -= 8 * mass
        if column <= 5 * 4 * n * z:
            column = 0
        # The workspace dies before the staggered rates and the two
        # temporary mass-grid momenta are allocated.
        fresh = shin_output + max(column, fresh + 2 * mass)
    # The RK owners are charged in full for output and checkpoint.
    # During physics count only their padding beyond the atmosphere
    # views. The original atmosphere ledger already rounds each field.
    overlap = 0
    if epilogue:
        from gpuwm.core.step_scratch import shin_air_bytes
        overlap = shin_air_bytes(cfg, items, aliases)
    elif plan is not None:
        overlap = sum(_up(items[name].nbytes) for name, _, _ in plan.air)
    backing = held - overlap
    ordinary = backing + atmosphere + fresh
    radiation = backing + atmosphere + rte
    # Direct D2H keeps only the derived P, T, THM and two surface planes
    # on the card. The independent restart copy is entirely host storage.
    history = held + 3 * mass + 2 * plane
    checkpoint = held
    # During restore the original composed PBL rates remain reachable.
    # Three replacement stacks (six PBL, five radiation, five cumulus)
    # coexist apart from the two displaced radiation allocations.
    u = _up(4 * z * (x + 1) * y)
    v = _up(4 * z * x * (y + 1))
    restore = 3 * (u + v) + 10 * mass - max(u, v) - mass
    # Restart also restores the first-theta and reflectivity volumes.
    # A fresh RUC setup can upload eight surface planes at once.
    build = constructor + max(restore + 2 * mass, 8 * plane) + tables
    if plan is not None:
        # The late map follows frame zero. The constructor retains the
        # old named MP and hail buffers until binding has succeeded.
        build = max(build, constructor + 3 * mass + 2 * plane + tables)
    if shin:
        # Only cold starts emit frame zero. Both temporary DA volumes
        # coexist with its output, never with a restore's private rates.
        # offline_child_run binds the completed RK views before the
        # analysis frame. Constructor above still counts the originals.
        build = max(build, history - private + 2 * mass)
    # A reusable block must fit a single request. Allow the pool to
    # retain separated staggered slices and a pending history handoff.
    reserve = _up(max(3 * pitch + 2 * plane, 160 * _MIB), _POOL_BIN)
    if shin and column:
        # Coupling can split the released column allocation into pieces.
        # The next launch needs one contiguous workspace again. The
        # 699x630 pool retained 443 MiB over live, including 349 MiB
        # for this allocation. Keep two staggered slices beside it.
        reserve = max(reserve, _up(column + 2 * pitch + 2 * plane, _POOL_BIN))
    outside, margin = _outside_pool(exp, profile, main=main)
    # Generic preflight includes the column workspace in the outside
    # term. Here its lifetime is inside the PBL phase instead. Keep
    # that distinction in the fixed-floor diagnostics as well.
    adjusted = replace(estimate, history_snapshot_bytes=0, non_pool_device_bytes=outside,
                       column_workspace_bytes=0)
    if plan is not None and not main:
        # Report the same non-owning Thompson views as the general price.
        # Build the late binding table first, from the complete inventory.
        # The phase totals above already charge each owner exactly once.
        from gpuwm.core.child_price_terms import _thompson_views
        adjusted = _thompson_views(exp, cfg, adjusted)
    return ChildWorkspaceEstimate(
        **vars(adjusted), initialization=build, ordinary=ordinary, radiation=radiation,
        history=history, checkpoint=checkpoint, reserve=reserve,
        shared_block_bytes=block, forcing_bytes=forcing, backing_bytes=backing,
        solver_bytes=rte, toolchain_margin=margin,
        pbl_workspace_bytes=estimate.column_workspace_bytes, private_rate_bytes=private,
        shin_epilogue=epilogue, shin_air_bytes=overlap, shin_nssl=shin_nssl,
        shin_scalars=scalars, mynn_layout=plan, whole_beside_bytes=0 if main else _whole_beside_the_pool(exp, profile, outside))
