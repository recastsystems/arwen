"""Whole-card inventory for mapped, offline NSSL LES children.

The LES driver has no MYNN workspace to lend. It retains a separate
composition target, does three-dimensional diffusion and, for km_opt=2,
advects prognostic TKE separately from moisture. Keep the generic
inventory intact for tiled execution and for every unqualified run.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import os

from gpuwm.core.child_memory import (
    ChildWorkspaceEstimate, _MIB, _POOL_BIN, _forcing, _outside_pool, _radiation, _up,
)


@dataclass(frozen=True, kw_only=True)
class LesChildWorkspaceEstimate(ChildWorkspaceEstimate):
    """The named pool terms are bytes, including the CuPy size quantum."""

    restored_zero_bytes: int
    atmosphere_bytes: int
    surface_output_bytes: int
    tke_work_bytes: int
    alias_bytes: int

    @property
    def construction_peak_bytes(self):
        """The most the card holds while the nest is built, before its first step.

        Read on an RTX 5080 every 20 ms: 5,820 MiB for 340 x 340 x 64 with its fields on the card, in 6 windows and in 4,
        268 of them this program's CUDA context. The parts named here come to 5,528 and 32 MiB more are kept, which holds
        the build without that context; whoever weighs it against free memory adds it (prepared_tile_memory._model).
        """
        return self.initialization + self.reserve + self.non_pool_device_bytes + 32 * _MIB

    @property
    def envelope_basis(self):
        return ("Offline NSSL LES with RUC and paired RTE. Charge separate "
                "RUC storage, the three-dimensional closure, unshared "
                "arrays during a restart and the largest live phase.")


def _diagnostic_storm(cfg):
    """An NSSL storm nest with prescribed (0) or predicted (-1) droplets: both keep the same sixteen fields."""
    from gpuwm.core import arwen_plus, les_fast

    return (cfg.mp_physics == 18 and cfg.nssl_ccn_on in (-1, 0)
            # The price was measured between these sizes. Any other nest keeps the general one.
            and min(cfg.nx, cfg.ny) >= 144 and max(cfg.nx, cfg.ny) <= 460
            and cfg.nssl_cccn == 0.5e9 and les_fast._storm_nest(cfg)
            and arwen_plus.les_child(cfg))


def _census_card(profile):
    from gpuwm.core.child_price_terms import price_checked

    return (price_checked(profile.compile_platform, "les_pool")
            and profile.multiprocessor_count == 70
            and profile.max_threads_per_multiprocessor == 1536
            and profile.default_stack_limit_bytes == 1024)


def _supported(cfg, estimate, profile):
    from gpuwm.config import DEFAULT_COLUMN_CHUNK, radiation_scheme_ids
    from gpuwm.core import nssl2_contract, nssl2_shape, regional_speed, rrtmg_fast
    from gpuwm.core.child_price_terms import price_checked

    storm = _diagnostic_storm(cfg)
    if profile is None or profile.backend != "cuda":
        return False
    # The arrays of a nest are the same on every card. Only the stack
    # follows the processors, and _outside_pool charges it for each card.
    # The older kinds keep the one card their prices were read on.
    if (not _census_card(profile)
            and not (storm and price_checked(profile.compile_platform, "rte_levels"))
            or estimate.envelope_family != "linux" or len(estimate.domains) != 1
            or estimate.hydro_memory or estimate.retained_forcing_intervals != 1
            or estimate.uses_shared_scratch_arena or estimate.uses_shared_dycore_state_workspace
            or estimate.uses_legacy_radiation or estimate.column_workspace_bytes
            or estimate.column_chunk != DEFAULT_COLUMN_CHUNK
            or (not storm and ((cfg.nx, cfg.ny) != (450, 450) or cfg.nz not in (49, 80)))
            # Deeper and severe runs need independent admission measurements.
            or (not storm and (cfg.nz == 80 or cfg.enable_severe_diagnostics)
                and os.environ.get("GPUWM_LES_DEEP_PRICE") != "1")):
        return False
    if (not regional_speed.fast_defaults_active()
            or regional_speed._mode_now() != "fast" or regional_speed.wrf_exact_requested()
            or regional_speed._adjoint_attached() or not cfg.moist or not cfg.moist_cq
            or cfg.mp_physics != 18 or cfg.diff_opt != 2 or cfg.km_opt not in (2, 3)
            or not cfg.mix_isotropic or cfg.bl_pbl_physics or cfg.sf_sfclay_physics != 5
            or cfg.sf_surface_physics != 3 or cfg.num_soil_layers != 9
            or not cfg.specified or cfg.nested or cfg.open_x or cfg.open_y
            or not (cfg.use_theta_m or storm) or cfg.cu_physics or cfg.shcu_physics
            or cfg.dfi_opt or cfg.chem_sets or cfg.obs_nudge_opt or cfg.madwrf_opt
            or cfg.use_adaptive_time_step or (cfg.zadvect_implicit and not storm) or cfg.tracer_opt
            or cfg.moist_adv_opt != 1 or cfg.scalar_adv_opt != 1
            or cfg.v_sca_adv_order != cfg.v_mom_adv_order
            or cfg.v_mom_adv_order not in ((3, 5) if storm else (3,))
            or cfg.h_sca_adv_order != 5 or cfg.h_mom_adv_order != 5
            or cfg.bl_mynn_mixscalars or cfg.bl_mynn_tkeadvect
            or cfg.spec_zone != 1 or not (5 <= cfg.relax_zone <= 20 if storm else cfg.relax_zone == 6)
            or cfg.mix_full_fields or cfg.hmix_k_diag or cfg.m_opt or cfg.rk_ord != 3
            or cfg.sf_surface_mosaic or cfg.sf_urban_physics
            or cfg.ra_physics != 4 or cfg.ra_rrtmg_variant != "rte-rrtmgp"
            or not regional_speed.fast_libm_enabled("fast")
            or not regional_speed.phy_prep_reuse_enabled("fast")
            or not rrtmg_fast.enabled(rrtmgp=True)
            or radiation_scheme_ids(cfg) != (4, 4)
            or os.environ.get("GPUWM_RRTMGP_COLUMN_CHUNK", "").strip()
            or cfg.icloud != 1 or cfg.icloud_bl != 1 or cfg.use_mp_re != 1
            or cfg.aer_opt or cfg.aer_ra_feedback or cfg.oz_phys_2015 or cfg.cu_rad_feedback
            or cfg.slope_rad or cfg.gsd_diagnostics or (cfg.nwp_diagnostics and not storm)
            or cfg.wind_farm_scheme != "off" or cfg.bldt or cfg.tke_budget
            or cfg.tke_adv_opt != 1 or cfg.momentum_adv_opt != 1
            or getattr(cfg, "physics_order", "wrf") != "wrf"
            or any(getattr(cfg, k, 0) for k in (
                "ifire", "afwa_diag_opt", "lightning_option", "pbl3d_opt", "solar_diagnostics",
                "spp_pbl", "spp_lsm", "sst_update", "mosaic_lu", "mosaic_soil"))):
        return False
    return ((storm or nssl2_contract.resolve_nssl2_mode_for_config(cfg) == nssl2_contract.DEFAULT_MODE)
            and nssl2_shape.resolved_shapes(cfg.nssl_alphah, cfg.nssl_alphahl,
                                           cfg.nssl_icdx, cfg.nssl_icdxhl)
            == nssl2_shape.DEFAULT_SHAPES)


def _aliases(items):
    """Existing, shape-checked loans in step_scratch.borrow_step_scratch.

    No credit for optional early rebinding, a transient block, cached
    land storage, or structural-zero rejoining after a restore.
    """
    from gpuwm.core import step_scratch as step

    names = set(step._NSSL_TENDENCIES)
    for group in (step._SCALARS, step._MICROPHYSICS, step._OUTSIDE_RK):
        for slot, owner in group.items():
            if (not slot.startswith("hail_") and slot in items and owner in items
                    and items[slot].nbytes <= items[owner].nbytes):
                names.add(slot)
    return names


def estimate_les_workspace(exp, estimate, profile, *, top_pa, restoring=False):
    """Return None if the physics suite or a physical owner is absent."""
    from gpuwm.core import preflight, step_scratch
    from gpuwm.core.child_price_terms import launched_nssl
    from gpuwm.core.rrtmgp import FUSED_FAST_COLUMN_CHUNK, paired_radiation

    cfg = exp.domains[0].run
    if (top_pa is None or not 0 < top_pa <= 100000 or not _supported(cfg, estimate, profile)
            or not paired_radiation(cfg.nz, top_pa)):
        return None
    rows = estimate.domains[0].items
    items = {i.name: i for i in rows}
    x, y, z = cfg.nx, cfg.ny, cfg.nz
    n = x * y
    if (len(items) != len(rows) or n <= FUSED_FAST_COLUMN_CHUNK
            or not {"lbc_forcing_tables", "ruc/sfctmp_outputs",
                    "ruc/sfctmp_workspace", "nssl2_driver_state"}.issubset(items)
            or items["nssl2_driver_state"].shape != (16, z, y, x)
            or any(k not in items or items[k].shape != (z, y, x)
                   for k in step_scratch._NSSL_TENDENCIES)):
        return None

    plane, mass = _up(4 * n), _up(4 * n * z)
    u, v, face = _up(4 * z * y * (x + 1)), _up(4 * z * x * (y + 1)), _up(4 * (z + 1) * n)
    forcing, replaced = _forcing(cfg)
    tables = 2 * estimate.k_tables_bytes + estimate.physics_tables_bytes
    # The solver inventory may be packed or unpacked. Charge every
    # transport, stress and limiter slot it declares unless the runtime
    # assigns its physical storage elsewhere.
    storm = _diagnostic_storm(cfg)
    aliases = _aliases(items)
    held = build = tables + forcing
    air = mass + plane  # previous physics theta and current column mass
    surface = alias_bytes = 0
    for row in rows:
        key, size = row.name, _up(row.nbytes)
        if key in replaced:
            continue
        if row.category == "transient":
            if key == "ruc/sfctmp_outputs":
                surface += size
            elif not key.startswith("columns/"):
                air += size
            continue
        if row.category != "scratch" or key.startswith(("hail_", "nssl2_", "mp_", "refl_")):
            build += size
        if key in aliases:
            alias_bytes += size
        else:
            held += size

    # Preflight already charges the composed target plus one backing
    # per zero stack. A restore writes 5 PBL, 5 cumulus and 4 radiation
    # zero components independently. Allow them to stay split throughout.
    restored = 3 * min(u, v) + 8 * mass if restoring else 0
    held += restored
    # At construction even the original stacks may coexist with the
    # three five-field replacements and the first theta / reflectivity.
    build += 3 * (u + v + 3 * mass) + 2 * mass
    # Surface output and the next inactive PBL backing are not live at
    # RK. TKE update has two chm volumes and up to three ufunc results.
    tke = (5 * mass + 2 * plane) if cfg.km_opt == 2 else 0
    ordinary = held + max(air + surface + max(u, v), tke)
    solver = _radiation(cfg, top_pa)
    radiation = held + air + solver
    history = held + 3 * mass + 2 * plane
    checkpoint = held  # restart copies stream to the host
    reserve = _up(max(3 * max(face, u, v) + 2 * plane, 160 * _MIB), _POOL_BIN)

    margin = 0
    if storm:
        # Pad the short-lived severe planes and diagnostic copies.
        reserve += _up(128 * plane, _POOL_BIN)
        outside, margin = _outside_pool(exp, profile)
    else:
        frames = launched_nssl(preflight.kernel_local_frame_bytes(exp, profile=profile), (cfg,), profile)
        outside = _up(profile.cuda_context_bytes + profile.reservation_bytes(max(frames.values())), _MIB)
    adjusted = replace(estimate, history_snapshot_bytes=0, non_pool_device_bytes=outside)
    return LesChildWorkspaceEstimate(
        **vars(adjusted), initialization=build, ordinary=ordinary, radiation=radiation,
        history=history, checkpoint=checkpoint, reserve=reserve, shared_block_bytes=0,
        forcing_bytes=forcing, backing_bytes=held, solver_bytes=solver, toolchain_margin=margin,
        restored_zero_bytes=restored, atmosphere_bytes=air, surface_output_bytes=surface,
        tke_work_bytes=tke, alias_bytes=alias_bytes)
