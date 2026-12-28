"""Physical inventory for the prepared Thompson / MYNN root, per stream."""
from __future__ import annotations

import os
from dataclasses import replace


def paired(model):
    """Use the two fused gas solves only for their guarded production path."""
    c = model.cfg
    if (c.mp_physics != 8 or c.nz != 49 or c.bl_pbl_physics != 5
            or c.bl_mynn_version != "gsd_41" or c.sf_sfclay_physics != 5
            or c.sf_surface_physics != 3 or c.num_soil_layers != 9
            or c.thompson_version != "wrf_461" or c.use_theta_m != 0
            or c.grid_id != 1 or not c.specified or c.nested or not c.moist
            or c.ra_rrtmg_variant != "rte-rrtmgp" or c.icloud != 1
            or c.cu_physics or c.shcu_physics or c.chem_sets or c.cu_rad_feedback
            or c.aer_ra_feedback or c.oz_phys_2015 or c.slope_rad or c.aer_opt
            or c.sf_urban_physics or c.sf_surface_mosaic or c.spp_lsm or c.ifire
            or c.dfi_opt or c.sst_update or not c.isfflx or c.bldt or c.bl_mynn_mixscalars
            or c.bl_mynn_tkeadvect or c.zadvect_implicit or c.use_adaptive_time_step
            or c.km_opt != 4 or c.diff_opt != 2 or c.physics_order != "wrf"
            or not c.moist_cq or (c.moist_adv_opt, c.scalar_adv_opt, c.momentum_adv_opt) != (1, 1, 1)
            or len(model.experiment.domains) != 1 or model.cam_ozone or model.follower_slots
            or getattr(model.options, "resident_snapshot_bytes", 0)
            or getattr(model.options, "store", None) != "host"
            or getattr(model.profile, "backend", None) != "cuda"
            or any(os.environ.get(k, "").strip() for k in (
                "GPUWM_RRTMGP_COLUMN_CHUNK", "GPUWM_MYNN_COLUMN_CHUNK",
                "GPUWM_MYNN_RADIATION_CLOUD"))):
        return False
    from gpuwm.config import DEFAULT_COLUMN_CHUNK, radiation_scheme_ids
    from gpuwm.core import preflight, regional_speed as speed, rrtmg_fast

    return (preflight.envelope_platform() == "linux"
            and model.experiment.column_chunk == DEFAULT_COLUMN_CHUNK
            and radiation_scheme_ids(c) == (4, 4)
            and speed.fast_defaults_active() and speed._mode_now() == "fast"
            and not speed.wrf_exact_requested() and not speed._adjoint_attached()
            and speed.fast_libm_enabled("fast") and rrtmg_fast.enabled(rrtmgp=True))


def adjust(model, domain, nx, ny, terms, *, sized):
    """Keep the packed column ledger, add only what the paired solve needs."""
    from gpuwm.core.child_memory import _radiation

    run = replace(model.cfg, nx=nx, ny=ny)
    columns = sum(i.nbytes for i in domain.items
                  if i.category == "transient" and i.name.startswith("columns/"))
    # The standalone fused path has no concentration loan with MP8.
    # Width is full for inputs and 50k for the successive LW and SW solves.
    peak = _radiation(run, model.experiment.vertical.p_top)
    terms["radiation_named_storage_bytes"] = max(0, peak - columns)
    items = {i.name: i for i in domain.items}
    lease, block = _lease(run, items)
    terms["lease_adjustment_bytes"] = -lease
    # The advection-only test step rejects a physics driver.
    terms["advection_adjustment_bytes"] = -sum(
        i.nbytes for i in domain.items if i.category == "scratch"
        and i.name in ("adv_ru", "adv_rv", "adv_rw"))
    terms["view_adjustment_bytes"] = -_views(items, sized)
    # Keep the geometry-free bound monotone through capacity thresholds.
    terms["block_adjustment_bytes"] = 0 if sized else -_offset_views(run, items, block)



def _lease(run, items):
    """Charge separate RUC driver storage but only one growing call block.

    Use the width selected for this buffer, never the full root's MYNN
    chunk. Both the persistent diagnostic output and one zero owner stay.
    RUC runs before MYNN on this stream. Allow a full growth quantum.
    """
    from gpuwm.core import mynn_pbl_scratch as mynn, ruc_memory as ruc
    from gpuwm.core.transient_block import GROW_QUANTUM

    zero = items.get(mynn.SLOT_ZERO_FACE)
    work = items.get("ruc/sfctmp_workspace")
    outputs = items.get("ruc/sfctmp_outputs")
    if zero is None or work is None or outputs is None:
        return 0, 0
    width, rem = divmod(zero.shape[0], run.nz + 1)
    if rem or not width:
        return 0, 0
    version = run.bl_mynn_version
    declared, held = mynn.mynn_pbl_borrowed_bytes(width, run.nz, bl_mynn_version=version)
    zeros = mynn.mynn_pbl_shared_zero_saving(width, run.nz, bl_mynn_version=version)
    n, soil = run.nx * run.ny, run.num_soil_layers
    _, words = ruc.sfctmp_scratch_layout(n, soil)
    surface = (4 * words + 511) // 512 * 512
    if (surface > work.nbytes or outputs.nbytes !=
            ruc.allocation_bytes(ruc.sfctmp_output_allocations(n, soil))):
        return 0, 0
    land = surface + outputs.nbytes
    block = max(land, held)
    return max(0, declared + zeros + land - block - GROW_QUANTUM), block


def _views(items, sized):
    """Fixed per-stream owners. MYNN, mixing, acoustic, scalar and MP order."""
    from gpuwm.core import step_scratch as step

    omit = {"pd_scale", "pd_divlow", "mp_thompson_frozen_reference_temperature",
            "mp_thompson_graupel_number_shadow"}
    if sized:
        # On a narrow window a horizontal flux outgrows a vertical face.
        # Do not introduce a capacity threshold in the binary search.
        omit.update(("pd_fxc", "pd_fyc"))
    owners = {**step._MIXING, **step._MICROPHYSICS, **step._SCALARS}
    saved = 0
    for name, owner in owners.items():
        if name not in omit and name in items and owner in items:
            src, dst = items[owner], items[name]
            if (src.category == dst.category == "scratch"
                    and src.dtype == dst.dtype == "float32"
                    and src.itemsize == dst.itemsize == 4 and src.nbytes >= dst.nbytes):
                saved += dst.nbytes
    return saved


def _offset_views(run, items, capacity):
    """Match the first ten fixed offsets of step_scratch._after_physics.

    bldt=0 on this route. RUC and MYNN both run before the first
    stage_fluxes and acoustic calls, after which the block is idle.
    Exclude optional land offsets and any space obtained by rounding up.
    """
    from gpuwm.core import step_scratch as step
    from gpuwm.core.transient_block import ALIGN

    x, y, z = run.nx, run.ny, run.nz
    words = x * y * z + max(x * y, y * z, x * z)
    pitch = (4 * words + ALIGN - 1) // ALIGN * ALIGN
    saved = 0
    for name, index in step._AFTER_PHYSICS.items():
        item = items.get(name)
        if (index < 10 and item is not None and item.category == "scratch"
                and item.dtype == "float32" and item.itemsize == 4
                and item.nbytes <= pitch and index * pitch + item.nbytes <= capacity):
            saved += item.nbytes
    return saved
