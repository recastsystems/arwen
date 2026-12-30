"""WRF surface feedback for the admitted Noah-MP option branches.

Native sources: WRF v4.6.1 Registry/registry.noahmp and
Registry/Registry.EM_COMMON; share/interp_fcn.F:1747-1906. The native
copy_fcnm/copy_fcni assignment copies a word; it does not average it.
"""
from __future__ import annotations


def selected_noahmp(cfg):
    from gpuwm.core.noahmp_surface_device import selected_options
    return (int(getattr(cfg, "sf_surface_physics", 0)) == 4
            and selected_options(cfg))


def feedback_fields(opt_run=3,opt_soil=1,dveg=4,soiltstep=0.0,opt_tdrn=0,noahmp_output=1,opt_irr=0,opt_crop=0):
    """The native-feedback subset of the fields the runtime allocates.

    TAUSS and RS have no native feedback flag. PGS, SMOISEQ, RECH and
    SMCWTD also have no feedback flag and must retain the parent's words.
    RUN5 only feeds back ZWT, terrain and the four geography fields; the
    other groundwater carriers have native restart/history flags only.
    """
    from gpuwm.core.noahmp_runtime import (
        NOAHMP_DIAGNOSTICS_2D, NOAHMP_STATE_2D,
        NOAHMP_STATE_SNOW_3D, NOAHMP_STATE_SNOWSOIL_3D)
    from gpuwm.core.noahmp_runtime import state_fields_2d,diagnostic_fields_2d
    from gpuwm.core.noahmp_soil_options import soil_input_shapes
    from gpuwm.core.noahmp_soil_cadence import shapes as cadence_shapes
    from gpuwm.core.noahmp_output import shapes as output_shapes
    from gpuwm.core.noahmp_irrigation_slab import MAPS,COUNTERS,ACCUMULATED
    from gpuwm.core.noahmp_groundwater_slab import CARRIERS as GW_CARRIERS
    groundwater_no_feedback = set(GW_CARRIERS) - {"zwtxy","ht","fdepthxy","eqzwt","rechclim","riverbedxy"} if int(opt_run)==5 else set()
    irrigation=(*MAPS,*COUNTERS,*ACCUMULATED) if int(opt_irr)>0 else ()
    return tuple(name for name in (
        *irrigation,
        *(("grainxy","gddxy","croptype","planting","harvest","season_gdd") if opt_crop else ()),
        *output_shapes(noahmp_output,(1,1)),
        *cadence_shapes(soiltstep,(1,1)),
        *soil_input_shapes(opt_soil,(1,1)),
        *state_fields_2d(opt_run,dveg,opt_tdrn,opt_irr,opt_crop), *diagnostic_fields_2d(dveg,opt_crop),
        *(("lfmassxy","rtmassxy","stmassxy","woodxy","stblcpxy","fastcpxy") if opt_crop and dveg not in (2,5,6) else ()),
        *NOAHMP_STATE_SNOW_3D, *NOAHMP_STATE_SNOWSOIL_3D,
        "isnowxy", "tslb", "smois", "sh2o", "snow", "snowh", "canwat",
        "tsk", "snowc", "acsnow", "acsnom") if not (int(opt_soil)==4 and name.endswith("_3d")) and name not in ("taussxy", "rs", "smcwtdxy", "rechxy", "smoiseq") and name not in groundwater_no_feedback)


def fields_fed_back(cfg):
    """:func:`feedback_fields` of one domain's Noah-MP options."""
    from gpuwm.core.noahmp_runoff_split import carrier_of
    return feedback_fields(carrier_of(cfg), getattr(cfg, "opt_soil", 1), getattr(cfg, "dveg", 4), getattr(cfg, "soiltstep", 0.0),
                           getattr(cfg, "opt_tdrn", 0), getattr(cfg, "noahmp_output", 1), getattr(cfg, "opt_irr", 0), getattr(cfg, "opt_crop", 0))


def default_feedback_operators(node):
    """``{field: operator}`` of Noah-MP's own Registry ``u`` rows, for a nest and its parent at the default options.

    Any other option takes :func:`feedback_selected_noahmp`, which writes the same rows.

    BREAKAGE IT PREVENTS: at the default options a two-way nest fed back SNOW, SNOWH and CANWAT, but not the snow
    layers (ISNOW, SNICE, SNLIQ, TSNO, ZSNSO) nor the canopy water they are the sum of.  The parent's snow then
    differed from the water in its own layers, and its next step stopped with "Water budget problem in NOAHMP LSM" as
    soon as the difference passed 0.1 mm; below that it went on with a snow cover that did not belong together.
    """
    pair = [getattr(getattr(domain, "cfg", None), "run", None) for domain in (node.parent, node)]
    if any(int(getattr(cfg, "sf_surface_physics", 0)) != 4 or selected_noahmp(cfg) for cfg in pair):
        return {}
    return {name: "ipick" if name == "isnowxy" else "pick" for name in fields_fed_back(pair[0])}


def feedback_selected_noahmp(node, reg, *, spec_zone, chunk_shape):
    """Commit bounded words into the canonical parent, including host stores.

    The option-off path returns before accessing a field or allocating an
    operand. One-way coupling returns in NestCoupler.feedback_commit.
    """
    import cupy as cp
    import numpy as np
    from gpuwm.core.nest_interp import feedback_parent_bounds
    from gpuwm.core.nest_operands import NestWindowSource

    parent = node.parent
    pcfg, ccfg = parent.cfg.run, node.cfg.run
    if not (selected_noahmp(pcfg) or selected_noahmp(ccfg)):
        return ()
    if any(int(getattr(cfg, "sf_surface_physics", 0)) != 4
           for cfg in (pcfg, ccfg)):
        raise NotImplementedError(
            "selected Noah-MP feedback requires Noah-MP on both domains")
    source, target = NestWindowSource(node.state), NestWindowSource(parent.state)
    # NestWindowSource resolves both owned and legacy published stores. A
    # resident domain has no store and reads its attached fields directly.
    snow_modes = tuple(int(getattr(cfg, "opt_alb", 2)) == 3 for cfg in (pcfg, ccfg))
    if any(snow_modes) and not all(snow_modes):
        raise ValueError("snow from papers requires opt_alb=3 on both feedback domains")
    names = fields_fed_back(pcfg)
    if all(snow_modes):
        names += ("taussxy", "snicar_statexy")  # effective radius is physical state for this option
        laps = tuple(int(getattr(cfg, "snicar_lap_opt", 0) or 0) > 0 for cfg in (pcfg, ccfg))
        if any(laps) and not all(laps):
            raise ValueError("snow particles (snicar_lap_opt) must be on for both feedback domains")
        if all(laps):
            names += ("snicar_lapxy",)
    # Zhang (2022) wetland store: carried state, fed back like the soil water
    # it partitions (a copied word, as copy_fcnm does), with its two
    # instantaneous diagnostics.  The static maps stay each domain's own
    # (FSATMX and WCAP are built for that domain's dx).
    wet_modes = tuple(int(getattr(cfg, "noahmp_wetland", 0)) != 0 for cfg in (pcfg, ccfg))
    if any(wet_modes) and not all(wet_modes):
        raise ValueError("noahmp_wetland must match on both feedback domains: the "
                         "parent cannot receive a wetland store it does not carry")
    if all(wet_modes):
        from gpuwm.core.noahmp_wetland import DIAGNOSTICS as WET_DIAGNOSTICS, STATE as WET_STATE
        names += (*WET_STATE, *WET_DIAGNOSTICS)
    # Validate the complete transaction before the first surface field write.
    for name in names:
        a, b = target.array(f"fields/{name}"), source.array(f"fields/{name}")
        if a is None or b is None:
            raise RuntimeError(f"Noah-MP nest feedback carrier missing: {name}")
        dtype = np.dtype(np.int32 if name in ("isnowxy","irnumsi","irnummi","irnumfi") else np.float32)
        if a.dtype != dtype or b.dtype != dtype or a.shape[:-2] != b.shape[:-2]:
            raise ValueError(f"Noah-MP nest feedback ABI differs: {name}")
    ilo, ihi, jlo, jhi = feedback_parent_bounds(reg, spec_zone=spec_zone)
    py, px = (max(1, int(chunk_shape[0]) // reg.nrj),
              max(1, int(chunk_shape[1]) // reg.nri))
    # These offsets are the native expressions, including ratios other than
    # three: odd offsets are ISTAG/JSTAG, not an assumed ratio//2.
    oy = (0 if reg.ystag else 1) if reg.nrj % 2 else reg.nrj // 2 - 1
    ox = (0 if reg.xstag else 1) if reg.nrj % 2 else reg.nri // 2 - 1
    for j in range(jlo, jhi + 1, py):
        for i in range(ilo, ihi + 1, px):
            je, ie = min(j + py, jhi + 1), min(i + px, ihi + 1)
            y0, x0 = ((j + 1 - reg.j_parent_start) * reg.nrj + oy,
                      (i + 1 - reg.i_parent_start) * reg.nri + ox)
            y1, x1 = y0 + (je - j - 1) * reg.nrj + 1, x0 + (ie - i - 1) * reg.nri + 1
            if min(y0, x0) < 0 or y1 > reg.nyc or x1 > reg.nxc:
                raise ValueError("Noah-MP feedback donor lies outside child")
            donor, window = (slice(y0, y1), slice(x0, x1)), (slice(j, je), slice(i, ie))
            for name in names:
                key = f"fields/{name}"
                block = source.device(key, donor)
                picked = cp.ascontiguousarray(block[..., ::reg.nrj, ::reg.nri])
                target.write(key, window, picked)
    return dict(fields=names, sync_bytes=(source.host_to_device_bytes
                + target.host_to_device_bytes + target.device_to_host_bytes))
