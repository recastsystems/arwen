"""Which carriers a split run's post-step seam exchange moves.

The seam exists so that, at the start of every step, each rank's halo holds
exactly what the neighbouring rank owns.  A carrier needs it only if some
rank could read a different value in its halo before writing it again.
These carriers can stay off the seam:

* :data:`OUTPUT_ONLY` -- running accumulators, diagnostics and history-only
  fields: each column's value is built from that column's own inputs and is
  read by history, checkpoints and the state digest, which all read a rank's
  OWNED interior.  A halo cell's copy is never read.
* :data:`STATIC` -- geography a rank gathers at build time and that changes, if
  ever, only by a column-local update from that column's own inputs (monthly
  vegetation, deep-soil temperature, an SST update table); the post-step seam
  copies its owner's identical value over it.  Two members are read in the
  halo and are safe only for that reason: ``scratch/diff1_theta_initial`` is
  WRF's T_INIT, the initial theta diff_opt = 1 diffusion reads through its
  stencil, halo included, and it never changes after initialization; and
  ``fields/mavail`` is rewritten every step by RUC, column-local, at the
  step's start, from that column's own soil state.  A writer that changed
  either from neighbouring columns would break this.
* :data:`PBL_DIAGNOSED` -- the boundary-layer height and its level index.  The
  next step reads ``fields/pblh`` in halo columns (the MYNN surface layer, SAS,
  Deng, CAM5, the fractional sea-ice path), so it is NOT output-only; it is
  safe off the seam because the PBL scheme writes both in every column of the
  window from fields the post-step seam made exact, and a column's value only
  ever comes from its own PBL call.  A writer of either after the dynamics,
  or a reader before a step's first PBL call, would break this.
* :data:`COLUMN_PHYSICS` -- MYNN closure, the surface layer over land and
  sea, RUC land, and RTE-RRTMGP surface fluxes and heating rates.  The first
  gather fills whole windows.  At the start of each step the state inputs
  are exact throughout the window, from the post-step seam or another whole
  window gather after a restart, nest feedback or a store write.  These
  schemes run over every column before the dynamics and read only that
  column.  From the first gather on, each halo column therefore writes the
  owner's words, including for values held until the next radiation call.
  The previous step's microphysics inputs (``driver/pending_rainbl`` and the
  ``fields/surface_*ncv`` amounts of rain, snow, graupel and hail) still cross
  the seam: they are written after the dynamics, where the halo is spent.
  A scheme writing any member from neighbouring columns, after the dynamics
  or only in owned columns would break this.
* :data:`REBUILT` -- diagnostics every rank rebuilds in every column of its
  window from the step's exchanged fields before anything reads them: the
  equation-of-state triple (p, al, alt) at the first RK stage, the time-t
  theta copy, the hydrostatic pressure and the PBL exchange coefficients.
  NOT in strict numerics: there WRF's first RK stage reads the p and al the
  previous step left (``gpuwm.core.dycore._wrf_reuse_diagnostics``), so they
  keep the seam.
* :data:`SHARED_ZERO` -- the radiation tendency components the driver keeps as
  one shared zero array (``shared_zero_components``).
* the cumulus tendencies when no cumulus scheme runs (``cu_physics = 0``: the
  driver never writes them), and the six PBL tendencies of :data:`PBL_EVERY_STEP`
  when the PBL runs every step (``bldt = 0``: the scheme rewrites them in every
  column before the dynamics reads them).

The sea-ice model's fields (``fields/ice_*``) keep the seam: they exist only
while that model runs, and then they are its prognostic state.
"""
from __future__ import annotations

from gpuwm.core.streaming import REFL_STORE_KEY

OUTPUT_ONLY = frozenset({
    "diag/cldfra", "diag/olr", "diag/rthraten",
    REFL_STORE_KEY,
    "scratch/mp_cloudnc", "scratch/mp_cloudncv",
    "scratch/mp_graupelnc", "scratch/mp_graupelncv",
    "scratch/mp_rainnc", "scratch/mp_rainncv",
    "scratch/mp_snownc", "scratch/mp_snowncv",
    "fields/refd_max",
    "fields/acgrdflx", "fields/achfx", "fields/aclhf",
    "fields/aclwdnb", "fields/aclwdnbc", "fields/aclwdnt", "fields/aclwdntc",
    "fields/aclwupb", "fields/aclwupbc", "fields/aclwupt", "fields/aclwuptc",
    "fields/acsnom", "fields/acsnow",
    "fields/acswdnb", "fields/acswdnbc", "fields/acswdnt", "fields/acswdntc",
    "fields/acswupb", "fields/acswupbc", "fields/acswupt", "fields/acswuptc",
    "fields/lwdnb", "fields/lwdnbc", "fields/lwdnt", "fields/lwdntc",
    "fields/lwupb", "fields/lwupbc", "fields/lwupt", "fields/lwuptc",
    "fields/swdnb", "fields/swdnbc", "fields/swdnt", "fields/swdntc",
    "fields/swupb", "fields/swupbc", "fields/swupt", "fields/swuptc",
    "fields/noahres", "fields/ebal", "fields/potevp",
    "fields/sfcrunoff", "fields/udrunoff",
    "fields/t2", "fields/th2", "fields/q2", "fields/u10", "fields/v10",
    "fields/regime",
})

STATIC = frozenset({
    "fields/isltyp", "fields/ivgtyp", "fields/lakemask", "fields/landmask",
    "fields/shdmax", "fields/shdmin", "fields/tmn", "fields/xland",
    "fields/albbck", "fields/embck", "fields/snoalb", "fields/vegfra",
    # Read in the halo; static after initialization (WRF's T_INIT).
    "scratch/diff1_theta_initial",
    # Rewritten every step by RUC, column-local, from its own column.
    "fields/mavail",
})

PBL_DIAGNOSED = frozenset({"fields/pblh", "fields/kpbl"})

#: Kept off the seam only with no sea-ice model and no ocean model: either may
#: change them, and neither is proven here.
STATIC_WITHOUT_OCEAN = frozenset({"fields/sst", "fields/xice", "fields/xicem"})

REBUILT = frozenset({
    "state/p", "state/al", "state/alt", "state/thp0",
    "fields/p_hyd", "fields/exch_h", "fields/exch_m", "acoustic/ww_pp",
})

SHARED_ZERO = frozenset({
    "driver/radiation_tendencies/ru", "driver/radiation_tendencies/rv",
    "driver/radiation_tendencies/rqv", "driver/radiation_tendencies/rqc",
})

CUMULUS_TENDENCIES = frozenset(
    f"driver/cumulus_tendencies/{c}" for c in ("ru", "rv", "rtheta", "rqv", "rqc"))

PBL_EVERY_STEP = frozenset(
    f"driver/pbl_tendencies/{c}" for c in ("ru", "rv", "rtheta", "rqv", "rqc", "rqi"))

COLUMN_PHYSICS = frozenset({
    "driver/rthratenlw", "driver/rthratensw",
    "fields/acrunoff", "fields/albbcksol", "fields/albedo", "fields/albsol",
    "fields/br", "fields/br_sea", "fields/canwat", "fields/cd", "fields/cd_sea",
    "fields/cda", "fields/cda_sea", "fields/ch", "fields/ch_sea", "fields/chklowq",
    "fields/chs", "fields/chs2", "fields/chs2_sea", "fields/chs_sea", "fields/ck",
    "fields/ck_sea", "fields/cka", "fields/cka_sea", "fields/cldfra_bl",
    "fields/coszen", "fields/cov", "fields/cpm", "fields/cpm_sea", "fields/cqs2",
    "fields/cqs2_sea", "fields/dew", "fields/dz8w1", "fields/el_pbl", "fields/emiss",
    "fields/fh", "fields/flhc", "fields/flhc_sea", "fields/flqc", "fields/flqc_sea",
    "fields/fm", "fields/glw", "fields/grdflx", "fields/gsw", "fields/gz1oz0",
    "fields/gz1oz0_sea", "fields/hfx", "fields/hfx_sea", "fields/keepfr3dflag",
    "fields/ktop_plume", "fields/lai", "fields/lh", "fields/lh_sea", "fields/maxmf",
    "fields/maxwidth", "fields/mol", "fields/mol_sea", "fields/precipfr",
    "fields/psfc", "fields/psih", "fields/psih_sea", "fields/psim", "fields/psim_sea",
    "fields/q2_sea", "fields/qc_bl", "fields/qcg", "fields/qfx", "fields/qfx_sea",
    "fields/qgh", "fields/qgh_sea", "fields/qi_bl", "fields/qke", "fields/qsfc",
    "fields/qsfc_sea", "fields/qsg", "fields/qsq", "fields/qstar", "fields/qstar_sea",
    "fields/qv1", "fields/qvg", "fields/rainbl", "fields/regime_sea", "fields/reslin",
    "fields/rhosnf", "fields/rib", "fields/rmol", "fields/rmol_sea",
    "fields/ruc_infiltr", "fields/ruc_runoff1", "fields/ruc_runoff2",
    "fields/ruc_smelt", "fields/sfcevp", "fields/sfcexc", "fields/sfcprs",
    "fields/sfctmp", "fields/sh2o", "fields/sh3d", "fields/sm3d", "fields/smcrel",
    "fields/smfr3d", "fields/smois", "fields/smstav", "fields/smstot",
    "fields/snopcx", "fields/snotime", "fields/snow", "fields/snowc",
    "fields/snowfallac", "fields/snowh", "fields/soilt1", "fields/sr", "fields/sstsk",
    "fields/swddif", "fields/swddir", "fields/swddni", "fields/swdown",
    "fields/swnorm", "fields/t2_sea", "fields/th2_sea", "fields/tke_pbl",
    "fields/tsk", "fields/tsk_save", "fields/tsk_sea", "fields/tslb", "fields/tsnav",
    "fields/tsq", "fields/u10_sea", "fields/ust", "fields/ust_sea", "fields/ustm",
    "fields/ustm_sea", "fields/v10_sea", "fields/wspd", "fields/wspd_sea",
    "fields/wstar", "fields/wstar_sea", "fields/z0", "fields/znt", "fields/znt_sea",
    "fields/zol", "fields/zol_sea", "fields/ztop_plume",
})


def _column_physics_local(cfg) -> bool:
    """Only the combination checked in every halo column on both sides."""
    from gpuwm.config import radiation_scheme_ids

    def option(name):
        return int(getattr(cfg, name, 0) or 0)

    return (option("bl_pbl_physics") == 5
            and option("sf_sfclay_physics") == 5
            and option("sf_surface_physics") == 3
            and radiation_scheme_ids(cfg) == (4, 4)
            and getattr(cfg, "ra_rrtmg_variant", "") == "rte-rrtmgp"
            and option("mp_physics") in (8, 18)
            and not option("shcu_physics")
            and not option("sf_urban_physics")
            and not option("sf_lake_physics")
            and not option("ifire")
            and not getattr(cfg, "chem_sets", "")
            and not option("bl_mynn_tkeadvect")
            and not option("bl_mynn_mixscalars")
            and not option("scalar_pblmix")
            # A shadow can depend on columns outside the window.
            and not option("slope_rad")
            and not option("topo_shading")
            and not option("cloud_shadow_3d"))


def off_seam(cfg, names, *, strict=None) -> frozenset:
    """The members of ``names`` the post-step seam does not need to move."""
    if strict is None:
        from gpuwm.core.dycore import WRF_EXACT as strict
    skip = set(OUTPUT_ONLY | STATIC | PBL_DIAGNOSED | SHARED_ZERO)
    if int(getattr(cfg, "tmn_update", 0) or 0):
        skip.discard("fields/tmn")  # written at midnight
    ocean = (int(getattr(cfg, "sf_ocean_physics", 0) or 0) != 0
             or any(str(name).startswith("fields/ice_") for name in names))
    if not ocean:
        skip |= STATIC_WITHOUT_OCEAN
    if not strict:
        skip |= REBUILT
    no_cumulus = int(getattr(cfg, "cu_physics", 0) or 0) == 0
    every_step = float(getattr(cfg, "bldt", 0.0) or 0.0) == 0.0
    if no_cumulus:
        skip |= CUMULUS_TENDENCIES
    if every_step:
        skip |= PBL_EVERY_STEP
    if not strict and not ocean and no_cumulus and every_step and _column_physics_local(cfg):
        skip |= COLUMN_PHYSICS
    return frozenset(name for name in names if name in skip)


def seam_carriers(cfg, names, *, strict=None) -> list:
    """``names`` in order, without :func:`off_seam`'s members."""
    skip = off_seam(cfg, names, strict=strict)
    return [name for name in names if name not in skip]
