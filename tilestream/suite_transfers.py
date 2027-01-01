"""What a main domain in tiles sends between its host store and the card: one row a suite.

A window's step reads some carriers, rewrites others whole and leaves the rest alone.  Sent both ways every step, the
3 km HRRR suite (700 x 630 x 49) moved 7.4 GB up and 6.1 GB down; more than half of it was fields the step writes
before it reads them, fields no scheme of the suite has, and held radiation fields between two radiation calls.

A suite is a row of :data:`SUITES`: the settings it is for, and which carriers fall in which class.  Another suite is
another row, not another path.  A configuration no row is for sends everything, and so does the first step of a run and
of a resume.  :func:`suite_for` looks at EVERY setting: one that is neither named by the row, nor in :data:`FREE`, nor
at its default, turns the row off, so a new option never runs on a list nobody read for it.

The store may miss the fields a step wrote and nobody asked for; :attr:`SuiteInventory.behind` names them.  Whoever
steps the domain says whether a reader of the store follows the step (``publish_ephemeral``).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import MISSING, dataclass, field, fields as dataclass_fields, replace

from gpuwm.core.physics_inventory import MYNN_SURFACE_OUTPUTS
from tilestream.nudging_windows import leased
from tilestream import physics_inventory as inv
from tilestream.seam_carriers import CUMULUS_TENDENCIES, PBL_EVERY_STEP, SHARED_ZERO

#: Settings that size, place and time a domain or change numbers inside a scheme, never which carriers it reads.
FREE = frozenset("""
    nx ny nz dx dy dt ztop run_seconds output_interval_s restart_interval_s eta_levels base_temp
    epssm time_step_sound emdiv smdiv damp_opt zdamp dampcoef w_damping khdif kvdif c_s c_k
    hybrid_opt etac hypsometric_opt h_sca_adv_order h_mom_adv_order v_sca_adv_order v_mom_adv_order _legacy_h_sca
    diff_6th_opt diff_6th_factor diff_6th_factor2 diff_6th_slopeopt diff_6th_form upper_wind_limiter_form
    moist_adv_opt scalar_adv_opt moist_cq mix_full_fields top_lid terrain_opt terrain_clock map_proj
    spec_bdy_width spec_zone relax_zone radt cudt_minutes ra_call_offset
    wif_input_opt aer_init_opt seaice_threshold usemonalb rdlai2d mfshconv
    ruc_irrigation ruc_qvg_cold_start ruc_2m_diagnostic ruc_snow ruc_soilprop
    thompson_fork_snow_fall rrtmg_cloud_optics_form wrf_rrtmg_compatibility
""".split())


def _fields(names: str) -> frozenset:
    return frozenset("fields/" + name for name in names.split())


# ---- What each scheme does with its carriers.  A row is put together from these.

#: The dry solver works these out again from the prognostic fields before it, or the physics, reads them.
SOLVER_WRITES = inv._EOS_OUTPUTS
#: MYNN with a call every step: its tendencies, its exchange coefficients, its plume diagnostics.
MYNN_WRITES = PBL_EVERY_STEP | _fields("exch_h exch_m") | inv._MYNN_PBL_DIAG_2D
#: The GSD 4.1 generation diagnoses the variances from this step's gradients and lengths, its closure predicts none of
#: them, its condensation reads the length scale only, and it has no ice cloud of its own (written zero).
MYNN_GSD41_WRITES = _fields("tsq qsq cov sh3d sm3d qi_bl")
#: The MYNN surface layer reads back seven of its outputs; these are the others.
MYNN_SURFACE_WRITES = inv._MYNN_PURE_SURFACE_OUT
#: The open-water call of the fractional sea-ice wrapper starts as a copy of the ordinary fields (``tsk_sea`` does not).
OPEN_WATER_WRITES = frozenset(f"fields/{name}_sea" for name in MYNN_SURFACE_OUTPUTS)
RUC_WRITES = inv._RUC_DIAG_2D | inv._RUC_SURFACE_PREP_2D
#: ``swint_opt = 1`` evaluates the surface sun every step from the fit of the last radiation call.
SWINT_WRITES = _fields("swdown gsw swddir swddif swddni")
SWINT_FIT = _fields("coszen_ref swddir_ref swdown_ref swint_bb swint_bx swint_gg swint_gx swint_albedo")
#: Written by a radiation call and by nothing else; no step in between reads them.
RADIATION_WRITES = inv._RADIATION_OUTPUTS | _fields("coszen")
#: Written by a radiation call and by nothing else, and read by every step.
RADIATION_HELD = inv._RAD_HELD_2D_OUT | {"driver/radiation_tendencies/rtheta"}
#: Made anew by a step that makes a frame, and by every step while the hourly maxima are on; the ring keeps its words.
REFLECTIVITY = frozenset((inv.REFL_KEY,))
#: What RUC and the lake read and no step writes (no sea-ice or ocean model, no lower-boundary update).
RUC_FIXED = inv._STANDALONE_STATIC_OUT
MOSAIC_FIXED = _fields("landusef soilctop")
#: The lake columns' geometry, taken again whenever a buffer changes its window.
LAKE_FIXED = _fields("lake_static lake_latitude")
#: Neither RUC nor the GSD MYNN has these: Noah's soil moisture change and the Shin-Hong and YSU turbulence energy.
NOT_THERE = inv._UNUSED


@dataclass(frozen=True)
class Suite:
    """One row.  ``settings`` are the values the row was read for; the sets are carrier names."""

    name: str
    settings: dict
    #: Rewritten by every step in every cell before anything reads them.  Up: never.  Down: when a reader follows.
    written: frozenset
    #: The same, but for the ring of cells the specified boundary leaves alone, and read by the radiation call.
    #: Up: before a step that sends them down, and before a radiation call.
    radii: frozenset = frozenset()
    #: The same ring, and nobody but the step itself reads them.  Up: the ring.  Down: when a reader follows.
    ringed: frozenset = frozenset()
    #: As ``ringed`` in a step that makes them, and untouched by any other.
    reflectivity: frozenset = frozenset()
    #: Up: never.  Down: after a radiation call.
    radiation: frozenset = frozenset()
    #: Up: always.  Down: after a radiation call.
    held: frozenset = frozenset()
    #: Up: always.  Down: never.
    fixed: frozenset = frozenset()
    #: Neither read nor written.  Up and down: never.
    idle: frozenset = frozenset()
    #: Zero because the scheme that would fill them is off.  Up and down: never; the buffer is set to zero.
    zero: frozenset = frozenset()
    #: What each driver of a buffer must have, by attribute name.
    needs: tuple = field(default=())
    #: Accumulators whose prior values are only read at their own column.
    interior_only: frozenset = frozenset()

    def moving(self, names: frozenset) -> "Suite":
        """This row for a run in which one more part of the step writes ``names``: they always travel."""
        return replace(self, **{f.name: getattr(self, f.name) - names for f in dataclass_fields(self)
                                if isinstance(getattr(self, f.name), frozenset)})


HRRR_V4 = Suite(
    name="hrrr-v4",
    settings=dict(
        mp_physics=(28,), thompson_version=("wrf_39_noaa",), mp_zero_out=(0, 1, 2), mp_zero_out_all=(0, 1),
        mp_zero_out_thresh=None, moist=(True,), use_theta_m=(0,), km_opt=(4,), diff_opt=(2,),
        bl_pbl_physics=(5,), bl_mynn_version=("gsd_41",), bl_mynn_mixlength=(2,), bldt=(0.0,), scalar_pblmix=(1,),
        sf_sfclay_physics=(5,), mynn_sfclay_variant=("gsl_wrf39",), isfflx=(1,), fractional_seaice=(1,),
        sf_surface_physics=(3,), num_soil_layers=(9,), mosaic_lu=(1,), mosaic_soil=(1,), sf_lake_physics=(1,),
        ra_lw_physics=(4,), ra_sw_physics=(4,), ra_rrtmg_variant=("rrtmg_legacy",), swint_opt=(1,), aer_opt=(3,),
        alb_sol=(1,), gwd_opt=(0, 1, 3), cu_physics=(0,), nwp_diagnostics=(0, 1), uh_layers=(0, 1),
        physics_order=("wrf",), specified=(True,), nested=(False,), grid_id=(1,)),
    written=(SOLVER_WRITES | MYNN_WRITES | MYNN_GSD41_WRITES | MYNN_SURFACE_WRITES | OPEN_WATER_WRITES | RUC_WRITES
             | SWINT_WRITES),
    radii=inv._MP_EFF_RADII,
    ringed=inv.ACOUSTIC_EDGE,
    reflectivity=REFLECTIVITY,
    radiation=RADIATION_WRITES,
    held=(RADIATION_HELD | SWINT_FIT) - SWINT_WRITES,
    fixed=RUC_FIXED | MOSAIC_FIXED | LAKE_FIXED,
    idle=NOT_THERE,
    zero=CUMULUS_TENDENCIES | SHARED_ZERO,
    needs=("swint", "mynn_sfclay_sea_result"))

# GSD 4.1 takes the previous qc_bl and cldfra_bl into GET_PBLH, and el_pbl into
# condensation. Keep those three and qke in both directions. Its radiation
# merge, including RRTMGP, splits qc_bl by temperature and ignores qi_bl
# (mynn_radiation._gsd41_split). The GSD predictor diagnoses qsq too.
# REFL_10CM retains the specified edge that the NWP maximum reads each step.
NSSL_GSD41 = Suite(
    name="nssl-gsd41",
    settings=dict(
        mp_physics=(18,), nssl_ccn_on=(0,), moist=(True,), use_theta_m=(1,), km_opt=(4,), diff_opt=(1,),
        bl_pbl_physics=(5,), bl_mynn_version=("gsd_41",), bl_mynn_closure=(2.6,), bl_mynn_cloudpdf=(2,),
        bl_mynn_mixlength=(1,), bldt=(0.0,), scalar_pblmix=(0,),
        sf_sfclay_physics=(5,), mynn_sfclay_variant=("gsl_wrf39",), isfflx=(1,), fractional_seaice=(0,),
        sf_surface_physics=(3,), num_soil_layers=(9,), seaice_prognostic=(False,), sf_lake_physics=(0,),
        lake_state_source=("auto", "forcing"), ra_physics=(4,), ra_lw_physics=(-1,), ra_sw_physics=(-1,),
        ra_rrtmg_variant=("rte-rrtmgp",), swint_opt=(0,), cu_physics=(0,), nwp_diagnostics=(1,),
        uh_layers=(1,), enable_severe_diagnostics=(True,), physics_order=("wrf",),
        specified=(True,), spec_zone=(1,), nested=(False,), grid_id=(1,), nz=(49,)),
    written=(SOLVER_WRITES | MYNN_WRITES | MYNN_GSD41_WRITES | MYNN_SURFACE_WRITES | RUC_WRITES
             | inv._SEVERE_CURRENT),
    radii=inv._MP_EFF_RADII,
    radiation=RADIATION_WRITES | inv._RAD_ONLY_2D_IO,
    held=RADIATION_HELD,
    fixed=RUC_FIXED | {"scratch/diff1_theta_initial"},
    idle=NOT_THERE,
    zero=CUMULUS_TENDENCIES | SHARED_ZERO,
    interior_only=inv._SHIN_WINDOW)

SUITES = (HRRR_V4, NSSL_GSD41)

_DEFAULTS: dict = {}


def _defaults(cls) -> dict:
    if cls not in _DEFAULTS:
        _DEFAULTS[cls] = {
            f.name: (f.default if f.default is not MISSING
                     else f.default_factory() if f.default_factory is not MISSING else MISSING)
            for f in dataclass_fields(cls)}
    return _DEFAULTS[cls]


def not_for(row: Suite, cfg) -> list:
    """The settings of ``cfg`` that ``row`` was not read for."""
    out = []
    for name, default in _defaults(type(cfg)).items():
        value = getattr(cfg, name)
        if name in row.settings:
            wanted = row.settings[name]
            if wanted is not None and value not in wanted:
                out.append(name)
        elif name not in FREE and value != default:
            out.append(name)
    return out


def suite_for(cfg, *, cards=()) -> Suite | None:
    """The row ``cfg`` runs on, or None: then every carrier goes both ways, as it always did."""
    from gpuwm.core import regional_speed as speed
    from gpuwm.core.physics_inventory import physics_reuses_pbl_composition
    from gpuwm.wrf_exact import ENABLED
    from gpuwm.core.storm_scale_fast import multirate_physics_requested
    from gpuwm.core.sea_windows import moved_by, without_updates

    if (ENABLED or speed.wrf_exact_requested() or not speed.fast_defaults_active() or speed._mode_now() != "fast"
            or speed._adjoint_attached() or not physics_reuses_pbl_composition(cfg)):
        return None
    row = next((row for row in SUITES if not not_for(row, without_updates(cfg))), None)
    if row is NSSL_GSD41 and cards:
        # This list was measured with one owner of the boundary and host store.
        return None
    if row is NSSL_GSD41 and multirate_physics_requested():
        return None  # The schedule may skip microphysics while still calling the boundary layer.
    return row if row is None or not moved_by(cfg) else row.moving(moved_by(cfg))


class SuiteInventory(inv.StepInventory):
    """The full list of carriers, and for one ordinary step the part of it that has to move."""

    def __init__(self, inventory):
        super().__init__(inventory)
        self.whole_step_made = False
        #: Carriers of the store that are older than its state: written by the last steps and not sent down.
        self.behind = frozenset()
        self._row = self._cfg = None
        self._needs_radii = False

    def invalidate(self):
        """The store was written from outside, by a resume: it is complete, and the next step sends everything."""
        super().invalidate()
        self.whole_step_made, self.behind = False, frozenset()

    def _suite(self, cfg):
        if cfg is not self._cfg:
            self._cfg, self._row = cfg, suite_for(cfg)
        return self._row

    def likely_skipped_keys(self, cfg):
        """Balance duplex copies by the bytes normally travelling in both directions."""
        row = self._suite(cfg)
        if row is None:
            return frozenset()
        return row.zero | row.idle | row.written | row.radiation | row.radii

    @staticmethod
    def edge_keys(cfg) -> frozenset:
        if not inv.edge_transfers():
            return frozenset()
        row = suite_for(cfg)
        return frozenset() if row is None else row.ringed | row.reflectivity

    @contextmanager
    def sweep(self, run, cfg, control, scalars, *, refl_due=False, publish_ephemeral=True):
        row = self._suite(cfg)
        count = (scalars or {}).get("call_counts", {}).get("radiation")
        values = dict(control.values) if control is not None else {}
        ordinary = (
            row is not None and count is not None and run.pre_step_hook is None
            and not leased(run)
            and all(t.physics.eclipse is None and all(getattr(t.physics, name, None) is not None for name in row.needs)
                    and values.get("surface_pbl_due_override", t.physics.surface_pbl_due_override) in (None, True)
                    for t in run.tiles))
        if not ordinary or not self.whole_step_made:
            # Everything up, everything down: the store is complete behind it.
            self._refuse_old_radii(run, cfg, values, scalars)
            if ordinary and self.zeros is None:
                # The configuration names them; the words are looked at once, for a start or a resume that filled one.
                self.zeros = row.zero if inv._all_zero_words(run.store, row.zero) else frozenset()
            yield
            self.whole_step_made, self.behind = ordinary, frozenset()
            return

        now, after = radiation_due(run, cfg, values, scalars)
        up_never = self.zeros | row.written | row.radiation | row.idle
        down_never = self.zeros | row.idle | row.fixed
        if not (now or after or publish_ephemeral):
            up_never |= row.radii
        self._needs_radii = not now and bool(row.radii & (up_never | self.behind))
        edge = frozenset()
        if inv.edge_transfers(run):
            edge = row.ringed
            if refl_due or inv.reflectivity_every_step(cfg):
                edge |= row.reflectivity
            else:
                up_never |= row.reflectivity
                down_never |= row.reflectivity
        kept_back = frozenset()
        if not publish_ephemeral:
            kept_back = row.written | edge | (frozenset() if after else row.radii)
        if now:
            self._refuse_old_radii(run, cfg, values, scalars)
        self.inputs, self.outputs, self.edge_only = up_never, down_never | kept_back, edge
        self.interior_only = row.interior_only
        self.radiation_count = count
        self.rad_held_out = row.radiation | row.held
        try:
            yield
            self.behind = kept_back
        finally:
            self.inputs = self.outputs = self.edge_only = self.rad_held_out = frozenset()
            self.interior_only = frozenset()
            self.radiation_count = None
            self._needs_radii = False

    def _refuse_old_radii(self, run, cfg, values, scalars):
        if self.behind & inv._MP_EFF_RADII and radiation_due(run, cfg, values, scalars)[0]:
            raise RuntimeError(OLD_RADII)

    def select_transfers(self, direction, tile, src, dst, stream):
        if (direction == "scatter" and self._needs_radii and self.radiation_count is not None
                and tile.physics.call_counts["radiation"] != self.radiation_count):
            raise RuntimeError(OLD_RADII)
        super().select_transfers(direction, tile, src, dst, stream)


OLD_RADII = ("a radiation call came at a step the radiation interval does not name, and the cloud particle sizes it "
             "reads had not been sent back to it; start again from the last checkpoint, or run the domain with "
             "--tiles off")


def radiation_due(run, cfg, values, scalars) -> tuple[bool, bool]:
    """Whether the step now taken, and the one after it, call radiation; (True, True) whenever that is not certain."""
    import numpy as np
    from gpuwm.core.physics import _physics_interval_steps, _radiation_step_due

    held = ("radiation_due_override", "force_radiation_next_step", "carriers_need_producer_refresh")
    if (not scalars or "elapsed_seconds" not in scalars or any(values.get(name) for name in held)
            or values.get("radiation_due_override") is not None or scalars.get("carriers_need_producer_refresh")
            or any(getattr(t.physics, held[0], None) is not None or getattr(t.physics, held[1], False)
                   or getattr(t.physics, held[2], False) for t in run.tiles)):
        return True, True
    record = scalars.get("carriers")
    if isinstance(record, dict) and any((record.get(name) or {}).get("source") in (None, "unwritten")
                                        for name in ("glw", "swdown", "gsw")):
        return True, True
    epoch = float(scalars.get("domain_start_offset", getattr(run.tiles[0], "domain_start_offset", 0.0)) or 0.0)
    step = int(np.floor((float(scalars["elapsed_seconds"]) - epoch) / cfg.dt + 0.5)) + 1
    minutes = float(run.tiles[0].physics.radt_minutes)
    every = _physics_interval_steps(minutes, cfg.dt)
    return tuple(_radiation_step_due(step + ahead, every, minutes, cfg.ra_call_offset) for ahead in (0, 1))
