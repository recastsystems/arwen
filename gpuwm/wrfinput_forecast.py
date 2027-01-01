"""Forecast WRF real.exe inputs through ArWen's shared domain-tree runtime."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping

import numpy as np

from gpuwm.forecast_initialization import DomainInitialization
from gpuwm.netcdf_bridge import NetcdfFileError
from gpuwm.progress_log import ProgressOptions, add_progress_arguments


#: WRF ``&time_control`` entries a ``--restart`` may change in namelist.input:
#: the history and restart cadence and each domain's history window, in
#: every unit form WRF reads.  With the output-only diagnostic switches
#: (``gpuwm.checkpoint_identity.CONFIG_DIAGNOSTIC_FIELDS``, which a namelist
#: names the same way) they are what
#: :meth:`WrfInitialization.preparation_receipt_sha256` leaves out of a
#: checkpoint's identity, as ``gpuwm.core.model.restart_identity_payload``
#: leaves them out of the experiment's.  The forecast length is not here:
#: the import receipt also derives other entries from the namelist window
#: (the eclipse check names it), and this door changes the length of a
#: resumed run with ``--run-seconds``, which leaves the namelist alone.
_RESTART_ADJUSTABLE_NAMELIST_KEY = re.compile(
    r"(history_interval|history_interval2|history_interval_change|history_begin"
    r"|history_end|restart_interval)(_[ydhms])?")


def restart_adjustable_namelist_key(key: str) -> bool:
    """Whether a namelist entry is one a ``--restart`` may change."""
    from gpuwm.checkpoint_identity import CONFIG_DIAGNOSTIC_FIELDS
    key = str(key).strip().lower()
    return (key in CONFIG_DIAGNOSTIC_FIELDS
            or _RESTART_ADJUSTABLE_NAMELIST_KEY.fullmatch(key) is not None)


def receipt_without_restart_adjustable(payload: dict, namelist: Path) -> dict:
    """``payload``, an import receipt, without the namelist entries a ``--restart`` may change.

    One rule for the wrfinput and the met_em door.  The namelist binds by its
    parsed values, not by its bytes; every other entry stays as it is."""
    from gpuwm.namelist_import import parse_namelist

    files = payload.get('source_files') or {}
    if _sha(namelist) != files.get('namelist_input'):
        raise RuntimeError(f'{namelist}: changed after its import receipt was written')
    kept = {group.lower(): {key.lower(): values for key, values in entries.items()
                            if not restart_adjustable_namelist_key(key)}
            for group, entries in parse_namelist(namelist).items()}
    files['namelist_input'] = {'restart_identity': hashlib.sha256(json.dumps(
        kept, sort_keys=True, separators=(',', ':'), default=str).encode('utf-8')).hexdigest()}
    translation = payload.get('namelist_translation')
    if isinstance(translation, dict):
        for name, entries in list(translation.items()):
            if isinstance(entries, list):
                translation[name] = [
                    entry for entry in entries
                    if not (isinstance(entry, dict)
                            and restart_adjustable_namelist_key(entry.get('key', '')))]
    # The formatted rendering of the translation above, counts included.
    payload.pop('namelist_translation_text', None)
    return payload


def _sha(path: Path) -> str:
    # Once per process for an unchanged file (gpuwm.file_digest): the leg
    # hashes each input before and after its read, for the receipt and at
    # the end of the run, and a changed file is still hashed again.
    from gpuwm.file_digest import sha256_file
    from gpuwm.filesystem_paths import io_path
    return sha256_file(io_path(path))


@dataclass(frozen=True)
class WrfLanduseIdentity:
    attributes: Mapping[str, object]

    def landuse_global_attrs(self):
        return dict(self.attributes)


@dataclass(frozen=True)
class WrfDomainBundle:
    grid_id: int
    restored: object
    static_fields: Mapping[str, np.ndarray]
    authority_sha256: Mapping[str, str]
    landuse: object
    geog_selection: WrfLanduseIdentity
    #: &physics fractional_seaice the land use above was initialised with;
    #: the Noah mosaic tile door must split sea ice the same way.
    fractional_seaice: bool = False
    #: A nest's WRF start (:class:`gpuwm.ingest.wrfinput_nest_initial
    #: .NestInputStart`): ``restored`` above already carries its blended
    #: HGT and adjusted T/QVAPOR; :meth:`WrfInitialization.finish_nest_start`
    #: applies its press_adj after the initial feedback.  ``None`` for the
    #: root and for a warm start.
    nest_start: object | None = None


@dataclass(frozen=True)
class WrfTreeInputs:
    prepared_root: Path
    experiment_config: Path
    experiment: object
    grids: tuple[object, ...]
    domains: tuple[WrfDomainBundle, ...]
    forcing_hours: tuple[float, ...]
    boundary_interval_seconds: int
    source_identity: Mapping[str, object]
    execution_plan: Mapping[str, object]
    authority_sha256: Mapping[str, str]
    artifact_paths: Mapping[str, Path]
    boundaries: object
    source: str = 'wrfinput'
    statics_corridor: object | None = None
    #: The prepared door's physics-profile assertion
    #: (:class:`gpuwm.prepared_domain_tree_forecast.PreparedTreeInputs`).
    #: The tree runner reads it on every source when it writes the run
    #: report, so the WRF-input doors carry it with the same default: a
    #: stock real.exe pair completed its simulation and then failed with
    #: AttributeError before the report was written.
    physics_profile_assertion: Mapping[str, object] | None = None
    #: The tree runner's acoustic substep derivation, filled in by the
    #: runner itself (``prepared_domain_tree_forecast._with_terrain_acoustics``)
    #: from these domains' static terrain, as on the prepared door.
    acoustic_substeps: Mapping[str, object] | None = None
    #: The tree runner's long-step derivation, filled in beside the
    #: substep one (``gpuwm.terrain_clock.clock_receipt``).
    terrain_clock: Mapping[str, object] | None = None
    #: ``mp_tend_radar = 1``: each forced domain's radar tendency, read
    #: from its state file (:mod:`gpuwm.ingest.wrfinput_radar`).  Empty
    #: when no domain is forced.
    # A factory, not a shared MappingProxyType default: Python 3.11 and 3.12
    # refuse an unhashable dataclass default, so the module did not import
    # there (found by the 2.9.1 CI rehearsal; 3.13 accepts it).
    radar_tendencies: Mapping[int, object] = field(
        default_factory=lambda: MappingProxyType({}))
    surface_analyses: Mapping[int, Path] | None = None


@dataclass(frozen=True)
class WrfInitialState:
    state: object
    coord: object
    base: object


def wrf_initial_result(restored, state):
    """Keep the actual WRF coordinate and base state for shared runtime output."""
    from gpuwm.ingest.wrfinput import wrf_coordinate_and_base
    coord, base = wrf_coordinate_and_base(restored)
    return WrfInitialState(state, coord, base)


def landuse_rows(landuse, first: int, rows: int, ny: int):
    """A land-use start reduced to ``rows`` of its rows, from ``first``."""
    if landuse is None:
        return None
    from dataclasses import fields
    return replace(landuse, **{
        item.name: getattr(landuse, item.name)[..., int(first):int(first) + int(rows), :]
        for item in fields(landuse)
        if item.init and np.ndim(getattr(landuse, item.name)) >= 2
        and np.shape(getattr(landuse, item.name))[-2] == int(ny)})


class WrfInitialization:
    def __init__(self, inputs: WrfTreeInputs):
        self.inputs = inputs
        self.lateral_boundaries = inputs.boundaries
        from gpuwm.experiment import delayed_domain_ids
        #: The nests that start later than d01, each from its own file (or, on
        #: a warm start, already running).  None reads a boundary record at its
        #: start, so no start has to be a forcing time.
        self.live_born_children = delayed_domain_ids(inputs.experiment)
        # Resolve a potentially large first-use public-data build before
        # restore_domain allocates resident forecast state on the card.
        for domain, bundle in zip(inputs.experiment.domains, inputs.domains):
            if domain.run.aercu_opt > 0 and not all(name in bundle.restored.raw for name in ('AEROMCU', 'AEROPCU')):
                from gpuwm.public_cumulus_aerosol import public_asset
                public_asset(bundle.restored.path.parent)
        from gpuwm.case_data import trace_gas_overrides_from_config
        self.trace_gas_overrides = trace_gas_overrides_from_config(
            inputs.experiment_config,
            expected_sha256=inputs.authority_sha256["experiment_config"])

    def restore_domain(self, domain, grid, bundle, *, start_time,
                       scratch_arena, dycore_state_workspace):
        from gpuwm.ingest.wrfinput import restore_domain_state
        from gpuwm.ingest.lateral_bc import attach_lateral_boundaries

        state = restore_domain_state(bundle.restored, domain.run, starts_the_run=self._starts_the_run(domain),
                                     scratch_arena=scratch_arena,
                                     dycore_state_workspace=dycore_state_workspace)
        if domain.run.dfi_opt:
            state._dfi_remember_physics = True
        if domain.parent_id == 0:
            attach_lateral_boundaries(state, self.inputs.boundaries)
        def initialize():
            return self._initialize_physics(state, domain, grid, bundle, bundle.restored,
                                            bundle.landuse, start_time)
        return DomainInitialization(wrf_initial_result(bundle.restored, state), initialize)

    def restore_delayed_domain(self, node, bundle, *, start_time, experiment,
                               scratch_arena=None, dycore_state_workspace=None):
        """Bring a nest that starts later than d01 to life at its start, from its own file.

        The file is read as at a start together with d01: ``bundle`` holds it
        with the blended terrain and the adjusted temperature and vapour of
        med_nest_initial already.  The radiation calendar counts from the
        run's start, as every domain's clock does.
        """
        started = self.restore_domain(
            node.cfg, node.grid, bundle, start_time=experiment.start_time,
            scratch_arena=scratch_arena, dycore_state_workspace=dycore_state_workspace)
        self._say_birth(node, bundle, start_time)
        return started

    def restore_delayed_store(self, node, bundle, restore, *, start_time):
        """:meth:`restore_delayed_domain` for a nest in host memory."""
        started = restore(None)
        self._say_birth(node, bundle, start_time)
        return started

    @staticmethod
    def _say_birth(node, bundle, start_time):
        print(f'wrfinput: d{int(node.cfg.grid_id):02d} started at {start_time:%Y-%m-%d_%H:%M:%S} from its own '
              f'{bundle.restored.path.name}.', flush=True)

    def _initialize_physics(self, state, domain, grid, bundle, restored, landuse, start_time):
        """The start-up physics of ``state`` from ``restored``: a domain, or some of its rows."""
        from gpuwm.ingest.wrfinput import initialize_wrfinput_physics
        from gpuwm.runtime import declared_constant_glw
        cfg = domain.run
        if cfg.sst_update and self.inputs.surface_analyses:
            cfg = replace(cfg, surface_analysis=str(self.inputs.surface_analyses[domain.grid_id]))
        from gpuwm.core.cam_ozone import cam_ozone_setup, ozone_parent_for
        cam = cam_ozone_setup(exp=self.inputs.experiment, dc=domain, grid=grid)
        from gpuwm.core.radiation_composition import make_radiation
        radiation = make_radiation(
            domain.run, start_time, restored.raw["XLAT"],
            restored.raw["XLONG"], p_top=self.inputs.experiment.vertical.p_top,
            column_chunk=self.inputs.experiment.column_chunk,
            trace_gas_overrides=self.trace_gas_overrides,
            ozone_parent=ozone_parent_for(cam),
            center_lat=restored.global_attributes.get("CEN_LAT"))
        return initialize_wrfinput_physics(
            state, restored, cfg, radiation=radiation,
            radiation_start_time=start_time,
            radiation_latitude=restored.raw['XLAT'],
            radiation_longitude=restored.raw['XLONG'],
            landuse=landuse,
            constant_glw_wm2=declared_constant_glw(self.inputs.experiment),
            fractional_seaice=bundle.fractional_seaice,
            hydro_parent_geometry=grid,
            **({"cam_ozone": cam} if cam is not None else {}))

    @staticmethod
    def loads_store_direct(exp) -> bool:
        """Whether nothing has the domains of ``exp`` whole on the card for their start (:meth:`starts_whole_for`)."""
        return not WrfInitialization.starts_whole_for(exp)

    @staticmethod
    def starts_whole_for(exp) -> str:
        """What keeps the domains of ``exp`` in tiles load their files straight to host memory.

        A file is then read onto the card a few rows at a time, and no
        state of its domain's own size is ever built there.  A nest starts
        the same way: its blended terrain and adjusted temperature are in
        the rows already, its first feedback goes from store to store, and
        :meth:`finish_nest_start` works on the stores.  What starts
        from the whole domain, or changes it before the first step, keeps
        the restore on the card: an
        initial perturbation, a monthly cumulus aerosol
        and nudging.  A fire's own grid is laid over the finished rows
        (:mod:`gpuwm.core.fire_rows`), and a digital filter runs in tiles
        from the store (:mod:`gpuwm.core.dfi_tiles`).  Strict numerics loads straight to host memory too: a
        slab's restore keeps WRF's T carrier on thb = 300 as the whole
        domain's does, and WRF's P beside it, row for row.
        """
        from gpuwm.core.tiles_runtime import whole_start_words
        names = ("aercu_opt", "ifire")
        for domain in exp.domains:
            if words := whole_start_words(domain.run, names):
                return words
        if getattr(exp, "perturbation", None) is not None:
            return "an initial perturbation ([perturbation])"
        if getattr(exp, "nudging", None) is not None:
            return "nudging to an analysis ([nudging])"
        return ""

    #: Rows built on either side of a slab's own and thrown away.  WRF's
    #: start-up vertical velocity reads the wind and the terrain one row
    #: either side, and the terrain slopes one row.
    STORE_HALO_ROWS = 2

    #: ``slabs_again(visit)`` builds the slabs of the last store again
    #: (:func:`gpuwm.ingest.prepared_store.walk_slab_states`); kept for a
    #: domain with a digital filter only.
    slabs_again = None

    def store_domain(self, domain, grid, bundle, *, start_time, rows_per_slab,
                     budget_bytes, finish_slab):
        """This domain in host memory, read off its file a few rows at a time.

        ``finish_slab(state, driver, cfg, grid)`` is the tree runner's part
        of a restore, applied to each slab.
        """
        from functools import partial

        from gpuwm.config import piece_of
        from gpuwm.core.fire_rows import fire_after_rows
        from gpuwm.ingest.prepared_store import store_from_slab_states, walk_slab_states
        from gpuwm.ingest.wrfinput_sfire import fire_static_fields
        from gpuwm.ingest.wrfinput import (restore_domain_state, restored_rows, wrf_coordinate_and_base,
                                           wrf_start_base_state)
        from tilestream.realdata import window_grid

        cfg = domain.run
        hypsometric = int(getattr(cfg, 'hypsometric_opt', 2))
        coord, base = wrf_coordinate_and_base(
            bundle.restored, hypsometric,
            cold_start=wrf_start_base_state(bundle.restored.raw, hypsometric))
        from gpuwm.core import sea_windows, wind_windows
        from gpuwm.hydro.windows import rows_of
        # The turbines are placed once, on the whole domain; every slab works those on its rows.
        raw = bundle.restored.raw
        wind_farm = wind_windows.place_farm(cfg, grid, latitude=raw.get('XLAT'), longitude=raw.get('XLONG'),
                                            static=raw)
        from gpuwm.fddaobs import forecast as observations
        # So are the reports of observation nudging: the first slab brings the domain's corner.
        reports = observations.ComingInParts.of(cfg)
        # One ocean for the domain, made once every slab's fields stand in the store.
        from gpuwm.ocean import windows as ocean_windows
        ocean = ocean_windows.awaited(cfg, lambda: (raw['XLAT'], raw['XLONG']))
        sea = sea_windows.DomainSea.in_slabs(cfg)

        def slab_state(first, rows):
            restored = restored_rows(bundle.restored, first, rows)
            slab = replace(domain, run=piece_of(cfg, ny=int(rows)))
            slab_grid = window_grid(grid, 0, first, int(cfg.nx), int(rows))
            state = restore_domain_state(restored, slab.run, starts_the_run=self._starts_the_run(domain))
            place = wind_windows.Place.rows(first, int(rows), int(cfg.nx))
            with (wind_windows.within(wind_farm, place), sea_windows.within(sea, place),
                  observations.within(reports, place), rows_of(grid), ocean_windows.within(ocean, place)):
                driver = self._initialize_physics(
                    state, slab, slab_grid, bundle, restored,
                    landuse_rows(bundle.landuse, first, rows, int(cfg.ny)), start_time)
            self._finish_slab_start(state, driver, slab, restored)
            finish_slab(state, driver, slab, slab_grid)
            return state

        plan = []
        with fire_after_rows(cfg) as after_rows:
            lay_fire = after_rows and partial(after_rows, static=fire_static_fields(bundle.restored, cfg))
            store = store_from_slab_states(
                cfg, coord=coord, base=base,
                boundaries=self.inputs.boundaries if domain.parent_id == 0 else None,
                slab_state=slab_state, halo_rows=self.STORE_HALO_ROWS,
                rows_per_slab=rows_per_slab, budget_bytes=budget_bytes,
                column_chunk=self.inputs.experiment.column_chunk,
                after_rows=lay_fire, source=str(bundle.restored.path), plan=plan)
        if ocean is not None:
            ocean_windows.made_from_store(ocean, cfg, grid, store.store, store.geography, latitude=raw['XLAT'],
                                          longitude=raw['XLONG'], start_time=start_time)

        def slabs_again(visit):
            with fire_after_rows(cfg):
                walk_slab_states(cfg, store, visit, slab_state=slab_state, halo_rows=self.STORE_HALO_ROWS, plan=plan)
            return lay_fire

        if cfg.dfi_opt:
            self.slabs_again = slabs_again
        return store

    def _finish_slab_start(self, state, driver, slab, restored):
        """What a slab's start adds to its physics once it is built: nothing
        for a cold start from wrfinput."""

    def start_store_view(self, domain, bundle, view):
        """Give the view of a domain in host memory what its start holds beside the store.

        Strict numerics with moist theta writes the file's own dry T in the
        first frame; the slabs each hold their rows of it.
        """
        if int(getattr(domain.run, "use_theta_m", 0)):
            view._wrf_start_history_t = np.asarray(bundle.restored.raw["T"], dtype=np.float32)

    def _starts_the_run(self, domain) -> bool:
        return int(domain.grid_id) not in self.live_born_children

    def _starts_with_its_parent(self, domain) -> bool:
        exp = self.inputs.experiment
        return exp.domain_start_time(domain.grid_id) == exp.domain_start_time(domain.parent_id)

    def finish_nest_start(self, node, bundle, *, late=False):
        """The rest of med_nest_initial once the tree holds this nest.

        WRF feeds the nest back into its parent BEFORE the nest's own
        start_domain (share/mediation_integrate.F:774-794), so the
        restriction reads the file's MU and press_adj moves the nest's MU
        only after it.  The tree runner calls this after the nest's
        initial feedback (none at feedback = 0): at the run's start, and with
        ``late`` at the start of a nest that starts later, whose place in the
        tree was only held until then.
        """
        start = getattr(bundle, 'nest_start', None)
        if start is None or late != (int(node.cfg.grid_id) in self.live_born_children):
            return
        from gpuwm.ingest.wrfinput_nest_initial import (
            apply_press_adj, restart_parent_domain)
        apply_press_adj(node.state, start)
        parent_bundle = next(b for b in self.inputs.domains
                             if b.grid_id == node.cfg.parent_id)
        from gpuwm.wrf_exact import ENABLED as wrf_exact
        if wrf_exact:
            from gpuwm.ingest.wrfinput_nest_initial import finish_strict_nest_start
            finish_strict_nest_start(node, start, parent_bundle.restored)
        if int(self.inputs.experiment.feedback) == 1 and self._starts_with_its_parent(node.cfg):
            restart_parent_domain(node.parent, parent_bundle.restored)

    def attach_step_forcings(self, nodes, steppers):
        """Attach ``mp_tend_radar = 1``'s radar tendency once the run's
        steppers are known; ``None`` when no domain is forced.  The caller
        detaches the returned handle when the integration ends."""
        if not self.inputs.radar_tendencies:
            return None
        from gpuwm.wrfinput_radar_forcing import WrfinputRadarTendency
        handle = WrfinputRadarTendency(self.inputs.radar_tendencies)
        try:
            handle.attach(nodes, steppers)
        except BaseException:
            handle.detach()
            raise
        return handle

    def verify_inputs(self, inputs):
        current = {name: _sha(path) for name, path in inputs.artifact_paths.items()}
        if current != dict(inputs.authority_sha256):
            changed = sorted(name for name in current if current[name] != inputs.authority_sha256.get(name))
            raise RuntimeError(f'WRF input artifacts changed during execution: {changed}')

    def preparation_receipt_sha256(self):
        """The import receipt as a checkpoint binds it: every entry, except
        the namelist entries a ``--restart`` may change.

        The receipt binds the namelist.input bytes (``source_files``) and
        lists every translated key, so writing a restart-adjustable switch
        into the namelist moved it.  Named breakage (V2W WoFS, 2026-10-29):
        resuming an nwp_diagnostics = 0 checkpoint with nwp_diagnostics = 1
        in namelist.input refused "tree restart d01 was written for a
        different run: experiment_identity, preparation_receipt_sha256
        differ(s)" while the same message lists nwp_diagnostics as a change a
        restart may make.  The experiment side already leaves these keys out
        (``restart_identity_payload`` and the diagnostic-switch normalisation
        in ``gpuwm.io.restart``); this is the same exemption for the receipt.
        The namelist binds by its parsed values without those entries; every
        other input file and receipt entry binds exactly as before.  The run
        length of a resumed run is ``--run-seconds``, not a namelist edit.
        """
        content = self.inputs.artifact_paths['preparation_receipt'].read_bytes()
        if hashlib.sha256(content).hexdigest() != self.inputs.authority_sha256['preparation_receipt']:
            raise RuntimeError('WRF import receipt changed before checkpoint identity was bound')
        payload = json.loads(content)
        if not isinstance(payload, dict) or payload.get('schema') != 'gpuwm-wrf-input-import-v1':
            raise ValueError('WRF-input checkpoint identity requires the verified WRF import receipt')
        payload = receipt_without_restart_adjustable(
            payload, Path(self.inputs.artifact_paths['namelist_input']))
        authority = {'schema': 'gpuwm-wrf-input-restart-authority-v1', 'preparation': payload}
        return hashlib.sha256(json.dumps(authority, sort_keys=True, separators=(',', ':'),
                                         allow_nan=False).encode('utf-8')).hexdigest()

    def domain_content_sha256(self, bundle):
        recovery = getattr(bundle.restored, 'soil_recovery', {})
        if recovery:
            from gpuwm.prepared_documents import json_bytes
            return hashlib.sha256(json_bytes({
                'wrfinput': bundle.authority_sha256['wrfinput'],
                'recovered_soil_fields': recovery['recovered_fields'],
            })).hexdigest()
        return bundle.authority_sha256['wrfinput']

    def domain_metadata(self, bundle):
        return {}


def wrfinput_window_seconds(run, run_seconds):
    """Bind a requested wrfinput run window to the shared forcing check.

    On a warm start ``run_seconds`` is the window AFTER the restart
    instant (what a reader asking for "one hour from the restart" means);
    the experiment's length is the simulation's, so the restart's elapsed
    seconds are added before the forcing check.
    """
    from gpuwm.ingest.preflight import check_forcing_window
    clock = getattr(run, 'restart_clock', None)
    total = float(run_seconds) + (0.0 if clock is None else clock.elapsed_seconds)
    if getattr(run, 'delayed_nests', ()):
        from types import SimpleNamespace
        from gpuwm.metem_forecast import refuse_nest_after_window
        waiting = tuple(nest for nest in run.delayed_nests
                        if clock is None or nest.start_time > clock.valid_time)
        refuse_nest_after_window(SimpleNamespace(experiment=run.experiment, delayed_nests=waiting), total)
    return check_forcing_window(total,
        coverage_seconds=run.coverage.coverage_seconds,
        source='gpuwm run --wrfinput', last_valid_time=run.coverage.end)


class WrfRestartInitialization(WrfInitialization):
    """The WRF-input door's warm start: state, physics and clock from wrfrst.

    The shared restore takes WRF's restart branch for a domain read from a
    restart file (the file's base state and W, no cold-start rebuild); the
    physics overlay then fills every cross-step carrier from the file
    (:func:`gpuwm.ingest.wrfrst.apply_warm_start_physics`), and the tree
    runner opens the clocks at the restart instant from
    :attr:`warm_start_clocks`.
    """

    def __init__(self, inputs: WrfTreeInputs):
        super().__init__(inputs)
        self.warm_start_clocks = MappingProxyType({
            int(bundle.grid_id): bundle.restored.warm_start.clock
            for bundle in inputs.domains if _restarted(bundle)})
        self.overlay_reports: dict[int, object] = {}
        self._slab_overlays: dict[int, list] = {}

    # A streamed restart loads straight to host memory as a cold start does
    # (WrfInitialization.loads_store_direct): each slab's carriers are laid
    # over its own physics from the restart's own rows (_finish_slab_start).

    def store_domain(self, domain, grid, bundle, **kwargs):
        """The restarted domain in host memory, the overlay laid slab by slab.

        The overlay's receipt is the whole domain's: every slab fills the
        same carriers for the same reasons, and the EOS checks are taken
        once over the store's pressure and inverse density.
        """
        if not _restarted(bundle):
            return super().store_domain(domain, grid, bundle, **kwargs)
        gid = int(domain.grid_id)
        self._slab_overlays[gid] = []
        loaded = super().store_domain(domain, grid, bundle, **kwargs)
        reports = self._slab_overlays.pop(gid)
        report = reports[0]
        for other in reports[1:]:
            if (other.filled != report.filled or other.rebuilt != report.rebuilt
                    or other.checks != report.checks):
                raise RuntimeError(
                    f"d{gid:02d}: the WRF restart's slabs filled different carriers "
                    "or counted different steps; the store would hold a start no "
                    "whole-domain restore makes")
        from gpuwm.ingest.wrfrst import record_eos_checks
        record_eos_checks({name: loaded.store.get(f"state/{name}") for name in ("p", "alt")},
                          bundle.restored.raw, report)
        self._record_overlay(domain, bundle, report)
        return loaded

    def _finish_slab_start(self, state, driver, slab, restored):
        from gpuwm.ingest.wrfrst import apply_warm_start_physics
        if getattr(restored, "warm_start", None) is None:
            return
        self._slab_overlays[int(slab.grid_id)].append(apply_warm_start_physics(
            state, driver, restored, slab.run, eos_checks=False))

    def _record_overlay(self, domain, bundle, report):
        self.overlay_reports[int(domain.grid_id)] = report
        path = self.inputs.prepared_root / f'warm-start-d{int(domain.grid_id):02d}.json'
        from gpuwm.prepared_documents import json_bytes
        path.write_bytes(json_bytes({
            'schema': 'gpuwm-wrf-warm-start-overlay-v1',
            'restart_file': str(bundle.restored.path),
            'overlay': report.receipt(),
            'read_checks': dict(bundle.restored.warm_start.checks)}))
        for name, value in sorted(report.checks.items()):
            if name.startswith('eos_') or name.startswith('step'):
                print(f'WRF warm start d{int(domain.grid_id):02d}: '
                      f'{name} = {value}', flush=True)

    def restore_domain(self, domain, grid, bundle, *, start_time,
                       scratch_arena, dycore_state_workspace):
        from gpuwm.ingest.wrfrst import apply_warm_start_physics

        initialized = super().restore_domain(
            domain, grid, bundle, start_time=start_time,
            scratch_arena=scratch_arena,
            dycore_state_workspace=dycore_state_workspace)
        if not _restarted(bundle):
            return initialized
        cold = initialized.initialize_physics
        state = initialized.state

        def initialize():
            driver = cold()
            from gpuwm.spectral_nudging.prepared import selected, allocate_held_tendencies
            controls = selected(self.inputs.experiment, domain.grid_id)
            if controls is not None and controls.grid_sfdda:
                allocate_held_tendencies(state, domain.run, controls)
            report = apply_warm_start_physics(state, driver, bundle.restored,
                                              domain.run)
            self._record_overlay(domain, bundle, report)
            return driver
        return DomainInitialization(initialized.initial_result, initialize)

    def domain_content_sha256(self, bundle):
        if not _restarted(bundle):
            return super().domain_content_sha256(bundle)
        return bundle.authority_sha256['wrfrst']


def _restarted(bundle) -> bool:
    """Whether a domain goes on from a WRF restart file, or starts from its wrfinput later in the run."""
    return getattr(bundle.restored, "warm_start", None) is not None


def wrfinput_urban_columns(run) -> dict[int, int] | None:
    """Read only the urban land-cover planes before reserving a shared card.

    The complete WRF restore remains in the worker.  Unknown land cover
    keeps the configuration bound; malformed supplied planes are refused
    by the same numeric and geometry checks as that restore.
    """
    from gpuwm import netcdf_bridge
    from gpuwm.core.urban_state import (bem_workspace_counted,
                                        prepared_urban_columns)
    from gpuwm.ingest.wrfinput import (_read_numeric,
                                       _validate_wrfinput_geometry)

    counts = {}
    metadata = getattr(run, 'metadata', {}) or {}
    for domain in getattr(run.experiment, 'domains', ()):
        cfg = domain.run
        if not bem_workspace_counted(cfg):
            continue
        item = metadata.get(int(domain.grid_id))
        attrs = getattr(item, 'global_attributes', {})
        if attrs.get('MMINLU') is None:
            continue
        expected = {'west_east': int(cfg.nx), 'south_north': int(cfg.ny)}
        with netcdf_bridge.open_dataset(item.path) as dataset:
            if 'LU_INDEX' not in dataset.variables:
                continue
            planes = {}
            for name in ('LU_INDEX', 'FRC_URB2D'):
                if name not in dataset.variables:
                    continue
                variable = dataset.variables[name]
                value = _read_numeric(variable)
                _validate_wrfinput_geometry(name, variable, expected, value)
                planes[name] = value
        count = prepared_urban_columns(
            cfg, planes['LU_INDEX'], landuse_dataset=str(attrs['MMINLU']),
            frc_urb2d=planes.get('FRC_URB2D'))
        if count is not None:
            counts[int(domain.grid_id)] = count
    return counts or None


def admit_wrf_forecast(run, exp):
    """The forecast stage's tile admission, asked before this door prepares.

    real.exe's boundary file runs as water vapour alone; --edge-hold reads the
    hydrometeor tables the file declares (:func:`read_wrfbdy`).
    """
    from gpuwm.prepared_domain_tree_forecast import admit_tiles_before_preparing
    species = ()
    if getattr(run, 'edge_hold', None) is not None:
        from gpuwm import netcdf_bridge
        from gpuwm.boundary_fields import BOUNDARY_HYDROMETEOR_MASSES
        from gpuwm.ingest.wrfinput import _linear_export_fields, active_moisture_map
        from gpuwm.wrf_direct import WRFBDY_HYDROMETEOR_ATTRIBUTE as attribute
        with netcdf_bridge.open_dataset(run.wrfbdy_path) as dataset:
            statement = (dataset.getncattr(attribute)
                         if attribute in dataset.ncattrs() else '')
        carried = _linear_export_fields(statement, {
            state: wrf for wrf, state in active_moisture_map(exp.root.run).items()})
        species = tuple(name for name in BOUNDARY_HYDROMETEOR_MASSES if name in carried)
    admit_tiles_before_preparing(
        exp, door='wrfinput',
        initialization_type=(WrfRestartInitialization
                             if getattr(run, 'restart_paths', None) is not None
                             else WrfInitialization),
        boundary_interval_seconds=run.coverage.forcing_interval_seconds,
        forcing_intervals=len(run.coverage.times), boundary_species=species,
        urban_columns=wrfinput_urban_columns(run))


def prepare_wrf_run(run, directory: Path, *, run_seconds: float | None = None,
                    soil_source=None, boundary_pair_file=None,
                    admit_forecast=None, nest_ground=None) -> WrfTreeInputs:
    """Validate the complete CPU handoff and bind the exact input bytes.

    ``admit_forecast(run, exp)`` is the forecast door's own question about
    memory, asked of the resolved experiment before anything is read.

    ``boundary_pair_file`` (the analysis door's IAU start) is the WRF-form state the boundary's
    first record is the coupling of, when it is not the run's wrfinput: the analysis the IAU
    window forces the background toward.  It is read, held to the first record by the same
    pair check, and bound into the input hashes like every other input file."""
    import re
    import tomllib
    from gpuwm.config import ConfigurationRefused, soil_layer_count
    from gpuwm.core.landuse import initialize_landuse
    from gpuwm.namelist_import import parse_namelist
    from gpuwm.experiment import build_experiment
    from gpuwm.ingest.wrfinput import read_wrfinput, read_wrfbdy
    from gpuwm.prepared_domain_tree_forecast import resolve_execution_plan
    from gpuwm.static.projection import grids_from_projection_config
    from gpuwm.static.wrf_ground import (MovingGround, fine_grounds, planned_start, sea_to_follow, with_months,
                                         wrfinput_ground)
    from gpuwm.wrfinput_door import surface_input_streams

    config = run.toml_text
    if run_seconds is not None:
        # Not an inline copy of "the window is capped by the forcing" any
        # more: gpuwm/metem_forecast.py reaches the same function, so the
        # two doors say one sentence about one configuration.
        run_seconds = wrfinput_window_seconds(run, run_seconds)
        config, count = re.subn(r'(?m)^run_seconds\s*=.*$', f'run_seconds = {float(run_seconds)}', config)
        if count != 1:
            raise ValueError('resolved experiment does not carry exactly one run_seconds')
    exp = build_experiment(tomllib.loads(config), source=str(run.namelist_input))
    moving_ground = MovingGround(exp)
    if admit_forecast is not None:
        admit_forecast(run, exp)
    grids = tuple(grids_from_projection_config(exp))
    warm = getattr(run, 'restart_paths', None) is not None
    moving_ground.fine = fine_grounds(moving_ground, nest_ground, directory=run.wrfbdy_path.parent, grids=grids,
                                      files={**run.wrfinput_paths, **run.restart_paths} if warm else run.wrfinput_paths)
    refuse_ground_above_the_coordinate(exp, moving_ground)
    paths = {'adapter_code': Path(__file__).resolve(),
             'state_adapter_code': Path(__file__).with_name('ingest') / 'wrfinput.py',
             'surface_adapter_code': Path(__file__).with_name('ingest') / 'wrfinput_noahmp.py',
             'soil_recovery_code': Path(__file__).with_name('ingest') / 'wrf_soil_recovery.py',
             'nest_initial_code': Path(__file__).with_name('ingest') / 'wrfinput_nest_initial.py',
             'namelist_input': run.namelist_input, 'wrfbdy': run.wrfbdy_path}
    if warm:
        paths['warm_start_code'] = Path(__file__).with_name('ingest') / 'wrfrst.py'
        paths.update({f'wrfrst_d{gid:02d}': path
                      for gid, path in run.restart_paths.items()})
        paths.update({f'wrfinput_d{domain.grid_id:02d}': run.wrfinput_paths[domain.grid_id]
                      for domain in exp.domains if domain.grid_id not in run.restart_paths})
    else:
        paths.update({f'wrfinput_d{gid:02d}': path
                      for gid, path in run.wrfinput_paths.items()})
    from gpuwm.spectral_nudging.prepared import selected as selected_nudging
    for domain in exp.domains:
        controls = selected_nudging(exp, domain.grid_id)
        if controls is not None and controls.grid_sfdda or domain.run.sf_surface_physics == 7 and domain.run.pxlsm_soil_nudge:
            stream_controls = controls if controls is not None and controls.grid_sfdda else domain.run
            from gpuwm.filesystem_paths import time_in_name
            name = stream_controls.sgfdda_inname.replace('<domain>', f'{domain.grid_id:02d}')
            name = name.replace('<date>', time_in_name(exp.start_time.strftime('%Y-%m-%d_%H:%M:%S')))
            paths[f'wrfsfdda_d{domain.grid_id:02d}'] = Path(run.namelist_input).parent / name
            from gpuwm.spectral_nudging.surface_forecast import upper_enabled
            if controls is not None and upper_enabled(controls):
                name = controls.gfdda_inname.replace('<domain>', f'{domain.grid_id:02d}')
                name = name.replace('<date>', time_in_name(exp.start_time.strftime('%Y-%m-%d_%H:%M:%S')))
                paths[f'wrffdda_d{domain.grid_id:02d}'] = Path(run.namelist_input).parent / name
    original_hashes = {name: _sha(path) for name, path in paths.items()}
    surface_sources, surface_intervals = surface_input_streams(exp, run.namelist_input)
    for domain in exp.domains:
        if domain.grid_id in surface_sources:
            sources = surface_sources[domain.grid_id]
            for index, source in enumerate(sources):
                key = f'surface_input_d{domain.grid_id:02d}_{index:04d}'
                paths[key] = source
                original_hashes[key] = _sha(source)
    if surface_sources:
        from gpuwm.surface_analysis import SOURCE_TABLE
        paths['surface_source_table'] = SOURCE_TABLE
        original_hashes['surface_source_table'] = _sha(SOURCE_TABLE)
    from gpuwm.prepared_documents import preparation_directory, json_bytes, write_document

    fractional_values = parse_namelist(run.namelist_input).get('physics', {}).get('fractional_seaice', [0])
    fractional_seaice = bool(fractional_values[0])
    bundles = []
    restored_by_id, nest_starts = {}, {}
    for domain in exp.domains:
        cfg = domain.run
        dimensions = {'west_east':cfg.nx,'west_east_stag':cfg.nx+1,
                      'south_north':cfg.ny,'south_north_stag':cfg.ny+1,
                      'bottom_top':cfg.nz,'bottom_top_stag':cfg.nz+1,
                      'soil_layers_stag':soil_layer_count(cfg)}
        restarted = warm and domain.grid_id in run.restart_paths
        if restarted:
            from gpuwm.ingest.wrfrst import read_wrfrst
            restored = read_wrfrst(run.restart_paths[domain.grid_id],
                                   expected_dimensions=dimensions, cfg=cfg,
                                   nudging_controls=selected_nudging(exp,domain.grid_id))
        else:
            restored = read_wrfinput(run.wrfinput_paths[domain.grid_id], expected_dimensions=dimensions, cfg=cfg,
                                    **({} if soil_source is None else {'soil_source': soil_source}))
        if domain.parent_id != 0 and not restarted:
            # wrf.exe starts an input-file nest by med_nest_initial, not
            # from the file's words: blended terrain, T/QVAPOR at the
            # blended mass, press_adj (gpuwm/ingest/wrfinput_nest_initial.py).
            # The parent is read as WRF holds it when the nest opens, so a
            # nest of a nest blends against its parent's blended HGT; with
            # feedback the parent's own file words then take the nest's
            # (terrain, land and surface fields), as med_nest_feedback
            # leaves them before the parent's second start_domain.
            from gpuwm.ingest.wrfinput_nest_initial import (
                feed_back_file_fields, nest_input_start)
            if domain.parent_id not in restored_by_id:
                raise ConfigurationRefused(
                    f'd{domain.grid_id:02d}: its parent d{domain.parent_id:02d} is not '
                    'read before it; WRF opens a nest from its live parent')
            parent_cfg = next(d for d in exp.domains if d.grid_id == domain.parent_id).run
            nest_start = nest_input_start(
                restored, restored_by_id[domain.parent_id],
                i_parent_start=domain.i_parent_start, j_parent_start=domain.j_parent_start,
                ratio=domain.parent_grid_ratio, spec_bdy_width=exp.spec_bdy_width,
                blend_width=exp.blend_width, hypsometric_opt=int(cfg.hypsometric_opt),
                use_theta_m=int(getattr(cfg, "use_theta_m", 0)))
            nest_starts[domain.grid_id] = nest_start
            restored = nest_start.restored
            # A nest that starts later than its parent leaves the parent's
            # start alone: the parent runs on its own ground until then.
            if (int(exp.feedback) == 1 and domain.spawn is None
                    and exp.domain_start_time(domain.grid_id) == exp.domain_start_time(domain.parent_id)):
                restored_by_id[domain.parent_id] = feed_back_file_fields(
                    restored_by_id[domain.parent_id], restored,
                    i_parent_start=domain.i_parent_start,
                    j_parent_start=domain.j_parent_start,
                    ratio=domain.parent_grid_ratio,
                    spec_zone=int(parent_cfg.spec_zone),
                    smooth_option=int(exp.smooth_option))
        for role, source in getattr(restored, 'soil_recovery', {}).get('input_files', {}).items():
            key = f'soil_recovery_d{domain.grid_id:02d}_{role}'
            paths[key] = Path(source['path'])
            original_hashes[key] = source['sha256']
        restored_by_id[domain.grid_id] = restored
    for domain in exp.domains:
        cfg = domain.run
        restored = restored_by_id[domain.grid_id]
        restarted = warm and domain.grid_id in run.restart_paths
        nest_start = nest_starts.get(domain.grid_id)
        attrs = restored.global_attributes
        names = ('MMINLU', 'NUM_LAND_CAT', 'ISWATER', 'ISLAKE', 'ISICE', 'ISURBAN', 'ISOILWATER')
        missing = sorted(set(names) - set(attrs))
        if missing:
            raise ConfigurationRefused(f'{restored.path}: missing land-use identity {missing}')
        land_attrs = {name: attrs[name] for name in names}
        landuse = initialize_landuse(
            restored.raw['LU_INDEX'], soil_type=restored.raw['ISLTYP'],
            urban_legend=int(getattr(cfg, 'sf_urban_physics', 0)) > 0,
            landmask=restored.raw['LANDMASK'], snow=restored.raw['SNOW'],
            xice=restored.raw.get('XICE', restored.raw.get('SEAICE')),
            valid_time=(run.restart_clock.valid_time if restarted
                        else planned_start(exp, domain.grid_id)),
            cen_lat=float(attrs['CEN_LAT']),
            mminlu=str(attrs['MMINLU']), iswater=int(attrs['ISWATER']),
            islake=int(attrs['ISLAKE']), isice=int(attrs['ISICE']),
            isoilwater=int(attrs['ISOILWATER']), fractional_seaice=fractional_seaice,
            soil_temperature=restored.raw['TSLB'], sst=restored.raw.get('SST'),
            # real.exe already wrote the monthly ALBBCK (fraction, water
            # 0.08) and SNOALB into wrfinput; under usemonalb landuse_init
            # leaves them in place, so they are handed over as they are.
            usemonalb=bool(getattr(cfg, 'usemonalb', False)),
            albbck_monthly=restored.raw.get('ALBBCK'),
            snoalb=restored.raw.get('SNOALB'))
        static = {name:restored.raw[name] for name in ('LANDMASK','LU_INDEX','ISLTYP','MAPFAC_M','MAPFAC_U','MAPFAC_V','F','E')}
        if moving_ground.moves:
            # What a nest is built again from after a move, under the names every other door has for it.
            static.update({name: value for name, value in with_months(wrfinput_ground(restored.raw)).items()
                           if name not in static})
        static['HGT_M'] = restored.raw['HGT']
        if domain.grid_id in moving_ground.plans:
            static['HGT_M'] = moving_ground.start_terrain(
                domain.grid_id, restored.raw['HGT'] if nest_start is None else nest_start.ht_fine,
                next(bundle for bundle in bundles if bundle.grid_id == domain.parent_id).static_fields['HGT_M'],
                blended=restored.raw['HGT'])
        state_key = ('wrfrst' if restarted else 'wrfinput')
        bundles.append(WrfDomainBundle(domain.grid_id, restored, MappingProxyType(static),
                       MappingProxyType({state_key: original_hashes[f'{state_key}_d{domain.grid_id:02d}']}),
                       landuse, WrfLanduseIdentity(MappingProxyType(land_attrs)),
                       fractional_seaice, nest_start))
    pair_restored = None
    if boundary_pair_file is not None:
        root_cfg = exp.root.run
        paths['boundary_pair'] = Path(boundary_pair_file)
        original_hashes['boundary_pair'] = _sha(paths['boundary_pair'])
        pair_restored = read_wrfinput(
            paths['boundary_pair'], cfg=root_cfg,
            expected_dimensions={'west_east': root_cfg.nx, 'west_east_stag': root_cfg.nx + 1,
                                 'south_north': root_cfg.ny, 'south_north_stag': root_cfg.ny + 1,
                                 'bottom_top': root_cfg.nz, 'bottom_top_stag': root_cfg.nz + 1,
                                 'soil_layers_stag': soil_layer_count(root_cfg)},
            **({} if soil_source is None else {'soil_source': soil_source}))
    derived_numbers = set()
    boundaries = read_wrfbdy(run.wrfbdy_path, run_seconds=exp.run_seconds,
                            restored=bundles[0].restored,
                            derived_numbers=derived_numbers,
                            forcing_interval_seconds=run.coverage.forcing_interval_seconds,
                            spec_bdy_width=exp.root.run.spec_bdy_width,
                            cfg=exp.root.run, pair_restored=pair_restored,
                            use_linear_export=getattr(run, "edge_hold", None) is not None)
    forcing_hours = tuple((t-exp.start_time).total_seconds()/3600
                          for t in (*run.coverage.times, run.coverage.end))
    cadence = int(run.coverage.forcing_interval_seconds)
    advection = {}
    if getattr(run, "edge_advect_minutes", None) is not None:
        from gpuwm.ingest.wrfinput import advect_wrf_boundaries
        from gpuwm.wrfinput_door import edge_advection_step
        step = edge_advection_step(run.coverage, run.edge_advect_minutes)
        restored = bundles[0].restored
        attributes = restored.global_attributes
        boundaries = advect_wrf_boundaries(
            boundaries, restored.raw, dx=float(attributes["DX"]),
            dy=float(attributes["DY"]), seconds=step)
        forcing_hours = tuple(iv.start_seconds/3600 for iv in boundaries.intervals)
        forcing_hours += (boundaries.intervals[-1].end_seconds/3600,)
        advection["edge_advection"] = dict(
            experimental=True, method="bidirectional_tangential_wind",
            fields=["qv", "theta", "u", "v"], source_seconds=cadence,
            interval_seconds=step)
        print(f"Experimental WRF edge advection along each side for qv, theta, "
              f"u and v every {step} s from {cadence} s records", flush=True)
        cadence = step
    from gpuwm.ingest.wrfinput_radar import prepare as prepare_radar_tendency
    radar_tendencies = prepare_radar_tendency(run, exp)
    if radar_tendencies:
        from gpuwm.core.streaming import with_radar_slots
        exp = with_radar_slots(exp, max(len(each.slots) for each in radar_tendencies.values()))
    for name, path in paths.items():
        if _sha(path) != original_hashes[name]:
            raise ValueError(f'{path}: changed while its input fields were read')
    directory, reused = preparation_directory(
        directory, receipt='wrf-import.json', source_files=original_hashes,
        documents={'experiment.toml': config.encode('utf-8')})
    directory.mkdir(parents=True, exist_ok=reused)
    surface_analyses = {}
    late_starts = {nest.grid_id: nest.start_time for nest in getattr(run, 'delayed_nests', ())}
    late_starts.update({domain.grid_id: planned_start(exp, domain.grid_id) for domain in exp.domains
                        if getattr(domain, 'spawn', None) is not None})
    for gid, sources in surface_sources.items():
        from gpuwm.surface_analysis import prepare_analysis
        output = directory / f'surface-d{gid:02d}'
        manifest = output / 'manifest.json'
        if not reused:
            # A restart's folder need hold no wrfinput: its own file is on the
            # same grid.  The start file's sea ice comes first where it is there.
            manifest = prepare_analysis(run.wrfinput_paths.get(gid) or run.restart_paths[gid], [('wrf-lower-boundary', source) for source in sources], output, interval_seconds=surface_intervals[gid],
                                        domain_start=late_starts.get(gid))
        surface_analyses[gid] = manifest
        for artifact in sorted(output.iterdir()):
            if artifact.is_file():
                paths[f'surface_d{gid:02d}_{artifact.name}'] = artifact
    config_path = directory/'experiment.toml'
    write_document(config_path, config.encode('utf-8'), reused=reused)
    receipt_path = directory/'wrf-import.json'
    receipt = {'schema':'gpuwm-wrf-input-import-v1', 'source_files':original_hashes, **advection,
               'initial_temperature': ('THM is the moist prognostic; T is dry history'
                   if int(getattr(exp.domains[0].run, 'use_theta_m', 0))
                   else 'T is dry perturbation potential temperature'),
               'boundary_temperature':(
                   'moist coupled theta retained in the selected prognostic variable'
                   if int(getattr(exp.domains[0].run, 'use_theta_m', 0)) else
                   'moist coupled THM converted to dry theta at each forcing time'
                   if int(bundles[0].restored.global_attributes['USE_THETA_M']) == 1
                   else 'dry perturbation potential temperature'),
               'vertical_coordinate':'file ZNW, compared with explicit namelist eta when present',
               'initial_boundary_pair':'verified for every consumed field and side',
               'surface_input_dispositions': {
                   f'd{bundle.grid_id:02d}': dict(bundle.restored.surface_input_dispositions)
                   for bundle in bundles},
               'soil_unit_conversions': {
                   f'd{bundle.grid_id:02d}': dict(bundle.restored.soil_unit_conversions)
                   for bundle in bundles if bundle.restored.soil_unit_conversions},
               'soil_source_recovery': {
                   f'd{bundle.grid_id:02d}': dict(bundle.restored.soil_recovery)
                   for bundle in bundles if getattr(bundle.restored, 'soil_recovery', {})},
               **({'nest_initialization': {
                   f'd{bundle.grid_id:02d}': dict(bundle.nest_start.receipt)
                   for bundle in bundles if bundle.nest_start is not None}}
                  if any(bundle.nest_start is not None for bundle in bundles) else {}),
               **({'radar_tendency': {
                   f'd{gid:02d}': tendency.receipt()
                   for gid, tendency in sorted(radar_tendencies.items())}}
                  if radar_tendencies else {}),
               'namelist_translation':asdict(run.substitution_report),
               'namelist_translation_text':run.substitution_report.format()}
    if getattr(run, "edge_hold", None) is not None:
        from gpuwm.ingest.lateral_bc import _HYDROMETEOR_RING_FIELDS
        fields = sorted(_HYDROMETEOR_RING_FIELDS.intersection(boundaries.intervals[0].fields))
        receipt["edge_hold"] = {"envelope_km": run.edge_hold, "fields": fields}
        status = " ".join(fields) if fields else "inactive, no linear condensate supplied"
        if derived_numbers:
            receipt["edge_hold"]["experimental_morrison_numbers"] = sorted(derived_numbers)
            status += ", experimental number closure for " + " ".join(sorted(derived_numbers))
        print(f"WRF edge hold {run.edge_hold:g} km, {status}", flush=True)
    if warm:
        clock = run.restart_clock
        receipt['initial_temperature'] = (
            'THM_2 retained as moist prognostic theta (USE_THETA_M = 1)'
            if int(getattr(exp.domains[0].run, 'use_theta_m', 0)) else
            'THM_2 converted to dry theta with QVAPOR (USE_THETA_M = 1)'
            if bundles[0].restored.warm_start.use_theta_m == 1
            else 'THM_2 is dry perturbation potential temperature')
        receipt['warm_start'] = {
            'restart_files': {f'd{gid:02d}': str(path)
                              for gid, path in run.restart_paths.items()},
            'restart_instant': clock.valid_time.strftime('%Y-%m-%d_%H:%M:%S'),
            'simulation_start': clock.simulation_start.strftime('%Y-%m-%d_%H:%M:%S'),
            'itimestep': clock.itimestep, 'dt_seconds': clock.dt_seconds,
            **({} if clock.last_step is None else
               {'adaptive_last_step_seconds': float(clock.last_step)}),
            'elapsed_seconds': clock.elapsed_seconds,
            'dtbc_seconds': clock.dtbc_seconds,
            'declared_changes': list(run.restart_notes),
            'read_checks': {f'd{bundle.grid_id:02d}': dict(bundle.restored.warm_start.checks)
                            for bundle in bundles if _restarted(bundle)},
            'variable_dispositions': {
                f'd{bundle.grid_id:02d}': dict(bundle.restored.warm_start.dispositions)
                for bundle in bundles if _restarted(bundle)},
        }
    corridors = None
    if moving_ground.moves:
        corridors, receipt['moving_ground'] = moving_ground.corridors(
            {bundle.grid_id: {**wrfinput_ground(bundle.restored.raw), 'HGT_M': bundle.static_fields['HGT_M']}
             for bundle in bundles},
            {bundle.grid_id: bundle.geog_selection.landuse_global_attrs() for bundle in bundles})
        from gpuwm.ingest.wrfinput import wrf_base_at
        for bundle in bundles:
            if bundle.grid_id in corridors:
                corridors[bundle.grid_id] = replace(corridors[bundle.grid_id], base_at=wrf_base_at(
                    bundle.restored, int(getattr(exp.domain(bundle.grid_id).run, 'hypsometric_opt', 2))))
        links, said = sea_to_follow(
            exp, surface_analyses, directory=directory, fractional=fractional_seaice,
            domains={bundle.grid_id: (grid, bundle.static_fields, bundle.geog_selection.landuse_global_attrs(),
                                      (bundle.restored.raw['XLAT'], bundle.restored.raw['XLONG']))
                     for bundle, grid in zip(bundles, grids)})
        surface_analyses.update(links)
        for line in (*moving_ground.lines(receipt['moving_ground']), *said):
            print(f'WRF import: {line}', flush=True)
    write_document(receipt_path, json_bytes(receipt), reused=reused)
    paths.update(experiment_config=config_path, preparation_receipt=receipt_path)
    hashes = {name:_sha(path) for name,path in paths.items()}
    return WrfTreeInputs(directory, config_path, exp, grids, tuple(bundles),
                         forcing_hours, cadence,
                         MappingProxyType({'handoff': 'WRF restart' if warm else 'WRF real.exe',
                                           'forcing_origin':'not declared by input files',
                                           **advection,
                                           **({'edge_hold': receipt['edge_hold']}
                                              if 'edge_hold' in receipt else {})}),
                         resolve_execution_plan(exp), MappingProxyType(hashes),
                         MappingProxyType(paths), boundaries,
                         radar_tendencies=MappingProxyType(radar_tendencies),
                         statics_corridor=corridors,
surface_analyses=MappingProxyType(surface_analyses))


def lake_plan_lines(run, *, restart=None):
    """What each domain's lakes will start from, for plan review and the dry run.

    The wrfinput files hold the lake mask the run starts on: the file's
    own ``LAKEMASK`` for a domain that runs the lake model
    (``sf_lake_physics = 1``, ``wrfinput_lake_physics_inputs``), and
    otherwise ``LU_INDEX == ISLAKE``, what ``initialize_landuse`` below
    makes the run's ``lakemask``.  So with ``lake_state_source = "auto"``
    each line is the run's own decision on that domain's lake cells
    (:func:`gpuwm.ingest.lake_state.input_plan_sentences`).  A WRF warm
    start restores its lakes from the wrfrst files, as a checkpoint resume
    does from its checkpoint (``skips_analysis_on_resume``), and either
    is one line that names no request.

    The resolved run is read as the door reads ``lake_state_note``: a
    stand-in that carries no domains or no input files (the launcher's
    unit tests hand the door one) has nothing to plan and gets no line.
    A :class:`gpuwm.wrfinput_door.WrfinputRun` always carries both.
    """
    from gpuwm.ingest.lake_state import input_plan_sentences
    experiment = getattr(run, 'experiment', None)
    if not getattr(experiment, 'domains', None):
        return []
    if restart is None and getattr(run, 'restart_paths', None):
        return input_plan_sentences(experiment, {}, latitude='XLAT', longitude='XLONG',
                                    restart=True, resume_source='the WRF restart files (wrfrst)')
    paths = getattr(run, 'wrfinput_paths', None)
    if restart is None and not paths:
        return []
    return input_plan_sentences(experiment, paths or {}, latitude='XLAT', longitude='XLONG',
                                lake_mask_record='LAKEMASK', restart=restart)


def refuse_incomplete_wrfinput(run):
    """Refuse the start files the forecast would refuse, from their variable names alone (the dry run's check).

    THE BREAKAGE THIS PREVENTS: a dry run printed its plan for a wrfinput without QNCCN under WDM6, and the forecast
    stopped on that file once it held a card."""
    from gpuwm import netcdf_bridge
    from gpuwm.config import ConfigurationRefused
    from gpuwm.ingest.wrfinput import missing_required_wrfinput
    paths = getattr(run, 'wrfinput_paths', None)
    if not paths or getattr(run, 'restart_paths', None):
        return
    for domain in run.experiment.domains:
        path = paths[domain.grid_id]
        with netcdf_bridge.open_dataset(path) as dataset:
            missing = missing_required_wrfinput(
                dict.fromkeys(dataset.variables), domain.run,
                attrs={name: getattr(dataset, name) for name in dataset.ncattrs()})
        if missing:
            raise ConfigurationRefused(f"{path} is missing mapped WRF variable(s): {missing}")


def announce_wrf_substitutions(run, receipt_path):
    """Show the actual scheme changes; retain the full translator record.

    A declared divergence (``item.reason``) prints its reason: the user is
    handing over a WRF run and must read, at the terminal, that ArWen will
    integrate a different variable and why.
    """
    for notice in getattr(run.substitution_report, "notices", ()):
        if notice.startswith("Thermal prognostic:"):
            print(f"WRF import: {notice}", flush=True)
    for item in run.substitution_report.substitutions:
        print(f'WRF import: {item.wrf_name} ({item.key}={item.wrf_value}) '
              f'→ {item.gpuwm_name} ({item.gpuwm_key}={item.gpuwm_value}).'
              + (f'  Declared divergence: {item.reason}' if item.reason else ''),
              flush=True)
    if run.substitution_report.substitutions:
        print(f'WRF import details: {receipt_path}', flush=True)


def announce_warm_start(run, experiment=None):
    """Say at the terminal what a warm start continues, and what changed."""
    clock = getattr(run, 'restart_clock', None)
    if clock is None:
        return
    from datetime import timedelta
    experiment = run.experiment if experiment is None else experiment
    end = experiment.start_time + timedelta(seconds=float(experiment.run_seconds))
    print(f'WRF warm start: {clock.path} at '
          f'{clock.valid_time:%Y-%m-%d_%H:%M:%S}, step {clock.itimestep} '
          + (f'of {clock.dt_seconds:g} s' if clock.last_step is None else
             f'(adaptive, the last one {float(clock.last_step):g} s)')
          + f' from {clock.simulation_start:%Y-%m-%d_%H:%M:%S}; '
          f'the run ends {end:%Y-%m-%d_%H:%M:%S}',
          flush=True)
    for note in run.restart_notes:
        print(f'WRF warm start: declared change: {note}', flush=True)


def worker_exit_status(code):
    """Preserve a worker failure and name a terminating signal to the caller."""
    from gpuwm.products_missing import MAPS_NOT_DRAWN_EXIT
    if code in (0, MAPS_NOT_DRAWN_EXIT):  # a finished forecast; the worker said what it did not draw
        return code
    import sys
    from gpuwm.runplan import StageExitError
    print(str(StageExitError('WRF forecast worker', code)), file=sys.stderr)
    return min(255, 128 - code) if code < 0 else code


def run_forecast_worker(command, env):
    """Run a WRF-input door's forecast worker; returns its exit code.

    THE BREAKAGES THIS PREVENTS.  ``subprocess.run`` answers a Ctrl-C by
    killing the worker a quarter of a second later, while it writes the
    restart file in flight and its last history: the first Ctrl-C now waits
    for the worker, which got the same signal, as long as ``gpuwm go`` waits
    for its stage, and a second one ends the wait.  And a door killed by pid
    left its worker running with the card held: the worker now ends with the
    door (gpuwm.parent_death), as ``gpuwm go``'s and ``gpuwm run``'s do.
    """
    import os
    import signal
    import subprocess
    import threading

    from gpuwm.explain import said_environment
    from gpuwm.parent_death import child_environment
    from gpuwm.signal_report import is_plain_interrupt
    from gpuwm.supervisor import INTERRUPTED_WORKER_WAIT_SECONDS

    env = {**env, **child_environment(), **said_environment()}
    if (os.name != 'posix' or threading.current_thread() is not threading.main_thread()
            or not is_plain_interrupt(signal.getsignal(signal.SIGINT))):
        return subprocess.run(command, env=env, check=False).returncode
    waiting = []

    def first(_number, _frame):
        signal.signal(signal.SIGINT, signal.default_int_handler)
        limit = threading.Timer(INTERRUPTED_WORKER_WAIT_SECONDS,
                                os.kill, (os.getpid(), signal.SIGINT))
        limit.daemon = True
        waiting.append(limit)
        limit.start()

    before = signal.signal(signal.SIGINT, first)
    try:
        code = subprocess.run(command, env=env, check=False).returncode
    finally:
        for limit in waiting:
            limit.cancel()
        signal.signal(signal.SIGINT, before)
    if waiting:
        raise KeyboardInterrupt
    return code


#: Where a WRF-input door's pictures go when no ``--render-dir`` was
#: given.  Named once, and claimed once: the early render of the first
#: committed frame and the finalize render at the end have to file into
#: ONE folder, or the receipt that licenses the finalize skip describes
#: a directory nothing looks in.
RENDER_ROOT_NAME = 'png'


def announce_render_readiness(door: str, *, announce: bool = True) -> str | None:
    """Say at plan review whether this install can draw, and how to fix it.

    Asked of :func:`gpuwm.go_cli.render_extra_missing`, which is the one
    answer ``gpuwm go``'s render stage already uses, so a WRF-input run
    and a chained run cannot disagree about whether this install draws.

    An absent renderer is ANNOUNCED, never refused: the forecast is
    worth running without pictures.  What it must not be is discovered
    at the end, which is what happens when the question is asked after
    the forecast: this is called before a card is selected or reserved,
    so the reader who needs `gpuwm setup` reads it while nothing is
    running.

    ``announce=False`` asks the same question and keeps the answer
    quiet.  The supervised re-launch re-enters this door in a child
    process, after the parent has already printed the pair at plan
    review, and one run that cannot draw is one message and not two.
    """

    from gpuwm.go_cli import render_extra_missing

    missing = render_extra_missing()
    if missing is not None and announce:
        print(f'{door}: this run will draw no pictures: {missing}', flush=True)
        print('  remedy: gpuwm setup', flush=True)
        print('  # stages the rust render engine, which draws the full '
              'catalog', flush=True)
    return missing


def door_render_plan(outdir, *, render_products=None, render_dir=None,
                     init=None, can_draw=True, restart=None) -> dict:
    """The plan dict this run's pictures are drawn from, claimed once.

    The very dict :func:`gpuwm.go_cli.render_command` and
    :func:`gpuwm.go_cli._render_stage` take, so a WRF-input run composes
    the same render command every other door composes and its products
    land where ``gpuwm render`` looks for them.

    The run folder is claimed HERE, before the forecast opens, through
    :func:`gpuwm.run_stamp.resolve` -- the single answer every front
    door asks.  ``render_command`` hardcodes ``--run-stamp off``
    (:func:`gpuwm.run_stamp.stage_flags`), which is a stage saying the
    folder is claimed above it; something has to do the claiming, and a
    door that left it to the render stage would have got no folder and
    no ``latest-run.txt`` at all.  Claiming it before the run is what
    makes the early render and the finalize render share one folder.

    ``render_products = 'none'`` claims nothing: the stage skips itself
    with its own sentence, and an unclaimed folder is not created.
    ``can_draw=False`` claims nothing for the same reason and from the
    same answer the announcement above was made from: an install
    without the render engine draws nothing, and a stamped run folder
    per run that never receives a picture is a directory a reader opens
    for nothing.

    ``restart`` is the checkpoint a resumed run continues, carried as the
    staged chain's plan carries it (``runplan._chain_render_plan``): the
    resumed run's maps take the colour scales the run held before it
    (:func:`gpuwm.colour_scales.run_hold`), and its first whole hour is
    drawn with the frames saved before the checkpoint
    (:mod:`gpuwm.restart_render`).  THE BREAKAGE: this plan carried no
    checkpoint, so ``gpuwm run --restart`` drew into
    ``segment-NNN/png/run-...`` with an empty ``colour-scales``, and its
    2 m temperature fell back to the standard -60..120 F scale where the
    run held 35..105 F (gpuwm 3.0.15 real-case run c3).
    """

    from gpuwm import run_stamp

    outdir = Path(outdir)
    root = (outdir / RENDER_ROOT_NAME if render_dir is None
            else Path(render_dir))
    plan = {'run': outdir, 'wrfout_dir': outdir / 'wrfout',
            'render': root, 'render_products': render_products}
    if restart is not None:
        plan['restart'] = restart
    if not can_draw or str(render_products or '').strip().lower() == 'none':
        return plan
    plan['render'] = run_stamp.resolve(root, init=init, create=True,
                                       publish=False)
    return plan


def arm_door_first_products(plan: dict, *, outdir, started):
    """This door's renders of each committed frame as it lands, or ``None``.

    Built by the shared
    :func:`gpuwm.prepared_single_domain_forecast._route_owned_first_products`
    rather than by a second decision here, so "did this run ask for
    pictures early?" is answered for these two doors exactly as it is
    answered for every other one: off by ABSENCE of a product spec,
    off for ``none``, on otherwise.
    """

    from gpuwm import prepared_single_domain_forecast as prepared_single

    return prepared_single._route_owned_first_products(
        _first_products_arguments(plan), outdir=Path(outdir), observer=None, started=started)


def _first_products_arguments(plan):
    from types import SimpleNamespace
    return SimpleNamespace(render_products=plan['render_products'], render_dir=plan['render'],
                           restart=plan.get('restart'))


def run_door_tree(inputs, *, plan, outdir, restart, started, initialization, **options):
    """The forecast of a door that reads WRF's own files, with its early maps; the maps' owner of the last attempt.

    THE BREAKAGE THIS PREVENTS: ``gpuwm go`` and ``gpuwm run CONFIG`` go back to a checkpoint and on with shorter steps
    when a forecast loses stability (:mod:`gpuwm.stability_retry`); from wrfinput and met_em files a run whose nest
    moves or starts late, or whose step is fixed, ended there. ``initialization`` makes the start of each attempt from
    its inputs; an analysis (``--analysis``) goes on from a checkpoint as it does in a run carried on by hand.
    """

    from gpuwm import prepared_single_domain_forecast as prepared_single, stability_retry
    from gpuwm.prepared_domain_tree_forecast import run_prepared_tree

    first_products = arm_door_first_products(plan, outdir=outdir, started=started)
    retry = stability_retry.StepRetry(getattr(inputs, 'experiment', None), outdir, restart=restart)
    while True:
        try:
            bound = retry.bound(inputs)
            with retry.leg():
                run_prepared_tree(bound, output_directory=outdir, restart=restart,
                                  initialization=initialization(bound), **options,
                                  **({} if first_products is None else {'first_products': first_products}))
            retry.finished()
            return first_products
        except BaseException as error:
            again = (retry.after(error, prepared_single._failure_clock(error, 0.0))
                     if isinstance(error, Exception) else None)
            if again is None:
                stop_door_renders(first_products, error)
                raise
        # Outside the handler: its traceback held the attempt's arrays on the card.
        restart, bound = again.restart, None
        first_products = prepared_single._go_on_shorter_steps(
            _first_products_arguments(plan), again, outdir=Path(outdir), observer=None,
            first_products=first_products, started=started)


def stop_door_renders(first_products, error: BaseException) -> None:
    """Stop this door's renders with a forecast that did not finish.

    A stop draws nothing more (the desktop and the terminal kill a run
    5 s after asking it to stop); a failure finishes drawing the frames
    it wrote rather than let the render die mid-picture with this
    process.  Nothing raises: the forecast's own failure is the news.
    """

    if first_products is None:
        return
    try:
        if isinstance(error, KeyboardInterrupt):
            getattr(first_products, 'halt', lambda: None)()
        else:
            first_products.wait()
    except BaseException:  # noqa: BLE001 - the failure is the news
        pass


def draw_door_products(plan: dict, *, first_products=None, door: str) -> bool:
    """Draw this run's pictures, then publish the pointer to them.

    The stage is :func:`gpuwm.go_cli._render_stage` verbatim, trigger
    included: the early render is joined and its digest-verified frame
    is dropped from this stage's list, so a frame drawn at second 46 is
    not redrawn at the end.

    ``latest-run.txt`` is published HERE, and only once a PNG is on
    disk.  The stage cannot publish it -- it runs with ``--run-stamp
    off``, so :mod:`gpuwm.render` allocates no folder of its own and its
    own pointer write is a no-op -- and a pointer written before
    anything was drawn names an empty folder, which is the one thing a
    script following the documented pointer must never read.
    """

    from types import SimpleNamespace

    from gpuwm import go_cli, run_stamp

    drawn = go_cli._render_stage(
        plan, explain=False, door=door,
        observer=SimpleNamespace(first_products=first_products))
    folder = Path(plan['render'])
    if drawn and run_stamp.is_run_folder(folder) and next(folder.rglob('*.png'), None):
        run_stamp.record_latest(folder.parent, folder)
    return drawn


def door_products_exit(plan: dict, *, drawn: bool, door: str) -> int:
    """0, or :data:`gpuwm.products_missing.MAPS_NOT_DRAWN_EXIT` when this run asked for maps and drew none.

    The same answer `gpuwm go` gives (:func:`gpuwm.go_cli.draw_finished_run`): the forecast is kept, the run's
    ``products-missing.json`` names the maps, the reason and the `gpuwm render` line that draws them, and the run
    says so in its last lines. THE BREAKAGE THIS PREVENTS: `gpuwm run --wrfinput` said "this run will draw no
    pictures" at its start and exited 0 at its end (four-card machine, job 4151, 21 Dec 2026).
    """

    import sys

    from gpuwm import go_cli, products_missing

    products = str(plan.get('render_products') or '').strip()
    row = go_cli.windowed_undrawn_row(plan)
    if row is None:
        if drawn or products.lower() == 'none':
            return 0
        why = go_cli.render_extra_missing() or 'the renderer drew no picture'
        try:
            draw = go_cli._drawing_line(plan)
        except Exception:  # noqa: BLE001 - the row still names the maps and why
            draw = None
        row = products_missing.missing_row(f'maps ({products})' if products else 'maps', why, draw)
    rows = [*[r for r in products_missing.read(plan['run'])
              if str(r.get('products') or '').split(' ')[0] != 'maps'], row]
    products_missing.write(plan['run'], rows)
    code = products_missing.exit_code(rows)
    print(f'{door}: warning: {products_missing.sentence([row])}', file=sys.stderr, flush=True)
    print(products_missing.exit_sentence(door, code), file=sys.stderr, flush=True)
    return code


WRF_VERSION_HELP = ("WRF inputs: run the scheme versions of this WRF release, such as 4.6.1. Without it real.exe's "
                    "files run the release their TITLE names, and this engine's own files run its own versions")


def parse_scheme_selectors(items):
    """``--scheme KEY=VALUE`` items as a dict (None when absent)."""
    if not items:
        return None
    from gpuwm.wrfinput_door import check_scheme_selectors
    selectors = {}
    for item in items:
        key, sep, value = str(item).partition("=")
        if not sep or not key.strip() or not value.strip():
            raise SystemExit(f"--scheme {item!r}: write KEY=VALUE, e.g. bl_mynn_version=wrf_480")
        selectors[key.strip()] = value.strip()
    check_scheme_selectors(selectors)
    return selectors


def refuse_ground_above_the_coordinate(exp, moving_ground):
    """Fine ground a nest reaches, against the vertical coordinate its wrfinput files were made with."""
    from gpuwm.vertical_adaptation import TerrainField, survey_vertical_coordinate
    grounds = [TerrainField(f'd{gid:02d} ground it moves over', terrain, float(exp.domain(gid).run.base_temp))
               for gid, terrain in moving_ground.highest()]
    vertical = exp.vertical
    if not grounds or not vertical.eta_levels:
        return
    found = survey_vertical_coordinate(np.asarray(vertical.eta_levels, dtype=np.float64), vertical.hybrid_opt,
                                       vertical.etac, vertical.p_top, grounds)
    if found is not None and found.adapted:
        from gpuwm.config import ConfigurationRefused
        raise ConfigurationRefused(
            f'the fine ground a nest reaches is too high for etac = {vertical.etac:g}, which the wrfinput files are '
            f'made with: {found.sentence()}. Make the files again with etac = {found.etac:g} or less in &dynamics, or '
            'take --nest-ground parent')


def build_parser(*, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument('--wrfinput', type=Path, required=True, help='real.exe directory with wrfinput, wrfbdy and namelist.input')
    parser.add_argument('--soil-source', type=Path, default=None, metavar='DIR',
                        help='original met_em and producing Vtable directory for automatic soil recovery; defaults to the WRF input directory')
    parser.add_argument('--rrtmg-variant', choices=('rrtmg_legacy','rte-rrtmgp'), default=None, help='preserve WRF RRTMG by default; choose rte-rrtmgp explicitly to change radiation')
    from gpuwm.ingest.lake_state import add_lake_state_arguments
    add_lake_state_arguments(parser)
    from gpuwm.static.wrf_ground import add_nest_ground_argument
    add_nest_ground_argument(parser)
    from gpuwm.wrfinput_door import add_edge_advection_argument, add_edge_hold_argument
    add_edge_hold_argument(parser)
    add_edge_advection_argument(parser)
    parser.add_argument('--thompson-version', choices=('wrf_461','wrf_44'), default=None,
                        help="classic Thompson generation; default: the one the files' producer TITLE names")
    from gpuwm.namelist_import import wrf_version_argument
    parser.add_argument('--wrf-version', type=wrf_version_argument, default=None, metavar='VERSION',
                        help=WRF_VERSION_HELP)
    parser.add_argument('--cu-gf-version', choices=('gfl_873b414','wrf_461'), default=None,
                        help="cu_physics=3: wrf_461 is the Grell-Freitas of WRF before 4.8, gfl_873b414 that of WRF 4.8.0 and "
                             "4.8.1; default: the one of the release the files' TITLE names, else gfl_873b414")
    parser.add_argument('--scheme', action='append', default=None, metavar='KEY=VALUE',
                        help="name one scheme generation selector the run uses (repeatable), e.g. "
                             "bl_mynn_version=wrf_480; it wins over the release the files' TITLE "
                             "names. Only the generation selectors in "
                             "gpuwm.wrfinput_door.SCHEME_SELECTORS are accepted")
    parser.add_argument('--urban-ucm-generation', choices=('wrf_471','wrf_480'), default=None)
    parser.add_argument('--urban-treeoption', type=int, choices=(0,1), default=None)
    parser.add_argument('--urban-ttscheme', type=int, choices=(0,1), default=None)
    parser.add_argument('--urban-fvg', type=float, default=None)
    parser.add_argument('--urban-table-dir', default=None)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--run-seconds', type=float, help='shorten the run inside the supplied boundary coverage')
    parser.add_argument('--io-mode', choices=('history','none'), default='history')
    parser.add_argument('--restart', type=Path)
    parser.add_argument('--restart-from', type=Path, default=None, metavar='WRFRST',
                        help='continue a WRF run from its wrfrst_d01 restart file (warm start)')
    parser.add_argument('--checkpoint-at', default=None, metavar='TIMES',
                        help='write only these scheduled checkpoints: comma-separated WRF valid times '
                             '(2022-06-13_22:00:00) or `end`; each must be a restart_interval instant of '
                             'the run.  Absent writes every scheduled checkpoint')
    parser.add_argument('--health-debug', action='store_true')
    from gpuwm.ensemble.door import add_arguments
    add_arguments(parser)
    parser.add_argument('--ensemble-request', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--products', dest='render_products', default=None, metavar='LIST',
                        help='which product plots this run draws, in gpuwm render\'s own spelling: '
                             'a comma-separated list, `all`, or `none` for no pictures.  '
                             'Absent draws the default catalog at the end of the run')
    parser.add_argument('--render-dir', type=Path, default=None, metavar='DIR',
                        help='where this run\'s pictures go; defaults to OUTDIR/' + RENDER_ROOT_NAME)
    add_progress_arguments(parser)
    parser.add_argument('--allow-shared-gpu', action='store_true',
                        help='proceed when another CUDA compute process holds the selected GPU. The requested configuration is retained')
    from gpuwm.metem_door import METEM_TILES_MODES
    parser.add_argument('--tiles', choices=METEM_TILES_MODES, default=None,
                        help="run each domain in tiles, one after another: 'auto' when the card cannot "
                             "hold it whole, 'on' always, 'off' never. Default: auto")
    from gpuwm.tiles_flags import add_argument as add_tiles_limit
    add_tiles_limit(parser)
    # THE BREAKAGE IT PREVENTS: this module is a door of its own (a leg
    # executor leg's argv, `python -m gpuwm.wrfinput_forecast`), and without
    # the flag a leg could not skip the priced envelope that `gpuwm run
    # --wrfinput --no-memory-gate` skips, so a briefly busy card refused it
    # resident and the whole leg streamed through host memory.
    parser.add_argument('--no-memory-gate', action='store_true', dest='no_memory_gate',
                        help='run a case whose priced peak envelope exceeds this card\'s free memory '
                             'anyway, as `gpuwm run --no-memory-gate` does: the envelope is an upper '
                             'bound and the card\'s own allocation then decides')
    parser.add_argument('--no-supervise', action='store_true',
                        help='integrate in this process without reserving an exclusive GPU')
    parser.add_argument('--benchmark', action='store_true',
                        help='time the forecast as a benchmark: no products, no post-run '
                             'verification, then a read, init, first step, steps and write summary')
    from gpuwm.da.analysis_door import add_analysis_arguments
    add_analysis_arguments(parser, worker=True)
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--_output-owner', help=argparse.SUPPRESS)
    return parser


DOOR = 'gpuwm run --wrfinput'


def _door_initialization(initialization, plan_path, outdir):
    """``initialization``, or the analysis door's wrapper of it when a plan was resolved."""
    if plan_path is None:
        return initialization
    from gpuwm.da.analysis_door import AnalysisInitialization, load_plan
    return AnalysisInitialization(initialization, load_plan(plan_path), outdir=outdir)


def run_wrf_forecast(directory, outdir, *, run_seconds=None, restart=None,
                     io_mode="history", health_debug=False, gpu_uuid=None,
                     exclusive_gpu=True, rrtmg_variant=None,
                     thompson_version=None, urban_ucm_generation=None, cu_gf_version=None,
                     urban_controls=None, scheme_selectors=None, wrf_version=None,
                     render_products=None, render_dir=None,
                     progress_options=None, relaunched=False, allow_shared_gpu=False,
                     output_owner=None, soil_source=None, ensemble_request=None,
                     restart_from=None, benchmark=False, analysis=None,
                     checkpoint_at=None, lake_state=None, lake_state_path=None, edge_hold=None,
                     edge_advect_minutes=None, tiles=None, tiles_vram_gib=None, nest_ground=None):
    import os
    import sys
    import time
    from gpuwm.go_cli import admit_render_products
    # WRF-directory go/run launches share the same catalog admission as
    # configured go launches: an invalid name must fail before integration.
    admit_render_products(render_products)
    from gpuwm.stage_reuse import claim_run_output
    from gpuwm.wrfinput_door import resolve_wrfinput_run
    started = time.perf_counter()
    from gpuwm import checkpoint_schedule
    # Parsed here, at plan review, so a malformed value is refused before
    # a card is reserved; resolved against the run's clock in the worker.
    checkpoint_instants = checkpoint_schedule.parse(checkpoint_at)
    marks = None
    if benchmark:
        # NV recipe dry run, D6: a timed run draws nothing and verifies
        # nothing after the forecast, and says where its wall clock went.
        from gpuwm import benchmark_timing
        if render_products is not None and str(render_products).strip().lower() != 'none':
            raise ValueError(f'--benchmark draws no products; --products {render_products} '
                             'asks for some. Drop one of the two')
        render_products = 'none'
        marks = benchmark_timing.Marks()
        marks.mark('read_start')
    from gpuwm.ensemble.door import request_for_inputs, production_run_scope
    request = request_for_inputs(override=ensemble_request)
    # THE ANALYSIS DOOR (gpuwm.da.analysis_door).  The parent checks the
    # bundle against the run and writes the plan, rewriting the run's inputs
    # (the analysis or its background as the wrfinput, the boundary rebased
    # onto it); the worker reads the plan and applies or forces the
    # increment once the tree is restored.  Resolved before anything else
    # reads the directory, so every check below is the rewritten run's.
    analysis_plan = None
    fresh_analysis_work = None
    if analysis is not None and analysis.get('plan') is not None:
        from gpuwm.da.analysis_door import load_plan
        analysis_plan = Path(analysis['plan'])
        load_plan(analysis_plan)
    elif analysis is not None:
        from gpuwm.da.analysis_door import resolve as resolve_analysis
        # One member filed as a pool (--member-pool: members 1, no recipe) is one forecast from one analysis.
        if request is not None and (request.members != 1 or request.recipe is not None):
            raise ValueError('--analysis starts one forecast from one analysis; a member roster runs one '
                             'process per member, each with its own bundle (the cycle driver does)')
        resolved = resolve_analysis(analysis, directory=Path(directory), outdir=Path(outdir),
                                    run_seconds=run_seconds, restart=restart,
                                    restart_from=restart_from, soil_source=soil_source)
        if resolved['plan'] is not None:
            if restart is None:
                fresh_analysis_work = Path(resolved['plan']).parent
            directory = resolved['directory']
            soil_source = resolved['soil_source']
            analysis_plan = Path(resolved['plan'])
            defaults = resolved['forecast_defaults']
            if rrtmg_variant is None and 'rrtmg_variant' in defaults:
                rrtmg_variant = defaults['rrtmg_variant']
            if thompson_version is None and 'thompson_version' in defaults:
                thompson_version = defaults['thompson_version']
            if urban_ucm_generation is None and 'urban_ucm_generation' in defaults:
                urban_ucm_generation = defaults['urban_ucm_generation']
            for key in ('urban_treeoption', 'urban_ttscheme', 'urban_fvg'):
                if key in defaults and key not in (urban_controls or {}):
                    urban_controls = dict(urban_controls or {})
                    urban_controls[key] = defaults[key]
    from gpuwm.ensemble.calibration_admission import refuse_native_random
    refuse_native_random(directory)
    from gpuwm.tiles_flags import effective_mode
    tiles = effective_mode(tiles, tiles_vram_gib)
    run = resolve_wrfinput_run(directory, rrtmg_variant=rrtmg_variant,
                               restart_from=restart_from,
                               urban_ucm_generation=urban_ucm_generation, urban_controls=urban_controls,
                               cu_gf_version=cu_gf_version,
                               scheme_selectors=scheme_selectors,
                               **({} if wrf_version is None else {"wrf_version": wrf_version}),
                               lake_state=lake_state, lake_state_path=lake_state_path,
                               **({} if edge_advect_minutes is None else
                                  {"edge_advect_minutes": edge_advect_minutes}),
                               **({} if edge_hold is None else {"edge_hold": edge_hold}),
                               **({} if tiles is None else {"tiles": tiles}),
                               **({} if tiles_vram_gib is None else {"tiles_vram_gib": tiles_vram_gib}),
                               **({} if thompson_version is None else {"thompson_version":thompson_version}))
    if restart is not None:
        from gpuwm.wrfinput_door import SCHEME_SELECTORS, keep_checkpoint_settings
        run = keep_checkpoint_settings(run, restart, stated={
            *(scheme_selectors or ()), *(urban_controls or ()),
            *(() if cu_gf_version is None else ('cu_gf_version',)),
            *(() if rrtmg_variant is None else ('ra_rrtmg_variant',)),
            *(() if wrf_version is None else (*SCHEME_SELECTORS, 'hailcast_version', 'bl_mynn_mixaerosols'))})
    if not relaunched:
        from gpuwm.namelist_import import announce_import_warnings
        announce_import_warnings(getattr(run, 'substitution_report', None), DOOR)
        for nest in getattr(run, 'delayed_nests', ()):
            print(f'{DOOR}: {nest.sentence(run.experiment.start_time)}.', flush=True)
    lake_state_note = getattr(run, 'lake_state_note', None)
    if lake_state_note is not None and not relaunched:
        print(f'{DOOR}: {lake_state_note}.', flush=True)
    # What the lakes will start from, at plan review, as the met_em door
    # says it.  This door printed a lake line only when --lake-state was
    # given, so a plain run (lake_state_source = "auto") learned whether
    # GLSEA was asked only from the forecast's own line.  A --lake-state
    # forcing or ROW choice printed its own line above and gets no second.
    if not relaunched and (lake_state_note is None or lake_state == 'auto'):
        for line in lake_plan_lines(run, restart=restart):
            print(f'{DOOR}: {line}', flush=True)
    if run_seconds is not None:
        wrfinput_window_seconds(run, run_seconds)
    from gpuwm.tables import _ensure_for_load as ensure
    ensure(run.experiment)
    # PLAN REVIEW, and it happens here rather than in the worker child
    # for one reason: everything below this in the supervised branch
    # takes a card.  A bad --outdir used to reach the reader as
    # [Errno 17] from inside the child, after select_gpu, GPUFileLock
    # and preflight_exclusive_gpu had reserved a GPU for a run that was
    # never going to start.
    try:
        output_claim = claim_run_output(outdir, flag='--outdir',
                                  protected_roots=(Path(directory),),
                                  resume=restart, owner_token=output_owner)
    except (ValueError, FileExistsError) as error:
        print(f'{DOOR}: --outdir refused: {error}', file=sys.stderr)
        if fresh_analysis_work is not None:
            import shutil
            shutil.rmtree(fresh_analysis_work, ignore_errors=True)
        return 2
    outdir = output_claim.path
    try:
        # Identity review includes the cold versus stepped surface-state
        # contract, before a supervised worker selects or reserves a card.
        # `relaunched` is the supervised child of the branch below, which
        # has already said this at plan review in the terminal both
        # processes print to.
        missing = announce_render_readiness(DOOR, announce=not relaunched)
        if exclusive_gpu:
            from gpuwm.supervisor import priced_reservation_bytes
            from gpuwm.ensemble.supervised_devices import input_device_lease
            command = [sys.executable, '-m', 'gpuwm.wrfinput_forecast',
                       '--wrfinput', str(Path(directory).resolve()),
                       '--outdir', str(outdir), '--io-mode', io_mode, '--_worker',
                       '--_output-owner', output_claim.token]
            if rrtmg_variant is not None:
                command += ['--rrtmg-variant', rrtmg_variant]
            if edge_hold is not None:
                command += ['--edge-hold', str(edge_hold)]
            if edge_advect_minutes is not None:
                command += ['--edge-advect-minutes', str(edge_advect_minutes)]
            if tiles is not None:
                command += ['--tiles', tiles]
            if tiles_vram_gib is not None:
                command += ['--tiles-vram-gib', repr(float(tiles_vram_gib))]
            if lake_state is not None:
                command += ['--lake-state', lake_state]
            if lake_state_path is not None:
                command += ['--lake-state-path', str(Path(lake_state_path).resolve())]
            if thompson_version is not None:
                command += ['--thompson-version', thompson_version]
            if cu_gf_version is not None:
                command += ['--cu-gf-version', cu_gf_version]
            for key, value in (scheme_selectors or {}).items():
                command += ['--scheme', f'{key}={value}']
            if wrf_version is not None:
                command += ['--wrf-version', wrf_version]
            if urban_ucm_generation is not None:
                command += ['--urban-ucm-generation', urban_ucm_generation]
            for key,value in (urban_controls or {}).items():
                command += ['--'+key.replace('_','-'), str(value)]
            if nest_ground is not None:
                from gpuwm.static.wrf_ground import nest_ground_word
                command += ['--nest-ground', nest_ground_word(nest_ground)]
            if soil_source is not None:
                from gpuwm.filesystem_paths import canonical_path
                command += ['--soil-source', str(canonical_path(soil_source))]
            if run_seconds is not None:
                command += ['--run-seconds', str(run_seconds)]
            if restart is not None:
                command += ['--restart', str(Path(restart).resolve())]
            if restart_from is not None:
                command += ['--restart-from', str(Path(restart_from).resolve())]
            if health_debug:
                command += ['--health-debug']
            if request is not None:
                import json
                command += ['--ensemble-request', json.dumps(request.receipt())]
            # The worker is this door's real body, so a flag this door was
            # given and did not pass on is a flag that did nothing.
            if render_products is not None:
                command += ['--products', str(render_products)]
            if render_dir is not None:
                command += ['--render-dir', str(Path(render_dir).resolve())]
            if benchmark:
                command += ['--benchmark']
            if checkpoint_instants is not None:
                command += ['--checkpoint-at', ','.join(checkpoint_instants)]
            if analysis_plan is not None:
                command += ['--analysis-plan', str(analysis_plan)]
            command += ProgressOptions.worker_flags(progress_options)
            urban_columns = wrfinput_urban_columns(run)
            pricing = ({} if urban_columns is None else
                       {'urban_columns': urban_columns})
            if edge_hold is not None:
                # The worker will validate the producer's inventory. Reserve
                # for all five possible masses and their scheme's moments.
                from gpuwm.boundary_fields import BOUNDARY_HYDROMETEOR_MASSES
                pricing['source'] = BOUNDARY_HYDROMETEOR_MASSES
            # An explicit hidden-device mask is a process constraint. Do
            # not select/reserve a physical card or reveal it on relaunch.
            from contextlib import nullcontext
            inherited_mask = os.environ.get('CUDA_VISIBLE_DEVICES')
            hidden = inherited_mask is not None and inherited_mask.strip() in ('', '-1')
            lease = (nullcontext(inherited_mask) if hidden else input_device_lease(
                request, gpu_uuid=gpu_uuid, run_id=f'wrf-input-{os.getpid()}',
                allow_shared_gpu=allow_shared_gpu, tiles_of=(run.experiment, pricing),
                reservation_bytes=priced_reservation_bytes(run.experiment, **pricing)))
            with lease as cuda_mask:
                # Priced against THIS run's reservation through the same
                # function `gpuwm run` prices from, so a co-tenant admitted
                # at one door is admitted at the other.
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=cuda_mask)
                if marks is not None:
                    # The door's own share of the start-up, for the worker's
                    # summary (benchmark_timing.DOOR_MARKS_ENV).
                    env[benchmark_timing.DOOR_MARKS_ENV] = benchmark_timing.door_marks(
                        marks, spawn=time.time())
                status = worker_exit_status(run_forecast_worker(command, env))
            if benchmark and status == 0:
                benchmark_timing.report(
                    outdir, process_start=benchmark_timing.process_start_unix())
            return status
        if gpu_uuid is not None:
            raise ValueError('--gpu-uuid requires the default fresh worker; remove --no-supervise')
        from gpuwm.go_cli import GoStageFailed
        from gpuwm.filesystem_paths import io_path
        worker_output = io_path(outdir)
        # NV recipe dry run, D5: step 1 compiled the dycore's diffusion
        # units (32 s of a 33.5 s first step on a warm kernel cache);
        # they now compile on a background thread while the input is read.
        from gpuwm import kernel_prewarm
        # Prebuilt kernel images under a mounted cache (gpuwm.kernel_cache_seed);
        # nothing when GPUWM_KERNEL_CACHE_SEED is unset.
        from gpuwm import kernel_cache_seed, kernel_prebuild
        kernel_cache_seed.seed()
        # GPUWM_KERNEL_RECORD: what this run compiles, for a prebuild on
        # other cards (gpuwm.kernel_prebuild); nothing when unset.
        kernel_prebuild.install_recorder()
        # The configuration's whole kernel set compiles on every core while
        # the input is read (gpuwm.kernel_plan), not one module at a time
        # inside step 1.
        kernel_prewarm.take_forecast_decision(getattr(run, 'experiment', None))
        kernel_prewarm.start_plan(getattr(run, 'experiment', None))
        prewarm = kernel_prewarm.start_for(getattr(run, 'experiment', None))
        plan_document = None
        if analysis_plan is not None:
            from gpuwm.da.analysis_door import load_plan
            plan_document = load_plan(analysis_plan)
        if marks is not None:
            marks.mark('prepare_start')
        inputs = prepare_wrf_run(run, worker_output/'input', run_seconds=run_seconds,
                                 admit_forecast=admit_wrf_forecast,
                                 **({} if soil_source is None else {'soil_source': soil_source}),
                                 **({} if nest_ground is None else {'nest_ground': nest_ground}),
                                 **({} if plan_document is None or not plan_document.get('boundary_pair_file')
                                    else {'boundary_pair_file': plan_document['boundary_pair_file']}))
        if marks is not None:
            marks.mark('read_end')
        announce_wrf_substitutions(run, inputs.prepared_root/'wrf-import.json')
        announce_warm_start(run, inputs.experiment)
        plan = door_render_plan(worker_output, render_products=render_products,
                                render_dir=None if render_dir is None else io_path(render_dir),
                                init=inputs.experiment.start_time,
                                can_draw=missing is None,
                                restart=None if restart is None else io_path(restart))
        from gpuwm.ensemble.door import request_with_the_namelists_patterns
        from gpuwm.ensemble.run_patterns import patterns_of_the_namelist
        written = inputs.prepared_root/'experiment.toml'
        request = request_with_the_namelists_patterns(request, written)
        with (production_run_scope(request, output_directory=worker_output, render_products=render_products),
              patterns_of_the_namelist(request, written, restart=restart)):
            begins = (WrfInitialization if getattr(run, 'restart_paths', None) is None
                      else WrfRestartInitialization)
            with checkpoint_schedule.selected(checkpoint_instants):
                first_products = run_door_tree(
                    inputs, plan=plan, outdir=worker_output, started=started,
                    restart=None if restart is None else io_path(restart),
                    initialization=lambda bound: _door_initialization(begins(bound), analysis_plan, worker_output),
                    io_mode=io_mode, health_debug=health_debug, progress_options=progress_options)
            if marks is not None:
                if prewarm is not None:
                    marks.values['kernel_prewarm'] = prewarm.receipt()
                from gpuwm import kernel_plan
                marks.values['kernel_plan'] = kernel_plan.receipt()
                marks.write(worker_output)
                if not relaunched:
                    benchmark_timing.report(
                        worker_output, process_start=benchmark_timing.process_start_unix())
                return 0
            try:
                drawn = draw_door_products(plan, first_products=first_products, door=DOOR)
            except GoStageFailed as failure:
                # The forecast is on disk and finished; the pictures are not.
                print(f'{DOOR}: the forecast finished and its output is in {outdir}; '
                      f'the render stage exited {failure.code}.', file=sys.stderr)
                return failure.code
            return door_products_exit(plan, drawn=drawn, door=DOOR)
        return 0
    finally:
        output_claim.close()


def analysis_request(args):
    from gpuwm.da.analysis_door import request_from_args
    return request_from_args(args)


def said_in_one_sentence() -> tuple:
    """The errors a WRF-file door prints as its own sentence, with exit 2; anything else is a fault and keeps its traceback.

    THE BREAKAGE (30 Dec 2026): another program filled the card between the check of ``gpuwm run --met-em`` and its start 25 s
    later, and the run ended in 73 lines of three chained tracebacks, exit 1, with the sentence that says what works last.
    """
    from tilestream.autoplan import CannotPlan

    from gpuwm.core.streaming import StreamingRefused
    from gpuwm.ingest.memory_refusal import InitializationMemoryRefused

    return ValueError, OSError, NetcdfFileError, CannotPlan, StreamingRefused, InitializationMemoryRefused


def main(argv=None, *, in_process=False, prog=None):
    """The door.  ``in_process=True`` runs the forecast in this process (the
    worker's body, as ``gpuwm run --no-supervise`` does) instead of a fresh
    supervised worker: the warm leg executor (:mod:`gpuwm.leg_executor`)
    runs successive legs this way on the card it was started on."""
    args = build_parser(prog=prog).parse_args(argv)
    try:
        from gpuwm.ensemble.calibration_admission import refuse_public_arguments
        refuse_public_arguments(args)
        from gpuwm.provenance_gate import announce
        announce(DOOR)
        import json
        from gpuwm.ensemble.door import request_for_inputs
        request = request_for_inputs(
            override=None if args.ensemble_request is None else json.loads(args.ensemble_request),
            members=args.members, keep_member_files=args.keep_member_files)
        # The flags reach the resident admission in this process and in the
        # worker it starts (gpuwm.core.resident_admission), as from `gpuwm run`.
        from gpuwm.core.resident_admission import memory_gate_override, shared_gpu_scope
        with memory_gate_override(args.no_memory_gate), shared_gpu_scope(args.allow_shared_gpu):
            return _run_from_args(args, request, in_process=in_process)
    except Exception as error:
        if not isinstance(error, said_in_one_sentence()):
            raise
        import sys
        print(f'{DOOR}: {error.sentence() if isinstance(error, NetcdfFileError) else error}', file=sys.stderr)
        return 2


def _run_from_args(args, request, *, in_process):
    return run_wrf_forecast(args.wrfinput, args.outdir, run_seconds=args.run_seconds,
                           restart=args.restart, io_mode=args.io_mode,
                           health_debug=args.health_debug,
                           exclusive_gpu=not (args._worker or in_process or args.no_supervise),
                           rrtmg_variant=args.rrtmg_variant,
                           thompson_version=args.thompson_version,
                           cu_gf_version=args.cu_gf_version,
                           scheme_selectors=parse_scheme_selectors(args.scheme),
                           wrf_version=args.wrf_version,
                           urban_ucm_generation=args.urban_ucm_generation,
                           urban_controls={key:getattr(args,key) for key in ("urban_treeoption","urban_ttscheme","urban_fvg","urban_table_dir") if getattr(args,key) is not None},
                           render_products=args.render_products,
                           render_dir=args.render_dir,
                           progress_options=ProgressOptions.from_args(args),
                           relaunched=args._worker,
                           allow_shared_gpu=args.allow_shared_gpu,
                           output_owner=args._output_owner, soil_source=args.soil_source,
                           restart_from=args.restart_from, benchmark=args.benchmark,
                           analysis=analysis_request(args),
                           checkpoint_at=args.checkpoint_at,
                           lake_state=args.lake_state, lake_state_path=args.lake_state_path,
                           edge_hold=args.edge_hold,
                           edge_advect_minutes=args.edge_advect_minutes,
                           **({} if args.nest_ground is None else {"nest_ground": args.nest_ground}),
                           **({} if args.tiles is None else {"tiles": args.tiles}),
                           **({} if args.tiles_vram_gib is None else
                              {"tiles_vram_gib": args.tiles_vram_gib}),
                           **({} if request is None else {"ensemble_request": request.receipt()}))


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        # Asked for: a stop, not a crash with a traceback.
        raise SystemExit(130) from None
