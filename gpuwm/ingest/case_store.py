"""Storage orchestration for a case initialized without a resident GPU state."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gpuwm.ingest.memory_refusal import InitializationMemoryRefused


def _host(value):
    return np.array(value.get() if hasattr(value, 'get') else value, copy=True)


def _physics_soil(surface):
    return SimpleNamespace(**{
        name: surface.fields[key] for name, key in {
            'tsk': 'TSK', 'soil_temperature': 'TSLB',
            'soil_moisture': 'SMOIS', 'liquid_moisture': 'SH2O',
            'deep_soil_temperature': 'TMN', 'xice': 'SEAICE',
            'snow_water': 'SNOW', 'snow_depth': 'SNOWH',
        }.items()})


@dataclass(frozen=True)
class CaseStoreRequest:
    """An internal storage choice; the preprocessing engine stays explicit."""

    path: Path
    backend: str = 'auto'
    resources: dict | None = None
    admissions: list = field(default_factory=list)
    single_domain_pbl_cadence: bool = True


@dataclass(frozen=True)
class CasePhysicsContext:
    """The resolved case inputs that are not in a prepared surface bundle."""

    vertical: object
    reconciled_soil_type: np.ndarray
    sst: np.ndarray
    trace_gas_overrides: object
    radiation_column_chunk: int
    cam_ozone: object = None
    single_domain_pbl_cadence: bool = True
    #: The cells the soil ingest made sea ice.  The sealed surface does not
    #: carry them, and XICE does not tell: ``seaice_threshold`` under
    #: ``fractional_seaice = 1`` leaves a cell it converted at XICE 0.
    sea_ice_cells: object = None
    #: The forcing's skin before open water took the SST: the ice skin of a
    #: lake the lake analysis has frozen and the forcing ran as water.
    input_skin: object = None

    def __call__(self, result, cfg, met, surface, static, landuse_attrs,
                 grid, valid_time, *, row_start, domain_rows,
                 center_lat=None, constant_glw_wm2=None):
        from gpuwm.runtime import (
            _initialize_real_case_physics, apply_single_domain_pbl_cadence,
        )

        if self.reconciled_soil_type.shape != (domain_rows, cfg.nx):
            raise ValueError('resolved soil categories differ from the case grid')
        rows = slice(row_start, row_start + cfg.ny)
        soil = _physics_soil(surface)
        if self.sea_ice_cells is not None:
            soil.sea_ice_cells = self.sea_ice_cells[rows]
        soil_fields = {'SST': self.sst[rows]}
        if self.input_skin is not None:
            soil_fields['SKINTEMP'] = self.input_skin[rows]
        cam = self.cam_ozone
        if cam is not None:
            from dataclasses import replace
            lat, lon = grid.latlon_mass()
            cam = replace(cam, latitude_deg=lat, longitude_deg=lon)
        _initialize_real_case_physics(
            result, cfg, met, soil, soil_fields, static,
            landuse_attrs, grid, valid_time, vertical=self.vertical,
            reconciled_soil_type=self.reconciled_soil_type[rows],
            trace_gas_overrides=self.trace_gas_overrides,
            radiation_column_chunk=self.radiation_column_chunk,
            center_lat=center_lat, constant_glw_wm2=constant_glw_wm2,
            **({"cam_ozone": cam} if cam is not None else {}))
        # The frozen ordinary loop makes this choice before its first step.
        # Apply it before the slab template is cloned into tile buffers.
        if self.single_domain_pbl_cadence:
            apply_single_domain_pbl_cadence(result.state.physics, cfg)


@dataclass(frozen=True)
class CaseStoreInput:
    path: Path
    identity: dict
    physics: Callable[..., None]
    landuse_attrs: dict
    constant_glw_wm2: float | None
    receipt: dict
    admissions: tuple[dict, ...]


def _write_case_cache(request, *, cfg, vertical, times, initial_result,
                      met, soil, boundaries, domain=None):
    from gpuwm.ingest.prepared_cache import write_prepared_cache
    from gpuwm.native_wrf_contract import canonical_noah_surface

    identity = {
        'schema': 'gpuwm-case-store-initialization-v1',
        'run': asdict(cfg), 'vertical': asdict(vertical),
        'forcing_times': [time.isoformat() for time in times],
        'preprocess_backend': request.backend,
    }
    if domain is not None:
        identity["domain_config"] = {"parent_id": int(domain.parent_id),
                                     "run": identity["run"]}
    # The admissions (the card's budget and the host's free bytes read
    # for this run) ride the initialization receipt's ``memory`` block,
    # not the cache: in its hashed metadata they made the same case's
    # store differ in content digest by the free memory alone (A138).
    receipt = write_prepared_cache(
        request.path, identity=identity, initial_result=initial_result,
        met=met, boundaries=boundaries, surface=canonical_noah_surface(soil))
    return identity, receipt


def write_case_store_input(request, *, cfg, vertical, times, initial_result,
                           met, soil, soil_fields, reconciled_soil_type,
                           boundaries, landuse_attrs, trace_gas_overrides,
                           radiation_column_chunk, constant_glw_wm2, cam_ozone=None):
    """Seal existing initialized arrays, then let the caller release them.

    This is an ephemeral, same-run cache. Its payload hashes are the existing
    prepared-cache contract; source/config provenance is still emitted by
    the ordinary runtime's run capsule.
    """
    identity, receipt = _write_case_cache(
        request, cfg=cfg, vertical=vertical, times=times, initial_result=initial_result,
        met=met, soil=soil, boundaries=boundaries)
    sea_ice = getattr(soil, 'sea_ice_cells', None)
    skin = soil_fields.get('SKINTEMP')
    context = CasePhysicsContext(
        vertical=vertical, reconciled_soil_type=_host(reconciled_soil_type),
        sst=_host(soil_fields.get('SST', soil.tsk)),
        trace_gas_overrides=trace_gas_overrides,
        radiation_column_chunk=radiation_column_chunk, cam_ozone=cam_ozone,
        single_domain_pbl_cadence=request.single_domain_pbl_cadence,
        sea_ice_cells=None if sea_ice is None else _host(sea_ice),
        input_skin=None if skin is None else _host(skin))
    return CaseStoreInput(request.path, identity, context,
                          dict(landuse_attrs), constant_glw_wm2, receipt,
                          tuple(request.admissions))


def seal_child_case(request, initialized, domain, *, exp, data, forcing_times,
                    radiation_parent):
    """Seal the CPU-built nest and initialize its physics a slab at a time."""
    from dataclasses import replace

    from gpuwm.runtime import (GeogSelection, PreparedRealCase,
                               current_sampling_contract, declared_constant_glw,
                               moisture_floor_field_names, prepare_child_case)

    cfg = domain.run
    real = initialized.real
    grid_id = int(domain.grid_id)
    geog = GeogSelection.from_case_data(data, domain_id=grid_id)
    constant_glw = declared_constant_glw(exp)
    identity, receipt = _write_case_cache(
        request, cfg=cfg, vertical=exp.vertical, times=forcing_times,
        initial_result=real, met=initialized.horizontal, soil=initialized.soil,
        boundaries=None, domain=domain)
    sea_ice = getattr(initialized.soil, "sea_ice_cells", None)
    # The records of a nest's sea temperature and ice are found with its whole grid; every slab reads the same ones.
    from gpuwm.surface_series import bind_runtime_series
    sea_records = bind_runtime_series(
        cfg, exp.start_time, grid_id=grid_id, outer_cfg=exp.root.run, exp=exp, grid=initialized.grid,
        static=initialized.static_fields, landuse_attrs=geog.landuse_global_attrs()).surface_analysis

    def initialize_slab(result, cfg, met, surface, static, landuse_attrs,
                        grid, valid_time, *, row_start, domain_rows,
                        center_lat=None, constant_glw_wm2=None):
        slab_exp = replace(exp, domains=tuple(
            replace(dc, run=replace(cfg, surface_analysis=sea_records)) if dc.grid_id == grid_id else dc
            for dc in exp.domains))
        # The experiment makes its domains anew where their tiles carry something of the run (the ozone of legacy
        # RRTMG, nudging, a split): the nest prepared is the one it holds then.
        slab_domain = slab_exp.domain(grid_id)
        soil = _physics_soil(surface)
        if sea_ice is not None:
            soil.sea_ice_cells = sea_ice[row_start:row_start + cfg.ny]
        slab = SimpleNamespace(
            grid=grid, state=result.state, real=result,
            static_fields=static, horizontal=met, soil=soil)
        prepare_child_case(
            slab, slab_domain, exp=slab_exp, data=data, forcing_times=forcing_times,
            radiation_parent=radiation_parent, center_lat=center_lat)

    metadata = SimpleNamespace(**{
        name: getattr(real, name, None) for name in (
            "initial_perturbation", "hydrometeor_initialization",
            "aerosol_initialization", "preparation", *moisture_floor_field_names(real))})
    if cfg.dfi_opt and cfg.dfi_write_filtered_input:
        from gpuwm.wrf_direct import runtime_wrfinput_fields
        metadata.dfi_input_snapshot = runtime_wrfinput_fields(
            real, initialized.horizontal, initialized.soil, initialized.static_fields, initialized.grid,
            cfg, exp.domain_start_time(grid_id))
    return PreparedRealCase(
        cfg=cfg, grid=initialized.grid, static_fields=initialized.static_fields,
        initial_result=metadata, final_analysis=None,
        initial_snow_water_kgm2=np.array(initialized.soil.snow_water, dtype=np.float64),
        forcing_times=tuple(forcing_times), geog_selection=geog,
        static_sampling_contract=current_sampling_contract(),
        store_input=CaseStoreInput(request.path, identity, initialize_slab,
                                  geog.landuse_global_attrs(), constant_glw,
                                  receipt, tuple(request.admissions)))


def case_slabs(prepared, *, valid_time, decision):
    """The sealed cache of a case and how its row slabs are built: ``(path, options)``."""
    from gpuwm.native_wrf_contract import native_static_export_fields

    inputs = prepared.store_input
    if inputs is None:
        raise ValueError('case has no sealed host initialization')
    return inputs.path, dict(
        expected_identity=inputs.identity, cfg=prepared.cfg,
        static=native_static_export_fields(prepared.static_fields, prepared.grid),
        landuse_attrs=inputs.landuse_attrs, grid=prepared.grid, valid_time=valid_time,
        rows_per_slab=min(64, int(decision.tile_ny), int(prepared.cfg.ny)),
        physics_initializer=inputs.physics, constant_glw_wm2=inputs.constant_glw_wm2)


def build_case_store(prepared, *, valid_time, decision, options, log=print, slabs=None):
    """Use the existing row-slab loader and its exact pinned-memory guard.

    ``slabs`` is :func:`case_slabs` of the same case, when the caller needs it afterwards too.
    """
    from dataclasses import replace

    from gpuwm.ingest.prepared_store import store_from_prepared_cache

    path, slab_options = slabs or case_slabs(prepared, valid_time=valid_time, decision=decision)
    inputs = prepared.store_input
    bundle = store_from_prepared_cache(
        path, **slab_options, budget_bytes=options.host_budget_bytes, log=log)
    initial = SimpleNamespace(
        **vars(prepared.initial_result), state=bundle.template,
        coord=bundle.coord, base=bundle.base)
    return replace(prepared, initial_result=initial, store_input=None,
                   streamed_store=bundle, initialization_receipt={
                       'schema': 'gpuwm-case-store-initialization-v1',
                       'preparation': dict(inputs.receipt),
                       'memory': list(inputs.admissions),
                       'store': dict(bundle.receipt),
                       'forcing_clock': 'elapsed_seconds',
                   }), bundle


def initialization_resources(options, *, device_id=None):
    """Read available capacity before initialization allocations begin."""
    from gpuwm.core.preflight import (
        device_memory_probe_subprocess, host_available_bytes,
    )

    if device_id is None:
        probe = device_memory_probe_subprocess()
    else:
        import cupy as cp

        with cp.cuda.Device(device_id):
            free, total = cp.cuda.runtime.memGetInfo()
        probe = {'free_bytes': free, 'total_bytes': total}
    device_budget = None if probe is None else int(probe['free_bytes'])
    configured = options.vram_budget_bytes
    if configured is not None:
        device_budget = (int(configured) if device_budget is None
                         else min(device_budget, int(configured)))
    available_host = host_available_bytes()
    return {'device_budget_bytes': device_budget,
            'host_available_bytes': available_host, 'device_probe': probe}


def admit_case_initialization(request, cfg, met, times):
    """Check the remaining phase's HOST floor, and record both estimates.

    The device half of this check is retired: it ran after horizontal
    interpolation had already allocated on the card, and could only
    refuse.  ``runtime.prepare_real_case`` now prices the whole host-store
    preparation before its first device allocation and runs the
    transforms in batches when the card cannot hold them whole (A65).
    The device estimate is still recorded.  An unknown price never becomes a
    feature refusal.
    """
    from gpuwm.core.preflight import (
        estimate_host_state_initialization, profile_from_device_probe,
    )

    shapes = {name: tuple(int(n) for n in value.shape)
              for name, value in met.fields.items()
              if len(value.shape) in (2, 3)}
    resources = request.resources or {}
    probe = resources.get('device_probe')
    total = None if probe is None else probe.get('total_bytes')
    estimate = estimate_host_state_initialization(
        cfg, analysis_shapes=shapes, forcing_times=len(times),
        vram_gib=None if total is None else int(total)/2**30,
        profile=profile_from_device_probe(probe))
    device_budget = resources.get('device_budget_bytes')
    host_budget = resources.get('host_available_bytes')
    record = {
        'preprocess_backend': request.backend, 'state_backend': 'store',
        'analysis_fields': shapes, 'forcing_times': len(times),
        'device_initialization_envelope_bytes': estimate.device.peak_envelope_bytes,
        'device_budget_bytes': device_budget,
        'host_initialization_floor_bytes': estimate.host_floor_bytes,
        'host_available_bytes': host_budget,
        'scope': 'remaining initialization after horizontal interpolation; host temporaries above the stated floor are unpriced',
    }
    request.admissions.append(record)
    if host_budget is not None and estimate.host_floor_bytes > host_budget:
        raise InitializationMemoryRefused(
            f"Host initialization requires at least {estimate.host_floor_bytes/2**30:.2f} GiB "
            f"against {host_budget/2**30:.2f} GiB available. Free host memory "
            "or reduce the prepared grid.")
    return record


def write_initialization_receipt(outdir, prepared, coverage):
    import json
    from gpuwm.fetch_guard import atomic_write_text

    record = dict(prepared.initialization_receipt or {})
    record['health_coverage'] = coverage
    atomic_write_text(Path(outdir)/'initialization.json',
                      json.dumps(record, indent=2, sort_keys=True, allow_nan=False)+'\n')
