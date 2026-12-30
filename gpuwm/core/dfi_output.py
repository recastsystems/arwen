"""DFI history snapshots and initialized input through the Rust NC writer.

History copies are CUDA graph nodes. Publication and the sole host download
occur after a complete pass, never between its weather solves.
"""
from pathlib import Path
from datetime import timedelta
from contextlib import contextmanager


@contextmanager
def _classic_template(template, directory):
    """Keep classic templates intact; transcribe NetCDF-4 through Rust IO.

    ClassicPatch preserves the template layout, but cannot read HDF5. WRF
    inputs may use either container. Stored-word reads avoid CF masking or
    scaling while the Rust writer carries every variable into CDF-5, whose
    types also accommodate the source's integer attributes.
    """
    template = Path(template)
    with template.open('rb') as source:
        if source.read(3) == b'CDF':
            yield template
            return
    from tempfile import TemporaryDirectory
    from gpuwm.netcdf_bridge import Dataset
    from gpuwm.io.nc_writer_bridge import ClassicSchema
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.dfi-template-',dir=directory) as temporary:
        converted = Path(temporary)/'wrfinput'
        with Dataset(template) as source:
            schema = ClassicSchema('cdf5')
            dimensions = {name:schema.def_dim(name,len(dim),unlimited=dim.isunlimited())
                          for name,dim in source.dimensions.items()}
            for name in source.ncattrs():
                schema.put_global_attr(name,source.getncattr(name))
            variables = {}
            for name,var in source.variables.items():
                index = schema.def_var(name,'S1' if var.is_character else var.dtype,
                                       [dimensions[d] for d in var.dimensions])
                for attr in var.ncattrs():
                    schema.put_var_attr(index,attr,var.getncattr(attr))
                variables[name] = index
            values = source.stored_words(source.variables)
            with schema.create(converted) as writer:
                for name,index in variables.items():
                    var = source.variables[name]
                    if var.dimensions and source.dimensions[var.dimensions[0]].isunlimited():
                        for record in range(var.shape[0]):
                            writer.write_record(record,index,values[name][record])
                    else:
                        writer.write_var(index,values[name])
        yield converted


class _ReaderArrays:
    """The ``array(name)`` face :func:`gpuwm.wrf_direct._wrfinput_fields` reads.

    Breakage this closes: a prepared-cache bundle carries a
    :class:`gpuwm.ingest.prepared_cache.PreparedCacheReader` (``read_array``),
    and the filtered input asked it for ``array``, so every digital-filter
    start from a prepared cache with ``dfi_write_filtered_input`` (the
    default) stopped after its passes with an AttributeError.
    """

    def __init__(self, reader):
        self._reader = reader

    def array(self, name):
        return self._reader.read_array(name)

    @property
    def _arrays(self):
        return self._reader.arrays

    @property
    def header(self):
        return self._reader.header


class DfiOutput:
    #: Grid ids of the nests that start after the filter: they have no filtered input.
    waiting = frozenset()

    def __init__(self, model, start_time, directory, *, waiting=()):
        self.model, self.start_time = model,start_time
        self.waiting = frozenset(waiting)
        self.directory = Path(directory)
        self.frames = []
        self.seen = set()
        #: The first moment of the pass under way that any domain writes, where some are not on the card.
        self.earliest = None
        self.clocks = {n.cfg.grid_id:n.clock for n in model.walk_parent_first()}

    def due(self, node, elapsed, phase):
        """Whether the filter's history has a frame at this time that is not taken yet."""
        if not node.cfg.run.dfi_write_dfi_history:
            return False
        clock = self.clocks[node.cfg.grid_id]
        offset = (elapsed-phase.start)*clock.tick_den
        return (offset == int(offset) and clock.spec.history_offset_due(int(offset))
                and (node.cfg.grid_id,bool(phase.backward),elapsed) not in self.seen)

    def of_store(self, node):
        """The same history for a domain in main memory, whose caller brings the fields.

        Each frame is written as it comes: main memory holds one.  ``begin``
        names the times of a pass, for the start every file of it states.
        """
        from types import SimpleNamespace
        first = {}
        def begin(times, phase):
            first[bool(phase.backward)] = min((t for t in times if self.due(node,t,phase)),default=0)
        def take(elapsed, phase, fields):
            self.seen.add((node.cfg.grid_id,bool(phase.backward),elapsed))
            self._publish(node,elapsed,bool(phase.backward),fields,
                          first[bool(phase.backward)] if self.earliest is None else self.earliest)
        return SimpleNamespace(begin=begin,due=lambda elapsed,phase:self.due(node,elapsed,phase),take=take)

    def capture(self, node, elapsed, phase):
        if not self.due(node,elapsed,phase):
            return
        self.seen.add((node.cfg.grid_id,bool(phase.backward),elapsed))
        import cupy as cp
        from gpuwm.io.wrfout import _device_state_frame
        state = node.state
        driver = state.physics
        if driver is None:
            state.physics = state._dfi_physics_initialization.driver
        try:
            fields = _device_state_frame(state,include_diagnostic_pressure=True)
            frozen = {name:cp.array(value,copy=True,order='C')
                      for name,value in fields.items()}
        finally:
            state.physics = driver
        self.frames.append((node,elapsed,bool(phase.backward),frozen))

    def _write(self, node, elapsed, fields, path, stage, start_seconds=0):
        import cupy as cp
        from gpuwm.ingest.ice_snow import with_start_ice
        from gpuwm.runtime import _metadata_frame, _global_wrf_attrs
        from gpuwm.io.wrfout import WrfoutWriter
        from gpuwm.config import soil_layer_count
        case = self.model._prepared_by_grid_id[node.cfg.grid_id]
        cfg = node.cfg.run
        frame = {name:cp.asnumpy(value) for name,value in fields.items()}
        frame.update(with_start_ice(_metadata_frame(node.grid,case.static_fields,cfg),node.state,case))
        frame.update(getattr(case,'wrf_file_grid',None) or {})
        attrs = _global_wrf_attrs(node.grid,self.start_time+timedelta(seconds=start_seconds),
            simulation_start_time=self.start_time,domain=node.cfg,
            coord=case.initial_result.coord,static_fields=case.static_fields)
        attrs.update(DFI_OPT=cfg.dfi_opt,DFI_STAGE=stage)
        path.parent.mkdir(parents=True,exist_ok=True)
        valid = self.start_time+timedelta(seconds=elapsed)
        with WrfoutWriter(path,nx=cfg.nx,ny=cfg.ny,nz=cfg.nz,dx=cfg.dx,dy=cfg.dy,
                title='WRF digital-filter initialization',global_attrs=attrs,
                field_schema=frame,soil_layers=soil_layer_count(cfg)) as writer:
            writer.write_frame(valid.strftime('%Y-%m-%d_%H:%M:%S'),frame)

    def _publish(self, node, elapsed, backward, fields, earliest):
        from gpuwm.io.wrfout import wrfout_filename
        phase = 'backward' if backward else 'forward'
        valid = self.start_time+timedelta(seconds=elapsed)
        path = self.directory/'dfi'/phase/f'd{node.cfg.grid_id:02d}'/wrfout_filename(valid,node.cfg.grid_id)
        self._write(node,elapsed,fields,path,phase,start_seconds=min(0,earliest))

    def flush(self):
        earliest = min((row[1] for row in self.frames),default=0) if self.earliest is None else self.earliest
        for row in self.frames:
            self._publish(*row,earliest)
        self.frames.clear()

    def initialized(self, elapsed, *, frames=None):
        """``frames`` holds the fields of a domain that is not on the card, by grid id."""
        from gpuwm.io.wrfout import _device_state_frame
        for node in self.model.walk_parent_first():
            if node.cfg.run.dfi_write_filtered_input and node.cfg.grid_id not in self.waiting:
                fields = (frames or {}).get(node.cfg.grid_id)
                if fields is None:
                    fields = _device_state_frame(node.state,include_diagnostic_pressure=True)
                case = self.model._prepared_by_grid_id[node.cfg.grid_id]
                template = getattr(case,'dfi_input_template',None)
                target = self.directory/f'wrfinput_initialized_d{node.cfg.grid_id:02d}'
                if template is None:
                    self._initialized_prepared(node,elapsed,fields,target,case)
                    continue
                import cupy as cp
                import numpy as np
                from gpuwm.io.nc_writer_bridge import ClassicPatch
                from gpuwm.io.wrfout import wrf_axis_array
                from gpuwm.netcdf_bridge import Dataset
                from gpuwm.wrf_direct import filtered_inverse_density
                run = node.cfg.run
                with _classic_template(template,self.directory) as classic, ClassicPatch(classic,target) as patch:
                    if {'AL','ALB'} <= patch.variables.keys():
                        # No frame carries AL: from the filtered fields and the template's own base.
                        with Dataset(classic) as source:
                            base = np.asarray(source.variables['ALB'][0],dtype=np.float32)
                        live = {key:wrf_axis_array(key,cp.asnumpy(fields[key]),nx=run.nx,ny=run.ny,nz=run.nz)
                                for key in ('P','PB','THM','QVAPOR')}
                        fields = {**fields,'AL':filtered_inverse_density(
                            {**live,'ALB':base},use_theta_m=bool(getattr(run,'use_theta_m',0)))}
                    for name,variable in patch.variables.items():
                        if name == 'Times':
                            value = np.frombuffer((self.start_time+timedelta(seconds=elapsed)).
                                strftime('%Y-%m-%d_%H:%M:%S').encode('ascii'),dtype='S1')
                        elif name == 'XTIME':
                            value = np.asarray([elapsed/60.],dtype=variable.dtype)
                        elif name in fields:
                            value = wrf_axis_array(name,cp.asnumpy(fields[name]),
                                nx=node.cfg.run.nx,ny=node.cfg.run.ny,nz=node.cfg.run.nz)
                        else:
                            continue
                        patch.put(name,value,record=0 if variable.is_record else None)

    def _initialized_prepared(self, node, elapsed, fields, target, case):
        """Use the stock input exporter for a prepared-cache initialization.

        History and wrfinput have different mandatory inventories. Reuse
        the existing input contract and fixed geography, then replace its
        live fields with the filtered state. Never label a history file
        as an initialized input.
        """
        import cupy as cp
        import numpy as np
        from gpuwm.io import npfiles
        from dataclasses import asdict
        from gpuwm.config import soil_layer_count
        from gpuwm.io.wrfout import wrf_axis_array
        from gpuwm.wrf_direct import (_load_contract, _physics_contract_bundle,
            _load_static_geometry_receipt, _wrfinput_fields, _land_category_contract,
            _dimensions, _global_updates, _write_wrfinput, filtered_inverse_density)
        cfg = node.cfg.run
        configuration = asdict(cfg)
        valid = self.start_time+timedelta(seconds=elapsed)
        bundle = getattr(case, 'dfi_prepared_bundle', None)
        if bundle is None:
            geometry, snapshot = node.state._dfi_input_snapshot
            values = dict(snapshot)
        else:
            if getattr(bundle,'geometry_receipt_path',None) is None:
                # A met_em start keeps no receipt of its grid: its files bring the geography.
                from contextlib import nullcontext
                from gpuwm.native_wrf_contract import native_geometry_contract
                geometry,geography = native_geometry_contract(node.grid,cfg),nullcontext(bundle.static_fields)
            else:
                geometry, _ = _load_static_geometry_receipt(
                    bundle.geometry_receipt_path,bundle.static_path)
                geography = npfiles.load(bundle.static_path,allow_pickle=False)
            cache = bundle.cache_reader
            if not hasattr(cache,'array'):
                cache = _ReaderArrays(cache)
            with geography as static:
                values = _wrfinput_fields(cache,static,geometry,valid,
                    p_top=float(node.state.p_top),mp_physics=cfg.mp_physics,
                    sf_surface_physics=cfg.sf_surface_physics,
                    num_soil_layers=soil_layer_count(cfg),run_config=configuration)
        for name in values.keys() & fields.keys():
            values[name] = wrf_axis_array(name,cp.asnumpy(fields[name]),
                nx=cfg.nx,ny=cfg.ny,nz=cfg.nz)
        if fields:
            values['AL'] = filtered_inverse_density(values,use_theta_m=bool(getattr(cfg,'use_theta_m',0)))
        contract = _physics_contract_bundle(_load_contract(),cfg.mp_physics,
                                            configuration)['wrfinput']
        contract,land_attrs = _land_category_contract(contract,values)
        attrs = _global_updates(valid_time=valid,nx=cfg.nx,ny=cfg.ny,nz=cfg.nz,
            dx=cfg.dx,dy=cfg.dy,dt=cfg.dt,geometry=geometry,
            run_config=configuration)
        attrs.update(land_attrs)
        attrs.update(START_DATE=self.start_time.strftime('%Y-%m-%d_%H:%M:%S'),
                     SIMULATION_START_DATE=self.start_time.strftime('%Y-%m-%d_%H:%M:%S'))
        attrs.update(GRID_ID=node.cfg.grid_id,PARENT_ID=node.cfg.parent_id,
            I_PARENT_START=node.cfg.i_parent_start,J_PARENT_START=node.cfg.j_parent_start,
            PARENT_GRID_RATIO=node.cfg.parent_grid_ratio)
        target.parent.mkdir(parents=True,exist_ok=True)
        _write_wrfinput(target,contract,_dimensions(contract,nx=cfg.nx,ny=cfg.ny,
            nz=cfg.nz,num_soil_layers=soil_layer_count(cfg)),attrs,values,
            valid.strftime('%Y-%m-%d_%H:%M:%S'),engine='rust')
