"""Startup-only DFI device storage, priced before a resident restore.

Array names follow ModelDfiState, DeviceDfiState and DfiPhysicsInitialization.
History uses the existing complete field inventory. Calendar and descriptor
entries are explicit upper bounds, not measured allocator corrections.
"""
from math import ceil


def window_shapes(run):
    """What a window of a tiled domain holds during the filter's passes (:mod:`gpuwm.core.dfi_tiles`).

    The sums that reach the filtered state, and the two fields WRF samples in
    another form than the model holds.  Everything else of the filter works on
    row slabs between the passes, while no window is on the card.
    """
    if not run.dfi_opt:
        return {}
    from gpuwm.core.dfi_model import MOIST_NAMES, SCALAR_NAMES
    from gpuwm.ingest.wrfinput import active_moisture_map
    nz,ny,nx = run.nz,run.ny,run.nx
    mass,full = (nz,ny,nx),(nz+1,ny,nx)
    shapes = {'sum/mu_2':(ny,nx),'sum/u_2':(nz,ny,nx+1),'sum/v_2':(nz,ny+1,nx),
              'sum/w_2':full,'sum/ph_2':full,'sum/t_2':mass,'sum/tke_2_bound':mass,'native/t_2':mass}
    if run.dfi_savehydmeteors:
        shapes.update({'sum/p':mass,'sum/pb':mass,'sum/phb':full,'sum/QVAPOR':mass,'native/p':mass})
    else:
        active = active_moisture_map(run)
        shapes.update({'sum/'+name:mass for name in MOIST_NAMES+SCALAR_NAMES if name in active})
    return shapes


def cell_bytes(run):
    """``(card, host)`` bytes of the filter: a cell of a window, a cell of a tiled domain.

    In main memory are the sums, the water the filter keeps beside them with
    ``dfi_savehydmeteors``, and the one set of history fields it writes at a time.
    """
    from math import prod
    from gpuwm.core.dfi_model import MOIST_NAMES, SCALAR_NAMES
    from gpuwm.ingest.wrfinput import active_moisture_map
    from gpuwm.io.history_layout import history_frame_bytes
    shapes,cells = window_shapes(run),run.nz*run.ny*run.nx
    host = sum(prod(shape) for name,shape in shapes.items() if name.startswith('sum/'))
    if run.dfi_savehydmeteors:
        active = active_moisture_map(run)
        host += (3+sum(name in active for name in MOIST_NAMES+SCALAR_NAMES))*cells
    host *= 4
    if run.dfi_write_filtered_input or run.dfi_write_dfi_history:
        host += history_frame_bytes(run,include_reflectivity=False)
    return 4*sum(map(prod,shapes.values()))/cells,host/cells


def startup_shapes(domain, *, step_seconds=None, store_slab=False):
    """What the filter holds of a domain on the card, or of one row slab of a domain built in main memory.

    A slab takes no step: it has no radiation calendar, no graph and no history of its own.
    """
    cfg = domain.run
    if not cfg.dfi_opt:
        return {}
    from gpuwm.config import soil_layer_count
    from gpuwm.core.dfi_model import MOIST_NAMES, SCALAR_NAMES
    from gpuwm.ingest.wrfinput import active_moisture_map
    from gpuwm.core.dfi_runtime import lifecycle
    from gpuwm.io.history_layout import history_frame_bytes
    from gpuwm.wrf_exact import ENABLED, DIAGNOSTICS_ENABLED

    nz,ny,nx = cfg.nz,cfg.ny,cfg.nx
    mass,full,surface = (nz,ny,nx),(nz+1,ny,nx),(ny,nx)
    soil = (soil_layer_count(cfg),ny,nx)
    active = active_moisture_map(cfg)
    moisture = (1+sum(n in active for n in MOIST_NAMES),*mass)
    scalar = (1+sum(n in active for n in SCALAR_NAMES),*mass)
    shapes = {'diagnostic/ww':full,'diagnostic/php':mass,'diagnostic/ph0':full,
        'binding/moist':moisture,'binding/scalar':scalar,
        'binding/re_cloud':mass,'binding/re_ice':mass,'binding/re_snow':mass,
        'saved/moist':moisture,'saved/scalar':scalar,'saved/rh':mass,
        'saved/re_cloud':mass,'saved/re_ice':mass,'saved/re_snow':mass}
    for name in ('t_2','php','p','tke_2','al','alt','pb'):
        shapes['saved/'+name] = mass
    for name in ('w_2','ww','phb','ph0','ph_2'):
        shapes['saved/'+name] = full
    shapes.update({'saved/mu_2':surface,'saved/u_2':(nz,ny,nx+1),
                   'saved/v_2':(nz,ny+1,nx)})
    for name in ('snow','snowh','snowc','canwat','tsk'):
        shapes['saved/'+name] = surface
    for name in ('tslb','smois'):
        shapes['saved/'+name] = soil
    if cfg.sf_surface_physics == 3:
        for name in ('qvg','tsnav','soilt1'):
            shapes['saved/'+name] = surface
        for name in ('smfr3d','keepfr3dflag'):
            shapes['saved/'+name] = soil
    for name in ('pb','alb','thb','dphb_resid'):
        shapes['base/'+name] = mass
    shapes.update({'base/phb':full,'base/mub':surface})
    if not ENABLED:
        shapes['binding/t_2'] = mass
    if not DIAGNOSTICS_ENABLED:
        shapes['binding/p'] = mass
    # Missing model TKE uses the native inactive carrier; a selected TKE
    # scheme aliases its existing carrier. Charging the mass array covers both.
    shapes['binding/inactive_tke_bound'] = mass
    for name in ('effc','effi','effs'):
        shapes['base/'+name+'_bound'] = mass
    phases,_ = lifecycle(cfg.dfi_opt,cfg.dfi_bckstop_seconds,cfg.dfi_fwdstop_seconds)
    dt = (step_seconds if step_seconds is not None else
          cfg.time_step_dfi if cfg.time_step_dfi > 0 else cfg.dt)
    steps = max(ceil(abs(p.stop-p.start)/dt) for p in phases)
    shapes['coefficients'] = (steps+1,)
    # uint64 descriptor rows and driver graph metadata are charged in
    # four-byte units. 64 KiB per solve bounds the added DFI event/row
    # descriptors without folding them into unrelated forecast storage.
    if store_slab:
        return shapes
    shapes['graph_descriptor_bound'] = (16384*(steps+1),)
    from gpuwm.core.dfi_graph import capture_enabled
    if capture_enabled() and (cfg.ra_physics or cfg.ra_lw_physics or cfg.ra_sw_physics):
        # Staged for a captured pass only. Per-time coszen, 64-bit day/night indices and the shipped
        # climatology interpolation. The native climatology has fewer
        # than 128 levels; model+128 also covers the model extensions.
        shapes['calendar_bound'] = (steps+1,ny,nx,nz+128+3)
    if cfg.dfi_write_dfi_history:
        interval = float(domain.history_interval_s)
        count = max(1 if interval <= 0 else
                    1+int(abs(p.stop-p.start)//interval) for p in phases)
        frame = history_frame_bytes(cfg,include_reflectivity=False)
        shapes['history_snapshots_bound'] = (count*((frame+3)//4),)
    return shapes
