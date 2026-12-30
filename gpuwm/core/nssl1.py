"""Pinned native WRF one-moment NSSL driver (legacy options 19 and 21).

Sedimentation executes in parallel over columns; source processes, complete
native condensation cleanup and RADARDD02 execute in parallel over cells.
No host numerical work, device readback or synchronization occurs in a step.
Native CALCNFROMCUTEN only updates number moments; all its guards are false
for ipconc=0 (module_mp_nssl_2mom.F:5624-5713).
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
from gpuwm.core.device_cache import cuda_cache

STATE_FIELDS = ('theta','qv','qc','qr','qi','qs','qg','qh','qndrop','qnr',
                'qni','qns','qng','qnh','qnn','qvolg','qvolh','qzr','qzg','qzh')
ENV_FIELDS = ('pressure','exner','rho','dz','w')
OUTPUT_FIELDS = (*STATE_FIELDS,'refl_10cm','effc_m','effi_m','effs_m')
SURFACE_FIELDS = ('rainnc','rainncv','snownc','snowncv','graupelnc',
                  'graupelncv','hailnc','hailncv','sr')


@cuda_cache(maxsize=None)
def kernels(nz: int, hail: bool, cccn=0.5e9, shapes=(0.0,1.0)):
    from gpuwm.core.kernels import module_source, _load_module_preserving_subnormals
    from gpuwm.wrf_exact import ENABLED, effective_options
    k = Path(__file__).with_name('kernels')
    # This unit supplies the already pinned WRF math and native lookup tables.
    # One-moment source paths do not consume the two-moment table buffers.
    from gpuwm.core.nssl2_shape import shape_defines
    from gpuwm.core.nssl1_coefficients import specialize
    prefix = ''.join(f'#define {n} {v}ULL\n' for n,v in shape_defines(shapes))
    source = prefix + module_source('nssl2_shape_gs')
    source += ('\n#define GPUWM_WRF_EXACT 1\n' if ENABLED else '\n')
    source += f'\n#define NSSL1_NZ {int(nz)}\n'
    source += (k/'nssl1_support.cuh').read_text()
    body, initialization = specialize((k/f'nssl1_mp{19 if hail else 21}.cuh').read_text(), cccn, shapes, hail)
    source += body + initialization
    source += (k/'nssl1_driver.cuh').read_text()
    options = ('-std=c++17','--ftz=false', '--fmad=false' if ENABLED else '--fmad=true')
    if ENABLED:
        options=effective_options(options)
    module = _load_module_preserving_subnormals(f'nssl1_{int(hail)}_{nz}',source,options)
    if initialization:
        module.get_function('nssl1_init_coefficients')((1,),(64,),())
    return (module.get_function('nssl1_sed'),module.get_function('nssl1_process'),module.get_function('nssl1_radar'),module.get_function('nssl1_velocity'),module.get_function('nssl1_precip'))


def launch(device, environment, diagnostics, surface, cells, dt, *, hail, due=True,
           compiled=None):
    """Shared numerical entry for production and captured native module replay."""
    nz, *horizontal = device['theta'].shape
    ncol = int(np.prod(horizontal))
    sediment, process = (kernels(nz,hail) if compiled is None else compiled)[:2]
    pointers = tuple(device[n] for n in STATE_FIELDS)
    pointers += tuple(environment[n] for n in ENV_FIELDS)
    pointers += tuple(device[n] for n in STATE_FIELDS)
    pointers += tuple(diagnostics[n] for n in OUTPUT_FIELDS[len(STATE_FIELDS):])
    pointers += tuple(surface[n] for n in SURFACE_FIELDS)
    args = (*pointers,cells,np.float32(dt),np.int32(ncol))
    velocity = (kernels(nz,hail) if compiled is None else compiled)[3]
    velocity(((ncol*nz+63)//64,),(64,),args)
    if nz <= 256:
        levels=1<<(nz-1).bit_length()
        sediment(((ncol+3)//4,6 if hail else 5),(4*levels,),args)
    else:
        sediment(((ncol*(6 if hail else 5)+63)//64,),(64,),args)
    precipitation=(kernels(nz,hail) if compiled is None else compiled)[4]
    precipitation(((ncol+127)//128,),(128,),args)
    process(((ncol*nz+63)//64,),(64,),(*args,np.int32(due)))


@dataclass(frozen=True)
class NSSL1ProductionBinding:
    state: object
    dt_s: np.float32
    mode: object
    cells: object
    compiled: tuple
    nssl_cccn: float = 0.5e9
    shapes: tuple = (0.0,1.0)

    def with_step(self,dt):
        from gpuwm.core.nssl2_driver_support import _step32
        step = _step32(dt)
        return self if step == self.dt_s else replace(self,dt_s=step)


def make_binding(state,dt,mode,*,nssl_cccn=0.5e9,shapes=(0.0,1.0)):
    from gpuwm.core.nssl2_driver_support import _step32
    from gpuwm.core.nssl2_shape import resolved_shapes
    shapes=resolved_shapes(*shapes)
    nz,ny,nx=state.p.shape
    return NSSL1ProductionBinding(state,_step32(dt),mode,
        state.scratch((27 if mode.hail else 22,nz,ny,nx),'nssl1_driver_state'),
        kernels(nz,mode.hail,nssl_cccn,shapes),nssl_cccn,shapes)


def apply(state,cfg,dt,*,refl_10cm_due=False):
    import cupy as cp
    from gpuwm.core.nssl2_runtime import (_validate_state_structure,
        _validate_driver_bindings,_prepare_fields,pin_absent_nssl2_fields)
    from gpuwm.core.nssl2_contract import resolve_nssl2_mode_for_config
    from gpuwm.core.microphysics import save_pre_mp_theta,moist_physics_finish,MicrophysicsDiagnostics
    from gpuwm.core.refl import stash_refl_10cm
    binding = state.physics.nssl2_binding
    mode = resolve_nssl2_mode_for_config(cfg)
    if not isinstance(binding,NSSL1ProductionBinding) or binding.state is not state or binding.mode!=mode:
        raise ValueError('one-moment NSSL binding differs from its DomainState/configuration')
    from gpuwm.core.nssl2_shape import resolved_shapes
    shapes=resolved_shapes(cfg.nssl_alphah,cfg.nssl_alphahl,cfg.nssl_icdx,cfg.nssl_icdxhl)
    if binding.nssl_cccn!=cfg.nssl_cccn or binding.shapes!=shapes:
        raise ValueError('one-moment NSSL coefficients differ from the prepared binding')
    binding=binding.with_step(dt)
    state.physics.nssl2_binding=binding
    shape=_validate_state_structure(state)
    pin_absent_nssl2_fields(state,mode)
    _,surface,_=_validate_driver_bindings(state,cfg,shape)
    fields=_prepare_fields(state,shape)
    device={n:fields.theta if n=='theta' else getattr(state,n,np.uint64(0)) for n in STATE_FIELDS}
    environment=dict(pressure=fields.pressure,exner=fields.pii,rho=fields.rho,dz=fields.dz,w=fields.w)
    diagnostics=dict(refl_10cm=state.scratch(shape,'refl_10cm'),
        effc_m=state.effc,effi_m=state.effi,effs_m=state.effs)
    save_pre_mp_theta(state)
    launch(device,environment,diagnostics,surface,binding.cells,dt,hail=mode.hail,
           due=refl_10cm_due,compiled=binding.compiled)
    if refl_10cm_due:
        temperature=state.scratch(shape,'refl_t')
        cp.multiply(fields.theta,fields.pii,out=temperature)
        stash_refl_10cm(state,diagnostics['refl_10cm'])
    moist_physics_finish(state,cfg,fields.theta,dt)
    return MicrophysicsDiagnostics(**surface)


#: What the radar kernel (kernels/nssl1_driver.cuh ``one_radar``) reads beside theta, density and the Exner function.
RADAR_FIELDS = ('qv','qc','qr','qi','qs','qg','qh','qvolg')


def reflectivity(state,cfg,temperature=None,pressure=None):
    """Native RADARDD02, without advancing the one-moment state.

    The launch hands the kernel only what it reads and a null pointer for every other argument.  A slab of a domain in
    tiles (:func:`gpuwm.core.refl.analysis_refl_10cm`) has neither heights nor a driver: asking for them stopped every
    ``[tiles]`` run of ``nssl_2moment_on = 0`` at its first history frame.
    """
    import cupy as cp
    from gpuwm.core import constants as c
    from gpuwm.core.nssl2_contract import resolve_nssl2_mode_for_config
    from gpuwm.core.nssl2_shape import resolved_shapes
    from gpuwm.core.state import DTYPE
    mode=resolve_nssl2_mode_for_config(cfg)
    shape=tuple(state.p.shape);nz,ny,nx=shape;ncol=ny*nx
    theta=state.scratch(shape,'mp_th');rho=state.scratch(shape,'mp_rho');pii=state.scratch(shape,'mp_pii')
    # As the step forms them (nssl2_runtime._prepare_fields).
    thb=state.thb if state.thb.ndim==3 else state.thb[:,None,None]
    theta[...]=state.total_theta() if getattr(state,'use_theta_m',0) else thb+state.thp
    rho[...]=DTYPE(1.0)/state.alt
    pii[...]=cp.power(state.p/DTYPE(c.P0),DTYPE(c.RCP))
    refl=state.scratch(shape,'refl_10cm')
    held=dict(theta=theta,rho=rho,exner=pii)
    for name in RADAR_FIELDS:
        held[name]=getattr(state,name,None)
    null=np.uint64(0)
    def pointer(name):
        return null if held.get(name) is None else held[name]
    args=tuple(pointer(n) for n in STATE_FIELDS+ENV_FIELDS)+(null,)*len(STATE_FIELDS)
    args+=tuple(refl if n=='refl_10cm' else null for n in OUTPUT_FIELDS[len(STATE_FIELDS):])
    args+=(null,)*len(SURFACE_FIELDS)+(null,np.float32(0),np.int32(ncol))
    shapes=resolved_shapes(cfg.nssl_alphah,cfg.nssl_alphahl,cfg.nssl_icdx,cfg.nssl_icdxhl)
    kernels(nz,mode.hail,cfg.nssl_cccn,shapes)[2](((ncol*nz+63)//64,),(64,),args)
    return refl
