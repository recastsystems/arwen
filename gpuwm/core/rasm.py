"""Public WRF RASM accumulator ownership and calendar alarms.

The clock decisions use WRF's REAL expression order. All field arithmetic
and counter updates execute in native_surface_diagnostics CUDA kernels.
"""
from __future__ import annotations
from datetime import timedelta
import math
import numpy as np
from gpuwm.core.native_surface_diagnostics import SURFACE, MEANS, rasm_mean, rasm_diurnal
from gpuwm.wrf_exact import ENABLED as WRF_EXACT

def _units(name):
    return ('Pa' if name in ('psfc','pmsl') else 'K' if name in ('tsk','t2','th2')
            else 'kg kg-1' if name=='q2' else 'm s-1' if name in ('u10','v10') else 'W m-2')

HISTORY = {f'rasm_{k}_mean': (k.upper()+'_M', _units(k), 'RASM interval mean '+k) for k in MEANS}
HISTORY.update({f'rasm_{k}_diurn': (k.upper()+'_D', _units(k), 'RASM monthly three-hour diurnal mean '+k) for k in SURFACE})
COUNTERS = ('rasm_nsteps_mean','rasm_nsteps_dtmp','rasm_nsteps_diurn')
TEMPORARY = tuple('rasm_'+k+'_dtmp' for k in SURFACE)
PERSISTENT = (*HISTORY,*TEMPORARY,*COUNTERS)
WORK = ('rasm_theta','rasm_p','rasm_pb')
NATIVE_SOURCES = {slot: row[0] for slot,row in HISTORY.items()}
NATIVE_SOURCES.update({slot:k.upper()+'_DTM' for slot,k in zip(TEMPORARY,SURFACE)})
NATIVE_SOURCES.update(zip(COUNTERS, ('NSTEP_M','NSTEP_DTM','NSTEP_D')))

def active(cfg): return bool(cfg.mean_diag or cfg.diurnal_diag)

def scratch_shapes(cfg):
    plane=(cfg.ny,cfg.nx)
    shapes={}
    if cfg.mean_diag:
        shapes.update({f'rasm_{k}_mean':plane for k in MEANS})
        shapes.update({k:plane for k in (*WORK,COUNTERS[0])})
    if cfg.diurnal_diag:
        shapes.update({f'rasm_{k}_diurn':(8,*plane) for k in SURFACE})
        shapes.update({k:plane for k in (*TEMPORARY,*COUNTERS[1:])})
    return shapes

def initialize(state,cfg):
    for name,shape in scratch_shapes(cfg).items():
        state.scratch(shape,name,dtype=np.int32 if name in COUNTERS else np.float32)

def _bound_clock(cfg):
    # Native diurnal rejects a rounded finish outside a three-hour clock
    # boundary. Keep that calendar check for fractional/non-dividing steps.
    return not WRF_EXACT and (not cfg.diurnal_diag or
                             (not getattr(cfg,"use_adaptive_time_step",False) and cfg.dt==int(cfg.dt) and 10800%cfg.dt==0))

def _hold_dry_theta(state,out=None):
    """Hold WRF's ``th_phy_m_t0`` of the lowest level: dry theta less 300 K, at the start of the step or at a solve's end.

    ``rasm_pmsl`` adds 300 K to this word.  ``thp`` is theta less the run's own base profile, which is 300 K only on
    the WRF-input doors, and it is moist theta under ``use_theta_m = 1``.
    """
    if out is None:out=state.existing_scratch('rasm_theta')
    theta=state.thb[0]+state.thp[0]
    if getattr(state,'use_theta_m',0):
        from gpuwm.core.constants import RVOVRD
        theta=theta/(np.float32(1)+np.float32(RVOVRD)*state.qv[0])
    out[...]=theta-np.float32(300)
    return out

#: The member of a checkpoint that holds it for a parent of nests, and its shape in tiles: the lowest level.
HELD_THETA='state/_wrf_th_phy_m_t0'

class ParentTheta:
    """A tiled parent's lowest-level theta from the end of its solve, before its nests feed back.

    WRF's th_phy_m_t0 is copied when the solve ends, and a nest's feedback then moves t_2.  A whole domain keeps the
    copy on its state (``gpuwm.core.nest_round_trip.th_phy_m_t0_after_step``).  In tiles the feedback writes the store,
    and the next step read the fed-back theta from it: the mean sea level pressure of ``mean_diag = 1`` was another
    number under every nest.  Each window keeps the plane of its own cells here, on its card, until the next step.
    """

    def __init__(self,stepper,run):
        self.run,self.planes,self.restored=run,{},None
        #: A slab of a split domain stays on its card between steps, and so does its plane.
        self.persistent=bool(getattr(stepper,'ranked',False))
        self._after=run.post_step_hook
        run.post_step_hook=self._solved
        if not self.persistent:
            self._before=run.pre_step_hook
            run.pre_step_hook=self._begin

    def _window(self,spec):
        import cupy as cp
        ny,nx=self.restored.shape[1:]
        # A window of a periodic domain runs past its ends and reads the other side.
        return cp.asarray(self.restored[0][np.ix_(np.arange(spec.cj0,spec.cj0+spec.cny)%ny,
                                                  np.arange(spec.ci0,spec.ci0+spec.cnx)%nx)])

    def _begin(self,tile,spec,index,stream):
        import cupy as cp
        if self._before is not None:self._before(tile,spec,index,stream)
        slot=tile.existing_scratch('rasm_theta')
        with stream:
            held=self.planes.get(index)
            if held is not None:
                stream.wait_event(held[1])
                cp.copyto(slot,held[0])
            elif self.restored is not None:cp.copyto(slot,self._window(spec))
            else:_hold_dry_theta(tile,slot)
        tile._rasm_theta_held=slot

    def _solved(self,tile,spec,index,stream):
        import cupy as cp
        if self._after is not None:self._after(tile,spec,index,stream)
        with stream:
            held=self.planes.get(index)
            if held is None:
                held=self.planes[index]=(cp.empty_like(tile.existing_scratch('rasm_theta')),
                                         cp.cuda.Event(disable_timing=True))
            _hold_dry_theta(tile,held[0])
            held[1].record(stream)
        if self.persistent:tile._rasm_theta_held=held[0]

    def member(self,ny,nx):
        """The domain's plane for a checkpoint, or nothing before the first step."""
        import cupy as cp
        if not self.planes:return {} if self.restored is None else {HELD_THETA:self.restored}
        # Cards of several machines hold a part of it each; the resumed run then takes the theta of the checkpoint.
        if getattr(self.run,'hosts',None):return {}
        out=np.empty((1,ny,nx),np.float32)
        for index,(plane,event) in self.planes.items():
            spec=self.run.specs[index]
            event.synchronize()
            out[0,spec.j0:spec.j1,spec.i0:spec.i1]=cp.asnumpy(plane)[
                spec.j0-spec.cj0:spec.j1-spec.cj0,spec.i0-spec.ci0:spec.i1-spec.ci0]
        return {HELD_THETA:out}

    def restore(self,plane):
        """Go on from a checkpoint's plane; ``None`` (one written without it) from the theta it holds."""
        import cupy as cp
        self.planes,self.restored={},None if plane is None else np.array(plane[:1],np.float32)
        if self.persistent:
            for tile,spec,device in zip(self.run.tiles,self.run.specs,self.run.devices):
                with cp.cuda.Device(device):
                    tile._rasm_theta_held=None if self.restored is None else self._window(spec)

def hold_parent_theta(stepper):
    """Bind :class:`ParentTheta` to a tiled or split parent, before its first step."""
    run=stepper.tiled_run
    held=getattr(run,'_parent_theta',None)
    if held is None:held=run._parent_theta=ParentTheta(stepper,run)
    return held

def prepare(state,cfg):
    if cfg.mean_diag:
        if getattr(state,'_rasm_theta_held',None) is not None:
            state._rasm_theta_bound=state._rasm_theta_held
            if not _bound_clock(cfg) and state._rasm_theta_held is not state.existing_scratch('rasm_theta'):
                state.existing_scratch('rasm_theta')[...]=state._rasm_theta_held
            return
        if _bound_clock(cfg):
            # Nest feedback owns the preceding solve's pre-feedback snapshot; otherwise the
            # time-t level is held before the solve advances it.
            previous=getattr(state,'_wrf_th_phy_m_t0',None)
            state._rasm_theta_bound=_hold_dry_theta(state) if previous is None else previous[0]
            return
        # th_phy_m_t0 is the preceding solve's final potential temperature.
        # It is held while the current solve advances t_2.
        previous=getattr(state,'_wrf_th_phy_m_t0',None)
        if previous is None and getattr(state,'use_theta_m',0):
            _hold_dry_theta(state)
        else:
            state.existing_scratch('rasm_theta')[...] = (state.thp if previous is None else previous)[0]

def _nint(x): return math.floor(float(np.float32(x))+.5)

def alarm(seconds,dt,interval, *, monthly=False, now=None):
    """Native getResetState/getAvgState, including INT(dt) calendar steps."""
    if monthly:
        off=timedelta(seconds=int(dt))
        return now.month!=(now-off).month,now.month!=(now+off).month
    f=np.float32; x=f(f(seconds)/f(60)); d=f(dt)
    divisor=_nint(f(f(interval)/d))
    if divisor<=0: raise ValueError('RASM interval rounds to zero native steps')
    return (_nint(f(f(x*f(60))/d))%divisor==0,
            _nint(f(f(f(x+f(d/f(60)))*f(60))/d))%divisor==0)

def mean_minutes(cfg):
    """The averaging interval in minutes; the marks of a month are the hours."""
    if cfg.mean_freq==5:return 60.
    return cfg.mean_interval*{1:1,2:60,3:3600,4:86400}[cfg.mean_freq]/60.

def _marks(state,cfg,minutes=None):
    """(reset, finish) from the interval clock, None where the native step count decides.

    The mean restarts on the domain's own intervals, as its history frames do;
    the diurnal bins (no ``minutes``) are hours of the day and keep the run's.
    """
    from gpuwm.core.output_diagnostics import domain_marks,interval_marks
    marks=(interval_marks(cfg,state.elapsed_seconds,180.) if minutes is None
           else domain_marks(state,cfg,minutes))
    return None if marks<0 else (bool(marks&1),bool(marks&2))

def _months(cfg,now):
    """(reset, finish) of the calendar month around the step from ``now``.

    WRF tests now-INT(dt) and now+INT(dt); the last step of a month with a
    fractional step never satisfies the second and the mean stays a sum.
    """
    from gpuwm.core.nwp_diagnostics import native_window
    if native_window():
        off=timedelta(seconds=int(cfg.dt))
        return now.month!=(now-off).month,now.month!=(now+off).month
    dt=float(cfg.dt);early=timedelta(seconds=.01*dt)
    back=timedelta(seconds=(.01 if getattr(cfg,"use_adaptive_time_step",False) else .99)*dt)
    begins=lambda at:(at+early).month!=(at-back).month
    return begins(now),begins(now+timedelta(seconds=dt))

def files_due(state,cfg,before,now):
    """(means, diurnal cycle): the files of the step that began at model second ``before``, date ``now``.

    They follow the marks on which :func:`update` closes the averages.  THE BREAKAGE: the writer counted native steps
    instead, NINT(seconds/dt) against NINT(interval/dt), so on an adaptive step the files of later intervals were
    missing, and on a fixed step that does not divide the interval they held a mean that was still a sum.
    """
    means=False
    if cfg.mean_diag:
        if cfg.mean_freq==5:means=_months(cfg,now)[1]
        else:
            from gpuwm.core.output_diagnostics import domain_marks
            marks=domain_marks(state,cfg,mean_minutes(cfg),at=before)
            means=(alarm(before,cfg.dt,60.*mean_minutes(cfg))[1] if marks<0 else bool(marks&2))
    return means,bool(cfg.diurnal_diag) and _months(cfg,now)[1]

def update(state,cfg):
    if not active(cfg): return
    if _bound_clock(cfg):return _update_bound(state,cfg)
    fields=state.physics.fields
    # These are the radiation driver's actual held boundary flux carriers.
    # A missing producer is a broken runtime binding, never a zero fallback.
    surface={k:fields[k] for k in SURFACE}
    start=state.physics.native_diagnostic_epoch
    now=start+timedelta(seconds=state.elapsed_seconds)
    s=state.existing_scratch
    if cfg.mean_diag:
        interval=cfg.mean_interval*{1:1,2:60,3:3600,4:86400,5:1}[cfg.mean_freq]
        reset,finish=(_months(cfg,now) if cfg.mean_freq==5 else
                      _marks(state,cfg,mean_minutes(cfg)) or
                      alarm(state.elapsed_seconds,cfg.dt,interval))
        import cupy as cp
        pb=state.pb[0] if state.pb.ndim==3 else state.pb[0]
        s('rasm_pb')[...] = pb
        cp.subtract(state.p[0],s('rasm_pb'),out=s('rasm_p'))
        rasm_mean(surface,dict(t=s('rasm_theta'),p=s('rasm_p'),pb=s('rasm_pb'),moist=state.qv[0],ht=state.ht),
            {k:s('rasm_'+k+'_mean') for k in MEANS},s(COUNTERS[0]),reset=reset,finish=finish,_validated=True)
    if cfg.diurnal_diag:
        marks=_marks(state,cfg)
        reset,finish=marks or alarm(state.elapsed_seconds,cfg.dt,10800)
        rm,fm=_months(cfg,now)
        # A marked finish is the step that reaches the hour, whole or in part.
        hour=(now+timedelta(seconds=int(cfg.dt) if marks is None else 1.01*cfg.dt)).hour
        if finish and hour%3: raise RuntimeError('native RASM cannot select this diurnal cycle')
        cycle=hour//3 or 8
        rasm_diurnal(surface,{k:s('rasm_'+k+'_dtmp') for k in SURFACE},
            {k:s('rasm_'+k+'_diurn') for k in SURFACE},s(COUNTERS[1]),s(COUNTERS[2]),
            reset=reset,reset_month=rm,finish=finish,finish_month=fm,cycle=cycle,_validated=True)

def _bind_calls(state,cfg):
    """Bind run-owned surface and accumulator arrays once per configuration.

    Physics updates these carriers in place. A new driver or configuration
    rebuilds the binding; checkpoint readers rebuild it from their owners.
    Only the held theta view and clock scalars change between solves.
    """
    from gpuwm.core.kernels import get_kernel
    n=cfg.nx*cfg.ny
    grid=((n+127)//128,);block=(128,)
    f=state.physics.fields;s=state.existing_scratch
    surface=tuple(f[k] for k in SURFACE)
    dt=np.float32(cfg.dt);zero=np.int32(0)
    mean=diurnal=None
    if cfg.mean_diag:
        interval=cfg.mean_interval*{1:1,2:60,3:3600,4:86400,5:1}[cfg.mean_freq]
        mean=(get_kernel('native_surface_diagnostics','rasm_mean_bound'),
            [*surface,s('rasm_theta'),state.p[0],state.pb[0],state.qv[0],state.ht,
             *(s('rasm_'+k+'_mean') for k in MEANS),s(COUNTERS[0]),np.int32(n),
             np.float32(0),dt,np.float32(interval),np.int32(cfg.mean_freq==5),
             zero,zero,np.int32(state.pb.ndim==3)])
    if cfg.diurnal_diag:
        diurnal=(get_kernel('native_surface_diagnostics','rasm_diurnal_bound'),
            [*surface,*(s('rasm_'+k+'_dtmp') for k in SURFACE),
             *(s('rasm_'+k+'_diurn') for k in SURFACE),s(COUNTERS[1]),s(COUNTERS[2]),
             np.int32(n),np.float32(0),dt,zero,zero,zero])
    calls=(cfg,f,grid,block,mean,diurnal,tuple(np.int32(k) for k in range(9)))
    state._rasm_bound_calls=calls
    return calls

def _update_bound(state,cfg):
    """Update clock words and launch the prebound resident arguments."""
    calls=getattr(state,'_rasm_bound_calls',None)
    if calls is None or calls[0] is not cfg or calls[1] is not state.physics.fields:
        calls=_bind_calls(state,cfg)
    _,_,grid,block,mean,diurnal,integers=calls
    seconds=np.float32(state.elapsed_seconds)
    rm=fm=cycle=integers[0]
    marks=None
    if mean is not None and cfg.mean_freq!=5:
        marks=_marks(state,cfg,mean_minutes(cfg))
    if cfg.diurnal_diag or cfg.mean_freq==5:
        now=state.physics.native_diagnostic_epoch+timedelta(seconds=state.elapsed_seconds)
        after=now+timedelta(seconds=int(cfg.dt))
        reset,finish=_months(cfg,now)
        rm=integers[reset];fm=integers[finish]
        cycle=integers[after.hour//3 or 8]
    if mean is not None:
        fn,args=mean
        args[17]=getattr(state,'_rasm_theta_bound',args[17])
        args[-7]=seconds;args[-3]=rm;args[-2]=fm
        if marks is not None:
            # The kernel's calendar branch takes the two flags as they are.
            args[-4]=integers[1];args[-3]=integers[marks[0]];args[-2]=integers[marks[1]]
        fn(grid,block,args)
    if diurnal is not None:
        fn,args=diurnal
        args[-5]=seconds;args[-3]=rm;args[-2]=fm;args[-1]=cycle
        fn(grid,block,args)

def registry_rows(registry):
    for key in ('mean_diag','diurnal_diag','mean_freq','mean_interval'):
        registry['parameters'][key]={'type':'integer','default':0,'minimum':0,
            'per_domain':key=='mean_interval','consuming_read':'gpuwm/core/rasm.py'}
    registry.setdefault('diagnostic_packages',{}).update({key:{'1':{
        'native_source':'WRF v4.7.1 phys/module_diag_rasm.F','licence':'WRF public domain',
        'maturity':'supported','consumer':'gpuwm/core/rasm.py:update',
        'oracle':'tools/surface_diagnostics_wrf461_oracle',
        'evidence_limit':'Real native reset, accumulation, interval finish and diurnal-bin finish replay; three-hour stock go/native comparison, native warm start, checkpoint, both feedback modes and ordinary ensemble. Monthly calendar has a separate native alarm check; no month-long forecast or observation skill claim.'}} for key in ('mean_diag','diurnal_diag')})
    registry.setdefault('diagnostic_state',{})['rasm']={native.lower():{'slot':slot,'restart':True,
        'history':slot in HISTORY,'type':'integer' if slot in COUNTERS else 'real'} for slot,native in NATIVE_SOURCES.items()}
