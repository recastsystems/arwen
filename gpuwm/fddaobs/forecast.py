"""Setup-only Rust observation packing and captured CUDA FDDA stage.

The dycore launches the graph into its held, undivided forward-tendency
slots. No observation processing, time decision, or device readback runs
in Python between model steps. Checkpoints carry the native mutable
report/innovation/weight inventory and the device clock.

A domain that comes up in parts (tiles, the cards of a split, the row slabs
of a store) has its reports once (:class:`Reports`), and every part nudges
its own columns (:class:`Nudging`) with the kernels of the whole run, which
count cells as the domain does. A report's error is taken by the part its
cell belongs to, before any part nudges (tilestream.observation_windows).
"""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import hashlib
import json
import tempfile
import numpy as np

from gpuwm.fddaobs import earlier
from gpuwm.fddaobs.config import whole_row_reason  # noqa: F401 - asked here by the forecast

#: What a report carries through the steps, and the nudging's clock: one of each for the domain.
MUTABLE = ('rko', 'varobs', 'errf', 'clock', 'frame')
#: The words of one report in each of them.
WORDS = dict(rko=1, varobs=6, errf=10)
KEYS = frozenset('state/fddaobs_' + name for name in MUTABLE)

#: The reports of the domain whose part is being initialized, and where that part lies (None: a window, placed later).
_WITHIN = ContextVar('gpuwm_observation_reports', default=None)


def _record(values, types):
    return np.array(tuple(values), dtype=[('v'+str(i), t) for i,t in enumerate(types)])[()]


@contextmanager
def within(domain, place=None):
    """Parts that are initialized here belong to ``domain`` (:class:`Reports` or :class:`ComingInParts`)."""
    token = _WITHIN.set(None if domain is None else (domain, place))
    try:
        yield
    finally:
        _WITHIN.reset(token)


def _owner(state):
    """What nudges ``state``; the view of a domain in host memory has it from the part it was made with."""
    held = vars(state) if hasattr(state, '__dict__') else {}
    return held.get('_fddaobs_owner') or getattr(held.get('_template_metadata', state), '_fddaobs_owner', None)


def reports_of(state):
    """The domain's reports behind its own state or behind a part of it; None without observation nudging."""
    owner = None if state is None else _owner(state)
    return None if owner is None else owner.reports


#: Where a domain's reports begin again on its own state, not on a part of it.
_WHOLE = object()


@contextmanager
def started_again(state, cfg, start):
    """The physics that is initialized here begins the nudging of ``state`` anew, at ``start`` seconds.

    WRF starts its nudging with the physics (fdob_init in phy_init), so the
    digital filter starts it for each of its passes and for the forecast.
    The reports are those of the start, all of them.
    """
    before = _owner(state) if getattr(cfg, 'obs_nudge_opt', 0) else None
    if before is None:
        yield
        return
    state._fddaobs_graph = state._fddaobs_owner = None
    if _WITHIN.get() is not None:       # a part of a domain, whose owner says which reports
        yield
        return
    with within(before.reports.again(cfg, start), _WHOLE):
        yield


class ComingInParts:
    """A domain that is initialized slab by slab: its first slab brings the origin, and the reports are read then."""

    def __init__(self, cfg):
        self.cfg, self.reports = cfg, None

    @classmethod
    def of(cls, cfg):
        return cls(cfg) if getattr(cfg, 'obs_nudge_opt', 0) else None

    def read(self, place, start_time, latitude, longitude, moist_theta, elapsed):
        if self.reports is None:
            if place is None or place.ci0 or place.cj0:
                raise ValueError('FDDAOBS_GEOGRAPHY: the first part of a domain must hold its south-west corner')
            self.reports = Reports.read(self.cfg, start_time, latitude, longitude, moist_theta, elapsed)
        return self.reports


class Reports:
    """The reports of one domain on one card: where they lie, their errors, and the clock of the nudging."""

    def __init__(self, cfg, host, metadata, identity, moist_theta, elapsed, *, before_the_start=False):
        import cupy as cp
        #: A pass of the digital filter that knows times before the start (:meth:`_frame_before_the_start`).
        self.before_the_start = bool(before_the_start)
        self.cfg, self.host, self.metadata, self.identity = cfg, host, metadata, identity
        self.moist_theta = moist_theta
        self.count = count = metadata['rows']
        self.shape = int(cfg.nz), int(cfg.ny), int(cfg.nx)
        self.interval = cfg.obs_ionf*cfg.obs_parent_grid_ratio**cfg.obs_levelidn
        self.rows = [cp.asarray(host[n*count:(n+1)*count]) for n in range(8)]
        self.rko = self.rows[2]
        self.varobs = cp.asarray(host[8*count:])
        self.errf = cp.zeros(count*10,dtype='f4')
        self.clock = cp.array([round(elapsed/cfg.dt)],dtype='i8')
        self.frame = cp.zeros(32,dtype='u1')
        self.frame.view('i4')[3] = -1  # first native call refreshes the report window
        self.error = cp.zeros(1,dtype='u4')
        self.published = cp.asarray([elapsed,cfg.dt],dtype='f4')
        self.module, source = _module(moist_theta)
        self.kernels = {name:self.module.get_function(name) for name in KERNELS+(MOIST if moist_theta else ())}
        self.kernels['fddaobs_publish'] = self.module.get_function('fddaobs_publish')
        #: The same reports on the other cards of a split; the first of them speaks for the domain.
        self.copies = []
        self._step, self._first = None, None

    @property
    def reports(self):
        return self

    @classmethod
    def read(cls, cfg, start_time, latitude, longitude, moist_theta, elapsed):
        """WRF's OBS_DOMAIN files, decoded and placed on the grid by the Rust reader."""
        from .config import validate
        validate(cfg)
        import cupy as cp
        from gpuwm import bridges
        if start_time is None or latitude is None or longitude is None:
            raise ValueError('FDDAOBS_GEOGRAPHY: bind the original UTC start time and mass-grid latitude/longitude')
        binary = bridges.find_artifact('GPUWM_RW_FDDAOBS', bridges.executable_name('rw_fddaobs'),
                                      crate_relative=bridges.RUSTWX_CRATE_RELATIVE)
        if binary is None:
            raise FileNotFoundError('FDDAOBS_RUST_READER: rw_fddaobs is missing; install its bridge bundle or build tools/rustwx with cargo build --release --locked -p rw-obs --bin rw_fddaobs')
        def origin(a):
            # Setup metadata only; the complete observation data path is Rust.
            value = a.reshape(-1)[:1]
            return float(cp.asnumpy(value)[0] if isinstance(value, cp.ndarray) else value[0])
        projection = dict(map_proj=cfg.map_proj, latitude_origin=origin(latitude), longitude_origin=origin(longitude),
                          truelat1=cfg.obs_truelat1, truelat2=cfg.obs_truelat2, stand_lon=cfg.obs_stand_lon,
                          dx=cfg.dx, dy=cfg.dy, e_we=int(cfg.nx)+1, e_sn=int(cfg.ny)+1)
        inputfile = Path(cfg.obs_inputfile or f'OBS_DOMAIN{cfg.obs_domain_id}01').resolve()
        if not inputfile.is_file():
            raise FileNotFoundError(f'WRF observation FDDA requires {inputfile}')
        from datetime import timezone
        original = start_time.replace(tzinfo=timezone.utc) if start_time.tzinfo is None else start_time
        with tempfile.TemporaryDirectory(prefix='gpuwm-fddaobs-') as directory:
            directory = Path(directory)
            request = dict(input=str(inputfile), output=str(directory/'observations.pack'), projection=projection,
                           original_start_unix_seconds=int(original.timestamp()), rovg=float(np.float32(287.)/np.float32(9.81)),
                           window=dict(capacity=cfg.max_obs,begin=cfg.fdda_start,end=cfg.fdda_end,
                                       hours=cfg.obs_twindo,dt_minutes=cfg.dt/60.,
                                       interval=cfg.obs_ionf*cfg.obs_parent_grid_ratio**cfg.obs_levelidn,adaptive=cfg.use_adaptive_time_step))
            (directory/'request.json').write_text(json.dumps(request), encoding="utf-8")
            from gpuwm.prep_output import run_tool
            run_tool([str(binary),str(directory/'request.json')],about=inputfile,text=True)
            packed=(directory/'observations.pack').read_bytes()
        if packed[:8] != b'GPWMOBS1':
            raise ValueError('observation pack ABI differs from gpuwm-fddaobs-pack-v1')
        length=int.from_bytes(packed[8:12],'little')
        metadata=json.loads(packed[12:12+length])
        host=np.frombuffer(packed, dtype='<f4', offset=12+length)
        if host.size!=metadata['rows']*14:
            raise ValueError('observation pack carrier length is inconsistent')
        # This digest binds immutable observation content, geometry and original
        # clock into the common setup fingerprint before any checkpoint restore.
        identity=earlier.identity(metadata,hashlib.sha256(_source().encode()).hexdigest(),
                                  hashlib.sha256(_text('theta_m.cu').encode()).hexdigest() if moist_theta else None)
        return cls(cfg, host, metadata, identity, moist_theta, elapsed)

    def again(self, cfg, start):
        """The reports as they were read, for a pass of the digital filter or the forecast behind it.

        WRF counts the steps of each from 0 (``grid%itimestep = 0`` in dfi_fwd_init and dfi_fst_init).
        """
        import cupy as cp
        made = Reports(cfg, self.host, self.metadata, self.identity, self.moist_theta, 0.,
                       before_the_start=start<0 or cfg.dt<0)
        made.published[...] = cp.asarray([start,cfg.dt],dtype='f4')
        made._step, made._first = 0, True
        return made

    def _frame_before_the_start(self, seconds, dt):
        """What ``fddaobs_clock`` works out, for a pass that knows times before the start.

        There in4dob keeps the reports of hour 0 (``XHOUR=AMAX1(XHOUR,0.0)``) and only their weights follow the
        time, and the nudging runs whenever ``xtime <= fdda_end``.  An fdda_start behind the start holds here as
        it does in the forecast.  One word of device memory a step is written; nothing is read back.
        """
        f4, cfg, hold = np.float32, self.cfg, getattr(self,'_held',(0,0))
        xtime = f4(seconds)/f4(60)
        begin, end, window = f4(cfg.fdda_start), f4(cfg.fdda_end), f4(cfg.obs_twindo)
        enabled = int(xtime<=end and (xtime>=begin or xtime<0 and begin<=0))
        fade = f4(1)
        if cfg.obs_idynin:
            ramp = abs(f4(cfg.obs_dtramp))
            fade = f4(1) if xtime<end-ramp else (end-xtime)*(f4(1)/ramp) if xtime<=end else f4(0)
        update = self._first or self._step%self.interval==0
        if update:
            times, nlev, lev = (self.host[n*self.count:(n+1)*self.count] for n in (3,4,5))
            hour = max(xtime/f4(60),f4(0))
            first = int(np.searchsorted(times,hour-window,side='left'))
            last = int(np.searchsorted(times,hour+window,side='right'))
            # in4dob reads on until a report lies behind the window, and that report stays, with all its levels.
            last = min(self.count,last+int(nlev[last]-lev[last])+1) if last<self.count else self.count
            hold = self._held = (first,last)
            if last-first>cfg.max_obs:
                enabled, fade = -1, f4(np.nan)
        return _record((*hold,enabled,self._step,int(update),xtime,fade,f4(dt)/f4(60)),['i4']*5+['f4']*3)

    def copied(self):
        """The same reports with arrays of their own on the card that is current."""
        import cupy as cp
        made = Reports(self.cfg, self.host, self.metadata, self.identity, self.moist_theta, 0.,
                       before_the_start=self.before_the_start)
        made.load({name:cp.asnumpy(getattr(self,name)) for name in MUTABLE})
        return made

    def load(self, words):
        """What a checkpoint or the domain's store holds; the arrays stay where the kernels know them."""
        import cupy as cp
        for name in MUTABLE:
            getattr(self,name)[...] = cp.asarray(words[name])
        self._step = int(self.clock.get()[0])
        self._first = int(self.frame.view('i4')[3].get()) < 0

    def clock_arguments(self):
        cfg=self.cfg
        return (self.clock,self.frame,self.rows[3],self.rows[4],self.rows[5],np.int32(self.count),np.int32(cfg.max_obs),
            np.float32(cfg.dt),np.float32(cfg.fdda_start),np.float32(cfg.fdda_end),np.float32(cfg.obs_twindo),np.int32(cfg.obs_idynin),np.float32(cfg.obs_dtramp),np.int32(self.interval),self.published)

    def publish(self, seconds, dt):
        self.kernels['fddaobs_publish']((1,),(1,),(self.published,np.float32(seconds),np.float32(dt)))

    def advance(self, seconds, dt):
        """The domain starts the step from ``seconds``. The reports whose errors it takes, or None on a step that
        keeps the last ones (``fddaobs_clock`` decides; its frame is read back on such a step only)."""
        if self._step is None:
            raise RuntimeError('the reports of this domain were not loaded before its first step')
        if self.before_the_start:
            import cupy as cp
            self.frame[...] = cp.asarray(np.frombuffer(self._frame_before_the_start(seconds,dt).tobytes(),dtype='u1'))
            self.clock[...] = self._step+1
        else:
            self.publish(seconds,dt)
            self.kernels['fddaobs_clock']((1,),(1,),self.clock_arguments())
        due=self._first or self._step%self.interval==0
        self._step+=1
        self._first=False
        if not due or not self.count:
            return None
        first,last,enabled=(int(n) for n in self.frame.get().view('i4')[:3])
        return range(first,last) if enabled and last>first else None

    def cells(self):
        """The mass cell of the domain each report belongs to, ``(column, row)`` from 0, as ``fddaobs_errob`` has it."""
        n=self.count
        half=np.float32(.5)
        return tuple(np.clip((self.host[k*n:(k+1)*n]-half).astype(np.int64),1,size)-1
                     for k,size in ((0,self.shape[2]),(1,self.shape[1])))

    def receipt(self):
        """Read only at a forecast/output seam, after the existing device sync."""
        everywhere = self.copies or [self]
        if any(int(each.error.get()[0]) for each in everywhere):
            raise RuntimeError('WRF fddaobs_driver STOP 6: surface-layer regime must be 1, 2, 3 or 4')
        return dict(identity=self.identity,observations=self.metadata,
            completed_steps=int(everywhere[0].clock.get()[0]),stages=[])


KERNELS=('fddaobs_clock','fddaobs_pack','fddaobs_ratios','fddaobs_errob','fddaobs_nudob_rows','fddaobs_vif','fddaobs_fold')
MOIST=('fddaobs_dry_theta','fddaobs_moist_tendency')


def _text(name):
    return Path(__file__).with_name(name).read_text(encoding="utf-8")


#: One weight in a field of the domain: a variable, a level, a row, a column of mass cells (kernels.cu keeps WRF's order).
_WEIGHT=('#define FDDAOBS_SAVWT(ivar,i,k,j) ((((long long)((ivar)-1)*(g.kme-g.kms+1)+(k)-g.kms)'
         '*(g.jme-g.jms)+(j)-g.jms)*(g.ime-g.ims)+(i)-g.ims)\n')


def _source():
    return _WEIGHT+_text('kernels.cu')+'\n'+_text('forecast.cu')


def _module(moist_theta):
    import cupy as cp
    from gpuwm.certify.kernel_manifest import record_module
    source=_source()
    if moist_theta:source+='\n'+_text('theta_m.cu')
    module=cp.RawModule(code=source,options=('--std=c++17',))
    record_module('gpuwm.fddaobs.forecast',source=source,options=('--std=c++17',),module=module)
    return module,source


class Nudging:
    """The nudging of a domain, or of one part of it, toward the reports of the domain."""

    def __init__(self, state, cfg, driver, reports, *, whole, place=None):
        import cupy as cp
        self.state, self.cfg, self.driver, self.reports = state, cfg, driver, reports
        self.nz, self.ny, self.nx = (int(n) for n in state.p.shape)
        self.whole, self.place, self.work, self.graph = whole, place, None, None
        #: What a part does where the errors are taken: ends its first pass there, or meets the other cards.
        self.giving, self.meeting = False, None
        state._fddaobs_identity = reports.identity
        state._fddaobs_earlier_identities = earlier.identities(reports.metadata, reports.moist_theta)
        state.fddaobs_savwt = cp.zeros((6,self.nz,self.ny,self.nx),dtype='f4')
        for name in ('uratx','vratx','tratx'):
            setattr(state,'fddaobs_'+name,cp.zeros((self.ny,self.nx),dtype='f4'))
        self.take(reports)
        from gpuwm.core.dycore import _smag2d_specs
        # Allocate before graph capture and checkpoint restore. The driver reads
        # these held slots on every RK stage even when all mixing is switched off.
        for field,_tend,_xk,_c1,_c2,slot,_stag in _smag2d_specs(state,None,None,time_t=True):
            state.scratch(field.shape,slot)
        self.targets=(state.scratch(state.u.shape,'smag_ru'),state.scratch(state.v.shape,'smag_rv'),
                      state.scratch(state.thp.shape,'smag_rth'),state.scratch(state.qv.shape,'smag_rqv'))
        self.labels, self.launches, self.timers = [], [], None
        state._fddaobs_owner = self

    def take(self, reports):
        """These are the reports from here on (a card of a split has a copy of its own)."""
        self.reports, self.kernels = reports, reports.kernels
        for name in MUTABLE:
            setattr(self.state,'fddaobs_'+name,getattr(reports,name))

    # -- the arrays and arguments of one part ------------------------------------------------------------------

    def _make(self):
        import cupy as cp
        state,cfg,nx,ny,nz=self.state,self.cfg,self.nx,self.ny,self.nz
        nxy=(nx+1)*(ny+1);volume=nxy*nz
        # Every bulk packing and weighting pass is a CUDA kernel. Fortran strides
        # remain the replay ABI; conversion to model C order is fused with folding.
        volume_names=('ub','vb','tb','qv','pb','pp','z','au','av','at','aq','wt','w2')
        plane_names=('ur','vr','tr','up','vp','mu','muu','muv','mx','my','mux','muy','vx','vy','ht','regime','pbl')
        self.work=work={name:cp.zeros(volume if name not in ('wt','w2') or cfg.obs_scl_neg_qv_innov else 1,dtype='f4') for name in volume_names}
        work.update({name:cp.zeros(nxy,dtype='f4') for name in plane_names})
        work['kp']=cp.zeros(nxy,dtype='i4')
        self.vif={suffix:cp.asarray([getattr(cfg,f'obs_nudgez{part}r{r}_{suffix}') for r in (1,2,4) for part in ('full','ramp')],dtype='f4') for suffix in ('uv','t','q')}
        self.heights={suffix:(cp.zeros(nxy,dtype='f4'),cp.zeros(nxy,dtype='f4')) for suffix in self.vif}
        self.surface_top={suffix:cp.zeros(nxy,dtype='i4') for suffix in self.vif}
        self.controls={}
        for ivar,suffix in ((1,'uv'),(2,'uv'),(3,'t'),(4,'q')):
            no_pbl=getattr(cfg,'obs_no_pbl_nudge_'+suffix)
            coef=cfg.obs_coef_wind if ivar<3 else cfg.obs_coef_temp if ivar==3 else cfg.obs_coef_mois
            self.controls[ivar]=_record([cfg.obs_domain_id,0,0,0,self.reports.interval,1-no_pbl,cfg.obs_sfc_scheme_horiz,cfg.obs_sfc_scheme_vert,cfg.obs_scl_neg_qv_innov,
                0.,cfg.dt/60.,cfg.obs_rinxy,cfg.dx,cfg.obs_twindo,cfg.obs_sfcfact,cfg.obs_sfcfacr,1.,2.,50.,1./cfg.obs_dpsmx,1.,coef,cfg.obs_max_sndng_gap],['i4']*9+['f4']*14)
        # WRF's analytic base-state first half level, not the terrain-following
        # model column, raises the minimum VIF depth when fullmin is positive.
        znu0=float(cp.asnumpy(state.znu[:1])[0])
        p0=np.float32(znu0)*(np.float32(100000.)-np.float32(state.p_top))+np.float32(state.p_top)
        logterm=np.log(p0/np.float32(100000.))
        invg=np.float32(1.)/np.float32(9.81)
        base=np.float32(.5)*np.float32(287.)*np.float32(50.)*invg*logterm*logterm-np.float32(287.)*np.float32(cfg.base_temp)*invg*logterm
        self.fullmin=max(np.float32(cfg.obs_nudgezfullmin),np.float32(1.1)*base) if cfg.obs_nudgezfullmin>0 else np.float32(0.)

    def _grids(self):
        """``(the part's cells, those whose wind ratios it can form, the domain's cells for the errors, its own)``.

        Cells are counted as the domain counts them, from 1; ``ims`` and ``jms`` are where the arrays begin. At an edge
        that is not the domain's the outermost column has no neighbour, so the ratios stop one column before it."""
        nz,ny,nx=self.reports.shape
        place=self.place
        if self.whole:
            west,south,own=1,1,(1,nx,1,ny)
        else:
            if place is None:
                raise RuntimeError('a part of a domain was nudged before it was told where it lies')
            west,south=place.ci0+1,place.cj0+1
            i0,i1,j0,j1=place.own
            own=(i0+1,i1,j0+1,j1)
        east,north=west+self.nx,south+self.ny
        def grid(its,ite,jts,jte):
            return _record([1,nx+1,1,ny+1,1,nz+1,west,east,south,north,1,nz,its,ite,jts,jte,1,nz],['i4']*18)
        inside=lambda low,high,size:(low if low==1 else low+2, high-1 if high==size+1 else high-2)
        return (grid(west,east-1,south,north-1),grid(*inside(west,east,nx),*inside(south,north,ny)),
                grid(1,nx,1,ny),tuple(np.int32(n) for n in own))

    # -- the kernels, in the order of fddaobs_driver -------------------------------------------------------------

    def _pack(self, run):
        state,work,f,driver,cfg=self.state,self.work,self.driver.fields,self.driver,self.cfg
        nxy=(self.nx+1)*(self.ny+1);block=(128,);grid=((nxy*self.nz+127)//128,)
        frame=self.reports.frame
        ratios=(state.fddaobs_uratx,state.fddaobs_vratx,state.fddaobs_tratx)
        ints=tuple(np.int32(v) for v in (self.nx,self.ny,self.nz,state.thb.ndim==3,state.pb.ndim==3,state.phb.ndim==3,getattr(state,'p_perturbation',None) is not None,
              cfg.sf_sfclay_physics in (1,5,7,91),cfg.sf_sfclay_physics!=0,driver.stepbl))
        run('fddaobs_pack',grid,block,(state.u,state.v,state.thp,state.thb,state.qv,state.p,state.pb,
            getattr(state,'p_perturbation',None) if getattr(state,'p_perturbation',None) is not None else state.p,state.php,state.phb,
            state.ht,state.mub2d,state.mup,state.msft,state.msfu,state.msfv,f['u10'],f['v10'],f['th2'],f['regime'],f['pblh'],f['kpbl'],
            *(work[n] for n in ('ub','vb','tb','qv','pb','pp','z','ur','vr','tr')),*ratios,
            *(work[n] for n in ('mu','muu','muv','mx','my','mux','muy','vx','vy','ht','regime','pbl','kp','au','av','at','aq')),*ints,frame))
        if self.reports.moist_theta:
            run('fddaobs_dry_theta',grid,block,(work['tb'],work['qv'],work['tr'],ratios[2],np.int32(self.nx),np.int32(self.ny),np.int32(self.nz),
                np.int32(driver.stepbl),frame))

    def _errors(self, run, grids):
        work,cfg,reports=self.work,self.cfg,self.reports
        _g,formed,domain,own=grids
        run('fddaobs_ratios',((self.nx+16)//16,(self.ny+16)//16),(16,16),(work['ur'],work['vr'],work['up'],work['vp'],formed))
        if reports.count:
            run('fddaobs_errob',((reports.count+127)//128,),(128,),(*(work[n] for n in ('ub','vb','tb','qv','pb','pp','z','up','vp','tr','kp')),
                reports.rows[0],reports.rows[1],reports.rko,reports.varobs,reports.errf,np.int32(reports.count),np.int32(6),np.int32(10),np.int32(cfg.obs_nudge_wind),np.int32(cfg.obs_nudge_temp),np.int32(cfg.obs_nudge_mois),np.float32(300.),np.float32(287./1004.5),domain,reports.frame,*own))

    def _nudge(self, run, grids):
        state,cfg,work,reports,heights=self.state,self.cfg,self.work,self.reports,self.heights
        nx,ny,nz,g=self.nx,self.ny,self.nz,grids[0]
        rio,rjo,_level,timeob,nlev,lev=reports.rows[:6]
        nxy=(nx+1)*(ny+1);block=(128,)
        for suffix in self.vif:
            run('fddaobs_vif',((nx+15)//16,(ny+15)//16),(16,16),(self.vif[suffix],work['regime'],work['pbl'],*heights[suffix],np.float32(cfg.obs_nudgezmax),np.float32(self.fullmin),np.float32(cfg.obs_nudgezrampmin),g,reports.error,work['z'],work['ht'],self.surface_top[suffix]))
        for ivar,suffix in ((1,'uv'),(2,'uv'),(3,'t'),(4,'q')):
            if not (cfg.obs_nudge_wind if ivar<3 else cfg.obs_nudge_temp if ivar==3 else cfg.obs_nudge_mois):
                continue
            mu=work['muu' if ivar==1 else 'muv' if ivar==2 else 'mu']
            mx,my=(work['mux'],work['muy']) if ivar==1 else (work['vx'],work['vy']) if ivar==2 else (work['mx'],work['my'])
            row_order = ivar == 4 and cfg.obs_scl_neg_qv_innov
            launch_grid, launch_block = ((((ny+31)//32,), (32,)) if row_order else (((nx+31)//32,ny,(nz+3)//4),(32,1,4)))
            run('fddaobs_nudob_rows',launch_grid,launch_block,(work[{1:'au',2:'av',3:'at',4:'aq'}[ivar]],state.fddaobs_savwt,work['wt'],work['w2'],
                mu,state.c1h,state.c2h,mx,my,rio,rjo,reports.rko,timeob,reports.varobs,reports.errf,nlev,lev,work['pb'],work['pp'],work['kp'],
                *heights[suffix],work['ht'],work['z'],work['qv'],np.int32(reports.count),np.int32(6),np.int32(10),np.int32(ivar),self.controls[ivar],g,reports.frame,self.surface_top[suffix]))
        if reports.moist_theta:
            run('fddaobs_moist_tendency',((nxy*nz+127)//128,),block,(work['at'],work['aq'],work['tb'],work['qv'],np.int32(nxy*nz)))
        run('fddaobs_fold',((max(a.size for a in self.targets)+127)//128,),block,(*(work[n] for n in ('au','av','at','aq')),*self.targets,np.int32(nx),np.int32(ny),np.int32(nz)))

    # -- a domain on one card, recorded once ----------------------------------------------------------------------

    def record(self):
        """Record only. Launching a warmup would advance the native clock and
        mutate report QC before the first actual model step."""
        import cupy as cp
        self._make()
        stamp=self.reports.module.get_function('fddaobs_stamp')
        self.timers=timers=tuple(cp.zeros(16,dtype='u8') for _ in range(3))
        def run(name,grid,block,arguments):
            stage=len(self.labels)
            self.labels.append(name)
            self.launches.append((name,self.kernels[name],grid,block,arguments))
            stamp((1,),(1,),(*timers,np.int32(stage),np.int32(0)))
            self.kernels[name](grid,block,arguments)
            stamp((1,),(1,),(*timers,np.int32(stage),np.int32(1)))
        grids=self._grids()
        stream=cp.cuda.Stream(non_blocking=True)
        cp.cuda.get_current_stream().synchronize()
        with stream:
            stream.begin_capture()
            if not self.reports.before_the_start:
                run('fddaobs_clock',(1,),(1,),self.reports.clock_arguments())
            self._pack(run)
            self._errors(run,grids)
            self._nudge(run,grids)
            self.graph=stream.end_capture()

    # -- one step --------------------------------------------------------------------------------------------------

    def launch(self, cfg):
        import cupy as cp
        if self.graph is not None:
            if self.reports.before_the_start:
                self.reports.advance(self.state.elapsed_seconds,cfg.dt)
            else:
                self.reports.publish(self.state.elapsed_seconds,cfg.dt)
            self.graph.launch(stream=cp.cuda.get_current_stream())
            return
        # A part: the domain's clock has been set for this step (Reports.advance).
        if self.work is None:
            self._make()
        run=lambda name,grid,block,arguments:self.kernels[name](grid,block,arguments)
        grids=self._grids()
        self._pack(run)
        if self.giving:
            self._errors(run,grids)
            from tilestream.whole_values import Rehearsed
            raise Rehearsed
        if self.meeting is not None and self.meeting.due(self):
            self._errors(run,grids)
            self.meeting.meet(self)
        self._nudge(run,grids)

    def receipt(self):
        out=self.reports.receipt()
        if self.timers is None:
            return out
        _start,sums,counts=(a.get() for a in self.timers)
        return dict(out,stages=[dict(name=name,calls=int(counts[i]),total_ns=int(sums[i]),
                         mean_ms=float(sums[i])/float(counts[i])/1.e6 if counts[i] else None)
                    for i,name in enumerate(self.labels)])


def attach(state, cfg, driver, *, start_time, latitude, longitude):
    if not cfg.obs_nudge_opt:
        return None
    if getattr(state, '_fddaobs_graph', None) is not None:
        raise ValueError('observation FDDA is already attached to this domain')
    bound, moist_theta = _WITHIN.get(), bool(getattr(state,'use_theta_m',0))
    if bound is None:
        whole = getattr(cfg, 'whole_nest', None)
        if whole and tuple(whole[:2]) != (int(cfg.nx), int(cfg.ny)):
            raise ValueError('FDDAOBS_GEOGRAPHY: a part of a domain needs the reports of the domain (gpuwm.fddaobs.forecast.within)')
        bound = Reports.read(cfg, start_time, latitude, longitude, moist_theta, state.elapsed_seconds), _WHOLE
    domain, place = bound
    if place is _WHOLE:
        owner = Nudging(state, cfg, driver, domain, whole=True)
        owner.record()
        state._fddaobs_graph = owner.graph
        return owner
    import cupy as cp
    if isinstance(domain, ComingInParts):
        reports = domain.read(place, start_time, latitude, longitude, moist_theta, state.elapsed_seconds)
    else:
        reports = domain
    if reports.rko.device != cp.cuda.Device():
        reports = reports.copied()
    owner = Nudging(state, cfg, driver, reports, whole=False, place=place)
    state._fddaobs_graph = owner   # what the dynamics ask for; a part has no recorded launch of its own
    return owner


def receipt(state):
    """Read only at a forecast/output seam, after the existing device sync."""
    owner=_owner(state)
    return None if owner is None else owner.receipt()


def frame_module():
    """The exact production compilation unit for local-memory measurement."""
    import cupy as cp
    source=_source()
    module=cp.RawModule(code=source,options=('--std=c++17',))
    from gpuwm.certify.kernel_manifest import record_module
    record_module('gpuwm.fddaobs.forecast:frame',source=source,
                  options=('--std=c++17',),module=module)
    return module,source


def launch(state,cfg):
    """Publish existing solve-entry metadata; all temporal selection is CUDA."""
    state._fddaobs_owner.launch(cfg)


def restore_native(state, cfg, restored):
    """Restore WRF's three restart fields; rebuild its non-restart work.

    Registry.EM_COMMON saves only URATX/VRATX/TRATX. The original
    IN4DOB report book is read again and IFREST forces first-call weights
    even when the restart step is between ordinary observation calls.
    """
    if not cfg.obs_nudge_opt:
        return {}
    import cupy as cp
    from gpuwm.ingest.wrfrst import _host_field
    nz, ny, nx = state.p.shape
    reasons = {}
    for name in ('uratx', 'vratx', 'tratx'):
        native = name.upper()
        key = 'fddaobs_' + name
        value = _host_field(restored.raw, native, (ny, nx), label=key)
        getattr(state, key)[...] = cp.asarray(value, dtype='f4')
        reasons[key] = native
    state.fddaobs_clock[...] = restored.warm_start.clock.itimestep
    state.fddaobs_frame[...] = 0
    state.fddaobs_frame.view('i4')[3] = -1
    reasons.update({
        'fddaobs_clock': 'native ITIMESTEP',
        'fddaobs_frame': 'native IFREST first-call refresh',
        'fddaobs_rko': 'IN4DOB rebuilt from original OBS_DOMAIN input',
        'fddaobs_varobs': 'IN4DOB rebuilt from original OBS_DOMAIN input',
        'fddaobs_errf': 'ERROB rebuilt on first IFREST call',
        'fddaobs_savwt': 'NUDOB rebuilt on first IFREST call',
    })
    return reasons
