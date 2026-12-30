"""One diagnostic driver for WRF's lightning packages. No state feedback."""
from __future__ import annotations
from contextvars import ContextVar
from functools import lru_cache
import numpy as np
from gpuwm.lightning_contract import LIGHTNING_OPTIONS, FLASH_FIELDS, validate_lightning

#: The windows of a domain in tiles (WindowFlashes), bound around each window's step; None on a whole domain.
_WINDOWS=ContextVar("gpuwm_lightning_windows",default=None)

def next_activation(activation, current, dt, interval):
    """WRF inclusive double clock test and repeated REAL clock addition."""
    activation=np.float32(activation)
    end=float(current)+float(np.float32(dt))
    if not float(current)<=float(activation)<=end:
        return None
    interval=np.float32(interval)
    while float(activation)<=end:
        updated=np.float32(activation+interval)
        if updated<=activation:
            raise ValueError("lightning_dt does not advance the float32 activation clock; WRF would loop forever")
        activation=updated
    return float(activation)

def initialize_lightning(state,cfg,*,latitude=None,longitude=None,start_time=None,inputs=None):
    if not cfg.lightning_option:
        return
    validate_lightning(cfg)
    from gpuwm.core.state import _state_array_module
    xp = _state_array_module(state)
    shape=(cfg.ny,cfg.nx)
    for name in LIGHTNING_OPTIONS[cfg.lightning_option]["fields"]:
        state.scratch(shape,"ltng_"+name)
    for name in ("iccg_in_num","iccg_in_den"):
        target=state.scratch((12,*shape),"ltng_"+name)
        if inputs is not None and name in inputs:
            target[...] = xp.asarray(inputs[name], dtype=np.float32)
    if cfg.lightning_option!=3 and cfg.iccg_method in (0,2) and (latitude is None or longitude is None):
        raise ValueError("lightning's geographic IC:CG split needs latitude and longitude; absent coordinates would choose the wrong fraction")
    for name,value in (("lat",latitude),("lon",longitude)):
        target=state.scratch(shape,"ltng_"+name)
        if value is not None:
            target[...] = xp.asarray(value, dtype=np.float32)
    if cfg.iccg_method==4 and cfg.lightning_option!=3 and start_time is None:
        raise ValueError("monthly IC:CG inputs need a start calendar; no month can be selected without it")
    calendar=state.scratch((6,),"ltng_calendar",dtype=np.int32)
    if start_time is not None:
        from datetime import datetime
        stamp=start_time if isinstance(start_time,datetime) else datetime.fromisoformat(str(start_time).replace("Z","+00:00"))
        calendar[...] = xp.asarray((stamp.year,stamp.month,stamp.day,stamp.hour,stamp.minute,stamp.second),dtype=np.int32)
    else:
        calendar[...] = 0
    if cfg.lightning_option == 11:
        state.scratch(shape,"ltng_ktop_deep",dtype=np.int32)[...] = -1
    clock=state.scratch((1,),"ltng_ltngacttime")
    clock[0]=np.float32(cfg.lightning_start_seconds)
    state._lightning_host_clock = {
        "activation": float(np.float32(cfg.lightning_start_seconds)),
        "calendar": ([stamp.year,stamp.month,stamp.day,stamp.hour,stamp.minute,stamp.second]
                     if start_time is not None else [0]*6)}

def host_clock(state):
    """Host mirror of small driver clocks, rebuilt once after a restore.

    Array carriers remain the checkpoint authority. Tile sweeps transport
    this mirror alongside their ordinary scalar clocks. No domain field is
    transferred here, and an initialized step never reads a device scalar.
    """
    canonical = getattr(state, "_canonical_scalars", None)
    cached = (canonical.get("lightning_clock") if canonical is not None
              else getattr(state, "_lightning_host_clock", None))
    if cached is None:
        clock = state.existing_scratch("ltng_ltngacttime")
        if clock is None:
            raise ValueError("lightning was not initialized; activation time and IC:CG inputs are missing")
        from gpuwm.core.state import _state_array_module
        xp = _state_array_module(state)
        calendar = state.existing_scratch("ltng_calendar")
        values = np.asarray(calendar if xp is np else xp.asnumpy(calendar))
        cached = {"activation": float(clock[0]), "calendar": [int(v) for v in values]}
        state._lightning_host_clock = cached
    return cached


def invalidate_host_clock(state):
    """A restored array carrier must replace a pre-restore driver mirror."""
    state._lightning_host_clock = None


def restored_clock(arrays):
    """The driver's clock of a checkpoint that was laid over ``arrays`` (a store), or None without lightning.

    A checkpoint keeps the clock in its arrays alone. A domain in tiles went on with the clock of its start, whose
    next call lay in the past: no lightning until the end of the run."""
    word,calendar=arrays.get("scratch/ltng_ltngacttime"),arrays.get("scratch/ltng_calendar")
    if word is None or calendar is None:
        return None
    host=lambda a:np.asarray(a if isinstance(a,np.ndarray) else a.get())
    return {"activation":float(host(word)[0]),"calendar":[int(v) for v in host(calendar)]}


def _activation(state):
    """The next lightning call. A nest that starts after it calls on its first step.

    WRF compares the run's clock with it for equality within one step, so a
    late nest's flash counts stay zero; strict numerics keeps that.
    """
    activation=host_clock(state)["activation"]
    from gpuwm.core.domain_step import domain_epoch
    epoch=domain_epoch(state)
    if epoch>activation:
        from gpuwm.core.nwp_diagnostics import native_window
        if not native_window():
            return epoch
    return activation


def lightning_due(state,cfg):
    if not cfg.lightning_option:
        return False
    interval=cfg.lightning_dt if cfg.lightning_dt>0 else cfg.dt
    return next_activation(_activation(state),state.elapsed_seconds,cfg.dt,interval) is not None

@lru_cache(maxsize=128)
def _validated_tiles(nx,ny,tiles):
    """Validate static launch geometry once, without a domain-sized host mask."""
    area=0
    for index,(i0,i1,j0,j1) in enumerate(tiles):
        if not (0<=i0<i1<=nx and 0<=j0<j1<=ny):
            raise ValueError("lightning tile lies outside the domain")
        area+=(i1-i0)*(j1-j0)
        for a0,a1,b0,b1 in tiles[:index]:
            if max(i0,a0)<min(i1,a1) and max(j0,b0)<min(j1,b1):
                raise ValueError("lightning tiles must cover the domain exactly once; overlaps double count flashes")
    if area!=nx*ny:
        raise ValueError("lightning tiles must cover the domain exactly once; gaps omit flashes")
    return tiles


def _refuse_lightning(flags):
    causes={1:"cumulus cloud top is outside the column",
            2:"PR93 freezing-level search would read below the column",
            4:"input IC:CG ratio is -1 and divides by zero"}
    if flags:
        raise ValueError("lightning refused: "+"; ".join(
            text for bit,text in causes.items() if flags & bit))


def launch_lightning(fields,output,*,option,method,cellcount_method,dx,dy,
                     interval,factor=1.,num=0.,den=1.,adjust=0.,month=1,tiles=None):
    """Fields are contiguous [k,j,i], including WRF's top memory level.

    top is one-based. tiles are disjoint exhaustive (i0,i1,j0,j1) rectangles.
    Method 2 reduces the domain once; method 1 reduces each tile.
    """
    import cupy as cp
    from gpuwm.core.kernels import get_kernel
    nz,ny,nx=fields["t"].shape
    if not 1<=month<=12:
        raise ValueError("IC:CG input month must be 1..12")
    if cellcount_method==0:
        cellcount_method=(1 if nx*dx>1.e4 else 2) if option==1 else 1
    tiles=_validated_tiles(nx,ny,tuple(tuple(tile) for tile in (tiles or [(0,nx,0,ny)])))
    summary=cp.zeros(2,dtype=cp.float32)
    invalid=cp.zeros(1,dtype=cp.int32)
    i32=np.int32;f32=np.float32
    first=("refl","w","t","z")
    if option in (1,2):
        levels=cp.empty(2*nz,dtype=cp.float32)
        level_kernel=get_kernel("lightning","lightning_levels")
        patch=get_kernel("lightning","lightning_patch")
        def reduce(tile):
            geometry=tuple(i32(v) for v in tile)
            level_kernel((nz,),(256,),
                         (fields["refl"],fields["w"],i32(nz),i32(ny),i32(nx),*geometry,levels))
            patch((1,),(256,),
                  (fields["refl"],fields["t"],fields["z"],fields["ht"],fields["land"],levels,
                   i32(nz),i32(ny),i32(nx),i32(option),*geometry,summary))
        if cellcount_method==2:
            reduce((0,nx,0,ny))
    columns=get_kernel("lightning","lightning_columns")
    order=(*first,"dz","theta","pi","qc","qr","qi","qs","qg",
           "ht","land","lat","lon","top","inputnum","inputden")
    for tile in tiles:
        if option in (1,2) and cellcount_method==1:
            reduce(tile)
        args=tuple(fields[k] for k in order)+(summary,)+tuple(i32(v) for v in (nz,ny,nx,option,method,month))
        args+=tuple(f32(v) for v in (dx,dy,adjust,num,den,factor,interval))
        args+=tuple(i32(v) for v in tile)+tuple(output[k] for k in (*FLASH_FIELDS,"lpi"))+(invalid,)
        columns(((nx*ny+127)//128,),(128,),args)
    from gpuwm.core.health_ledger import read_status
    code=read_status(invalid,site="lightning",describe=_refuse_lightning)
    _refuse_lightning(code)

def update_lightning(state,cfg,*,history_reflectivity_due=False):
    if not lightning_due(state,cfg):
        return
    import cupy as cp
    from datetime import datetime,timedelta
    from gpuwm.core.physics import _prepare_atmosphere
    from gpuwm.core.refl import consume_refl_10cm
    a=_prepare_atmosphere(state)
    nz,ny,nx=state.p.shape
    def extend(value,top=None):
        value=cp.broadcast_to(value,(nz,ny,nx))
        last=value[-1:] if top is None else cp.full((1,ny,nx),top,dtype=cp.float32)
        return cp.ascontiguousarray(cp.concatenate((value,last)))
    zero=cp.zeros((nz+1,ny,nx),dtype=cp.float32)
    z=cp.ascontiguousarray(0.5*(a["z_interface"][:-1]+a["z_interface"][1:]))
    fields={"t":extend(a["temperature"]),"theta":extend(a["theta"]),"pi":extend(a["exner"]),
            "z":extend(z),"dz":extend(a["dz"],0.),"w":cp.ascontiguousarray(state.w),
            "ht":state.ht,"land":state.physics.fields["xland"]}
    for name in ("lat","lon"):
        fields[name]=state.existing_scratch("ltng_"+name)
    for name in ("qc","qr","qi","qs","qg"):
        species=getattr(state,name,None)
        fields[name]=zero if species is None else extend(species,0.)
    if cfg.lightning_option in (1,2):
        refl=state.physics.refl_10cm
        if refl is None:
            raise ValueError("lightning has no reflectivity from this microphysics call; convective cells cannot be identified")
        fields["refl"]=extend(refl,-35.)
        if not history_reflectivity_due:
            consume_refl_10cm(state)
    else:
        fields["refl"]=zero
    top=state.existing_scratch("ltng_ktop_deep")
    if cfg.lightning_option==11 and top is None:
        raise ValueError("lightning_option=11 has no produced cumulus cloud top; PR92z cannot infer a flash rate")
    fields["top"]=cp.ones((ny,nx),dtype=cp.int32) if top is None else top
    for name,symbol in (("inputnum","iccg_in_num"),("inputden","iccg_in_den")):
        fields[name]=state.existing_scratch("ltng_"+symbol)
    output={name:state.scratch((ny,nx),"ltng_"+name) for name in LIGHTNING_OPTIONS[cfg.lightning_option]["fields"]}
    output.setdefault("lpi",cp.zeros((ny,nx),dtype=cp.float32))
    interval=cfg.lightning_dt if cfg.lightning_dt>0 else cfg.dt
    month = 1
    if cfg.iccg_method == 4 and cfg.lightning_option != 3:
        calendar=host_clock(state)["calendar"]
        month=(datetime(*(int(v) for v in calendar))+timedelta(seconds=state.elapsed_seconds)).month
    windows=_WINDOWS.get()
    if windows is not None and cfg.lightning_option in (1,2):
        windows.keep(fields,month)
    else:
        launch_lightning(fields,output,option=cfg.lightning_option,method=cfg.iccg_method,
                     cellcount_method=cfg.cellcount_method,dx=cfg.dx,dy=cfg.dy,
                     interval=interval,factor=cfg.flashrate_factor,num=cfg.iccg_prescribed_num,
                     den=cfg.iccg_prescribed_den,adjust=cfg.cldtop_adjustment,month=month)
    clock=state.existing_scratch("ltng_ltngacttime")
    value=next_activation(_activation(state),state.elapsed_seconds,cfg.dt,interval)
    clock[0]=np.float32(value)
    state._lightning_host_clock["activation"]=value


class WindowFlashes:
    """Price and Rind lightning (options 1 and 2) of a domain that runs in windows.

    The flash rate follows from the strongest updraft (1) or the highest cold storm top (2) and from the number of
    storm cells of the whole domain, which no window knows during its step. So a window only keeps, of its own
    columns, what the rate and its split need: per level the storm cells, the strongest updraft and the cold tops,
    and per column which levels are storm. After the last window :meth:`finish` puts the levels together and lets the
    kernels of the whole run compute the flashes on two made-up levels that hold the same words.
    """

    def __init__(self,cfg,nwindows):
        import cupy as cp
        self.cfg=cfg
        self.levels=int(cfg.nz)+1
        words=(self.levels+63)//64
        shape=(int(cfg.ny),int(cfg.nx))
        self.per_level=cp.zeros((int(nwindows),2*self.levels),dtype=cp.float32)
        self.cold=cp.zeros((3,int(nwindows),self.levels),dtype=cp.float64)
        self.storm=cp.zeros((words,*shape),dtype=cp.uint64)
        self.heights=(cp.zeros((2,*shape),dtype=cp.float32) if cfg.iccg_method==3 else None)
        self.place=None
        self.kept=set()
        self.month=1

    @staticmethod
    def card_bytes(cfg,nwindows=1):
        """What the windows hold on the card, and what :meth:`finish` takes for a moment."""
        words=(int(cfg.nz)+64)//64
        plane=int(cfg.ny)*int(cfg.nx)
        held=plane*(8*words+(8 if cfg.iccg_method==3 else 0))+32*int(nwindows)*(int(cfg.nz)+1)
        return held+plane*4*(8+2+2+2+4+1)

    def keep(self,fields,month):
        """Inside a window's step, on its stream: this window's share."""
        import cupy as cp
        from gpuwm.core.kernels import get_kernel
        itile,spec=self.place
        refl=fields["refl"]
        nz,ny,nx=refl.shape
        west,south=int(spec.halo_left),int(spec.halo_south)
        box=(west,west+int(spec.interior_nx),south,south+int(spec.interior_ny))
        own=(Ellipsis,slice(box[2],box[3]),slice(box[0],box[1]))
        at=(Ellipsis,slice(int(spec.j0),int(spec.j1)),slice(int(spec.i0),int(spec.i1)))
        i32=np.int32
        get_kernel("lightning","lightning_levels")((nz,),(256,),
            (refl,fields["w"],i32(nz),i32(ny),i32(nx),*(i32(v) for v in box),self.per_level[itile]))
        strong=refl[own]>np.float32(20.)
        for word in range(self.storm.shape[0]):
            part=strong[64*word:64*(word+1)]
            weight=(cp.uint64(1)<<cp.arange(part.shape[0],dtype=cp.uint64))[:,None,None]
            self.storm[word][at]=(part*weight).sum(axis=0,dtype=cp.uint64)
        if self.cfg.lightning_option==2:
            cold=strong&(fields["t"][own]<np.float32(273.15))
            top=fields["z"][own]-fields["ht"][own]
            self.cold[0,itile]=cold.sum(axis=(1,2))
            self.cold[1,itile]=cp.where(cold,fields["land"][own],np.float32(0.)).sum(axis=(1,2),dtype=cp.float64)
            self.cold[2,itile]=cp.where(cold&(top>0.),top,np.float32(0.)).max(axis=(1,2))
        if self.heights is not None:
            # WRF's cloud top and its freezing level below it: the two heights whose distance splits the flashes.
            k=cp.arange(nz,dtype=cp.int32)[:,None,None]
            ktop=cp.where(~(refl[own]<np.float32(20.)),k,0).max(axis=0)
            warm=~(fields["t"][own]<np.float32(273.15))&(k<=ktop)
            kfreeze=cp.where(warm,k,0).max(axis=0)
            z=fields["z"][own]
            self.heights[0][at]=cp.take_along_axis(z,ktop[None],axis=0)[0]
            self.heights[1][at]=cp.take_along_axis(z,kfreeze[None],axis=0)[0]
        self.month=int(month)
        self.kept.add(int(itile))

    def take(self,other,specs,first):
        """What the windows ``specs`` of another card kept; the first of them is window ``first`` of the domain."""
        import cupy as cp
        def host(array):
            with array.device:return cp.ascontiguousarray(array).get()
        at=slice(first,first+len(specs))
        self.per_level[at]=cp.asarray(host(other.per_level))
        self.cold[:,at]=cp.asarray(host(other.cold))
        for name in ("storm","heights"):
            theirs=getattr(other,name)
            if theirs is None:continue
            for spec in specs:
                box=(Ellipsis,slice(int(spec.j0),int(spec.j1)),slice(int(spec.i0),int(spec.i1)))
                getattr(self,name)[box]=cp.asarray(host(theirs[box]))
        self.month=other.month
        self.kept|={first+itile for itile in other.kept}
        other.kept=set()

    def finish(self,read,write):
        """After the last window: the flashes of the step. ``read(name)`` gives a carrier of the domain as a card
        array, ``write(name, array)`` takes one back. The caller has waited for every window."""
        if not self.kept:
            return False
        import cupy as cp
        from gpuwm.core.kernels import get_kernel
        from gpuwm.core.health_ledger import read_status
        c=self.cfg
        if len(self.kept)!=self.per_level.shape[0]:
            raise ValueError(f"lightning: only {len(self.kept)} of {self.per_level.shape[0]} windows counted their storm cells")
        self.kept=set()
        i32=np.int32;f32=np.float32
        nz=self.levels
        ny,nx=int(c.ny),int(c.nx)
        counts=cp.minimum(self.per_level[:,:nz].astype(cp.int64).sum(axis=0),16777216)
        levels=cp.concatenate((counts.astype(cp.float32),self.per_level[:,nz:].max(axis=0)))
        # One made-up column that holds the domain's sums, for the kernel that turns them into the rate.
        column=lambda value:cp.ascontiguousarray(value.astype(cp.float32)).reshape(nz,1,1)
        cells=self.cold[0].sum(axis=0)
        ktop=cp.where(counts>0,cp.arange(nz),0).max()
        share=(self.cold[1].sum(axis=0)[ktop].astype(cp.float32)/cells[ktop].astype(cp.float32)).reshape(1,1)
        summary=cp.zeros(2,dtype=cp.float32)
        get_kernel("lightning","lightning_patch")((1,),(256,),
            (column(cp.where(cells>0,30.,0.)),column(cp.zeros(nz)),column(self.cold[2].max(axis=0)),
             cp.zeros((1,1),dtype=cp.float32),share,levels,i32(nz),i32(1),i32(1),i32(c.lightning_option),
             i32(0),i32(1),i32(0),i32(1),summary))
        # Two made-up levels: below, the storm cells of the level the rate counts; above, the cloud top.
        level=summary[1].astype(cp.int64)
        word=self.storm[0] if self.storm.shape[0]==1 else cp.take(self.storm,level//64,axis=0)
        refl=cp.full((2,ny,nx),30.,dtype=cp.float32)
        refl[0]=cp.where((word>>(level%64).astype(cp.uint64))&cp.uint64(1),f32(30.),f32(0.))
        zero=cp.zeros((2,ny,nx),dtype=cp.float32)
        t=cp.full((2,ny,nx),200.,dtype=cp.float32);t[0]=300.
        z=zero if self.heights is None else cp.ascontiguousarray(self.heights[::-1])
        summary[1]=0.
        given=lambda name:cp.ascontiguousarray(cp.asarray(read("ltng_"+name),dtype=cp.float32))
        tables=[given(name) if c.iccg_method==4 else zero for name in ("iccg_in_num","iccg_in_den")]
        if c.iccg_method==4:
            tables=[cp.ascontiguousarray(table[self.month-1]) for table in tables]
        out={name:given(name) for name in FLASH_FIELDS}
        invalid=cp.zeros(1,dtype=cp.int32)
        interval=c.lightning_dt if c.lightning_dt>0 else c.dt
        args=(refl,zero,t,z,*[zero]*8,zero,zero,given("lat"),given("lon"),cp.zeros((ny,nx),dtype=cp.int32),*tables,summary)
        args+=tuple(i32(v) for v in (2,ny,nx,c.lightning_option,c.iccg_method,1))
        args+=tuple(f32(v) for v in (c.dx,c.dy,c.cldtop_adjustment,c.iccg_prescribed_num,c.iccg_prescribed_den,
                                     c.flashrate_factor,interval))
        args+=tuple(i32(v) for v in (0,nx,0,ny))+tuple(out[name] for name in FLASH_FIELDS)+(zero[0].copy(),invalid)
        get_kernel("lightning","lightning_columns")(((nx*ny+127)//128,),(128,),args)
        _refuse_lightning(read_status(invalid,site="lightning",describe=_refuse_lightning))
        for name,value in out.items():
            write("ltng_"+name,value)
        return True
