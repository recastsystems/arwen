"""Device column entry for FAST_SBM, using packaged initialiser tables.

No compiler, oracle fixture or host reference is needed at forecast time.
All mutable workspace is supplied by the state scratch allocator.
"""
import re
from functools import lru_cache
from pathlib import Path
import hashlib,json
import numpy as np
from gpuwm.core.fast_sbm_contract import (CUDA_OPTIONS,FLAG_FIELDS,TABLE_ORDER,
                                        EXTRA_TABLES,STATE_FIELDS,corrected_flags)
from gpuwm.io import npfiles
from gpuwm.core.device_cache import cuda_cache

KERNEL_DIR=Path(__file__).parent/"kernels"
DATA=Path(__file__).parents[1]/"data/fast_sbm"

#: Includes that stand in the host half of a condition. NVRTC never reads them, and the store of built programs keeps
#: no text that names a header outside it.
_HOST_INCLUDES=("#include <cmath>\n#include <cstdint>\n","#include <stdint.h>\n")
#: Entries of fast_sbm.cu that only tools/fast_sbm_host launches: the whole-tile order and the 64-bit build. They are two
#: thirds of the compile (108 s with them, 36 s without; NVRTC 13.4.92, sm_120), so a forecast's program leaves them out.
_ORACLE_ENTRIES=re.compile(r'^extern "C" __global__ void (?:fsbm_\w+_f64|fsbm_tile_f32|fsbm_prepare_f32)\(.*?^\}\n',re.S|re.M)


#: The entries that walk whole columns, one thread each: strict numerics. Any other run takes the scheme in parts, one thread a cell.
_COLUMN_ENTRY=re.compile(r'^extern "C" __global__ void (?:fsbm_columns_f32|fsbm_prepare_columns_f32)\(.*?^\}\n',re.S|re.M)


#: Where the 32-bit forms stand in the parts' own text. Without them the text is the one before them, and so is its image.
_SHORT_PLACES=re.compile(r"^#ifdef WOOF_FAST_SBM_COND_SHORT_CUH[^\n]*\n(?:(?!#)[^\n]*\n)*(?:#else\n((?:(?!#)[^\n]*\n)*))?#endif\n",re.M)


def by_cells():
    """Whether this process runs the scheme in parts (kernels/fast_sbm_cells.cuh): always, but in strict numerics."""
    from gpuwm.numerics import is_strict
    return not is_strict()


def in_32_bits():
    """Whether the collisions, the condensation and the activation run in 32 bit (kernels/fast_sbm_*_short.cuh): in a default run,
    unless GPUWM_BINARY64=fast_sbm keeps their 64 bits (:mod:`gpuwm.fp32`). Temperature, vapour and every test that decides on a
    branch stay in 64 bit, and a cell the 32-bit form does not settle goes to the 64-bit routine."""
    from gpuwm import fp32
    return by_cells() and fp32.scheme_in_binary32("fast_sbm")


def module_source(oracle=False):
    """The text the program is built from: fast_sbm.cu with its own headers written out in place.

    ``oracle`` keeps the entries of tools/fast_sbm_host.

    THE BREAKAGE THIS PREVENTS: the headers were read through -I, and :mod:`gpuwm.nvrtc_ptx_cache` keeps a built program
    only for a text that stands alone, so every mp_physics = 30 run built the scheme again: 167 s of its first step on
    an RTX 5080 (29 Dec 2026), at each start, each restart and each nest process.
    """
    from gpuwm.core.kernels import fast_fix_text
    from gpuwm.core.pass_bound import bounded
    from gpuwm.fp32_source import expand_includes
    source=(KERNEL_DIR/"fast_sbm.cu").read_text(encoding="utf-8")
    cells=by_cells() and not oracle
    if cells:
        from gpuwm.core.fast_sbm_room import built
        flags,short=corrected_flags(),in_32_bits()
        source=(_COLUMN_ENTRY.sub("",source)+"#define FSBM_FIXED_FLAGS "+",".join(str(flags[name]) for name in FLAG_FIELDS)
                +'\n#include "fast_sbm_cells.cuh"\n#include "fast_sbm_condense_fast.cuh"\n#include "fast_sbm_nucl_fast.cuh"\n'
                +('#include "fast_sbm_cond_short.cuh"\n#include "fast_sbm_nucl_short.cuh"\n' if short else "")
                +built()[0]+'#include "fast_sbm_condense.cuh"\n'
                +('#include "fast_sbm_coll_short.cuh"\n' if short else ""))
    column='#include "fast_sbm_column.cuh"\n'
    text=(KERNEL_DIR/"fast_sbm_column.cuh").read_text(encoding="utf-8")
    if bounded(text)!=text:
        source=source.replace(column,bounded(text)+"\n")
    source=expand_includes(fast_fix_text("fast_sbm")+source,(f"-I{KERNEL_DIR}",))
    for host_only in _HOST_INCLUDES:
        source=source.replace(host_only,"")
    if cells and not short: source=_SHORT_PLACES.sub(lambda place:place[1] or "",source)
    return source if oracle else _ORACLE_ENTRIES.sub("",source)


@lru_cache(maxsize=None)
def module(device,oracle=False):
    """The scheme's program on ``device``; ``oracle`` adds the whole-tile and 64-bit entries of tools/fast_sbm_host."""
    import cupy as cp
    from gpuwm import nvrtc_ptx_cache as compiler
    with cp.cuda.Device(device):
        ptx,_=compiler.compile_using_nvrtc(module_source(oracle),CUDA_OPTIONS,None,"fast_sbm.cu")
        result=cp.cuda.function.Module()
        result.load(ptx.encode() if isinstance(ptx,str) else ptx)
    return result


@cuda_cache(maxsize=None, ready=True)
def tables(device,precision="float32"):
    import cupy as cp
    from gpuwm.tables import table_path
    path=table_path("fast-sbm", DATA/f"tables-{precision}.npz")
    manifest=json.loads(table_path("fast-sbm", DATA/"packed-manifest.json").read_text())
    expected=manifest["outputs"][path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise RuntimeError(f"FAST_SBM initialiser table hash differs: {path}")
    dtype=np.float32 if precision=="float32" else np.float64
    with cp.cuda.Device(device),npfiles.load(path,allow_pickle=False) as data:
        arrays=[cp.asarray(data[name],dtype=dtype) for name in TABLE_ORDER]
        for name in EXTRA_TABLES:
            key="ecoal_own" if name=="ecoalmassm" else name
            kind=np.int32 if name=="ima" else (dtype if name in ("dropradii","rccn") else np.float64)
            arrays.append(cp.asarray(data[key],dtype=kind))
        pointers=cp.asarray([a.data.ptr for a in arrays],dtype=np.uint64)
        flags=cp.asarray([corrected_flags()[name] for name in FLAG_FIELDS],dtype=np.int32)
        return tuple(arrays),pointers,np.int32(data["ikr_spon_break"][0]),flags


#: The bits of a colliding cell's word (fsbm_collide_key_f32) that order the 32 bit collisions: which spectra it has, then its place.
#: They wait for the memory more than for each other, and neighbours lie side by side there; the first and last bins between are left out.
BY_PLACE = np.uint64(0x7C00000007FFFFFF)

#: Threads per block for the column-local kernels (one column per thread).
#: One thread per block idled 31 of every warp's 32 lanes; a nested 3 km/1 km
#: tree spent most of each step waiting on FAST_SBM at that width. Column
#: arithmetic does not depend on it, so any width gives the same bytes.
COLUMN_BLOCK = 64


def column_launch(columns):
    """(grid, block) for ``columns`` independent columns."""
    columns=int(columns)
    return ((max(1,-(-columns//COLUMN_BLOCK)),),(COLUMN_BLOCK,))


#: What the scheme's check at a WRF source line found, for the lines with a plain reading.
STOPS={7070:"condensation or evaporation of drops changed a cell's temperature by more than 3 K in one step",
       7132:"condensation or evaporation of drops changed a cell's temperature by more than 5 K in one step",
       7694:"growth or evaporation of ice changed a cell's temperature by more than 5 K in one step",
       8239:"drops and ice together changed a cell's temperature by more than 5 K in one step",
       8636:"a cell's temperature changed by more than 5 K in one step"}


#: Stands for a line of the scheme's checks without a plain reading, where only the kind of the refusal is known.
OTHER_STOP=-1


def stopped(errors,*,step,grid_id=None,columns=...):
    """The failure of a step whose columns ``errors`` names by the WRF source line of the check that refused each (0: none).
    ``columns`` None: ``errors`` holds one entry for each kind of refusal, and how many columns refused is not known.

    It is the model state out of bounds, as the step's own gate says it, so a forecast goes back to its last checkpoint
    and on with shorter steps (:mod:`gpuwm.stability_retry`). THE BREAKAGE THIS PREVENTS: the check ended the run for
    good, in the words "stopped at WRF source line 7070 in column 41".
    """
    from gpuwm.core.health import StepStabilityError
    bad=np.flatnonzero(errors)
    line=int(errors[bad[0]])
    found=STOPS.get(line,"a check of the scheme's own refused a column")
    source="" if line==OTHER_STOP else f"WRF source line {line}"
    where="; ".join(part for part in ("" if columns is None else f"{bad.size} of {len(errors)} columns",source) if part) or "found after the step"
    return StepStabilityError(
        f"the spectral bin microphysics (mp_physics = 30) cannot take this step: {found} "
        f"({where}). "
        "A shorter time_step makes the change in a step smaller; another mp_physics has no such check",
        grid_id=grid_id,step=step,variable="spectral bin microphysics")


#: Room for FsbmSure; the kernel refuses to compile when the struct outgrows it (fsbm_fixed_f32).
SURE_DOUBLES=25600


@cuda_cache(maxsize=None, ready=True)
def fixed_numbers(device):
    """The scheme's numbers that depend on a bin only, worked out once on the card by the scheme's own functions: FsbmFixed
    and, for the collisions in pairs of 32-bit numbers, FsbmSure (kernels/fast_sbm_sure.cuh)."""
    import cupy as cp
    with cp.cuda.Device(device):
        _arrays,tp,ikr,flags=tables(device)
        out,sure=cp.zeros((2048,),dtype=np.float64),cp.zeros((SURE_DOUBLES,),dtype=np.float64)
        none=cp.zeros((32,),dtype=np.uint64)
        zero=np.uint64(0)
        module(device).get_function("fsbm_fixed_f32")((1,),(1,),(np.int32(0),np.float32(0),np.float32(0),np.float32(0),cp.ones((18,),dtype=np.int32),
            tp,ikr,flags,none,none,zero,zero,zero,out,sure,zero,zero,zero,np.int32(0)))
        return out,sure


@cuda_cache(maxsize=None, ready=True)
def short_numbers(device):
    """What the 32 bit collisions need of a bin or a pair of bins (FsbmShort), worked out once on the card."""
    import cupy as cp
    with cp.cuda.Device(device):
        _arrays,tp,ikr,flags=tables(device)
        out=cp.zeros((32768,),dtype=np.float32)
        none,zero=cp.zeros((32,),dtype=np.uint64),np.uint64(0)
        module(device).get_function("fsbm_short_fill_f32")((1,),(1,),(np.int32(0),np.float32(0),np.float32(0),np.float32(0),cp.ones((18,),dtype=np.int32),
            tp,ikr,flags,none,none,zero,zero,zero,fixed_numbers(device)[0],zero,zero,zero,zero,np.int32(0),out))
        return out


@cuda_cache(maxsize=None)
def beside_stream():
    """The stream for the cells whose collisions are known to need 64 bits."""
    import cupy as cp
    return cp.cuda.Stream(non_blocking=True)


def hold_size(nc,nz):
    """fsbm_hold: temperature and vapour of a cell between the parts, then what each of the 99 bins of a column lost at the ground."""
    return nc*max(2*nz,50)


def _cells(unit,args,n,nc,nz,work,scratch,masses,halo_columns,room):
    """The scheme in parts: each launch covers the cells or columns its part needs (kernels/fast_sbm_cells.cuh)."""
    import cupy as cp
    from gpuwm.core.fast_sbm_condense import grow
    zero=np.uint64(0); cells=nc*nz
    if cells>>27: raise ValueError(f"FAST_SBM: {cells} cells in one domain; the list of colliding cells numbers up to {1<<27}")
    hold=scratch((hold_size(room,nz),),"fsbm_hold",np.float64)
    stage=scratch((room*nz,),"fsbm_stage",np.int32)
    listed=scratch((2,),"fsbm_listed",np.int32); listed.fill(0)
    # A byte for each cell that outlives the call. Whatever stands in it, the words are the same; only the time depends on it.
    doubt=scratch(((room*nz+3)//4,),"fsbm_doubt",np.int32).view(np.int8)
    kept=cp.empty((cells,14),dtype=np.float64) if masses else zero
    # The columns' work words, free once the ice forcing is made, hold the list: 8 bytes for each cell.
    words=work[7*n+(n&1):][:2*cells].view(np.uint64)
    fixed,sure=fixed_numbers(cp.cuda.runtime.getDevice())
    args=args+(fixed,hold,stage,kept,words)
    everywhere=args+(np.int32(0),)
    unit.get_function("fsbm_fields_f32")(*column_launch(halo_columns),everywhere)
    unit.get_function("fsbm_entry_f32")(*column_launch(cells),everywhere)
    unit.get_function("fsbm_forcing_f32")(*column_launch(nc),everywhere)
    grow(unit,args[:13],cells,hold,stage,kept,scratch,work[7*n:],room=room*nz)
    unit.get_function("fsbm_collide_key_f32")(*column_launch(cells),everywhere+(listed,doubt))
    count,known=(int(v) for v in cp.asnumpy(listed))
    short=in_32_bits() and not masses
    if count and short: words[:count]&=BY_PLACE      # leaves out the bit of the known cells too: this form settles nearly every cell
    if count: words[:count].sort()
    left=0; ended=None
    def in_64_bits(first,k): unit.get_function("fsbm_collide_f32")(*column_launch(k),args[:-1]+(words[first:],np.int32(k),doubt))
    def in_64_bits_beside(first,k):      # they use the 64-bit units and little else: other work goes on meanwhile
        beside=beside_stream(); beside.wait_event(cp.cuda.get_current_stream().record())
        with beside: in_64_bits(first,k)
        return beside.record()
    if count and masses: in_64_bits(0,count)      # the rime of a cell needs the 64-bit sums
    elif count and short:      # the 64 bit routine takes the cells the 32 bit one leaves
        own=args+(np.int32(count),)
        unit.get_function("fsbm_collide_short_f32")(*column_launch(count),own+(short_numbers(cp.cuda.runtime.getDevice()),))
        unit.get_function("fsbm_collide_left_f32")(*column_launch(count),own)
    elif count:      # most cells are settled in 32 bits, word for word
        rest=count-known      # the known ones stand at the end of the list
        if known: ended=in_64_bits_beside(rest,known)
        if rest:
            listed.fill(0)
            unit.get_function("fsbm_collide_sure_f32")(*column_launch(rest),args+(np.int32(rest),sure,listed,doubt))
            left=int(listed[0])
        if ended is not None: cp.cuda.get_current_stream().wait_event(ended)
        if left:
            words[:rest].sort()      # the settled ones, all ones, go to the end
            ended=in_64_bits_beside(0,left)
    unit.get_function("fsbm_finish_f32")(*column_launch(cells),everywhere)
    if left:
        cp.cuda.get_current_stream().wait_event(ended)
        unit.get_function("fsbm_finish_open_f32")(*column_launch(left),everywhere[:-1]+(np.int32(left),))
    unit.get_function("fsbm_fall_f32")(*column_launch(99*nc),everywhere)
    unit.get_function("fsbm_sums_f32")(*column_launch(cells),everywhere)
    unit.get_function("fsbm_ground_f32")(*column_launch(nc),everywhere)


def launch(step,dt,dx,dy,dims,fields,scratch,*,grid_id=None,masses=True,columns=0):
    """Advance the scheme's fields: packed ones in Fortran layout, as WRF passes them, or the model's own (level, j, i) arrays with
    the bins as (bin, level, j, i), which ``dims`` tells by a memory without the staggered point (not in strict numerics).

    ``scratch(shape,name,dtype)`` owns every work array. The fields stay on
    the device; only the compact failure vector crosses to the host.
    Returns the tallies of each column (fsbm_tile, fast_sbm_driver.cuh); without ``masses`` its masses 1 to 7 stay zero
    and a forecast, which reads none of them, needs no memory for them. ``columns``: the most columns any launch on this state
    takes (the tiles of a run differ); a work array keeps the shape it was first asked for.
    """
    import cupy as cp
    d=np.asarray(dims,dtype=np.int32)
    n=int((d[7]-d[6]+1)*(d[11]-d[10]+1)*(d[9]-d[8]+1))
    nz=int(d[17]-d[16]+1)
    nc=int((d[13]-d[12]+1)*(d[15]-d[14]+1))
    if nz<2 or nc<1: raise ValueError("FAST_SBM needs at least two levels and a nonempty active tile")
    own=bool(d[7]<d[1])
    if own and not by_cells(): raise ValueError("FAST_SBM in strict numerics takes the fields as WRF passes them")
    for name in STATE_FIELDS:
        a=fields[name]
        if a.dtype!=np.float32 or not (a.flags.c_contiguous if own else a.flags.f_contiguous):
            raise TypeError(f"FAST_SBM {name} must be {'C' if own else 'Fortran'}-contiguous float32")
    room=max(nc,int(columns))
    dd=scratch((18,),"fsbm_dims",np.int32); dd[:]=cp.asarray(d)
    ap=scratch((len(STATE_FIELDS),),"fsbm_pointers",np.uint64)
    ap[:]=cp.asarray([fields[name].data.ptr for name in STATE_FIELDS],dtype=np.uint64)
    work=scratch((7*n+2*room*(nz+2),),"fsbm_work",np.float32); work.fill(0)
    kz=scratch((room,),"fsbm_cloud_base",np.int32); kz.fill(0)
    tally=scratch((room,17),"fsbm_tally",np.float64); tally.fill(0)
    status=scratch((room,),"fsbm_status",np.int32); status.fill(0)
    _arrays,tp,ikr,flags=tables(cp.cuda.runtime.getDevice())
    args=(np.int32(step),np.float32(dt),np.float32(dx),np.float32(dy),dd,tp,ikr,flags,
          ap,work,kz,tally,status)
    unit=module(cp.cuda.runtime.getDevice())
    halo_columns=(min(int(d[1])-1,int(d[13])+1)-max(int(d[12])-1,1)+1)*(min(int(d[3])-1,int(d[15])+1)-max(int(d[14])-1,1)+1)
    if by_cells(): _cells(unit,args,n,nc,nz,work,scratch,masses,halo_columns,room)
    else:
        unit.get_function("fsbm_grid_fields_f32")(*column_launch(halo_columns),args)
        unit.get_function("fsbm_prepare_columns_f32")(*column_launch(nc),args)
        unit.get_function("fsbm_columns_f32")(*column_launch(nc),args)
    from gpuwm.core import health_ledger
    if health_ledger.active() is None:
        errors=cp.asnumpy(status[:nc])
        if errors.any():
            raise stopped(errors,step=step,grid_id=grid_id)
        return tally
    # A forecast reads its checks after the step and before it writes anything. Waiting here for the card would leave it
    # idle while the processor prepares the next step: 14 to 21 of 167 to 175 ms a step
    # on an RTX 5090 (180x168x49, three pairs in turns).
    def refuse(bits):
        lines=[line for at,line in enumerate(STOPS) if bits>>at&1]
        raise stopped(np.asarray(lines or [OTHER_STOP]),step=step,grid_id=grid_id,columns=None)
    health_ledger.read_status(_refusals()(status[:nc]).reshape(1),site="fast_sbm",describe=refuse)
    return tally


@lru_cache(maxsize=None)
def _refusals():
    """One word for the columns' source lines: a bit for each line of STOPS, in its order, and one more for any other."""
    import cupy as cp
    bits="".join(f"line=={line} ? {1<<at}u : " for at,line in enumerate(STOPS))
    return cp.ReductionKernel("int32 line","uint32 word",f"line==0 ? 0u : {bits}{1<<len(STOPS)}u","a|b","word=a","0","fsbm_refusals")
