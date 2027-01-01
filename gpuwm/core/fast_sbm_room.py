"""The 64 bit routines of the growth part with their arrays in the card's ordinary memory.

A kernel's local arrays live on its stack, and the card holds that stack for every thread that could run at once: 19.6 KB
for each of 107,520 threads were 2.1 GB of an RTX 5070 Ti, for the few thousand cells a step that take these routines.
Here a fixed number of warps goes through the lists, and the arrays of each stand in work memory that is idle meanwhile.

The statements stay those of the kernel files: :func:`source` takes the text of the routines from them and changes only
where an array stands (:data:`LANES`), its declaration and its parameter type.
"""
import re
from functools import lru_cache
from pathlib import Path

KERNEL_DIR=Path(__file__).parent/"kernels"
#: Routines with arrays of bins, by file. The condensation of these cells carries no crystals: three species of zeros are left out.
CONDENSE={"fast_sbm_aux.cuh":("jerrate_ks","jertimesc_ks","jernewf_ks","jerdfun_ks","jerdfun_new_ks"),
          "fast_sbm_core.cuh":("onecond1","fsbm_ice_rates","fsbm_ice_remaps","fsbm_species_init","fsbm_ice_mass_sum","onecond2","onecond3")}
NUCLEATE={"fast_sbm_nucl.cuh":("cloud_base_super","water_nucleation","ice_nucl","jernucl01_ks")}
#: Parameters that stay plain pointers: tables of the scheme and arrays of up to four words.
PLAIN=frozenset(("x","cap","ro","isym2","sfn11","sfni1","tally"))
SIZES={"FSBM_NKR":33,"FSBM_NKR_AERO":43}

#: An array of a warp's 32 threads: word i of one stands beside word i of the others.
LANES="""
template <class T> struct Lane {
  T* p;
  __device__ __forceinline__ explicit Lane(T* p) : p(p) {}
  template <class U> __device__ __forceinline__ Lane(const Lane<U>& o) : p(o.p) {}
  __device__ __forceinline__ T& operator[](long i) const { return p[32 * i]; }
  __device__ __forceinline__ Lane operator+(long i) const { return Lane(p + 32 * i); }
  __device__ __forceinline__ explicit operator bool() const { return p != 0; }
};
struct LaneRoom {
  char* p; int lane;
  __device__ __forceinline__ LaneRoom(char* room, int thread) : p(room + (long)(thread / 32) * 32 * FSBM_ROOM), lane(thread % 32) {}
  template <class T> __device__ __forceinline__ Lane<T> take(int words) { T* q = reinterpret_cast<T*>(p) + lane; p += 32 * sizeof(T) * (long)words; return Lane<T>(q); }
};
"""
_SPECIES="""template <class R> struct FsbmSpecies {
  Lane<double> rd, rnd, vrd; Lane<R> b1, fi, fl, cap, ro;
  __device__ __forceinline__ FsbmSpecies(LaneRoom& room) : rd(room.take<double>(FSBM_NKR + 1)), rnd(room.take<double>(FSBM_NKR + 1)),
    vrd(room.take<double>(FSBM_NKR + 1)), b1(room.take<R>(FSBM_NKR + 1)), fi(room.take<R>(FSBM_NKR + 1)), fl(room.take<R>(FSBM_NKR + 1)),
    cap(room.take<R>(FSBM_NKR + 1)), ro(room.take<R>(FSBM_NKR + 1)) {}
};
"""
_DECLARED=re.compile(r"^( *)(double|R|int) ((?:\w+\[[^\]]+\],?\s*)+);",re.M)
_ARRAY=re.compile(r"(\w+)\[([^\]]+)\]")
_POINTER=re.compile(r"\b(const )?(double|R)\* (\w+)")


def _routine(text,name):
    found=re.findall(rf"^(?:template <class R>\n)?FHD(?:_NOINLINE)? \w+ {name}\([^{{]*\) \{{\n.*?^\}}\n",text,re.S|re.M)
    if len(found)!=1: raise ValueError(f"FAST_SBM kernel text has {len(found)} routines {name}")
    return found[0]


def _words(expression,crystals):
    return eval(expression,{"__builtins__":{}},{**SIZES,"FSBM_ICEMAX":crystals})


def _placed(text,names,crystals):
    """One routine with its arrays in the room, and the bytes a thread of it needs there."""
    own=0
    def declare(match):
        nonlocal own
        pad,kind,arrays=match.groups(); out=[]
        for name,size in _ARRAY.findall(arrays):
            if "FSBM_NKR" in size:
                own+=_words(size,crystals)*(8 if kind=="double" else 4)
                out.append(f"Lane<{kind}> {name} = room.take<{kind}>({size});")
            else: out.append(f"{kind} {name}[{'4' if 'FSBM_ICEMAX' in size else size}];")
        return pad+" ".join(out)
    head,body=text.split(") {\n",1)
    first=head.index("(",head.index("FHD"))+1
    head=head[:first]+"LaneRoom room, "+_POINTER.sub(lambda m: m[0] if m[3] in PLAIN else f"Lane<{m[1] or ''}{m[2]}> {m[3]}",head[first:])
    body=_DECLARED.sub(declare,body)
    body=body.replace("FsbmSpecies<R> s3, s4, s5;","FsbmSpecies<R> s3(room), s4(room), s5(room);")
    own+=3*(3*8+5*4)*(SIZES["FSBM_NKR"]+1)*body.count("s5(room)")
    body=re.sub(r"\(const (R|double)\*\)0",r"Lane<const \1>(0)",body)
    body=re.sub(rf"\b({'|'.join(names)})(<R>)?\(",r"\1\2(room, ",body)
    return head+") {\n"+body,own


def _family(files,crystals):
    names=[n for group in files.values() for n in group]
    texts,own,calls=[],{},{}
    for file,group in files.items():
        whole=(KERNEL_DIR/file).read_text(encoding="utf-8")
        for name in group:
            text,own[name]=_placed(_routine(whole,name),names,crystals)
            calls[name]=set(re.findall(rf"\b({'|'.join(names)})(?:<R>)?\(room, ",text.split(") {\n",1)[1]))
            texts.append(text)
    deep=lambda name: own[name]+max((deep(n) for n in calls[name]),default=0)
    return "".join(texts),max(map(deep,names))


@lru_cache(maxsize=None)
def built():
    """(program text, bytes of the room a thread needs)."""
    nkr,aero=SIZES["FSBM_NKR"]+1,SIZES["FSBM_NKR_AERO"]+1
    condense,deep=_family(CONDENSE,0); nucleate,wide=_family(NUCLEATE,3)
    # The arrays of the two kernels themselves (fast_sbm_condense.cuh).
    room=max(deep+12*4*nkr,wide+4*(nkr+aero+3*SIZES["FSBM_NKR"]+1))
    room=-(-room//8)*8
    return (f"#define FSBM_ROOM {room}\n{LANES}namespace lanes {{\n#undef FSBM_ICEMAX\n#define FSBM_ICEMAX 0\n{_SPECIES}{condense}"
            f"#undef FSBM_ICEMAX\n#define FSBM_ICEMAX 3\n{nucleate}}}\n"),room


def warps(size,cells):
    """Warps that ``size`` bytes of idle memory let through the lists at once: at most one for each 32 of ``cells``."""
    return min(size//(32*built()[1]),(cells+31)//32)


def room_shape(cells):
    """The room where no loan has one: 1 warp for each 4,096 cells and at least 64, as float64."""
    return (max(64,min(1024,int(cells)>>12)),4*built()[1])


#: Work arrays that hold nothing from one call to the next, by the beginning of their names.
_LENT=("sbm_group_","fsbm_work","fsbm_hold","fsbm_stage","fsbm_sup","fsbm_lists","fsbm_counts","fsbm_room")
_ALIGN=512


def lent(name):
    return name.startswith(_LENT)


def borrows(cfg):
    """Whether these arrays of a whole domain stand in the physics block (gpuwm.core.transient_block). MYNN holds one there of
    about the same size, and it is idle from the end of the physics to the next step's."""
    from gpuwm.core.fast_sbm_cuda import by_cells
    from gpuwm.core.transient_block import radiation_borrows_config
    return int(cfg.mp_physics)==30 and by_cells() and radiation_borrows_config(cfg,domains=1)


def loan_bytes(shapes,size=4):
    total=0
    for shape in shapes:
        words=1
        for n in shape: words*=int(n)
        total+=-(-words*size//_ALIGN)*_ALIGN
    return total


def scheme_bytes(cfg,room=True):
    """What one call of the scheme borrows; without ``room`` the arrays beside it."""
    from gpuwm.core.fast_sbm_condense import slots
    from gpuwm.core.fast_sbm_cuda import hold_size
    nx,ny,nz=int(cfg.nx),int(cfg.ny),int(cfg.nz)
    ring=2*max(int(cfg.spec_zone),0) if cfg.specified or cfg.nested else 0
    columns=(nx-ring)*(ny-ring)
    return (loan_bytes([(7*nx*ny*nz+2*columns*(nz+2),),(columns*nz,)])+loan_bytes([(hold_size(columns,nz),)]+[room_shape(columns*nz)]*bool(room),8)
            +sum(loan_bytes([shape],8 if kind=="float64" else 4) for shape,kind in slots(columns*nz).values()))


def work_bytes(cfg):
    """What the physics block has to hold for them."""
    from gpuwm.core.fast_sbm_groups import loan_bytes as transport
    return max(scheme_bytes(cfg),transport(cfg))


def declared_bytes(cfg):
    """What the registry of the scratch slots prices for them, one after another."""
    from gpuwm.core.fast_sbm_groups import loan_bytes as transport,planned
    return scheme_bytes(cfg,room=not planned(cfg))+transport(cfg)


def land_bytes(cfg):
    """What the land model borrows of the same block before MYNN does (ruc_gpu.surface_workspace); the plan lists it by itself.

    Taken off here alone: the plan's margin for other schemes was measured with it on top."""
    from gpuwm.core import regional_speed
    if int(cfg.sf_surface_physics)!=3 or not regional_speed.fast_libm_enabled(): return 0
    from gpuwm.core import ruc_memory
    from gpuwm.config import soil_layer_count
    n,layers=int(cfg.nx)*int(cfg.ny),soil_layer_count(cfg)
    scratch=4*ruc_memory.sfctmp_scratch_layout(n,layers)[1]
    return -(-scratch//_ALIGN)*_ALIGN+ruc_memory.allocation_bytes(ruc_memory.sfctmp_output_allocations(n,layers))


class Loan:
    """``scratch(shape, name, dtype)`` for the length of one call: from the physics block where that is lent, else from the state."""

    def __init__(self,state,cfg,owner,need):
        from gpuwm.core.transient_block import mynn_borrows
        self.state,self.cfg,self.lease,self.taken=state,cfg,None,{}
        if borrows(cfg) and not getattr(state,"_tile_buffer",False) and mynn_borrows(state,cfg.bl_mynn_version):
            self.lease=state.transient_block().lease(owner,need)

    def __call__(self,shape,name,dtype=None):
        import numpy as np
        if self.lease is None or not lent(name): return self.state.scratch(shape,name,dtype)
        if name not in self.taken: self.taken[name]=self.lease.array(shape,np.float32 if dtype is None else dtype)
        return self.taken[name]

    def capacity(self):
        """The bytes of the lent block, 0 without one."""
        return 0 if self.lease is None else self.lease.block.capacity

    def rest(self):
        """The bytes nobody has taken; without a loan the buffers the transport is done with, or None where it has none."""
        if self.lease is None:
            from gpuwm.core.fast_sbm_groups import BUFFERS,buffers_shape,planned
            return self.state.scratch(buffers_shape(self.state.p.shape),BUFFERS) if planned(self.cfg) else None
        block=self.lease.block      # the last piece: whoever asks after it gets memory of the pool
        return self.lease.take(block.capacity-(-(-self.lease.offset//_ALIGN)*_ALIGN))

    def close(self):
        self.taken={}
        if self.lease is not None: self.lease.close()
