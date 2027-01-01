"""Nucleation and condensation of the spectral bins, each launch on its own cells (kernels/fast_sbm_condense.cuh)."""
import numpy as np
from gpuwm.core.device_cache import cuda_cache

#: The launches of one round, in this order: each fills the lists of the ones behind it and of the next round.
ROUND=("fsbm_nucleate_f32","fsbm_nucleate_left_f32","fsbm_condense_drops_f32","fsbm_condense_ice_f32","fsbm_condense_both_f32",
      "fsbm_condense_unsure_f32")
ROUNDS=3
#: From this length on the 32 bit forms sort a list of the first round before they read it.
SORTED_FROM=1<<15
#: Those of 64 bit: a set number of warps goes through their lists, each with its arrays in the room.
SLOW=("fsbm_nucleate_left_f32","fsbm_condense_unsure_f32")


def slots(cells):
    """Work arrays of these launches: name -> (shape, dtype)."""
    return {"fsbm_sup":((2*cells,),"float64"),"fsbm_lists":((4*cells,),"int32"),"fsbm_counts":((9*(ROUNDS+1),),"int32")}


@cuda_cache(maxsize=None, ready=True)
def bin_numbers(device):
    """What depends on a bin only (CondTab and NuclTab), worked out once on the card by the scheme's own functions."""
    import cupy as cp
    from gpuwm.core.fast_sbm_cuda import module,tables
    with cp.cuda.Device(device):
        _arrays,tp,ikr,flags=tables(device)
        pairs,seeds=cp.zeros((2048,),dtype=np.float64),cp.zeros((512,),dtype=np.float64)
        none,zero=cp.zeros((32,),dtype=np.uint64),np.uint64(0)
        module(device).get_function("fsbm_growth_tables_f32")((1,),(1,),(np.int32(0),np.float32(0),np.float32(0),np.float32(0),
            cp.ones((18,),dtype=np.int32),tp,ikr,flags,none)+(zero,)*10+(pairs,seeds,np.int32(0)))
        return pairs,seeds


def by_place(tail,lists,counts,cells):
    """The condensation lists of the first round, nine in ten of all cells, in the order of the cells' places (FsbmGrow::place).
    In 32 bit the launches wait for the memory, where neighbours lie side by side; the 64 bit work gains nothing from it. The results
    do not depend on the order."""
    import cupy as cp
    drops,ice,both=cp.asnumpy(counts[11:14]).tolist()
    for part in (tail[cells:cells+drops],tail[2*cells-ice:2*cells],lists[2*cells:2*cells+both]):
        if part.size>=SORTED_FROM: part.sort()


def grow(unit,args,cells,hold,stage,masses,scratch,tail,room=0):
    """The three condensation passes of ``cells`` cells. ``args``: the 13 arguments every kernel of the scheme takes; ``tail``: the
    columns' work words; ``room``: the cells its work arrays are asked for."""
    import cupy as cp
    from gpuwm.core import fast_sbm_room
    from gpuwm.core.fast_sbm_cuda import column_launch,in_32_bits
    short=in_32_bits()
    sup,lists,counts=(scratch(shape,name,np.dtype(kind)) for name,(shape,kind) in slots(max(cells,room)).items())
    counts.fill(0)
    # What a loan has left beside the arrays before, else a slot of its own.
    rest=getattr(scratch,"rest",None)
    own_room=rest() if rest is not None else None
    if own_room is None or not fast_sbm_room.warps(own_room.nbytes,cells+96):
        own_room=scratch(fast_sbm_room.room_shape(max(cells,room)),"fsbm_room",np.float64)
    at_once=fast_sbm_room.warps(own_room.nbytes,cells+96)
    own=args+(hold,stage,masses,sup,lists,counts)+bin_numbers(cp.cuda.runtime.getDevice())
    unit.get_function("fsbm_growth_open_f32")(*column_launch(cells),own+(np.int32(0),))
    for turn in range(1,ROUNDS+1):
        for name in ROUND:      # as many threads as there could be cells: the length of a list stays on the card
            if short and turn==1 and name=="fsbm_condense_drops_f32": by_place(tail.view(np.int32),lists,counts,cells)
            if name in SLOW: unit.get_function(name)((at_once,),(32,),own+(np.int32(turn),own_room))
            else: unit.get_function(name)(*column_launch(cells),own+(np.int32(turn),))
