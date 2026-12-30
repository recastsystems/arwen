"""Nucleation and condensation of the spectral bins, each launch on its own cells (kernels/fast_sbm_condense.cuh)."""
import numpy as np
from gpuwm.core.device_cache import cuda_cache

#: The launches of one round, in this order: each fills the lists of the ones behind it and of the next round.
ROUND=("fsbm_nucleate_f32","fsbm_nucleate_left_f32","fsbm_condense_drops_f32","fsbm_condense_ice_f32","fsbm_condense_both_f32",
      "fsbm_condense_unsure_f32")
ROUNDS=3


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


def grow(unit,args,cells,hold,stage,masses,scratch,room=0):
    """The three condensation passes of ``cells`` cells. ``args``: the 13 arguments every kernel of the scheme takes; ``room``: the
    cells its work arrays are asked for."""
    import cupy as cp
    from gpuwm.core.fast_sbm_cuda import column_launch
    sup,lists,counts=(scratch(shape,name,np.dtype(kind)) for name,(shape,kind) in slots(max(cells,room)).items())
    counts.fill(0)
    own=args+(hold,stage,masses,sup,lists,counts)+bin_numbers(cp.cuda.runtime.getDevice())
    unit.get_function("fsbm_growth_open_f32")(*column_launch(cells),own+(np.int32(0),))
    for turn in range(1,ROUNDS+1):
        for name in ROUND:      # as many threads as there could be cells: the length of a list stays on the card
            # The 64 bit routine starts each of its three lists in a warp of its own: up to 31 idle threads a list.
            size=(((cells+96+31)//32,),(32,)) if name==ROUND[-1] else column_launch(cells)
            unit.get_function(name)(*size,own+(np.int32(turn),))
