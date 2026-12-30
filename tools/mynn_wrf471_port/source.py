"""Assemble only MYNN's existing, qualified math helpers for the new unit."""
from hashlib import sha256

from gpuwm.core.kernels import module_source


def shipped_text(nz=49):
    """(text, sha256) of the unit this process runs, as gpuwm.core.mynn471_gpu.image puts it together."""
    from gpuwm.core.mynn471_gpu import source
    from gpuwm.core.mynn_plume_heat import repaired
    from gpuwm.fp32 import cold_fits
    text = repaired('mynn471', cold_fits(source(nz)))
    return text, sha256(text.encode()).hexdigest()


def cuda_source(work):
    old = module_source('mynn_pbl')
    prefix = old[:old.index('extern "C" __global__')]
    start = old.index('__device__ __forceinline__ real mynn_scale_exponent(')
    end = old.index('// Fortran real**real,', start)
    return prefix + old[start:end] + '\n' + (work / 'mynn471.cu').read_text()
