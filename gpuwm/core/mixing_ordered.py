"""Ordered full-metric horizontal mixing on the qualified CUDA compiler.

The closures and boundary conditions keep their ordinary launchers. The
fused operators below take over only the stresses after those launches.
The block-edge marker preserves explicit product boundaries in fast mode.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from gpuwm.core import kernels


_BLOCK = (16, 4, 8)
_OPTIONS = kernels.DIFFUSION_OPTIONS + ("-DGPUWM_BLOCK_EDGES_NO_CONTRACTION=1",)


def _w_rounding():
    from gpuwm.core.preflight import live_device_local_memory_profile
    from gpuwm.core.storm_platform import W_PAIRED, W_SPLIT, checked

    device = live_device_local_memory_profile()
    if device is not None and device.backend == "cuda":
        for part in (W_PAIRED, W_SPLIT):
            if checked(device.compile_platform, part):
                return part
    return None


def _face_source(w, path, rounding):
    """Reuse the frozen grid, tile loads, metrics and final divergence."""
    from gpuwm.core.storm_platform import W_SPLIT

    head = w[:w.index("__device__ __forceinline__\nreal mixw_face(")]
    face = (path / "mixing_w_faces.cuh").read_text(encoding="utf-8")
    if rounding == W_SPLIT:
        face = "#define GPUWM_MIX_W_SPLIT 1\n" + face
    body = w[w.index('extern "C" __global__'):]
    body = body.replace("real tau_x[512], tau_y[512], zx",
                        "MixwFace tau_x[512], tau_y[512];\n    __shared__ real zx")
    body = body.replace("tau_y[s] = 0.f;", "tau_y[s] = MixwFace{};")
    body = body.replace("tau_x[s+1] - tau_x[s]", "mixw_difference(tau_x, s, 1)")
    body = body.replace("tau_y[s+16] - tau_y[s]", "mixw_difference(tau_y, s, 16)")
    return head + face + "\n" + body


@lru_cache(maxsize=3)
def source(rounding=None):
    """Share the reference layout and terrain helpers with smag2d.cu."""
    base = kernels.module_source_int_defines("smag2d", (("GPUWM_SMAG_INDEX32", 1),))
    prefix = base[:base.index('extern "C" __global__\nvoid smag2d_km')]
    grid = base[base.index("struct WrfSmagGrid {"):
                base.index("__device__ __forceinline__\nreal wrf_full_weights")]
    args = base[base.index("#define WRF_SMAG_GRID_ARGS"):
                base.index('extern "C" __global__\nvoid wrf_smag_hd_u')]
    path = Path(__file__).with_name("kernels")
    parts = [(path / name).read_text(encoding="utf-8")
             for name in ("mixing_ordered.cuh", "mixing_uv.cuh", "mixing_w.cuh")]
    if rounding is not None:
        parts[-1] = _face_source(parts[-1], path, rounding)
    return "\n".join([prefix, grid, args] + parts)


@lru_cache(maxsize=1)
def bins_source():
    """The scalar launch alone, its first row a mass field like the others: the spectral bins come without theta."""
    text = source()
    text = text[:text.index(Path(__file__).with_name("kernels").joinpath("mixing_uv.cuh").read_text(encoding="utf-8"))]
    first = "MassField f{fields.src[n],thb,xy,n==0,base3d};"
    if text.count(first) != 1:
        raise ValueError("the ordered scalar launch changed: its theta row is not where it was")
    return text.replace(first, first.replace("n==0", "false"))


def _kernel(name):
    return kernels.compile_diffusion_source(
        source(_w_rounding()), "gpuwm.core.mixing_ordered", _OPTIONS).get_function(name)


def qualified(state, cfg):
    """The exact FMA choices are specific to these two reference cubins."""
    from gpuwm.core import ad_seams, launch_observer, regional_speed
    from gpuwm.core.state import DomainState
    from gpuwm.core.storm_platform import audited_device
    from gpuwm.core.preflight import live_device_local_memory_profile
    if (type(state) is not DomainState or not state.has_msf or not cfg.specified
            or cfg.nested or cfg.diff_opt != 2 or not cfg.moist or cfg.chem_sets
            or cfg.tracer_opt or cfg.dfi_opt or cfg.m_opt or cfg.hmix_k_diag
            or ad_seams.HANDLER is not None or launch_observer.OBSERVER is not None
            or not regional_speed.fast_defaults_active()
            or regional_speed._mode_now() != "fast" or regional_speed.wrf_exact_requested()
            or regional_speed._adjoint_attached()):
        return False
    z, y, x = state.p.shape
    if min(z, y, x) < 3 or max(z, y, x) >= 65535 or (x+1)*(y+1)*(z+1) >= 2**30:
        return False
    return audited_device(live_device_local_memory_profile(), "ORDERED_MIXING")


def _args(state, cfg):
    from gpuwm.core import dycore
    args = tuple(dycore._wrf_smag_grid_args(state, cfg, time_t=True))
    dims = (*state.p.shape, state.phb.ndim == 3, 1, 1)
    return args, tuple(map(np.int32, dims))


def launch_uv(state, cfg, specs, deformation):
    nz, ny, nx = state.p.shape
    u, v = [state.scratch(r[0].shape, t) for r, t in zip(specs[:2], ("diff6_x", "diff6_y"))]
    args, dims = _args(state, cfg)
    _kernel("mix_uv")(((nx+30)//30, (ny+6)//6, 1), (32, 8, 1),
                      (*args, specs[0][2], *deformation, u, v, *dims))
    return True


def launch_w(state, cfg, row):
    nz, ny, nx = state.p.shape
    args, dims = _args(state, cfg)
    out = state.scratch(row[0].shape, row[5])
    _kernel("mix_w")(((nx+14)//15, (ny+2)//3, (nz+6)//6), _BLOCK,
                     (*args, row[2], out, *dims))
    return True


def launch_bins(state, cfg, kh, fields, outs):
    """:func:`launch_scalars` for up to 32 mass fields without a theta row, into ``outs``."""
    desc = np.zeros((2, 32), dtype=np.uint64)
    for n, (field, out) in enumerate(zip(fields, outs)):
        desc[:, n] = field.data.ptr, out.data.ptr
    unit = kernels.compile_diffusion_source(bins_source(), "gpuwm.core.mixing_ordered.bins", _OPTIONS)
    _launch_rows(state, cfg, unit.get_function("mix_scalars"), kh, desc, len(fields))


def launch_scalars(state, cfg, rows):
    """Fluxes and divergence share one geometry evaluation across scalar rows."""
    if not rows or len(rows) > 32 or rows[0][5] != "smag_rth":
        return False
    kh = rows[0][2]
    if any(stag or coeff is not kh or field.shape != kh.shape or field.dtype != np.float32
           or not field.flags.c_contiguous for field, _, coeff, _, _, _, stag in rows):
        return False
    desc = np.zeros((2, 32), dtype=np.uint64)
    for n, (field, _, _, _, _, slot, _) in enumerate(rows):
        desc[0, n] = field.data.ptr
        desc[1, n] = state.scratch(field.shape, slot).data.ptr
    _launch_rows(state, cfg, _kernel("mix_scalars"), kh, desc, len(rows))
    return True


def _launch_rows(state, cfg, kernel, kh, desc, count):
    arg = desc.reshape(-1).view(np.dtype(("V", desc.nbytes)))
    z, y, x = kh.shape
    args, dims = _args(state, cfg)
    sx, sy, sz = _BLOCK
    grid = ((x-1)//(sx-1)+1, (y-1)//(sy-1)+1, (z-1)//(sz-2)+1)
    kernel(grid, _BLOCK, (*args, kh, state.thb, arg, np.int32(count), np.int32(state.thb.ndim == 3), *dims))
