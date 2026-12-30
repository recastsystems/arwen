"""WRF's polarimetric radar operator for the fast spectral bin scheme, on the GPU.

``sbm_diagnostics = 1`` with ``mp_physics = 30``: horizontal and vertical reflectivity, ZDR, LDR, KDP and the co-polar
correlation of drops, snow, hail and their sum, for a radar of 11 cm.  Worked out only on a step whose history frame is
due, from the bins the scheme has just left; nothing reads the rows back.  The operator is
``kernels/fast_sbm_radar.cuh``; the scattering amplitudes are NCAR's (``gpuwm/data/fast_sbm/PROVENANCE.md``).
"""
import hashlib
import json

import numpy as np

from gpuwm.core.fast_sbm_cuda import DATA, column_launch
from gpuwm.fast_sbm_radar_contract import EMPTY, SLOTS, active
from gpuwm.io import npfiles
from gpuwm.core.device_cache import cuda_cache


@cuda_cache(maxsize=None, ready=True)
def tables(device):
    """The 33 particle masses and the amplitudes of drops, snow and hail, one table temperature after the other."""
    import cupy as cp
    from gpuwm.tables import table_path
    path = table_path("fast-sbm-radar", DATA / "radar-tables.npz")
    expected = json.loads(table_path("fast-sbm-radar", DATA / "radar-manifest.json").read_text())["outputs"][path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"FAST_SBM scattering table hash differs: {path}")
    with cp.cuda.Device(device), npfiles.load(path, allow_pickle=False) as data:
        return (cp.asarray(data["bin_mass"], dtype=np.float64),
                cp.asarray(np.concatenate([data[name] for name in ("drops", "snow", "hail")]), dtype=np.float64))


def launch(bins, theta, exner, rho, rows):
    """Fill ``rows`` (24 float32 arrays, the order of ``SLOTS``) from cells of the same shape."""
    import cupy as cp
    from gpuwm.core.kernels import get_kernel
    cells = int(theta.size)
    for array in (bins, theta, exner, rho, *rows):
        if array.dtype != np.float32 or not array.flags.c_contiguous:
            raise TypeError("the Fast SBM radar operator takes C-contiguous float32 arrays")
    if bins.size < 99 * cells or len(rows) != len(SLOTS) or any(row.size != cells for row in rows):
        raise ValueError("the Fast SBM radar operator takes 99 bins and 24 rows of one shape")
    mass, amplitudes = tables(cp.cuda.runtime.getDevice())
    pointers = cp.asarray([row.data.ptr for row in rows], dtype=np.uint64)
    get_kernel("fast_sbm_radar", "fast_sbm_radar")(
        *column_launch(cells), (bins, theta, exner, rho, mass, amplitudes, pointers, np.int64(cells)))


def stash(state, cfg, theta, exner, rho):
    """The rows of the frame that is due, from the bins and the temperature the scheme has just left."""
    if not active(cfg):
        return
    shape = tuple(state.p.shape)
    rows = [state.scratch(shape, slot) for _, slot in SLOTS]
    launch(state.fast_sbm_bins, theta, exner, rho, rows)
    from gpuwm.wrf_exact import ENABLED
    width = max(int(cfg.spec_zone), 0) if cfg.specified or cfg.nested else 0
    if ENABLED and width:
        # WRF's scheme never enters the specified ring, and its rows keep their initial zeros there.
        for row in rows:
            for strip in (row[:, :width], row[:, -width:], row[:, :, :width], row[:, :, -width:]):
                strip.fill(0)


def prepare(state, cfg):
    """The rows before a step has worked them out, so that the first frame has them.

    A state that carries bins (a restart, a nest under a spectral parent) shows its own; one made from an analysis has
    none before its first step and shows WRF's values of an empty cell.  WRF's own first frame holds zeros, and so does
    this one in exact mode.
    """
    if not active(cfg) or getattr(state, "fast_sbm_bins", None) is None:
        return ()
    import cupy as cp
    from gpuwm.core import constants as c
    from gpuwm.wrf_exact import ENABLED
    shape = tuple(state.p.shape)
    if ENABLED or not bool(cp.any(state.fast_sbm_bins[:99])):
        for i, (_, slot) in enumerate(SLOTS):
            state.scratch(shape, slot).fill(0 if ENABLED else EMPTY[i % len(EMPTY)])
    else:
        thb = state.thb if state.thb.ndim == 3 else state.thb[:, None, None]
        theta = state.scratch(shape, "mp_th")
        theta[:] = state.total_theta() if getattr(state, "use_theta_m", 0) else thb + state.thp
        rho = state.scratch(shape, "mp_rho")
        rho[:] = 1. / state.alt
        exner = state.scratch(shape, "mp_pii")
        exner[:] = cp.power(state.p / np.float32(c.P0), np.float32(c.RCP))
        stash(state, cfg, theta, exner, rho)
    return tuple(slot for _, slot in SLOTS)
