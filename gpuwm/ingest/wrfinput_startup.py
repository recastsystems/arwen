"""Native WRF cold-start vertical velocity initialization."""
from __future__ import annotations

import os

import numpy as np

#: The vertical velocity of a start whose source carries none, for the
#: routes that build their own start state (``gpuwm prep`` and what reads
#: it, ``gpuwm run --met-em``).  ``zero`` (unset) keeps real.exe's zeros,
#: which these routes have always integrated from; ``wrf`` fills the column
#: from the wind over the terrain, as WRF does with those same zeros before
#: its first step and as ``gpuwm run --wrfinput`` does.
START_W_ENV = "GPUWM_START_W"
START_W_CHOICES = ("zero", "wrf")

#: What the receipt says when the column was filled.
WRF_START_W_POLICY = {
    "state_field": "w",
    "policy": "wrf-set_w_surface-filled",
    "wrf_citation": ("dyn_em/start_em.F:1476-1532 calls set_w_surface with "
                     "fill_w_flag=.true. when the surface W is zero "
                     "everywhere; dyn_em/module_bc_em.F fills w = w(sfc) * "
                     "znw**2"),
    "selected_by": f"{START_W_ENV}=wrf",
}


def start_w_choice(environ=None) -> str:
    """The declared start W, refusing a spelling nobody reads."""
    value = (os.environ if environ is None else environ).get(START_W_ENV, "")
    value = value.strip() or START_W_CHOICES[0]
    if value not in START_W_CHOICES:
        raise ValueError(f"{START_W_ENV} must be one of "
                         f"{', '.join(START_W_CHOICES)}, got {value!r}")
    return value


def fill_start_vertical_velocity(result, cfg, *, environ=None) -> bool:
    """Fill a built start state's zero W as WRF's start_domain_em does.

    ``result`` is a :class:`gpuwm.ingest.real.RealInitResult` whose state
    already holds its map factors and its final terrain.  Nothing happens
    unless ``GPUWM_START_W=wrf``, and never to a W the source carried.
    Every line rounds as the ``wrf_cold_start_w`` kernel does (one FP32
    rounding per operation).
    """
    if start_w_choice(environ) != "wrf":
        return False
    state = result.state
    if isinstance(state.w, np.ndarray):
        xp = np
    else:
        import cupy as xp
    if bool(xp.any(state.w != 0)):
        return False
    f32 = np.float32
    ht, msft = state.ht, state.msft
    if state.u.shape[0] < 3:
        raise ValueError("WRF's start W requires three wind levels")
    cf1, cf2, cf3 = f32(state.cf1), f32(state.cf2), f32(state.cf3)
    uc = cf1 * state.u[0] + cf2 * state.u[1] + cf3 * state.u[2]
    vc = cf1 * state.v[0] + cf2 * state.v[1] + cf3 * state.v[2]
    # A donor outside the grid is the edge itself, or the far edge on a
    # periodic axis.
    limited = cfg.specified or cfg.nested
    wrap_x = not (cfg.open_x or limited)
    wrap_y = not (cfg.open_y or limited)
    north = xp.concatenate((ht[1:], ht[:1] if wrap_y else ht[-1:]), axis=0)
    south = xp.concatenate((ht[-1:] if wrap_y else ht[:1], ht[:-1]), axis=0)
    east = xp.concatenate((ht[:, 1:], ht[:, :1] if wrap_x else ht[:, -1:]), axis=1)
    west = xp.concatenate((ht[:, -1:] if wrap_x else ht[:, :1], ht[:, :-1]), axis=1)
    rdx, rdy = f32(1.0) / f32(cfg.dx), f32(1.0) / f32(cfg.dy)
    surface = (
        msft * f32(0.5) * rdy * ((north - ht) * vc[1:] + (ht - south) * vc[:-1])
        + msft * f32(0.5) * rdx * ((east - ht) * uc[:, 1:] + (ht - west) * uc[:, :-1]))
    for k in range(state.w.shape[0]):
        level = f32(float(state.znw[k]))
        state.w[k] = surface if k == 0 else surface * level * level
    if getattr(state, "w0", None) is not None:
        state.w0[...] = state.w
    receipt = getattr(result, "vertical_velocity_initialization", None)
    if receipt is not None:
        receipt.clear()
        receipt.update(WRF_START_W_POLICY)
        receipt["surface_w_m_s"] = {"minimum": float(surface.min()),
                                    "maximum": float(surface.max())}
    return True


def initialize_wrfinput_vertical_velocity(
        state, restored, cfg, *, use_input_w=False,
        periodic_x=False, periodic_y=False):
    """Apply WRF v4.7.1 start_em.F:1475-1532 to a cold imported state.

    WRF diagnoses a near-zero input surface W regardless of use_input_w.
    Otherwise use_input_w preserves the file when true and diagnoses when
    false. The caller supplies the producing namelist's periodic controls.
    Both current and previous time levels receive the initialized column.
    """
    import cupy as cp
    from gpuwm.core.kernels import get_kernel

    for name, value in (("use_input_w", use_input_w),
                        ("periodic_x", periodic_x), ("periodic_y", periodic_y)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be the producing WRF logical value")
    nz, ny, nx = state.u.shape[0], state.w.shape[-2], state.w.shape[-1]
    if nz < 3 or state.w.shape != (nz + 1, ny, nx):
        raise ValueError("WRF cold-start W requires three wind levels and one extra W interface")
    if state.u.shape != (nz, ny, nx + 1) or state.v.shape != (nz, ny + 1, nx):
        raise ValueError("WRF cold-start W requires native staggered U and V dimensions")
    for name in ("u", "v", "w", "ht", "znw"):
        value = getattr(state, name)
        if value.dtype != np.dtype(np.float32) or not value.flags.c_contiguous:
            raise ValueError(f"WRF cold-start W needs contiguous stored FP32 {name} for the kernel layout")
    surface = state.w[0]
    threshold = float(np.float32(1.e-6))
    zero_surface = (abs(float(cp.max(surface).item())) < threshold
                    and abs(float(cp.min(surface).item())) < threshold)
    if use_input_w and not zero_surface:
        return False

    raw = restored.raw
    # Directional factors retain their producing WRF values; they are not
    # combined into the runtime's single isotropic map-factor carrier.
    mx_source = raw["MAPFAC_MX"] if "MAPFAC_MX" in raw else raw["MAPFAC_M"]
    my_source = raw["MAPFAC_MY"] if "MAPFAC_MY" in raw else raw["MAPFAC_M"]
    mx = cp.ascontiguousarray(cp.asarray(mx_source, dtype=cp.float32))
    my = cp.ascontiguousarray(cp.asarray(my_source, dtype=cp.float32))
    if mx.shape != (ny, nx) or my.shape != (ny, nx):
        raise ValueError("WRF cold-start W map factors must match the native mass grid")
    rdx = np.float32(np.float32(1.0) / np.float32(cfg.dx))
    rdy = np.float32(np.float32(1.0) / np.float32(cfg.dy))
    kernel = get_kernel("wrf_cold_start_w", "wrf_cold_start_w")
    kernel(((ny * nx + 127) // 128,), (128,),
           (state.u, state.v, state.ht, mx, my, state.znw, state.w,
            np.float32(state.cf1), np.float32(state.cf2), np.float32(state.cf3),
            rdx, rdy, np.int32(periodic_x), np.int32(periodic_y),
            np.int32(nz), np.int32(ny), np.int32(nx)))
    if getattr(state, "w0", None) is not None:
        state.w0[...] = state.w
    return True
