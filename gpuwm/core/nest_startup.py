"""Short-lived initialization of a new resident child, never a restart.

The terrain used to calculate static mass, map factors and the EOS stays
fixed. The lower boundary sees the change in relief progressively. Remove
the step adapter as soon as the last increment has been applied.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace

from gpuwm.core import constants as c

RAMP_SECONDS = 180.0


def _volume(field):
    return field[:, None, None] if field.ndim == 1 else field


def _thickness(state):
    """The layer thickness actually used by calc_p_alpha, in m2 s-2."""
    phb = _volume(state.phb)
    return ((phb[1:] - phb[:-1]) + _volume(state.dphb_resid)
            + (state.php[1:] - state.php[:-1]))


def _interior(cp, cfg):
    y, x = cp.ogrid[:cfg.ny, :cfg.nx]
    edge = cp.minimum(cp.minimum(y, cfg.ny - 1 - y), cp.minimum(x, cfg.nx - 1 - x))
    return cp.clip((edge.astype(cp.float32) - int(cfg.spec_bdy_width) + 1) / 8, 0, 1)


def _seed_layer(cp, state, cfg, depth, mask):
    """A single, interior version of the cell perturbation method.

    doi:10.1175/MWR-D-18-0077.1 and doi:10.3390/atmos12010055.
    The published inflow method refreshes blocks. Here there is just one
    draw per block and level at birth. Cap the Eckert amplitude at 0.2 K
    on these coarser grids. Subtract the weighted level mean. The dry
    column mass and pressure are held, so thickness scales like theta_v.
    """
    from gpuwm.core.inflow_perturbation import BLOCK_CELLS, ECKERT

    nz, ny, nx = state.thp.shape
    depth = cp.asarray(depth, dtype=cp.float32)
    b = BLOCK_CELLS
    rng = cp.random.RandomState((cfg.inflow_perturbation_seed + 65537 * cfg.grid_id) % 2**32)
    pattern = rng.uniform(-1., 1., size=(nz, (ny + b - 1)//b, (nx + b - 1)//b),
                          dtype=cp.float32)
    # Work in level batches. Mask both the draw and the mean correction.
    rise = cp.zeros_like(state.php)
    base = _volume(state.phb)
    phi0 = base[0] + state.php[0]
    thick = _thickness(state)
    mass = state.mub2d + state.mup
    for k in range(0, nz, 8):
        slab = slice(k, min(k + 8, nz))
        height = (base[:-1][slab] + state.php[:-1][slab] - phi0 + .5 * thick[slab]) / c.G
        u = .5 * (state.u[slab, :, 1:] + state.u[slab, :, :-1])
        v = .5 * (state.v[slab, 1:] + state.v[slab, :-1])
        amplitude = cp.minimum((u*u + v*v) / (ECKERT * c.CP), .2)
        weight = mask * cp.where((height > 0) & (height < .9 * depth), amplitude, 0)
        draw = pattern[slab].repeat(b, 1).repeat(b, 2)[:, :ny, :nx]
        air = (_volume(state.c1h[slab]) * mass + _volume(state.c2h[slab])) / state.msft**2
        scale = air * weight
        total = scale.sum(axis=(1, 2), keepdims=True)
        mean = (scale * draw).sum(axis=(1, 2), keepdims=True) / cp.maximum(total, 1.e-12)
        delta = weight * (draw - mean) / (1 + cp.abs(mean))
        if cfg.use_theta_m:
            delta *= 1 + c.RVOVRD * state.qv[slab]
        before = state.thp[slab].copy()
        state.thp[slab] += delta
        change = state.thp[slab] - before
        rise[1:][slab] = thick[slab] * change / (_volume(state.thb)[slab] + before)
    state.php[1:] += cp.cumsum(rise[1:], axis=0)


def _restore_overturning(cp, state, cfg, ratio, mask):
    """Leading inverse box filter, as a discrete curl of mass flux.

    A box of r child cells adds (r**2 - 1)/24 times the second
    difference to a smooth field. Undo that term on resolved cloudy
    updrafts. Each interior face exchanges equal and opposite vertical
    mass flux between columns. Its vertical difference is returned on
    the corresponding staggered wind face, so even across a sloping
    layer the correction has zero net finite-volume divergence.
    """
    coeff = min((ratio * ratio - 1) / 24., .5)
    if coeff <= 0:
        return
    cloud = cp.zeros_like(state.qv)
    for name in ("qc", "qr", "qi", "qs", "qg", "qh"):
        q = getattr(state, name, None)
        if q is not None:
            cloud += q
    w = state.w[1:-1]
    active = mask * cp.clip((cloud[1:] + cloud[:-1]) / .001, 0, 1) * cp.clip(w / 5., 0, 1)
    area = (cfg.dx * cfg.dy) / state.msft**2
    face_mass = area * 2 / (state.alt[:-1] + state.alt[1:])
    flux = w * face_mass
    layer = _thickness(state) / (c.G * state.alt)
    change = cp.zeros_like(w)
    for axis, wind, metric, length in ((2, state.u, state.msfu, cfg.dy),
                                       (1, state.v, state.msfv, cfg.dx)):
        def section(start, end):
            return (slice(None),) * axis + (slice(start, end),)
        left, right, face = section(None, -1), section(1, None), section(1, -1)
        exchange = cp.zeros_like(wind[face])
        # No vertical flux at the lid or through the ground. A zero
        # mask on either side leaves the entire specified ring intact.
        amount = coeff * cp.minimum(active[left], active[right]) * (flux[left] - flux[right])
        change[left] += amount
        change[right] -= amount
        exchange[:-1] -= amount
        exchange[1:] += amount
        wind[face] += (exchange * metric[face[1:]] * (2 / length)
                       / (layer[left] + layer[right]))
    w += change / face_mass


def _live_pressure(cp, state, cfg, pressure):
    """Invert the same EOS used on the next RK stage, on the child's base."""
    theta = state.prognostic_theta()
    if not cfg.use_theta_m:
        theta *= 1 + c.RVOVRD * state.qv
    alpha = (c.RD / c.P0) * theta * (pressure / c.P0)**(-c.CV / c.CP)
    mass = state.mub2d + state.mup
    if cfg.hypsometric_opt == 2:
        upper = _volume(state.c3f[1:]) * mass + _volume(state.c4f[1:]) + state.p_top
        drop = _volume(state.dc3f) * mass + _volume(state.dc4f)
        center = _volume(state.c3h) * mass + _volume(state.c4h) + state.p_top
        thick = alpha * center * cp.log1p(drop / upper)
    else:
        thick = -alpha * (_volume(state.c1h) * mass + _volume(state.c2h)) / _volume(state.rdnw)
    base = _volume(state.phb)
    residual = thick - ((base[1:] - base[:-1]) + _volume(state.dphb_resid))
    state.php[1:] = state.php[0] + cp.cumsum(residual, axis=0)


def inherit_live(node):
    """Use the evolving parent instead of re-ingesting a different storm."""
    import cupy as cp
    from gpuwm.core.nest_fields import nest_field_kinds
    from gpuwm.ingest.nest_init import _registration, _reconstruction_sint

    child, cfg = node.state, node.cfg.run
    parent = node.parent.state
    source = node.parent.cfg.run
    if (source.mp_physics != cfg.mp_physics or source.nz != cfg.nz
            or source.use_theta_m != cfg.use_theta_m or not isinstance(parent.p, cp.ndarray)):
        raise ValueError("nest_storm_start needs a resident parent with the same microphysics, "
                         "vertical levels and theta variable to carry its storm state")
    reg = {s: _registration(node.cfg, node.parent, s) for s in ("", "x", "y")}

    def down(field, stagger=""):
        return _reconstruction_sint(field, reg[stagger], device_windows=True)

    for name in nest_field_kinds(cfg):
        if name in ("t", "ph", "mu") or name.startswith("chem_"):
            continue
        target = getattr(child, name, None)
        donor = getattr(parent, name, None)
        if target is None or donor is None:
            continue
        target[...] = down(donor, {"u": "x", "v": "y"}.get(name, ""))
        if name not in ("u", "v", "w"):
            cp.maximum(target, 0, out=target)
    child.mup[...] = down(parent.mup)
    child.thp[...] = down(parent.theta_perturbation())
    pressure = _volume(child.pb) + down(parent.p - _volume(parent.pb))
    _live_pressure(cp, child, cfg, pressure)
    from gpuwm.core.diagnostics import update_diagnostics
    update_diagnostics(child, cfg.hypsometric_opt)
    fields = getattr(getattr(parent, "physics", None), "fields", {})
    return down(parent.ht), down(fields["pblh"]) if fields.get("pblh") is not None else None


def _surface(state, cfg, terrain):
    from gpuwm.core.dycore import set_w_surface
    # Only the kinematic lower boundary uses the effective relief. Never
    # overwrite the actual grid, even transiently or inside a CUDA graph.
    view = copy(state)
    view.ht = terrain
    set_w_surface(view, cfg)


def startup_acoustics(cfg):
    """Keep the pressure extrapolation time when shortening sound steps.

    The gradient sees p + smdiv * (p - p_old). The difference scales
    with dtau. Raising the count alone shortened smdiv * dtau by a third
    on a four-step grid and increased five-second surface pressure noise.
    """
    from gpuwm.acoustic_adaptation import adapted_run

    adjusted = adapted_run(cfg, 6)
    if adjusted.time_step_sound == cfg.time_step_sound:
        return adjusted
    scale = adjusted.time_step_sound / cfg.time_step_sound
    # During the initial imbalance use the backward Euler limit of
    # the vertical acoustic solve to damp the unresolved vertical modes.
    return replace(adjusted, smdiv=cfg.smdiv * scale, epssm=1.0)


def fraction(seconds):
    t = min(1., max(0., seconds / RAMP_SECONDS))
    return t * t * (3. - 2. * t)


@dataclass
class Startup:
    relief: object
    lapse: object
    elapsed: float = 0.

    def wrap(self, step, restore):
        """Install for three minutes, then put the original callable back."""
        last = acoustic = None

        def advance(state, cfg, **kwargs):
            # A shorter sound step across the initial orographic adjustment.
            # Keep the clock, outer dt, and any higher acoustic floor.
            start = self.elapsed
            end = start + float(cfg.dt)
            nonlocal last, acoustic
            if start < 60 and last is not cfg:
                last, acoustic = cfg, startup_acoustics(cfg)
            step(state, acoustic if start < 60 else cfg, **kwargs)
            f = fraction(end)
            if self.lapse is not None:
                _soil(state, self.lapse * (f - fraction(start)))
            if self.relief is not None and f < 1:
                _surface(state, cfg, state.ht - (1 - f) * self.relief)
            self.elapsed = end
            if end >= RAMP_SECONDS:
                restore(step)
        return advance


def _soil(state, amount):
    for name in ("tsk", "tslb"):
        field = state.physics.fields.get(name)
        if field is not None:
            field[...] += amount


def _initial_lapse(state, increment, already_adjusted):
    # A masked interpolation from the live parent still has its temperature.
    # An offline input already includes the fine terrain's lapse. Back out
    # that increment only in the latter case, then apply it once over time.
    if already_adjusted:
        _soil(state, -increment)
    return increment


def begin(state, cfg, ratio, *, pblh=None, terrain=None, soil_lapse=None,
          soil_already_adjusted=True):
    """Prepare a new child on the card. Return only the two surface increments."""
    import cupy as cp
    from gpuwm.core.diagnostics import update_diagnostics
    from gpuwm.ingest.nest_init import seed_rk_time_t_copies

    mask = _interior(cp, cfg)
    _restore_overturning(cp, state, cfg, ratio, mask)
    if pblh is not None:
        _seed_layer(cp, state, cfg, pblh, mask)
        update_diagnostics(state, cfg.hypsometric_opt)
    relief = lapse = None
    if terrain is not None:
        relief = mask * (state.ht - cp.asarray(terrain, dtype=cp.float32))
        old = state.w[0].copy()
        _surface(state, cfg, state.ht - relief)
        state.w[0] = cp.where(mask > 0, state.w[0], old)
    if soil_lapse is not None:
        lapse = mask * cp.asarray(soil_lapse, dtype=cp.float32)
        lapse = _initial_lapse(state, lapse, soil_already_adjusted)
    seed_rk_time_t_copies(state)
    return Startup(relief, lapse)


def resume(state, cfg, elapsed, terrain, soil_lapse):
    """A checkpoint already contains the thermal and velocity increments."""
    import cupy as cp
    mask = _interior(cp, cfg)
    return Startup(None if terrain is None else mask * (state.ht - cp.asarray(terrain, dtype=cp.float32)),
                   None if soil_lapse is None else mask * cp.asarray(soil_lapse, dtype=cp.float32),
                   float(elapsed))

def start_live(node, *, feedback, streamed, parent_land=False):
    """Run only at first activation, before the first child integration."""
    from gpuwm import wrf_exact
    if wrf_exact.ENABLED or streamed or feedback:
        raise ValueError("nest_storm_start needs the live state of a one-way resident tree. "
                         "Use fast numerics, feedback=0 and --tiles off.")
    import cupy as cp
    terrain, depth = inherit_live(node)
    fields = getattr(getattr(node.state, "physics", None), "fields", {})
    lapse = None
    if fields.get("xland") is not None and fields.get("tslb") is not None:
        lapse = cp.where(fields["xland"] == 1, -.0065 * (node.state.ht - terrain), 0)
    node._nest_startup = begin(node.state, node.cfg.run, node.cfg.parent_grid_ratio,
                               pblh=depth, terrain=terrain, soil_lapse=lapse,
                               soil_already_adjusted=not parent_land)


def install(node, steppers, step):
    """A short schedule leg may end before the adjustment is complete."""
    grid_id = node.cfg.grid_id
    present = grid_id in steppers

    def restore(original):
        if present:
            steppers[grid_id] = original
        else:
            steppers.pop(grid_id)
        del node._nest_startup

    steppers[grid_id] = node._nest_startup.wrap(steppers.get(grid_id, step), restore)
