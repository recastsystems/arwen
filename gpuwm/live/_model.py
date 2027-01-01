"""One build of a live run's model: two grids on the world's ground, in the air of a column or of an earlier build."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import math

import numpy as np

from gpuwm.live import air, parts
from gpuwm.live.frames import Place
from gpuwm.live.presets import Preset
from gpuwm.live.world import ICE, LAND, WATER, Column, Ground

RATIO = 3
SPEC = 10                       # rows of the open edges
SUITE = "thompson-mp8-shinhong-mm5-noah-rrtmg-legacy-v1"
FOREVER = 3600 * 24 * 400
NEST_EVERY_S = 60.0
#: Fields of the state that make the weather; the rest follows from them.
CARRIED = ("thp", "php", "mup", "u", "v", "w", "qv", "qc", "qr", "qi", "qs", "qg", "qh", "nc", "nr", "ni", "ns", "ng", "nh",
           "qke", "tke", "thp0")
#: Driver fields that belong to the kind of ground, not to the weather on it.
GEOGRAPHY = frozenset("""landmask xland xland_open lakemask ivgtyp isltyp vegfra shdmax shdmin lu_index albbck albedo_background
    snoalb tmn emiss embck z0 znt mavail thc ht xlat xlong lat lon""".split())


def eta_levels(column: Column, levels: int, top_m: float, lowest_m: float = 90.0) -> tuple[float, ...]:
    """Dry-pressure levels, from 1 to 0, whose layers grow evenly with height from ``lowest_m``."""
    n = np.arange(levels + 1)
    grow = 2.0 * (top_m - lowest_m * levels) / (levels * (levels - 1.0))
    z = lowest_m * n + 0.5 * grow * n * (n - 1)
    # Layers stop growing at 1.35 times the mean: storm tops live up there.
    most = 1.35 * top_m / levels
    dz = np.minimum(np.diff(z), most)
    dz[dz < most] *= (top_m - most * (dz >= most).sum()) / dz[dz < most].sum()
    z = np.concatenate([[0.0], np.cumsum(dz)])
    p = np.interp(z, column.z, column.pressure()[1])
    eta = (p - p[-1]) / (p[0] - p[-1])
    eta[0], eta[-1] = 1.0, 0.0
    return tuple(float(e) for e in eta)


def longest_step(preset: Preset, column: Column, shorter: int = 0) -> float:
    """The longest outer step the wind allows, ``shorter`` places further down the list."""
    speed = float(np.max((np.abs(column.u) + np.abs(column.v))[column.z <= preset.top_m]))
    steps = preset.steps()
    first = next((i for i, dt in enumerate(steps) if speed * dt / preset.spacing_m <= 0.7), len(steps) - 1)
    return steps[min(first + shorter, len(steps) - 1)]


def experiment(preset: Preset, *, start: datetime, dt: float, p_surf: float, eta, nest_i0: int, nest_j0: int, latitude: float):
    """The run's configuration for ``execute_experiment``: an outer domain with open edges and one nest in it."""
    from gpuwm.config import RunConfig, validate_run_config
    from gpuwm.experiment import DomainConfig, ExperimentConfig, ProjectionConfig, VerticalConfig
    from gpuwm.physics_compat import single_domain_runtime_switches

    dx, sound = preset.spacing_m, 4
    forever, hour = (float(round(s / dt) * dt) for s in (FOREVER, 3600.0))         # a run is a whole number of steps
    while 340.0 * dt / (sound * dx) > 0.57:
        sound += 2
    options = single_domain_runtime_switches(SUITE)
    options.update(
        radt=preset.radiation_min, radt_minutes=preset.radiation_min, nx=preset.outer, ny=preset.outer, nz=preset.levels,
        dx=dx, dy=dx, ztop=preset.top_m, dt=float(dt), p_surf=float(p_surf), run_seconds=forever, output_interval_s=hour,
        moist=True, open_x=False, open_y=False, damp_opt=3, zdamp=5000.0, dampcoef=0.2, emdiv=0.01, w_damping=1, epssm=0.5,
        # The joined kernels take these two; WRF's own defaults they are as well.
        h_sca_adv_order=5, use_theta_m=1, terrain_opt=1, time_step_sound=sound, hailcast_opt=0, km_opt=4, diff_opt=1, mix_full_fields=True, grid_id=1,
        specified=True, spec_bdy_width=SPEC, spec_zone=1, relax_zone=SPEC - 1, spec_exp=0.0, relax_w=False)
    if hasattr(RunConfig, "ra_sw_eclipse"):
        options.update(ra_sw_eclipse=0)
    outer = RunConfig(**options)
    validate_run_config(outer)
    inner = replace(outer, nx=preset.inner, ny=preset.inner, whole_nest=None, dx=dx / RATIO, dy=dx / RATIO, nested=True, grid_id=2,
                    dt=float(np.float32(dt) / np.float32(RATIO)), specified=False, spec_bdy_width=5, spec_zone=1, relax_zone=4,
                    spec_exp=0.0, bldt=0.0)
    common = dict(history_interval_s=hour)
    domains = (DomainConfig(grid_id=1, parent_id=0, i_parent_start=1, j_parent_start=1, parent_grid_ratio=1,
                            parent_time_step_ratio=1, run=outer, time_step=int(dt), **common),
               DomainConfig(grid_id=2, parent_id=1, i_parent_start=nest_i0 + 1, j_parent_start=nest_j0 + 1,
                            parent_grid_ratio=RATIO, parent_time_step_ratio=RATIO, run=inner, **common))
    return ExperimentConfig(name="live", start_time=start, run_seconds=forever, vertical=VerticalConfig((), 0.0, 1, 0.2),
                            projection=ProjectionConfig("lambert", float(np.clip(latitude, -75, 75)) or 1.0, 0.0, 30.0, 60.0, 0.0),
                            restart_interval_s=0.0, domains=domains)


def surface(ground: dict, column: Column, *, snow: bool) -> dict:
    """What ``initialize_physics`` needs to know about the ground, from the world's classes and the air over it."""
    h, land = ground["heights"], ground["land"]
    table = lambda i: np.array([row[i] for row in LAND])[land]
    water, ice = land == WATER, land == ICE
    warm = np.interp(h, column.z, column.temperature())
    white = ~water & (ice | (snow & (warm < 273.15)))
    tsk = np.where(white, np.minimum(warm, 272.5), warm + 0.5)
    deep = np.where(white, np.minimum(warm - 1.0, 272.0), warm - 3.0)
    if "climate_c" in ground:
        deep = 0.5 * (deep + ground["climate_c"] + 273.15)
    sea = ground["sea_c"] + 273.15 if "sea_c" in ground else np.maximum(warm - 1.0, 273.5)
    deep, tsk = np.where(water, sea, deep), np.where(water, sea, tsk)
    share = np.array([0.9, 0.7, 0.4, 0.1])[:, None, None]
    return dict(landmask=(~water).astype(float), xland=np.where(water, 2.0, 1.0), ivgtyp=table(1).astype(int),
                isltyp=table(2).astype(int), vegfra=np.where(white, 0.0, table(3)), tsk=tsk, tmn=deep, sst=sea,
                soil_temperature=deep + share * (tsk - deep), soil_moisture=np.where(water, 1.0, ground["soil_wet"]),
                snow=np.where(white, 60.0, 0.0), snow_depth=np.where(white, 0.3, 0.0))


@dataclass
class Spot:
    """Where the grids stand, in outer cells counted from the world's origin."""

    west: int
    south: int
    i0: int                     # the nest's first outer cell, 0-based
    j0: int


def nest_bounds(preset: Preset) -> tuple[int, int]:
    """The first and the last outer cell a nest may begin at."""
    rim = SPEC + 2
    return rim, preset.outer - math.ceil(preset.inner / RATIO) - rim


def spot_around(preset: Preset, east_m: float, north_m: float) -> Spot:
    """Both grids centred on a point."""
    d, half = preset.spacing_m, preset.outer // 2
    i, j = math.floor(east_m / d), math.floor(north_m / d)
    inside = half - preset.inner // (2 * RATIO)
    return Spot(i - half, j - half, inside, inside)


class LiveModel:
    """The model tree on the card with the world under it."""

    def __init__(self, *, preset: Preset, ground: Ground, spot: Spot, world, base: Column, eta, start: datetime, dt: float,
                 column: Column, snow: bool, carried: dict | None = None):
        self.preset, self.ground, self.world, self.snow = preset, ground, world, snow
        self.base = base.with_(qv=np.zeros_like(base.qv))
        self.column, self.spot, self.start = column, spot, start
        self.experiment = experiment(preset, start=start, dt=dt, p_surf=base.p_surf, eta=eta, nest_i0=spot.i0, nest_j0=spot.j0,
                                     latitude=world.latitude)
        run = self.experiment.root.run
        self._air = lambda heights: parts.air_at_rest(run, heights, z_m=base.z, theta_k=base.theta, p_surf_pa=base.p_surf,
                                                      eta_levels=eta)
        self._carried = carried
        root = parts.root_state(run, *self._air(ground.coarse["heights"]))
        self._fill(root, run, wind=True)
        if carried:
            self._stamp_state(root, "outer", Place(0, 0, 0, spot.west, spot.south))
        self.model = parts.build_tree(self.experiment, root, prepare=self._prepare, child_initializer=self.initializer())
        self._carried = None
        self.edges = air.OpenEdges(self.outer.state, run, self.base)

    # -- the parts of a build
    def _fill(self, state, run, *, wind):
        air.fill(state, air.table(self.column, self.base), hypsometric_opt=run.hypsometric_opt)
        if wind:
            z = state.height_half()
            z = z.mean(axis=(1, 2)) if z.ndim == 3 else z
            import cupy as cp
            for field, values in ((state.u, self.column.u), (state.v, self.column.v)):
                field[...] = cp.asarray(np.interp(z, self.column.z, values), field.dtype)[:, None, None]

    def _ground(self, state, domain):
        heights = self.ground.window(domain.i_parent_start - 1, domain.j_parent_start - 1, domain.run.nx)["heights"]
        parts.own_ground(state, domain.run, heights, self._air)

    def initializer(self):
        """The nest's initializer, for the build and for its moves."""
        return parts.nest_initializer(self._ground, note="the world's own ground, one sample per nest cell")

    def _prepare(self, state, domain, grid, start_time):
        from gpuwm.core.diagnostics import update_diagnostics
        from gpuwm.ingest.nest_init import seed_rk_time_t_copies

        name = "outer" if domain.grid_id == 1 else "inner"
        place = self._place(name, domain)
        if self._carried and name == "inner":
            self._stamp_state(state, name, place)
        update_diagnostics(state, domain.run.hypsometric_opt)
        if self._carried:
            seed_rk_time_t_copies(state)
        self.physics(state, domain, start_time)
        if self._carried:
            stamp(driver_fields(state), self._carried.get(name), place, skip=GEOGRAPHY)

    def physics(self, state, domain, start_time):
        """Attach the physics of a grid over its ground."""
        from gpuwm.core.physics import initialize_physics
        name = "outer" if domain.grid_id == 1 else "inner"
        ground = self.ground.coarse if name == "outer" else self.ground.window(
            domain.i_parent_start - 1, domain.j_parent_start - 1, domain.run.nx)
        place = self._place(name, domain)
        east = place.east0_m + np.arange(domain.run.nx) * place.spacing_m
        north = place.north0_m + np.arange(domain.run.ny) * place.spacing_m
        lat, lon = self.world.lat_lon(*np.meshgrid(east, north))
        return initialize_physics(state, domain.run, **surface(ground, self.column, snow=self.snow),
                                  radiation_start_time=start_time, radiation_latitude=lat, radiation_longitude=lon)

    def _stamp_state(self, state, name, place):
        from gpuwm.core.diagnostics import update_diagnostics
        kept = self._carried.get(name)
        if kept:
            stamp({f"state/{k}": getattr(state, k, None) for k in CARRIED}, kept, place)
            update_diagnostics(state, self.experiment.root.run.hypsometric_opt)

    # -- where and what
    @property
    def outer(self):
        return self.model.node(1)

    @property
    def inner(self):
        return self.model.node(2)

    def nodes(self) -> dict:
        return {"outer": self.outer, "inner": self.inner}

    def _place(self, name, domain) -> Place:
        d, s = self.preset.spacing_m, self.spot
        if name == "outer":
            return Place((s.west + 0.5) * d, (s.south + 0.5) * d, d, s.west, s.south)
        i, j = s.west + domain.i_parent_start - 1, s.south + domain.j_parent_start - 1
        f = d / RATIO
        return Place(i * d + 0.5 * f, j * d + 0.5 * f, f, i * RATIO, j * RATIO)

    def places(self) -> dict:
        return {name: self._place(name, node.cfg) for name, node in self.nodes().items()}

    def kept(self) -> dict:
        """``{grid: {name: array}}`` of everything a later build carries on from."""
        out = {}
        for name, node in self.nodes().items():
            out[name] = {f"state/{k}": a for k in CARRIED if (a := getattr(node.state, k, None)) is not None}
            out[name].update(driver_fields(node.state))
        return out


def driver_fields(state) -> dict:
    """What the physics of a grid remembers from step to step: surface, soil, snow, sums, held heating."""
    driver, out = state.physics, {}
    for name, a in driver.fields.items():
        if getattr(a, "ndim", 0) >= 2:
            out[f"fields/{name}"] = a
    for name in ("rthratenlw", "rthratensw"):
        a = getattr(driver, name, None)
        if a is not None:
            out[f"driver/{name}"] = a
    for name, a in vars(driver.microphysics).items():
        if getattr(a, "ndim", 0) >= 2:
            out[f"sums/{name}"] = a
    return out


def overlap(new: Place, old: Place, n_new: int, n_old: int, axis: str):
    """(slice of the new grid, slice of the old one) of the cells both have along an axis, or None."""
    shift = (new.i0 - old.i0) if axis == "i" else (new.j0 - old.j0)
    first, last = max(0, -shift), min(n_new, n_old - shift)
    return (slice(first, last), slice(first + shift, last + shift)) if last - first > 0 else None


def stamp(target: dict, kept, place: Place, *, skip=frozenset()) -> int:
    """Write what was kept of another build over the cells both have.  ``kept`` is (place, {name: array})."""
    import cupy as cp
    if not kept:
        return 0
    old, arrays = kept
    done = 0
    for name, a in target.items():
        b = arrays.get(name)
        if a is None or b is None or name.split("/")[-1] in skip or a.ndim != b.ndim or a.shape[:-2] != b.shape[:-2]:
            continue
        j = overlap(place, old, a.shape[-2], b.shape[-2], "j")
        i = overlap(place, old, a.shape[-1], b.shape[-1], "i")
        if i is None or j is None:
            continue
        a[..., j[0], i[0]] = cp.asarray(b[..., j[1], i[1]])
        done += 1
    return done
