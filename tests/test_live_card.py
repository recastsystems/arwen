"""gpuwm.live on a card: the two kernel files against plain arithmetic, the open edges, and whole sessions on a small grid."""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import time

import numpy as np
import pytest

pytestmark = pytest.mark.gpu
cp = pytest.importorskip("cupy")

from gpuwm.live import Frames, Preset, Session, Weather, carry_on, hills
from gpuwm.live.frames import GROUND, VOLUME

TINY = Preset("tiny", 48, 42, 24, 1800.0, 8.0, 4, None, None)


# The battery compares with WRF word for word and runs strict numerics; a live run is a fast one, and a process keeps to one.
STRICT = os.environ.get("GPUWM_NUMERICS", "").strip().lower() == "strict"


def test_the_rest_of_this_file_in_fast_numerics():
    if not STRICT:
        pytest.skip("this process is the fast one")
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", __file__],
                          env=dict(os.environ, GPUWM_NUMERICS="fast"), capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stdout[-6000:]


@pytest.fixture(autouse=True)
def _a_card(request):
    if STRICT and "fast_numerics" not in request.node.name:
        pytest.skip("runs in the fast process")
    try:
        cp.cuda.runtime.getDeviceCount()
        cp.zeros(1)
    except Exception as error:
        pytest.skip(f"no card: {error}")


def _model(kind="summer_storms", world=None, t_steps=0):
    from gpuwm.live import _model
    from gpuwm.live.world import Ground
    weather, world = Weather(kind), world or hills()
    spot = _model.spot_around(TINY, 0.0, 0.0)
    ground = Ground(world, spot.west * TINY.spacing_m, spot.south * TINY.spacing_m, TINY.outer, TINY.spacing_m)
    column = weather.column
    eta = _model.eta_levels(column.with_(qv=0 * column.qv), TINY.levels, TINY.top_m)
    return weather, _model.LiveModel(preset=TINY, ground=ground, spot=spot, world=world, base=column, eta=eta, start=weather.when,
                                     dt=8.0, column=column, snow=False)


@pytest.fixture(scope="module")
def built():
    return _model()


def test_a_fresh_domain_is_the_column_over_its_ground_and_at_rest(built):
    weather, live = built
    s, c = live.outer.state, weather.column
    qv, p = cp.asnumpy(s.qv).astype(float), cp.asnumpy(s.p).astype(float)
    phb = cp.asnumpy(s.phb).astype(float)
    z = ((phb if phb.ndim == 3 else phb[:, None, None]) + cp.asnumpy(s.php)) / 9.81
    zh = 0.5 * (z[1:] + z[:-1])
    thb = cp.asnumpy(s.thb).astype(float)
    theta = (thb if thb.ndim == 3 else thb[:, None, None]) + cp.asnumpy(s.thp)
    if s.use_theta_m:
        theta = theta / (1 + 461.6 / 287.0 * qv)
    assert np.abs(theta - np.interp(zh, c.z, c.theta)).max() < 0.05
    assert np.abs(qv - np.interp(zh, c.z, c.qv)).max() < 5e-5
    # The pressure the model works out is the weight of the air in the column it was given.
    assert np.abs(p / np.interp(zh, c.z, c.pressure()[0]) - 1).max() < 4e-3
    rho = p / (287.0 * theta * (p / 1e5) ** (287.0 / 1004.5) * (1 + 461.6 / 287.0 * qv)) * (1 + qv)
    lift = -(p[1:] - p[:-1]) / (zh[1:] - zh[:-1]) / (0.5 * (rho[1:] + rho[:-1])) - 9.81
    assert np.abs(lift).max() < 0.12


def test_refreshed_edges_equal_attached_ones_and_leave_the_clock(built):
    from gpuwm.ingest.lateral_bc import (LateralBoundaries, attach_lateral_boundaries, build_lateral_interval_from_sides,
                                         extract_lateral_side, refresh_lateral_edges)
    from gpuwm.live.parts import edge_fields, refresh_edges
    _, live = built
    state = live.outer.state
    fields = edge_fields(state)
    cut = lambda f, k: {side: {n: cp.asarray(extract_lateral_side({n: a}, side, 10)[n]) * cp.float32(k) for n, a in f.items()}
                        for side in ("west", "east", "south", "north")}
    first, second = cut(fields, 1.0), cut(fields, 1.01)
    host = lambda sides: {s: {n: cp.asnumpy(a) for n, a in f.items()} for s, f in sides.items()}
    tables = lambda: {(n, side, part): cp.asnumpy(getattr(getattr(b, side), part))
                      for n, b in state._lateral_boundary_device.intervals[0].fields.items()
                      for side in ("west", "east", "south", "north") for part in ("value", "tendency")}
    before = state.elapsed_seconds, state.lateral_boundaries, getattr(state, "_lateral_boundary_device", None)
    try:
        state.elapsed_seconds = 120.0
        state._lateral_boundary_device = None
        refresh_edges(state, None, second, start_s=100.0, end_s=160.0, width=10)
        refresh_edges(state, first, second, start_s=120.0, end_s=180.0, width=10)
        assert state.elapsed_seconds == 120.0
        got, interval = tables(), state.lateral_boundaries.intervals[0]
        assert (interval.start_seconds, interval.end_seconds) == (120.0, 180.0)
        attach_lateral_boundaries(state, LateralBoundaries(
            (build_lateral_interval_from_sides(host(first), host(second), start_seconds=120.0, end_seconds=180.0),), 10, 1, 9))
        for key, a in tables().items():
            scale = np.abs(a).max() + 1e-12
            assert np.abs(a - got[key]).max() <= 3e-5 * scale + (np.abs(a).max() if key[2] == "tendency" else 0) * 1e-2, key
        refresh_edges(state, None, first, start_s=150.0, end_s=210.0, width=10)
        half = tables()["theta", "west", "value"]
        want = 0.5 * (cp.asnumpy(first["west"]["theta"]) + cp.asnumpy(second["west"]["theta"]))
        assert np.allclose(half, want, rtol=1e-5, atol=1.0)
        with pytest.raises(ValueError):
            refresh_lateral_edges(state, None, second, start_seconds=5.0, end_seconds=5.0)
    finally:
        state.elapsed_seconds, state.lateral_boundaries, state._lateral_boundary_device = before


def test_edges_cut_the_documented_way_are_taken(built):
    """What the text of refresh_edges names: sides from extract_lateral_side, which hands over host arrays."""
    from gpuwm.ingest.lateral_bc import extract_lateral_side
    from gpuwm.live.parts import edge_fields, refresh_edges
    _, live = built
    state = live.outer.state
    saved = {n: getattr(state, n, None) for n in ("_lateral_boundary_device", "lateral_boundaries", "elapsed_seconds")}
    host = {side: dict(extract_lateral_side(edge_fields(state), side, 10)) for side in ("west", "east", "south", "north")}
    card = {side: {n: cp.asarray(a) for n, a in fields.items()} for side, fields in host.items()}
    assert all(isinstance(a, np.ndarray) for a in host["west"].values())
    try:
        tables = []
        for given in (host, card):
            state._lateral_boundary_device = None
            refresh_edges(state, given, given, start_s=0.0, end_s=60.0, width=10)
            refresh_edges(state, None, given, start_s=30.0, end_s=90.0, width=10)
            fields = state._lateral_boundary_device.intervals[0].fields
            tables.append({(n, side): cp.asnumpy(getattr(fields[n], side).value) for n in fields for side in host})
        for key, table in tables[0].items():
            np.testing.assert_array_equal(table, tables[1][key], err_msg=str(key))
            np.testing.assert_array_equal(table, host[key[1]][key[0]], err_msg=str(key))
    finally:
        for name, value in saved.items():
            setattr(state, name, value)


def test_a_program_of_parts_alone():
    """Two grids over their own ground, open edges, a nest that moves: with gpuwm.live.parts and the settings only."""
    from dataclasses import replace
    from datetime import datetime

    from gpuwm.config import RunConfig, validate_run_config
    from gpuwm.experiment import DomainConfig, ExperimentConfig, ProjectionConfig, VerticalConfig
    from gpuwm.live import parts

    n, m, dx, top = 48, 42, 1800.0, 15000.0
    z, start = np.linspace(0.0, 16000.0, 161), datetime(2026, 7, 1, 12)
    column = dict(z_m=z, theta_k=299.0 + 4e-3 * z + np.where(z > 11000, 0.012 * (z - 11000), 0.0), p_surf_pa=101000.0)
    hill = lambda x, y: 900.0 * np.exp(-((x - 0.5 * n * dx) ** 2 + (y - 0.4 * n * dx) ** 2) / 8000.0 ** 2)
    centres = lambda first, count, d: (first + np.arange(count) + 0.5) * d
    options = parts.switches("thompson-mp8-shinhong-mm5-noah-rrtmg-legacy-v1")
    options.update(nx=n, ny=n, nz=24, dx=dx, dy=dx, ztop=top, dt=8.0, p_surf=101000.0, run_seconds=160.0, output_interval_s=160.0,
                   moist=True, open_x=False, open_y=False, damp_opt=3, zdamp=5000.0, dampcoef=0.2, w_damping=1, epssm=0.5,
                   h_sca_adv_order=5, use_theta_m=1, terrain_opt=1, time_step_sound=4, km_opt=4, diff_opt=1, mix_full_fields=True,
                   grid_id=1, specified=True, spec_bdy_width=10, spec_zone=1, relax_zone=9, spec_exp=0.0, relax_w=True,
                   relax_timescale_s=0.0, ra_sw_eclipse=0, radt=4.0, radt_minutes=4.0)
    outer = RunConfig(**options)
    validate_run_config(outer)
    inner = replace(outer, nx=m, ny=m, dx=dx / 3, dy=dx / 3, dt=float(np.float32(8.0) / np.float32(3)), nested=True, grid_id=2,
                    specified=False, spec_bdy_width=5, relax_zone=4, relax_w=False)
    domains = (DomainConfig(grid_id=1, parent_id=0, i_parent_start=1, j_parent_start=1, parent_grid_ratio=1,
                            parent_time_step_ratio=1, history_interval_s=160.0, run=outer, time_step=8),
               DomainConfig(grid_id=2, parent_id=1, i_parent_start=15, j_parent_start=17, parent_grid_ratio=3,
                            parent_time_step_ratio=3, history_interval_s=160.0, run=inner))
    experiment = ExperimentConfig(name="parts", start_time=start, run_seconds=160.0, vertical=VerticalConfig((), 0.0, 1, 0.2),
                                  projection=ProjectionConfig("lambert", 45.0, 0.0, 30.0, 60.0, 0.0), restart_interval_s=0.0,
                                  domains=domains)
    air = lambda heights: parts.air_at_rest(outer, heights, **column)

    def own(state, domain):
        parts.own_ground(state, domain.run, hill(*np.meshgrid(centres(3 * (domain.i_parent_start - 1), m, dx / 3),
                                                             centres(3 * (domain.j_parent_start - 1), m, dx / 3))), air)

    def physics(state, domain, grid, start_time):
        parts.update_diagnostics(state, domain.run)
        shape = (domain.run.ny, domain.run.nx)
        lat, lon = grid.latlon_mass()
        full = lambda v: np.full(shape, v)
        parts.attach_physics(state, domain.run, start_time=start_time, latitude=lat, longitude=lon, landmask=full(1.0),
                             xland=full(1.0), ivgtyp=full(10), isltyp=full(6), vegfra=full(40.0), tsk=full(300.0), tmn=full(290.0),
                             soil_temperature=np.full((4, *shape), 295.0), soil_moisture=np.full((4, *shape), 0.25))

    def moved(state, domain, grid, parent_node):
        physics(state, domain, grid, start)
        parts.mixing_reference(state, domain.run)

    root = parts.root_state(outer, *air(hill(*np.meshgrid(centres(0, n, dx), centres(0, n, dx)))),
                            theta=lambda x, zc: 2.0 * np.exp(-(((zc - 1500.0) / 1200.0) ** 2)))
    root.qv[...] = cp.asarray(0.012 * np.exp(-np.asarray(root.height_half()) / 2500.0), root.qv.dtype)
    root.thp[...] += (root.thb if root.thb.ndim == 3 else root.thb[:, None, None]) * 1.6078 * root.qv
    parts.balance(root)
    root.u[...] = 5.0
    model = parts.build_tree(experiment, root, prepare=physics, child_initializer=parts.nest_initializer(own))
    sides = parts.edge_sides(root, 10, w=True)
    assert set(sides) == {"west", "east", "south", "north"} and "w" in sides["west"]
    parts.refresh_edges(root, sides, sides, start_s=0.0, end_s=3600.0, width=10)
    assert parts.keep_inside(4000) > 0
    steps, at = [], [21.0, 23.0]
    mover = parts.nest_mover(model, where=lambda: tuple(at), every_s=8.0, prepare=moved, initializer=parts.nest_initializer(own))

    def progress(*args, **named):
        steps.append(model.node(2).cfg.i_parent_start)
        if len(steps) == 8:
            at[0] += 3.0                                       # the player walks east

    parts.run(model, progress=progress, nest_mover=mover)
    assert len(steps) >= 20 and steps[0] == 15 and steps[-1] == 18
    nest = model.node(2).state
    ground = np.meshgrid(centres(3 * 17, m, dx / 3), centres(3 * 16, m, dx / 3))
    middle = (slice(12, -12),) * 2
    assert np.abs(cp.asnumpy(nest.ht)[middle] - hill(*ground)[middle]).max() < 0.1
    for node in (model.node(1), model.node(2)):
        assert all(bool(cp.isfinite(getattr(node.state, f)).all()) for f in ("thp", "qv", "u", "v", "w", "php", "mup"))
        assert float(cp.abs(node.state.w).max()) < 20.0


def test_the_edges_of_a_run_are_the_columns_of_its_start(built):
    """Fed with the starting air the tables hold what the starting state has there, so nothing has to settle."""
    from gpuwm.ingest.lateral_bc import extract_lateral_side
    from gpuwm.live.parts import edge_fields
    from gpuwm.live.session import _mean_heights
    weather, live = built
    c, z = weather.column, _mean_heights(live.outer.state)
    live.edges.refresh(0.0, c, np.interp(z, c.z, c.u), np.interp(z, c.z, c.v), over_s=60.0)
    fields = edge_fields(live.outer.state)
    held = live.outer.state._lateral_boundary_device.intervals[0].fields
    for side in ("west", "east", "south", "north"):
        for name in ("theta", "qv", "mu", "phi"):
            a = cp.asnumpy(extract_lateral_side({name: fields[name]}, side, 10)[name]); b = cp.asnumpy(getattr(held[name], side).value)
            assert np.abs(a - b).max() <= 2e-5 * max(np.abs(a).max(), 1.0) + (60.0 if name == "phi" else 0), (name, side)
    assert not any(cp.abs(getattr(b, side).tendency).max() > 1e-2 * cp.abs(getattr(b, side).value).max() + 1e-6
                   for b in held.values() for side in ("west", "east", "south", "north"))


def test_packed_fields_are_the_model_s_own(built):
    """Volumes and maps against the same arithmetic in numpy, for a state with made-up clouds and winds."""
    from gpuwm.live.frames import Frame, Packer
    _, live = built
    node, rng = live.outer, np.random.default_rng(1)
    s, f = node.state, node.state.physics.fields
    kept = {n: getattr(s, n).copy() for n in ("qc", "qr", "qi", "qs", "qg", "u", "v", "w")}
    kept_t2, kept_psfc = f["t2"].copy(), f["psfc"].copy()
    try:
        for n in ("qc", "qr", "qi", "qs", "qg"):
            a = np.where(rng.random(s.p.shape) < 0.3, rng.random(s.p.shape) * 2e-3, 0)
            getattr(s, n)[...] = cp.asarray(a, cp.float32)
        for n in ("u", "v", "w"):
            getattr(s, n)[...] = cp.asarray(rng.normal(0, 8, getattr(s, n).shape), cp.float32)
        f["t2"][...] = cp.asarray(rng.uniform(270, 300, f["t2"].shape), cp.float32)
        f["psfc"][...] = s.p[0] + cp.asarray(rng.choice([-900.0, 900.0], f["psfc"].shape), cp.float32)      # columns lighter and heavier
        packer = Packer(Frames(volume=tuple(VOLUME), inner_stride=1, outer_stride=2, levels=48), heights=(0.0, 14000.0))
        lands = {g: cp.asarray(np.ascontiguousarray(a)) for g, a in (("outer", live.ground.coarse["land"]), ("inner", live.ground.window(
            live.inner.cfg.i_parent_start - 1, live.inner.cfg.j_parent_start - 1, TINY.inner)["land"]))}
        event, buffer, size, grids, entries = packer.queue(live.nodes(), live.places(), lands, t=0.0, dt=None)
        event.synchronize()
        frame = Frame(dict(seq=1, t=0.0, step=0, grids=grids, arrays=entries), bytes(buffer[:size]))
        qv, p = cp.asnumpy(s.qv).astype(float), cp.asnumpy(s.p).astype(float)
        thb = cp.asnumpy(s.thb); th = (thb if thb.ndim == 3 else thb[:, None, None]) + cp.asnumpy(s.thp).astype(float)
        t = (th / (1 + 461.6 / 287.0 * qv) if s.use_theta_m else th) * (p / 1e5) ** (287.0 / 1004.5)
        rho = p / (287.0 * t * (1 + 0.608 * qv))
        phb = cp.asnumpy(s.phb); z = ((phb if phb.ndim == 3 else phb[:, None, None]) + cp.asnumpy(s.php).astype(float)) / 9.81
        zh = 0.5 * (z[1:] + z[:-1])
        q = {n: cp.asnumpy(getattr(s, n)).astype(float) for n in ("qc", "qr", "qi", "qs", "qg")}
        cloud = rho * (q["qc"] + q["qi"] + q["qs"]) * 1e3
        u = cp.asnumpy(s.u).astype(float); u = 0.5 * (u[..., 1:] + u[..., :-1])
        two = lambda a: a.reshape(*a.shape[:-2], a.shape[-2] // 2, 2, a.shape[-1] // 2, 2).mean(axis=(-3, -1))
        law = grids["outer3"]["z"]; k = np.arange(48); level = law["z0_m"] + law["a_m"] * k + law["c_m"] * k * k
        zc, ground = two(zh), two(z[:1])[0]
        for name, field in (("cloud", two(cloud)), ("u", two(u)), ("temp", two(t) - 273.15)):
            want = np.stack([[np.interp(level, zc[:, j, i], field[:, j, i]) for i in range(24)] for j in range(24)]).transpose(2, 0, 1)
            got = frame.value(name, "outer3")
            if name == "cloud":
                above = (level[:, None, None] >= ground) & (level[:, None, None] <= zc[-1])
                assert (got[~above] == 0).all()
                assert np.abs(got - want)[above].max() < 0.05 * want[above].max()
            else:
                assert np.abs(got - np.clip(want, -60 if name == "u" else -80, 60 if name == "u" else 50)).max() < (0.3 if name == "u" else 0.4)
        assert set(frame.names("outer")) <= set(GROUND) and {"t2", "u10", "rain", "land", "cloud_low", "dbz_max"} <= set(frame.names("outer"))
        assert np.abs(frame.value("t2", "outer") - (cp.asnumpy(f["t2"]) - 273.15)).max() < 0.004
        assert np.array_equal(frame.raw("land", "outer"), live.ground.coarse["land"])
        assert np.abs(frame.value("ground", "outer") - z[0]).max() < 0.2
        # Sea-level pressure starts from the lowest level's pressure on a fine grid, from the column's weight at 2 km.
        sea = lambda foot: 0.01 * foot * (1 - 0.0065 * z[0] / (t[0] + 0.0065 * zh[0])) ** -5.257
        assert TINY.spacing_m < 2000.0
        assert np.abs(frame.value("mslp", "outer") - sea(p[0] * np.exp(9.81 * (zh[0] - z[0]) / (287.0 * t[0])))).max() < 0.02
        places = {**live.places(), "outer": dataclasses.replace(live.places()["outer"], spacing_m=2000.0)}
        event, buffer, size, at_2_km, entries = packer.queue(live.nodes(), places, lands, t=0.0, dt=None)
        event.synchronize()
        coarse = Frame(dict(seq=2, t=0.0, step=0, grids=at_2_km, arrays=entries), bytes(buffer[:size]))
        assert np.abs(coarse.value("mslp", "outer") - sea(cp.asnumpy(f["psfc"]).astype(float))).max() < 0.02
        assert np.array_equal(coarse.raw("mslp", "inner"), frame.raw("mslp", "inner"))
        assert np.array_equal(coarse.raw("td2", "outer"), frame.raw("td2", "outer"))
        path = 1.0 - np.exp(-(rho * (q["qc"] + q["qi"] + 0.25 * q["qs"]) * np.diff(z, axis=0) * ((zh - z[0]) < 2000)).sum(axis=0) / 0.02)
        assert np.abs(frame.value("cloud_low", "outer") - path).max() < 0.01
        g = {n: 1e3 * rho[0] * a[0] for n, a in q.items()}
        fog = np.where(g["qc"] < 1e-4, 0.0, 3912.0 / (1002.0 * np.maximum(g["qc"], 1e-4) ** -0.6473))
        dim = fog + 2.24 * (g["qr"] ** 0.75 + g["qg"] ** 0.75) + 327.8 * g["qi"] + 10.36 * g["qs"] ** 0.7776          # per km
        assert np.abs(frame.value("vis", "outer") / np.clip(3912.0 / np.maximum(dim, 1e-9), 20.0, 100000.0) - 1).max() < 0.06
        wet = (q["qc"] + q["qi"] + 0.25 * q["qs"]) > 1.0e-5
        assert np.abs(frame.value("cloud_base", "outer") - np.where(wet.any(axis=0), np.take_along_axis(z[:-1], wet.argmax(axis=0)[None], 0)[0], 0)).max() < 1.0
    finally:
        for n, a in kept.items():
            getattr(s, n)[...] = a
        f["t2"][...], f["psfc"][...] = kept_t2, kept_psfc


# ------------------------------------------------------------------ whole sessions
def _session(kind="fair", **more):
    events, frames = [], []
    options = dict(preset=TINY, rate=1000.0, card_share=1.0, frames=Frames(every_s=0.05, volume=("cloud", "w"), levels=32),
                   on_event=events.append, on_frame=frames.append)
    options.update(more)
    s = Session(options.pop("world", None) or hills(), Weather(kind), **options)
    s.seen, s.frames_seen = events, frames
    return s


def _until(ready, s, timeout=120.0):
    end = time.monotonic() + timeout
    while not ready():
        assert s.state != "failed", s.error
        assert time.monotonic() < end, (s.state, s.clock, s.seen[-3:])
        time.sleep(0.02)


def test_a_session_has_one_map_and_leaves_the_process_as_it_was(monkeypatch):
    from gpuwm.core import card_room
    from gpuwm.live.session import SWITCHES
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUWM_SKIN_CAP_K", "360")                      # the user's own
    pool = cp.get_default_memory_pool()
    before = pool.get_limit(), card_room._LIMIT
    with _session() as s:
        assert s.wait("running", 600) and os.environ["GPUWM_FLAT_FAST"] == "1"
        for grid in ("outer", "inner"):
            held = s.read(["msft", "msfu", "f", "e"], grid).result(60)
            assert (held["msft"] == 1).all() and (held["msfu"] == 1).all() and not held["f"].any() and not held["e"].any(), grid
    assert [name for name in SWITCHES if name in os.environ] == ["GPUWM_SKIN_CAP_K"] and os.environ["GPUWM_SKIN_CAP_K"] == "360"
    assert (pool.get_limit(), card_room._LIMIT) == before


def test_a_session_runs_is_read_steered_saved_and_carried_on(tmp_path):
    with _session(save_dir=tmp_path) as s:
        assert s.wait("running", 600)
        f = s.frame(wait_s=60)
        assert f.names("inner3") == ("cloud", "w") and np.isfinite(f.value("t2")).all() and 0 < f.value("t2").mean() < 40
        column = s.column(0.0, 0.0).result(60)
        assert column["grid"] == "inner" and np.all(np.diff(column["z_m"]) > 0) and len(column["temp_c"]) == TINY.levels
        assert s.read(["u", "t2"], "outer").result(60)["u"].shape == (TINY.levels, TINY.outer, TINY.outer + 1)
        with pytest.raises(ValueError):
            s.read("nothing").result(60)
        # A warmer, windier air arrives everywhere.
        t0, was = s.clock["t"], s.read(["u", "thp"], "outer").result(60)
        s.steer(wind=(8.0, 0.0), warmer_k=3.0, over_s=600.0).result(60)
        _until(lambda: s.clock["t"] > t0 + 900, s)
        now = s.read(["u", "thp"], "outer").result(60)
        k = TINY.levels // 2
        assert 5.0 < (now["u"][k] - was["u"][k]).mean() < 10.0 and 2.0 < (now["thp"][k] - was["thp"][k]).mean() < 4.0
        # The clock stands when it is told to, and reads still work.
        s.set_clock(paused=True)
        assert s.wait("paused", 60)
        t = s.clock["t"]
        time.sleep(0.4)
        assert s.clock["t"] == t
        s.set_clock(paused=False)
        s.trigger(0.0, 0.0, strength_k=4.0).result(60)
        path = s.save("one").result(120)
        saved = np.load(path)
        assert path.exists() and not list(tmp_path.glob("*.part"))
    assert s.state == "stopped" and [e["kind"] for e in s.seen].count("saved") == 1
    seqs = [f.seq for f in s.frames_seen]
    assert seqs == sorted(set(seqs)) and len(seqs) > 5
    with carry_on(path, hills(), rate=1000.0, card_share=1.0, frames=dict(every_s=0.05, volume=())) as again:
        assert again.wait("running", 600)
        first = again.frame(wait_s=60)
        assert first.t < s.clock["t"] + 600 and again.clock["t"] >= float(first.t) > 900
        u = again.read("u", "outer").result(60)["u"]
        assert np.abs(u[k] - saved["outer|state/u"][k]).mean() < 2.0
    with pytest.raises(RuntimeError, match="not the one this save was made on"):
        with carry_on(path, hills(5), card_share=1.0) as elsewhere:
            elsewhere.wait("running", 600)


def test_a_stopped_session_gives_the_card_back():
    """All but the engine's own tables, which a process makes once: the second session leaves nothing more than the first."""
    import cupy as cp
    pool, left = cp.get_default_memory_pool(), []
    for _ in range(2):
        with _session() as s:
            assert s.wait("running", 600) and s.frame(wait_s=60)
            running = pool.used_bytes()
        left.append(pool.used_bytes())
        del s
    model = running - left[0]
    assert model > 50 << 20 and left[1] - left[0] < model // 20, (running >> 20, [n >> 20 for n in left])


def test_the_grids_follow_the_player_and_keep_the_weather():
    with _session("summer_storms") as s:
        assert s.wait("running", 600)
        _until(lambda: s.clock["t"] > 600, s)
        s.move_to(5 * TINY.spacing_m, 0.0)                                      # the nest moves
        _until(lambda: any(e["kind"] == "nest_moved" for e in s.seen), s)
        s.set_clock(paused=True); assert s.wait("paused", 60)
        s.set_clock(paused=False)
        s.move_to(16 * TINY.spacing_m, 4 * TINY.spacing_m)                       # out of the part a nest can stand in
        before = s.frame(wait_s=10)
        _until(lambda: any(e["kind"] == "outer_moved" for e in s.seen), s)
        moved = next(e for e in s.seen if e["kind"] == "outer_moved")
        assert moved["carried"] > 0.4
        n = s.frame().seq
        after = s.frame(newer_than=n + 2, wait_s=120)
        assert after is not None and s.state == "running"
        # Where both stood the ground is the same and the weather has not begun again.
        d = TINY.spacing_m
        shift = round((after.grids["outer"]["east0_m"] - before.grids["outer"]["east0_m"]) / d)
        up = round((after.grids["outer"]["north0_m"] - before.grids["outer"]["north0_m"]) / d)
        assert (shift, up) == (16, 4)
        a, b = before.value("ground", "outer")[up:, shift:], after.value("ground", "outer")[:-up, :-shift]
        assert np.abs(a - b).max() < 0.3
        a, b = before.value("tskin", "outer")[up:, shift:], after.value("tskin", "outer")[:-up, :-shift]
        assert np.abs(a - b).mean() < 1.0
        inner = after.grids["inner"]
        assert abs(inner["east0_m"] + inner["nx"] * inner["d_m"] / 2 - 16 * d) < 4 * d
        s.move_to(3000 * d, 0.0)                                                 # a teleport
        _until(lambda: sum(e["kind"] == "outer_moved" for e in s.seen) == 2, s)
        assert s.frame(newer_than=s.frame().seq + 1, wait_s=120).grids["outer"]["east0_m"] > 2900 * d


def test_a_broken_state_is_never_handed_out_and_the_run_goes_on():
    with _session("fair") as s:
        assert s.wait("running", 600)
        _until(lambda: s._good is not None, s)

        def poison():
            s._live.outer.state.thp[3, 20, 20] = cp.nan
        t_bad = s._ask(poison, write=True)
        t_bad.result(60)
        _until(lambda: any(e["kind"] == "recovered" for e in s.seen), s)
        n = s._seq
        _until(lambda: s.frame(newer_than=n) is not None, s)
        assert s.state == "running"
    for f in s.frames_seen:
        assert f.value("t2", "outer").min() > -60 and f.value("w", "outer3").max() < 20
    told = next(e for e in s.seen if e["kind"] == "recovered")                    # the clock went back, and it was said
    assert told["t_back"] <= told["t"] and all(f.t >= told["t_back"] for f in s.frames_seen if f.seq > n)


def test_a_break_with_a_save_and_a_column_on_their_way_loses_neither(tmp_path):
    """No verdict arrives from the break on, so that everything asked for is still waiting when the run ends."""
    s = _session("supercell", save_dir=tmp_path)
    with s:
        s.wait("running", 600)
        _until(lambda: s._good is not None and s._flying == 0 or s.clock["t"] > 400, s)
        for _ in range(2):
            seen, known_good = len(s.seen), s._known_good
            s._known_good = lambda scan: False
            save, column = s.save("over_the_break"), s.column(0.0, 0.0)
            _until(lambda: {"copy", "frame"} <= {row[1] for row in list(s._pending)}, s)
            s._ask(lambda: s._live.inner.state.thp.__setitem__((3, 20, 20), cp.nan), write=True)
            _until(lambda: any(e["kind"] == "recovered" for e in s.seen[seen:]), s)
            s._known_good = known_good
            assert np.isfinite(column.result(60)["temp_c"]).all()
            with np.load(save.result(60)) as kept:
                assert all(np.isfinite(kept[n]).all() for n in kept.files if kept[n].dtype.kind == "f")
            at = s._seq
            _until(lambda: s.frame(newer_than=at + 6) is not None, s)                   # more frames than there are buffers
            assert 0 <= s._flying <= 3 and s.state == "running"


def test_auto_goes_to_a_smaller_grid_when_the_card_refuses_memory(monkeypatch):
    """While card8 runs the pool may not grow any more, as if a game had taken the rest: the session has to go on as card6."""
    from gpuwm.live import presets, session as module
    monkeypatch.setattr(module, "pick_preset", lambda *a, **k: (presets()["card8"], "Preset card8: for this test."))
    limit, refused = module.Session._limit, []

    def tight(self, provisional=False):
        limit(self, provisional)
        if self.preset.name == "card8" and not provisional:
            self._pool.free_all_blocks()
            self._pool.set_limit(size=self._pool.total_bytes() + (4 << 20))
    after = module.Session._after
    monkeypatch.setattr(module.Session, "_limit", tight)
    monkeypatch.setattr(module.Session, "_after", lambda self, error, build: refused.append(error) or after(self, error, build))
    told = []
    s = _session("supercell", preset="auto", rate=1000.0, on_event=told.append)
    try:
        s.start()
        _until(lambda: s.preset is not None and s.preset.name == "card6" and s.state in ("running", "failed"), s)
        assert s.state == "running", s.error
        said = [e["text"] for e in told if e["kind"] == "warning"]
        assert len(said) == 1 and "card8 did not fit into the" in said[0]
        assert [type(e) for e in refused] == [cp.cuda.memory.OutOfMemoryError]            # the card's own refusal
        at = s.clock["t"]
        _until(lambda: s.clock["t"] > at + 800.0, s)                  # past two calls of the radiation, where the peak is
        frame = s.frame(wait_s=20)
        assert frame.grids["outer"]["nx"] == 112 and np.isfinite(frame.value("t2", "outer")).all()
    finally:
        s.stop()


def test_a_limit_too_small_ends_with_a_plain_sentence():
    s = _session(memory_mib=480.0)
    with pytest.raises(RuntimeError, match="does not fit into the 480 MiB"):
        with s:
            s.wait("running", 600)
