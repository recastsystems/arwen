"""SASE (bl_pbl_physics = 900) in parts of a domain: its constants over the whole domain, and its edges.

THE BREAKAGE: the scheme takes two closure constants, the depth of the boundary layer and the mean layer thickness from the
whole domain, and its sideways operators wrap: beside a lateral boundary they read the opposite edge. A window of the tiles
or a card's slab would have taken both from its own columns, so the scheme was refused there. The parts now give what the
sums are made of and lend each other the domain's edges, and the undivided run keeps its own order of summing."""
import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from tilestream import closure_sums, spec
from tilestream.whole_values import Closure, Rehearsed, wanted

SASE = dict(bl_pbl_physics=900, km_opt=0)
GRID = dict(nx=96, ny=80, nz=20, dx=3000.0, dy=3000.0, ztop=16000.0, dt=12.0, run_seconds=60.0)


def _cfg(**more):
    from gpuwm.config import RunConfig
    return RunConfig(**{**GRID, **SASE, **more})


def test_tiles_take_the_scheme_and_its_owner():
    from gpuwm.core.streaming import cannot_run_in_tiles
    cfg = _cfg(specified=True)
    assert wanted(cfg) == ("closure",) and cannot_run_in_tiles(cfg) is None
    assert wanted(_cfg(bl_pbl_physics=1, km_opt=4)) == ()


@pytest.mark.parametrize("edges, far", [(dict(specified=True), 2), (dict(nested=True), 2), (dict(open_x=True), 2), ({}, 0)])
def test_the_halo_has_the_borrowed_columns(edges, far):
    from tilestream import harness
    cfg, without = _cfg(**edges), _cfg(**edges, bl_pbl_physics=0)
    assert closure_sums.far_columns(cfg) == far and closure_sums.far_columns(without) == 0
    for radius in (harness.halo_radius, harness.stage_halo_radius, harness.first_stages_halo_radius):
        assert radius(cfg) - radius(without) == far


@pytest.mark.parametrize("tile", [(48, 40), (32, 40), (96, 27)])
def test_every_window_borrows_the_edge_it_lacks(tile):
    """What a window's wrap finds is what the domain's wrap finds, in every column it owns."""
    cfg = _cfg(specified=True)
    specs = spec.plan_tiles(cfg.nx, cfg.ny, *tile, 14, False, balance_edges=True)
    rim = closure_sums.Rim(cfg, specs)
    domain = np.arange(cfg.ny * cfg.nx).reshape(cfg.ny, cfg.nx)
    lent = np.full(rim.columns, -1)
    for each, (cells, places) in zip(specs, rim.gives):
        window = domain[np.ix_(np.arange(each.cny) + each.cj0, np.arange(each.cnx) + each.ci0)]
        assert (lent[places] == -1).all()
        lent[places] = window.ravel()[cells]
    assert rim.lacking and (lent >= 0).all()
    for each, (cells, places) in zip(specs, rim.takes):
        window = domain[np.ix_(np.arange(each.cny) + each.cj0, np.arange(each.cnx) + each.ci0)].copy()
        window.ravel()[cells] = lent[places]
        for axis in (0, 1):
            for step in (-2, -1, 1, 2):
                near, whole = np.roll(window, step, axis), np.roll(domain, step, axis)
                own = (slice(each.halo_south, each.halo_south + each.j1 - each.j0),
                       slice(each.halo_left, each.halo_left + each.i1 - each.i0))
                assert np.array_equal(near[own], whole[each.j0:each.j1, each.i0:each.i1])


def test_a_domain_that_wraps_borrows_nothing():
    cfg = _cfg()
    rim = closure_sums.Rim(cfg, spec.plan_tiles(cfg.nx, cfg.ny, 48, 40, 14, True))
    assert not rim.lacking and not rim.columns and not any(cells.size for cells, _ in rim.takes)


def test_only_the_domains_own_rows_are_held_at_the_floor():
    cfg, held = _cfg(specified=True), np.zeros((GRID["ny"], GRID["nx"]), int)
    for each in spec.plan_tiles(cfg.nx, cfg.ny, 32, 40, 14, False, balance_edges=True):
        south, north, west, east = closure_sums.outer_rows(cfg, each, 5)
        floor = np.zeros((each.cny, each.cnx), int)
        floor[:south] = floor[each.cny - north:] = 1
        floor[:, :west] = floor[:, each.cnx - east:] = 1
        held[each.j0:each.j1, each.i0:each.i1] += floor[each.halo_south:, each.halo_left:][:each.j1 - each.j0, :each.i1 - each.i0]
    want = np.ones_like(held)
    want[5:-5, 5:-5] = 0
    assert np.array_equal(held, want)


def test_the_first_pass_comes_before_the_steps_that_call_the_scheme():
    cfg = _cfg(specified=True)
    owner = Closure(cfg, spec.plan_tiles(cfg.nx, cfg.ny, 48, 40, 14, False, balance_edges=True), None)
    owner.domain = SimpleNamespace(solve=lambda card, room, rim: (card, room, rim))
    passes = []
    sweep = SimpleNamespace(queue=None, rehearse=lambda each: passes.append(each.giving),
                            boundary_layer_seconds=lambda: 12.0)
    owner.begin(sweep)
    assert passes == [True] and not owner.giving and owner.values == (0, owner.room, owner.rim)
    sweep.boundary_layer_seconds = lambda: 0.0
    owner.begin(sweep)
    assert passes == [True] and owner.values is None
    with pytest.raises(ValueError, match="first pass was left out"):
        owner.constants(*[None] * 7)


@pytest.mark.parametrize("how, says", [
    (dict(hosts=["a", "b"]), "several machines"), (dict(step_mode="sequential"), "one after another")])
def test_cards_that_cannot_meet_are_refused_with_the_reason(how, says):
    from gpuwm.core.devices import DevicesRefused
    options = SimpleNamespace(hosts=how.get("hosts"), device_ids=lambda: (0, 1))
    with pytest.raises(DevicesRefused, match=says):
        closure_sums.refuse_unmet(_cfg(), options, how.get("step_mode", "threads"))
    closure_sums.refuse_unmet(_cfg(bl_pbl_physics=1, km_opt=4), options, how.get("step_mode", "threads"))
    closure_sums.refuse_unmet(_cfg(), SimpleNamespace(hosts=None, device_ids=lambda: (0, 1)), "threads")


def test_a_card_that_fails_lets_the_others_go():
    domain, seen = closure_sums.Domain(_cfg(), 2), []

    def other():
        try:
            domain.wait()
        except closure_sums.ClosureAborted as error:
            seen.append(error)
    waiting = threading.Thread(target=other)
    waiting.start()
    domain.abort()
    waiting.join(30)
    assert len(seen) == 1
    domain.reset()
    waiting = threading.Thread(target=other)
    waiting.start()
    domain.wait()
    waiting.join(30)
    assert len(seen) == 1


def test_the_plan_pays_for_a_solve_that_no_window_has_room_for():
    shape = 50, 800, 1000
    rim = 4 * (800 * 1000 + (9 * 50 + 6) * 4 * 1800)
    assert closure_sums.work_bytes(shape, 50 * 800 * 1000) == rim
    assert closure_sums.work_bytes(shape, 0) == rim + 4 * 58 * 4 * 800 * 1000


def _air(cp, seed=4):
    draw = np.random.default_rng(seed)
    nz, ny, nx = GRID["nz"], GRID["ny"], GRID["nx"]
    real = lambda *a: cp.asarray(draw.normal(*a, (nz, ny, nx)), dtype=cp.float32)
    depth = cp.asarray(draw.uniform(20.0, 900.0, (nz, ny, nx)), dtype=cp.float32)
    theta = cp.asarray(np.sort(draw.uniform(290.0, 340.0, (nz, ny, nx)), axis=0), dtype=cp.float32)
    return dict(u=real(8.0, 3.0), v=real(-2.0, 3.0), w=real(0.0, 0.4), theta=theta, e=cp.abs(real(0.0, 1.0)),
                n2=real(1e-5, 2e-4), dz_col=depth)


@requires_gpu
@pytest.mark.parametrize("cards", [1, 2, 3])
@pytest.mark.parametrize("levels", [4, 7, 20])
@pytest.mark.parametrize("bw", [0, 5])
def test_the_parts_have_the_constants_of_the_undivided_run(cards, levels, bw):
    """Word for word, for any number of cards and any range of levels that fits."""
    import cupy as cp
    from gpuwm.core import sase
    cfg, air = _cfg(specified=bw > 0), _air(cp)
    asked = dict(dx=cfg.dx, dy=cfg.dy, delta=3000.0)
    u, v, w, theta, e, n2, depth = air.values()
    c_nu, f = sase.launch_dynamic_solve(u, v, w, e, dz=sase.domain_mean_depth(depth), exclude_boundary_width=bw, **asked)
    top = sase.launch_bulk_richardson_zi(u, v, theta, dz_col=depth)
    want = (c_nu, f, sase._mean_zi(top, bw), *sase.launch_w_sensor_moments(w, e, n2=n2, exclude_boundary_width=bw),
            cfg.nz * (cfg.ny - 2 * bw) * (cfg.nx - 2 * bw))
    domain, found = closure_sums.Domain(cfg, cards), [None] * cards
    specs = spec.plan_tiles(cfg.nx, cfg.ny, 32, 40, 14, not bw, balance_edges=bool(bw))
    for each in specs:
        at = np.ix_(np.arange(cfg.nz), (np.arange(each.cny) + each.cj0) % cfg.ny, (np.arange(each.cnx) + each.ci0) % cfg.nx)
        cut = lambda a: cp.asarray(cp.asnumpy(a)[at if a.ndim == 3 else at[1:]].reshape(*a.shape[:-2], each.cny, each.cnx))
        domain.give(each, [cut(a) for a in (u, v, w, e, n2)], cut(depth),
                    cp.asarray(cp.asnumpy(top)[np.ix_(at[1].ravel(), at[2].ravel())]), bw=bw, **asked)
    cp.cuda.get_current_stream().synchronize()

    def solve(card):
        found[card] = domain.solve(card, levels * cfg.ny * cfg.nx)
    threads = [threading.Thread(target=solve, args=(card,)) for card in range(cards)]
    for each in threads:
        each.start()
    for each in threads:
        each.join(300)
    assert found == [want] * cards


@requires_gpu
def test_the_blocks_of_a_range_are_the_domains():
    """Levels that do not hold whole blocks: 96 x 81 columns are 60 blocks and 96 cells."""
    import cupy as cp
    from gpuwm.core import sase
    draw = np.random.default_rng(7)
    air = [cp.asarray(draw.normal(size=(9, 81, 96)), dtype=cp.float32) for _ in range(4)]
    asked = dict(dx=3000.0, dy=3000.0, dz=250.0, delta=3000.0, bw=3)
    whole, columns = sase._solve_partials(*air, **asked), 81 * 96
    first, last = 3 * columns // 128, 5 * columns // 128
    low, high = first * 128 // columns - 1, 6
    part = sase._solve_partials(*(cp.ascontiguousarray(a[low:high]) for a in air), **asked,
                                cells=(first * 128 - low * columns, last * 128 - low * columns))
    for all_of_it, some in zip(whole, part):
        assert np.array_equal(all_of_it[:, first:last], some)
