"""The sea under a nest: its own where one is prepared for its grid, else the one of the domain around it, wherever it lies."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from test_ocean_in_windows_gpu import DT, _cfg, _fields, _saved, _sea, _step, _weather, _whole

NEST, RATIO = (30, 36), 3


class Node:
    """What of a domain's node the sea reads."""

    def __init__(self, cfg, driver, parent=None, start=(1, 1), ratio=1):
        self.cfg = SimpleNamespace(grid_id=cfg.grid_id, run=cfg, i_parent_start=start[0], j_parent_start=start[1],
                                   parent_grid_ratio=ratio)
        self.state, self.parent = SimpleNamespace(physics=driver), parent


def _nest_ground(shape=NEST, seed=5):
    rng = np.random.default_rng(seed)
    water = np.repeat(np.repeat(rng.random((shape[0] // 3, shape[1] // 3)) < 0.8, 3, 0), 3, 1)
    return SimpleNamespace(water=water, shape=shape)


def _nest_driver(cfg, ground):
    import cupy as cp

    from gpuwm.ocean.door import attach_atmosphere

    driver = SimpleNamespace(fields=_fields(_weather(ground, 0)))
    ny, nx = ground.shape
    attach_atmosphere(driver, cfg, latitude=np.full((ny, nx), 10.0), longitude=np.full((ny, nx), 10.0),
                      state=SimpleNamespace(msft=cp.ones((ny, nx), cp.float32)))
    return driver


def _tree(folder, *, parent="whole", feedback=True):
    from gpuwm.ocean import windows

    sea = _sea(folder, factor=2, solvers=("waves",), feedback=feedback)
    outer = _whole(sea, _cfg(sea), _fields(_weather(sea, 0)))
    if parent == "windows":
        windows.domain_of(outer)
    d01 = Node(_cfg(sea), outer)
    ground = _nest_ground()
    cfg = _cfg(sea, nx=NEST[1], ny=NEST[0], grid_id=2, nested=True)
    d02 = Node(cfg, _nest_driver(cfg, ground), d01, (12, 9), RATIO)
    return sea, d01, d02, ground


def _step_outer(sea, node, step):
    """The outer domain's step, whole or as one window that covers it."""
    from gpuwm.core.wind_windows import Place
    from gpuwm.ocean import windows

    ocean = node.state.physics.ocean
    if not isinstance(ocean, windows.DomainOcean):
        return _step(node.state.physics, _weather(sea, step), step)
    ny, nx = sea.shape
    part = SimpleNamespace(fields=_fields(_weather(sea, step)))
    part.ocean = windows.OceanPart(ocean, part.fields, Place.rows(0, ny, nx))
    _step(part, _weather(sea, step), step)
    ocean.step()


def _coarse(node):
    """The waves' roughness as the outer domain's last step left it, and its water, on the host."""
    import cupy as cp

    ocean = node.state.physics.ocean
    coupler = getattr(ocean, "coupler", ocean)
    cp.cuda.runtime.deviceSynchronize()
    alpha, z0 = cp.empty_like(coupler.alpha), cp.empty_like(coupler.z0)
    coupler.coarse_roughness(alpha, z0)
    return z0.get(), coupler.bathymetry.wet.get(), {n: p.get() for n, (_k, p) in coupler.history_planes().items()}


def _under(ground, start, plane, factor=2):
    rows = (start[1] - 1 + np.arange(ground.shape[0]) // RATIO) // factor
    columns = (start[0] - 1 + np.arange(ground.shape[1]) // RATIO) // factor
    return plane[np.ix_(rows, columns)]


@pytest.mark.gpu
@pytest.mark.parametrize("parent", ["whole", "windows"])
def test_a_nest_reads_the_sea_it_lies_over_and_follows_a_move(tmp_path, parent):
    pytest.importorskip("cupy")
    from gpuwm.core.nest import NestCoupler
    from gpuwm.ocean import windows

    sea, d01, d02, ground = _tree(tmp_path / "sea", parent=parent)
    assert isinstance(windows.ocean_under(d02.state), windows.ParentSea)
    edge = SimpleNamespace(child_node=d02)
    NestCoupler._join_sea(edge)
    rough_sea = {}
    for step in range(1, 7):
        if step == 4:
            d02.cfg.i_parent_start, d02.cfg.j_parent_start = 30, 20
            NestCoupler._join_sea(edge)
        start = d02.cfg.i_parent_start, d02.cfg.j_parent_start
        _step_outer(sea, d01, step)
        NestCoupler._join_sea(edge, stepped=True)
        z0, wet, rows = _coarse(d01)
        weather = _weather(ground, step)
        sea_here = (weather["xland"] >= 1.5) & (weather["xice"] <= 0.01) & (_under(ground, start, wet) > 0.5)
        want = np.where(sea_here, _under(ground, start, z0), np.float32(0.0)).astype(np.float32)
        for _ in range(2):      # the nest's steps until the parent's next
            znt, rough = _step(d02.state.physics, weather, step)
            assert rough.tobytes() == want.tobytes()
            assert znt.tobytes() == np.where(want > 0.0, want, weather["znt"]).tobytes()
        rough_sea[step] = bool(np.any(want))
        shown = d02.state.physics.ocean.history_fields()
        assert set(shown) == set(rows)
        for name, plane in rows.items():
            mask = np.ones(ground.shape, bool) if name in ("OCEAN_ELEVATION", "OCEAN_WET") else (
                (weather["xland"] >= 1.5) & (_under(ground, start, wet) > 0.5))
            assert shown[name].get().tobytes() == np.where(
                mask, _under(ground, start, plane), np.float32(0.0)).astype(np.float32).tobytes(), name
    # The sea is calm until its first own step, every second one of the atmosphere; then before and after the move.
    assert rough_sea[3] and rough_sea[4] and rough_sea[6], rough_sea


@pytest.mark.gpu
def test_the_windows_of_a_nest_and_a_nest_in_the_nest_read_the_same_cells(tmp_path):
    pytest.importorskip("cupy")
    from gpuwm.core.nest import NestCoupler
    from gpuwm.core.wind_windows import Place
    from gpuwm.ocean import windows
    from tilestream.spec import plan_tiles

    sea, d01, d02, ground = _tree(tmp_path / "sea")
    cfg = _cfg(sea, nx=24, ny=20, grid_id=3, nested=True)
    inner = SimpleNamespace(shape=(20, 24), water=ground.water[12:22][:, 9:21].repeat(2, 0).repeat(2, 1))
    d03 = Node(cfg, _nest_driver(cfg, inner), d02, (10, 13), 2)
    for node in (d02, d03):
        NestCoupler._join_sea(SimpleNamespace(child_node=node))
    for step in range(1, 5):        # until the waves have made the sea rough
        _step_outer(sea, d01, step)
        for node in (d02, d03):
            NestCoupler._join_sea(SimpleNamespace(child_node=node), stepped=True)
    weather = _weather(ground, 1)
    weather["xice"][:] = 0.0
    znt, rough = _step(d02.state.physics, weather, 1)
    below = d02.state.physics.ocean.domain
    for spec in plan_tiles(NEST[1], NEST[0], 18, 15, 4, False):
        place = Place.window(spec)
        window = slice(place.cj0, place.cj0 + place.cny), slice(place.ci0, place.ci0 + place.cnx)
        part = SimpleNamespace(fields=_fields(weather, window))
        part.ocean = windows.OceanPart(below, part.fields)
        part.ocean.stand(place)
        mine = _step(part, weather, 1, window)
        assert mine[0].tobytes() == np.ascontiguousarray(znt[window]).tobytes()
        assert mine[1].tobytes() == np.ascontiguousarray(rough[window]).tobytes()
    whole = {name: plane.get() for name, plane in d02.state.physics.ocean.history_fields().items()}
    rows = {name.removeprefix("sea/"): plane for name, plane in below.frame_rows(weather["xland"]).items()}
    assert {name: plane.tobytes() for name, plane in whole.items()} == {name: plane.tobytes() for name, plane in rows.items()}
    # The nest in the nest: the same sea cells under the same ground.
    small = {name: plane[12:22][:, 9:21].repeat(2, 0).repeat(2, 1) for name, plane in weather.items()}
    _znt, finer = _step(d03.state.physics, small, 1)
    assert finer.tobytes() == np.ascontiguousarray(rough[12:22][:, 9:21].repeat(2, 0).repeat(2, 1)).tobytes()
    assert np.any(finer)


@pytest.mark.gpu
def test_the_outer_domain_keeps_its_words_under_a_nest(tmp_path):
    pytest.importorskip("cupy")
    from gpuwm.core.nest import NestCoupler

    kept = []
    for nested in (False, True):
        sea, d01, d02, ground = _tree(tmp_path / str(nested))
        for step in range(1, 5):
            _step_outer(sea, d01, step)
            if nested:
                NestCoupler._join_sea(SimpleNamespace(child_node=d02), stepped=True)
                _step(d02.state.physics, _weather(ground, step), step)
                d02.state.physics.ocean.history_fields()
        kept.append({name: plane.tobytes() for name, plane in _saved(d01.state.physics.ocean)[1].items()})
    assert kept[0] == kept[1]


@pytest.mark.gpu
def test_a_nest_has_an_ocean_of_its_own_where_one_is_prepared_for_its_grid(tmp_path, capsys):
    pytest.importorskip("cupy")
    from gpuwm.core.nest import NestCoupler
    from gpuwm.ocean import windows
    from gpuwm.ocean.coupling import DeviceCoupler

    outer = _sea(tmp_path / "outer")
    d01 = Node(_cfg(outer), _whole(outer, _cfg(outer), _fields(_weather(outer, 0))))
    fine = _sea(tmp_path / "fine", dx=1000.0, shape=NEST, corner=(30.3, -79.5))
    own = _whole(fine, _cfg(fine, grid_id=2, nested=True), _fields(_weather(fine, 0)))
    assert isinstance(own.ocean, DeviceCoupler)
    assert "d02 runs over an ocean of its own" in capsys.readouterr().err
    # The same size at another place is not this nest's sea; its own table names it, so nothing is taken in its stead.
    there = _sea(tmp_path / "there", dx=1000.0, shape=NEST, corner=(31.0, -79.5))
    fine.config = there.config
    cfg = _cfg(fine, grid_id=2, nested=True)
    lost = Node(cfg, _whole(fine, cfg, _fields(_weather(fine, 0))), d01, (10, 10), RATIO)
    assert isinstance(lost.state.physics.ocean.domain, windows.ParentSea)
    with pytest.raises(ValueError, match="prepared for another grid than this nest's"):
        NestCoupler._join_sea(SimpleNamespace(child_node=lost))
