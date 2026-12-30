"""A coupled ocean under a domain that runs in windows: the words of the whole domain."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

SHAPE, STEPS, DT = (46, 63), 7, 20.0


def _sea(folder, *, factor=2, solvers=("waves", "surge"), feedback=True, dx=3000.0, shape=SHAPE, corner=(30.0, -80.0)):
    """A prepared sea on a turned grid, and what the atmosphere over it knows of the ground."""
    from tilestream.suite_gate import write_sea

    ny, nx = shape
    y, x = np.mgrid[:ny, :nx].astype(np.float64)
    turn = 0.2 + x / 900.0
    latitude, longitude = corner[0] + dx * y / 111195.0, corner[1] + dx * x / 95000.0
    water = np.sin(x / 9.0) + np.cos(y / 6.0) > -0.6
    config = write_sea(folder, latitude=latitude, longitude=longitude, water=water, dx=dx, cosalpha=np.cos(turn),
                       sinalpha=np.sin(turn), coarsening=factor, solvers=solvers, feedback=feedback, interval=2 * DT)
    return SimpleNamespace(
        config=config, latitude=latitude, longitude=longitude, water=water, shape=shape,
        geometry=SimpleNamespace(wind_rotation=lambda stagger=0: (np.sin(turn), np.cos(turn))),
        state=SimpleNamespace(msft=np.float32(1.0 + 0.02 * np.cos(y / 11.0)), ht=np.zeros(shape, np.float32)))


def _cfg(sea, **more):
    from gpuwm.config import RunConfig

    ny, nx = sea.shape
    return RunConfig(**{**dict(nx=nx, ny=ny, nz=10, dx=3000.0, dy=3000.0, ztop=16000.0, dt=DT, run_seconds=3600.0,
                               output_interval_s=6 * DT, sf_sfclay_physics=1, ocean_config=sea.config), **more})


def _whole(sea, cfg, fields):
    from gpuwm.ocean.door import attach_atmosphere
    import cupy as cp

    driver = SimpleNamespace(fields=fields, hydro_parent_geometry=sea.geometry)
    attach_atmosphere(driver, cfg, latitude=sea.latitude, longitude=sea.longitude,
                      state=SimpleNamespace(msft=cp.asarray(sea.state.msft), ht=cp.asarray(sea.state.ht)))
    return driver


def _weather(sea, step):
    """The surface of the atmosphere before a step, as host planes."""
    rng = np.random.default_rng(step)
    ny, nx = sea.shape
    noise = lambda size: (size * rng.standard_normal((ny, nx))).astype(np.float32)
    f32 = lambda plane: np.asarray(plane, np.float32)
    ice = np.zeros((ny, nx), np.float32)
    ice[:, : 4 + step] = 0.4                                            # an edge of ice that grows
    land = np.where(sea.water, 2.0, 1.0)
    land[10 : 12 + step, 20:23] = 1.0                                   # and water that turns to land ice
    return dict(u10=f32(18.0) + noise(3.0), v10=f32(-6.0) + noise(3.0), psfc=f32(99000.0) + noise(200.0),
                ust=np.abs(f32(0.7) + noise(0.1)), t=f32(290.0) + noise(1.0), qv=np.abs(f32(0.01) + noise(0.001)),
                xland=f32(land), xice=ice, znt=np.abs(f32(1e-3) + noise(2e-4)))


def _fields(weather, window=None):
    import cupy as cp

    rows, columns = window or (slice(None), slice(None))
    return {name: cp.asarray(np.ascontiguousarray(plane[rows][:, columns])) for name, plane in weather.items()}


def _step(driver, weather, step, window=None):
    """The two places where a step meets the ocean. Returns the roughness the surface layer goes on with."""
    now = _fields(weather, window)
    for name, plane in now.items():
        driver.fields[name][...] = plane
    f = driver.fields
    driver.ocean.surface_roughness(f["znt"], f["ust"], ice=f["xice"])
    rough = f["znt"].get(), driver.ocean.feedback_z0
    rough = rough[0], None if rough[1] is None else rough[1].get()
    driver.ocean.atmosphere_step(f, dict(p_interface=f["psfc"][None], temperature=f["t"][None], qv=f["qv"][None]),
                                 (step - 1) * DT, DT)
    return rough


def _saved(ocean):
    from gpuwm.ocean.checkpoint import snapshot
    kept = snapshot(ocean)
    return kept["metadata"], {name: value.get() for name, value in kept["arrays"].items()}


def _same(one, other):
    assert set(one) == set(other)
    return [name for name in one if np.asarray(one[name]).tobytes() != np.asarray(other[name]).tobytes()]


@pytest.mark.gpu
@pytest.mark.parametrize("factor, solvers, feedback", [
    (2, ("waves", "surge"), True), (1, ("waves",), True), (3, ("waves",), True), (2, ("surge",), False)])
def test_windows_give_the_ocean_of_the_whole_domain(tmp_path, factor, solvers, feedback):
    pytest.importorskip("cupy")
    from gpuwm.core.wind_windows import Place
    from gpuwm.ocean import windows
    from tilestream.spec import plan_tiles

    sea = _sea(tmp_path / "sea", factor=factor, solvers=solvers, feedback=feedback)
    cfg = _cfg(sea)
    ny, nx = sea.shape
    whole = _whole(sea, cfg, _fields(_weather(sea, 0)))
    joined = windows.domain_of(_whole(sea, cfg, _fields(_weather(sea, 0))))
    specs = plan_tiles(nx, ny, 32, 23, 5, False)
    assert len(specs) == 4
    parts = []
    for spec in specs:
        place = Place.window(spec)
        window = slice(place.cj0, place.cj0 + place.cny), slice(place.ci0, place.ci0 + place.cnx)
        driver = SimpleNamespace(fields=_fields(_weather(sea, 0), window))
        driver.ocean = windows.OceanPart(joined, driver.fields)
        parts.append((driver, place, window))
    for step in range(1, STEPS + 1):
        if step == 5:       # a stop: the windows go on from the whole run's checkpoint, and it from theirs
            theirs, ours = joined.checkpoint(), _saved(whole.ocean)
            joined.restore(*ours, xland=_weather(sea, 4)["xland"])
            from gpuwm.ocean.checkpoint import restore
            import cupy as cp
            restore(whole.ocean, *theirs, cp.asarray)
        weather = _weather(sea, step)
        rough = _step(whole, weather, step)
        for driver, place, window in parts:
            driver.ocean.stand(place)
            for one, other in zip(rough, _step(driver, weather, step, window)):
                assert (one is None) == (other is None)
                if one is not None:
                    assert np.ascontiguousarray(one[window]).tobytes() == other.tobytes(), (step, place.key)
        joined.step()
        want, got = _saved(whole.ocean), joined.checkpoint()
        assert want[0] == got[0]
        assert _same(want[1], got[1]) == [], step
    rows = whole.ocean.history_fields()
    shown = {name.removeprefix("sea/"): plane for name, plane in joined.frame_rows(_weather(sea, STEPS)["xland"]).items()}
    assert _same({name: plane.get() for name, plane in rows.items()}, shown) == []
    for name in ("OCEAN_HS",) * ("waves" in solvers) + ("OCEAN_ETA",) * ("surge" in solvers):
        assert np.any(shown[name]), name


@pytest.mark.gpu
@pytest.mark.parametrize("suite", ["sea", "sea-surge", "sea-surge-only", "sea-myj"])
def test_a_domain_over_an_ocean_has_the_same_words_in_windows(monkeypatch, suite):
    pytest.importorskip("cupy")
    # Fast, as a forecast runs: in strict numerics the gate's made-up start takes Noah's skin past the 355 K of RRTMGP.
    monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    from tilestream import suite_gate
    row = suite_gate.run_forced(suite)
    assert row["windows"] == 4
    assert row["equal"], row["differing"]


@pytest.mark.gpu
@pytest.mark.parametrize("factor, solvers", [(1, ("waves", "surge")), (2, ("waves",)), (3, ("surge",))])
def test_the_ocean_holds_no_more_than_the_plan_counts(tmp_path, factor, solvers):
    cp = pytest.importorskip("cupy")
    from gpuwm.ocean import windows

    sea = _sea(tmp_path / "sea", factor=factor, solvers=solvers)
    cfg, pool = _cfg(sea), cp.get_default_memory_pool()
    driver = _whole(sea, cfg, _fields(_weather(sea, 0)))        # what the libraries keep for good is there now
    del driver
    pool.free_all_blocks()
    fields = _fields(_weather(sea, 0))
    before = pool.used_bytes()
    driver = _whole(sea, cfg, fields)
    _step(driver, _weather(sea, 1), 1)
    windows.domain_of(driver)       # and the planes the windows give into
    held = pool.used_bytes() - before
    assert held <= windows.card_bytes(cfg) <= 3 * held


@pytest.mark.gpu
def test_a_step_that_misses_a_part_stops(tmp_path):
    pytest.importorskip("cupy")
    from gpuwm.core.wind_windows import Place
    from gpuwm.ocean import windows

    sea = _sea(tmp_path / "sea")
    joined = windows.domain_of(_whole(sea, _cfg(sea), _fields(_weather(sea, 0))))
    ny, nx = sea.shape
    driver = SimpleNamespace(fields=_fields(_weather(sea, 0), (slice(0, 20), slice(None))))
    driver.ocean = windows.OceanPart(joined, driver.fields, Place.rows(0, 20, nx))
    _step(driver, _weather(sea, 1), 1, (slice(0, 20), slice(None)))
    with pytest.raises(RuntimeError, match="1260 of the domain's 2898 columns"):
        joined.step()
