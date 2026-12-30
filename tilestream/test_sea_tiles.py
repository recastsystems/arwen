"""Sea temperature and ice that follow their records (sst_update = 1), in parts against the same domain whole."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json

import numpy as np
import pytest

from tilestream import test_same_words as words

pytestmark = pytest.mark.gpu

START = datetime(2011, 4, 27, 18, tzinfo=timezone.utc)
#: The start's record and two more within the six steps of 15 s.
RECORDS = (0, 30, 60)
RUC = dict(words.NOAH, sf_surface_physics=3, num_soil_layers=9, sf_sfclay_physics=5, bl_pbl_physics=5)
#: name: (settings, switches of fast numerics); None: strict numerics too.
CASES = {
    "Noah": (dict(words.NOAH, fractional_seaice=0), None),
    "Noah, shares of ice": (dict(words.NOAH, fractional_seaice=1), None),
    "Noah-MP": (dict(words.NOAHMP, fractional_seaice=1), None),
    "MYNN and RUC": (dict(RUC, fractional_seaice=1), None),
    "MYNN and RUC, aerosol-aware Thompson": (dict(RUC, fractional_seaice=1, mp_physics=28), None),
    "MYNN and RUC, sun-angle albedo": (dict(RUC, fractional_seaice=1, alb_sol=1), None),
    "SSiB": (dict(words.CASES["SSiB"][0]), None),
}


def _sea(cfg):
    """Land in the west, a lake in the south-east corner, ice in the north; no two columns of the sea alike."""
    ny, nx = cfg.ny, cfg.nx
    water = np.ones((ny, nx), np.float32)
    water[:, :nx // 4] = 0
    lake = np.zeros_like(water)
    lake[4:12, nx - 16:nx - 6] = 1
    rng = np.random.default_rng(90)
    temperature = [np.where(water > 0, rng.uniform(272.0, 300.0, water.shape), np.nan).astype("<f4")
                   for _ in RECORDS]
    ice = []
    for edge, part in ((12, 0.75), (24, 0.4), (6, 0.6)):   # over new rows, thinner; then it leaves most of them
        share = np.zeros_like(water)
        share[ny - edge:] = 1.0 if not cfg.fractional_seaice else part
        ice.append(np.where(water > 0, share * (lake < 0.5), np.nan).astype("<f4"))
    return water, lake, temperature, ice


def _settings(folder, options):
    """The run's settings with a manifest of :func:`_sea` behind them."""
    from dataclasses import replace

    from tilestream import harness

    cfg = words._config(options)
    water, lake, temperature, ice = _sea(cfg)
    at = harness.make_geography(cfg)
    folder.mkdir()

    def plane(name, value):
        data = value.astype("<f4").tobytes()
        (folder / name).write_bytes(data)
        return dict(filename=name, sha256=hashlib.sha256(data).hexdigest())

    records = [dict(target=target, mask="water", valid_time=(START + timedelta(seconds=second)).isoformat(),
                    interval_seconds=60, **plane(f"{target.lower()}-{k}.f32", planes[k]))
               for k, second in enumerate(RECORDS) for target, planes in (("SST", temperature), ("SEAICE", ice))]
    coordinates = np.asarray(at.lat, "<f4").tobytes() + np.asarray(at.lon, "<f4").tobytes()
    (folder / "manifest.json").write_text(json.dumps(dict(
        schema="gpuwm-surface-analysis-v1", time_policy="hold-latest-no-lookahead", shape=[cfg.ny, cfg.nx],
        surface_categories=dict(water=17, ice=15), records=records, water=plane("water.f32", water),
        lake=plane("lake.f32", lake), coordinates_sha256=hashlib.sha256(coordinates).hexdigest())))
    given = dict(options, sst_update=1, surface_analysis=str(folder / "manifest.json"))
    assert replace(words._config(given), sst_update=0, surface_analysis="") == cfg

    def place(cfg):
        return dict(physics=dict(landmask=1.0 - water * (ice[0] == 0), xice=np.nan_to_num(ice[0]),
                                 sst=np.where(water > 0, temperature[0], 285.0).astype(np.float32),
                                 tsk=np.where(water > 0, temperature[0], 290.0).astype(np.float32)))
    return given, place


def _the_sea_moved(want, options):
    """The last record stands in the open sea, and the ice that left is water."""
    water, lake, temperature, ice = _sea(words._config(options))
    open_sea = (water > 0) & (ice[-1] == 0)
    np.testing.assert_array_equal(want["fields/sst"][open_sea], temperature[-1][open_sea])
    left = open_sea & (lake < 0.5) & (ice[0] > 0)
    assert left.any() and not want["fields/xice"][left].any() and (want["fields/xland"][left] == 2.0).all()


@words._passes(CASES)
def test_tiles_give_the_words_of_the_whole_domain(case, mode, tmp_path, monkeypatch):
    options, environment = CASES[case]
    words._switches(monkeypatch, environment, mode)
    monkeypatch.setenv("GPUWM_TILES_KEPT", "stop")
    given, place = _settings(tmp_path / "surface", options)
    want, got = words.both_ways(monkeypatch, given, place)
    _the_sea_moved(want, options)
    assert words.differing(want, got) == []


@pytest.mark.parametrize("stop", [2, 3])
@words._passes(CASES, ["Noah, shares of ice", "MYNN and RUC"])
def test_a_run_in_tiles_goes_on_where_another_one_stopped(case, mode, stop, tmp_path, monkeypatch):
    """At a record's time (step 2) and between two of them; the frame it writes is the whole domain's too."""
    options, environment = CASES[case]
    words._switches(monkeypatch, environment, mode)
    given, place = _settings(tmp_path / "surface", options)
    frames = []
    want, got = words.both_ways(monkeypatch, given, place, stop=stop, frames=frames)
    _the_sea_moved(want, options)
    assert words.differing(want, got) == []
    assert words.differing(*frames) == []


@words._passes(CASES, ["Noah, shares of ice", "MYNN and RUC", "MYNN and RUC, aerosol-aware Thompson"])
def test_two_halves_give_the_words_of_the_whole_domain(case, mode, tmp_path, monkeypatch):
    import cupy as cp

    from gpuwm.core import streaming
    from gpuwm.core.dycore import step

    options, environment = CASES[case]
    words._switches(monkeypatch, environment, mode)
    given, place = _settings(tmp_path / "surface", options)
    cfg = words._config(given)
    whole = words._build(cfg, place, None)
    streaming.prime_lazy_carriers(whole, cfg)
    for _ in range(words.STEPS):
        step(whole, cfg)
    want = {name: words._numpy(value) for name, value in streaming.streamed_store_inventory()(whole).items()}
    _the_sea_moved(want, options)
    del whole
    cp.get_default_memory_pool().free_all_blocks()
    split, store = words._in_halves(words._build(cfg, place, None), cfg)
    try:
        for _ in range(words.STEPS):
            split(None, cfg)
        split.tiled_run.drain()
        assert words.differing(want, {name: words._numpy(value) for name, value in store.items()}) == []
    finally:
        split.tiled_run.close()


def test_a_domain_that_comes_up_in_rows_binds_the_records_of_the_whole(tmp_path, monkeypatch):
    """What a run whose arrays never stand on the card at once does: slab by slab, then in tiles."""
    from types import SimpleNamespace

    import cupy as cp

    from gpuwm.core import sea_windows
    from gpuwm.core.wind_windows import Place
    from tilestream import harness

    options, _ = CASES["Noah, shares of ice"]
    words._switches(monkeypatch, None)
    given, place = _settings(tmp_path / "surface", options)
    cfg = words._config(given)
    whole = words._build(cfg, place, None)
    at = whole.physics.surface_analysis
    sea = sea_windows.DomainSea.in_slabs(cfg)
    ground = harness.make_geography(cfg)
    slabs = []
    for first, rows in ((0, 30), (30, 30), (60, cfg.ny - 60)):
        fields = {name: value[..., first:first + rows, :].copy() for name, value in whole.physics.fields.items()
                  if getattr(value, "shape", ())[-2:] == (cfg.ny, cfg.nx)}
        driver = SimpleNamespace(fields=fields)
        if first:                                # nothing is known before the last slab is there
            with pytest.raises(RuntimeError, match="before every slab"):
                sea.due(0.0)
        with sea_windows.within(sea, Place.rows(first, rows, cfg.nx)):
            sea_windows.bind_part(driver, cfg, START, ground.lat[first:first + rows],
                                  ground.lon[first:first + rows])
        slabs.append((slice(first, first + rows), driver))
    assert slabs[0][1].surface_analysis.sha256 == at.sha256
    for elapsed in (0.0, 15.0, 30.0, 45.0, 60.0):
        at.advance(whole.physics.fields, elapsed)
        for _, driver in slabs:
            driver.surface_analysis.advance(driver.fields, elapsed)
    for rows, driver in slabs:
        for name, value in driver.fields.items():
            assert cp.asnumpy(value).tobytes() == cp.asnumpy(whole.physics.fields[name][..., rows, :]).tobytes(), name



@words._passes(CASES, ["Noah, shares of ice", "MYNN and RUC"])
def test_a_checkpoint_states_the_records_its_fields_hold(case, mode, tmp_path, monkeypatch):
    """Between two records: a whole run goes on with the words of the one that never stopped.

    It loaded the record that stood a second time, over water the land model had fitted to its share of ice.
    """
    from gpuwm.core import streaming
    from gpuwm.core.dycore import step
    from gpuwm.io import restart

    options, environment = CASES[case]
    words._switches(monkeypatch, environment, mode)
    given, place = _settings(tmp_path / "surface", options)
    cfg = words._config(given)
    take = streaming.streamed_store_inventory()
    whole = words._build(cfg, place, None)
    streaming.prime_lazy_carriers(whole, cfg)
    for _ in range(3):
        step(whole, cfg)
    file = restart.write_restart(tmp_path / "between.gpuwmrst", whole, cfg)
    second = (START + timedelta(seconds=RECORDS[1])).isoformat()
    assert restart.read_restart_header(file)["driver"]["surface_analysis_held"] == {"SEAICE water": second, "SST water": second}
    again = words._build(cfg, place, None)
    streaming.prime_lazy_carriers(again, cfg)
    restart.restore_restart(file, again, cfg)
    for _ in range(words.STEPS - 3):
        step(whole, cfg)
        step(again, cfg)
    want, got = ({name: words._numpy(value) for name, value in take(state).items()} for state in (whole, again))
    _the_sea_moved(want, options)
    assert words.differing(want, got) == []
