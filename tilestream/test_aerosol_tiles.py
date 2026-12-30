"""The monthly aerosol of the cumulus scheme (aercu_opt = 1 and 2) in tiles against the same domain whole."""
import numpy as np
import pytest

from tilestream import test_same_words as words

pytestmark = pytest.mark.gpu

AEROSOL = dict(words.NOAH, mp_physics=40, cu_physics=11, cudt_minutes=0.0)
CASES = {
    "clouds of the cumulus scheme": (dict(AEROSOL, aercu_opt=1), None),
    "clouds and drops": (dict(AEROSOL, aercu_opt=2), None),
}


def _maps(raw, _source_directory):
    """What the reader of the climatology gives for these places: every column has its own aerosol, every month too."""
    latitude, longitude = (np.asarray(raw[name], np.float64) for name in ("XLAT", "XLONG"))
    month, level = np.arange(12)[:, None, None, None], np.arange(30)[:, None, None]
    place = 1.0 + 0.4 * np.sin(np.radians(17.0 * latitude)) * np.cos(np.radians(11.0 * longitude))
    pressure = (300.0 + 101000.0 * (level + 1) / 30.0) * (1.0 + 0.01 * place) * (1.0 + 0.0005 * month)
    # Four sizes of dust, sea salt, sulfate, two of soot and two of organic carbon near the ground, less with height.
    kind = np.array([0.1, 0.2, 0.3, 0.2, 2.0, 1.0, 0.02, 0.05, 0.2, 0.5])[:, None, None, None, None]
    concentration = kind * place * (1.0 + 0.1 * month) * ((level + 1) / 30.0) ** 2
    return {**raw, "AEROPCU": pressure.astype(np.float32), "AEROMCU": concentration.astype(np.float32),
            "AEROSOL_FORCING_RECEIPT": dict(source="made for this test")}


@pytest.fixture(autouse=True)
def _reader(monkeypatch):
    from gpuwm.core import cumulus_aerosol

    monkeypatch.setattr(cumulus_aerosol, "load_native_monthly_aerosol", _maps)


@words._passes(CASES)
def test_tiles_give_the_words_of_the_whole_domain(case, mode, monkeypatch):
    options, environment = CASES[case]
    words._switches(monkeypatch, environment, mode)
    monkeypatch.setenv("GPUWM_TILES_KEPT", "stop")
    want, got = words.both_ways(monkeypatch, options)
    aerosol = want["state/aerocu"]
    assert float(np.ptp(aerosol[5, 0])) > 0.1 * float(aerosol[5, 0].mean()) > 0.0      # it differs from place to place
    assert not words.differing(want, got)


@pytest.mark.parametrize("stop", [3])
@words._passes(CASES, ["clouds and drops"])
def test_a_run_in_tiles_goes_on_where_another_one_stopped(case, mode, stop, monkeypatch):
    options, environment = CASES[case]
    words._switches(monkeypatch, environment, mode)
    frames = []
    want, got = words.both_ways(monkeypatch, options, stop=stop, frames=frames)
    assert not words.differing(want, got)
    assert not words.differing(*frames)


@words._passes(CASES)
def test_two_halves_give_the_words_of_the_whole_domain(case, mode, monkeypatch):
    """What two cards do: each half has its own columns' maps, rim included."""
    import cupy as cp

    from gpuwm.core import streaming
    from gpuwm.core.dycore import step

    options, environment = CASES[case]
    words._switches(monkeypatch, environment, mode)
    cfg = words._config(options)
    whole = words._build(cfg, None, None)
    streaming.prime_lazy_carriers(whole, cfg)
    for _ in range(words.STEPS):
        step(whole, cfg)
    want = {name: words._numpy(value) for name, value in streaming.streamed_store_inventory()(whole).items()}
    del whole
    cp.get_default_memory_pool().free_all_blocks()
    split, store = words._in_halves(words._build(cfg, None, None), cfg)
    try:
        for _ in range(words.STEPS):
            split(None, cfg)
        split.tiled_run.drain()
        assert words.differing(want, {name: words._numpy(value) for name, value in store.items()}) == []
    finally:
        split.tiled_run.close()


def test_a_checkpoint_in_tiles_names_the_maps_of_the_whole_domain(monkeypatch):
    """A run in tiles goes on whole and the other way round: both state the setup alike, not the last window's."""
    from gpuwm.core import streaming
    from gpuwm.core.dycore import step
    from gpuwm.io import restart
    from tilestream import checkpoint, restart_stream

    options, environment = CASES["clouds and drops"]
    words._switches(monkeypatch, environment, "fast")
    cfg = words._config(options)
    whole = words._build(cfg, None, None)
    streaming.prime_lazy_carriers(whole, cfg)
    step(whole, cfg)
    want = restart.setup_fingerprint(whole)
    state = words._build(cfg, None, None)
    captured = checkpoint.DomainSetup.capture(state, cfg)
    tiled = words._in_tiles(state, cfg)
    tiled(state, cfg)
    tiled._run.drain()
    with restart_stream.domain_header_view(tiled.restart_setup(), tiled._run.tiles[0]) as view:
        assert restart.setup_fingerprint(view) == want
    assert restart.setup_fingerprint(captured) == want
