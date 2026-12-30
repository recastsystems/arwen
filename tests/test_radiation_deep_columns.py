"""The radiation of a column too deep for the paired kernels.

Both paired kernels sit in one compiled unit and keep their columns in block
memory: 256 bytes a layer and 96 more for the shortwave one, 48 KiB in all.
The compiler refuses the unit at 192 layers, so a run of 200 levels stopped
at its first radiation call.
"""
from types import SimpleNamespace

import pytest

from gpuwm.core import rrtmg_fast, rrtmgp as r

#: Layers above a 50 hPa top: 13 longwave, one shortwave.
TOP = 5000.0


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.delenv("GPUWM_RRTMGP_COLUMN_CHUNK", raising=False)
    monkeypatch.setattr(rrtmg_fast, "enabled", lambda **kw: True)


def test_the_bound_is_the_block_memory():
    assert 256 * 191 + 96 <= 48 * 1024 < 256 * 192 + 96
    assert r.paired_solver_fits(191) and not r.paired_solver_fits(192)


def test_each_wave_counts_its_own_layers(fast):
    assert r.rrtmgp_above_model_layer_counts(TOP) == (13, 1)
    assert r.paired_radiation(178, TOP) and not r.paired_radiation(179, TOP)
    assert r.paired_radiation(190, TOP, longwave=False)
    assert not r.paired_radiation(191, TOP, longwave=False)


def test_without_the_fast_form_nothing_is_paired(monkeypatch):
    monkeypatch.setattr(rrtmg_fast, "enabled", lambda **kw: False)
    assert not r.paired_radiation(49, TOP)


def test_every_solve_outside_the_pair_returns_to_the_default_width():
    auto = SimpleNamespace(column_chunk=r.FUSED_FAST_COLUMN_CHUNK, _automatic_fast_chunk=True)
    assert r._ordinary_column_chunk(auto, 192) == r.DEFAULT_COLUMN_CHUNK
    # A shallower one too, unless its plan has a width (tests/test_chem_radiation_width.py).
    assert r._ordinary_column_chunk(auto, 191) == r.DEFAULT_COLUMN_CHUNK
    asked = SimpleNamespace(column_chunk=4000)
    assert r._ordinary_column_chunk(asked, 192) == 4000


@pytest.fixture
def adapter(fast, monkeypatch):
    """The real adapter without a card: NumPy holds its arrays."""
    import sys
    from datetime import datetime
    import numpy as np
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        asarray=np.asarray, ascontiguousarray=np.ascontiguousarray, asnumpy=np.asarray, ndarray=np.ndarray))
    monkeypatch.setattr(r, "_top_ladder_device", lambda: None)
    grid = np.zeros((200, 200), "f4")
    return lambda **own: r.RRTMGPRadiation(datetime(2023, 3, 31, 22), grid, grid, **own)


def _window(whole):
    """The adapter a window, or a slab on another card, is given."""
    import numpy as np
    from gpuwm.core.streaming import _tile_scheme
    grid = np.zeros((200, 136), "f4")
    return _tile_scheme(whole, grid, grid)


def _widths(engine, nz):
    """Columns at a time, longwave and shortwave, as the call chooses them."""
    return tuple(r._index_safe_chunk(
        engine, r._fused_column_chunk(engine) if r.paired_solver_fits(layers)
        else r._ordinary_column_chunk(engine, layers), layers, 256)
        for layers in (nz + up for up in r.rrtmgp_above_model_layer_counts(TOP)))


@pytest.mark.parametrize("nz,ordinary", ((64, ()), (128, ()), (178, ()), (179, (0,)), (192, (0, 1)), (300, (0, 1))))
def test_a_window_takes_no_more_columns_at_once_than_the_whole_nest(adapter, nz, ordinary):
    """The ordinary solver keeps every g-point of its columns: 27,200 columns of 300 levels would be 94 GiB."""
    from gpuwm.core.prepared_tile_memory import standalone_rte_storage_bytes
    whole = adapter()
    window = _window(whole)
    assert window.latitude_deg.shape == (200, 136)
    assert _widths(whole, nz) == _widths(window, nz) == _widths(_window(window), nz)
    for wave, width in enumerate(_widths(window, nz)):
        assert (width == r.DEFAULT_COLUMN_CHUNK) == (wave in ordinary)
    if ordinary == (0, 1):
        held, charged = (sum(standalone_rte_storage_bytes(nz, 200 * 136, width, TOP).values())
                         for width in (max(_widths(window, nz)), r.DEFAULT_COLUMN_CHUNK))
        assert held == charged < 12 * 2**30


@pytest.fixture
def card(monkeypatch):
    """A card that can still give so many bytes."""
    from gpuwm.core import rrtm_lw, rrtmg_sw
    room = SimpleNamespace(bytes=0, asked=0, capturing=False)

    def give(cp=None, scratch=None):
        room.asked += 1
        return room.bytes
    monkeypatch.setattr(rrtmg_sw, "sw_batch_free_device_bytes", give)
    monkeypatch.setattr(rrtm_lw, "_stream_is_capturing", lambda cp: room.capturing)
    return room


@pytest.mark.parametrize("gib", (0.1, 0.5, 1, 2, 4, 8, 12))
@pytest.mark.parametrize("nz", (179, 192, 300, 320))
def test_a_piece_of_a_deep_window_fits_what_the_card_can_give(adapter, card, nz, gib):
    window = _window(adapter())
    card.bytes = int(gib * 2**30)
    for up, gpoints in zip(r.rrtmgp_above_model_layer_counts(TOP), (256, 224)):
        layers = nz + up
        if r.paired_solver_fits(layers):
            continue
        width = r._fitting_ordinary_chunk(window, r._ordinary_column_chunk(window, layers), layers, gpoints)
        need = width * r.ordinary_piece_bytes_per_column(layers, gpoints)
        assert 64 <= width <= r.DEFAULT_COLUMN_CHUNK
        assert width == 64 or need <= card.bytes / 2
        # No smaller than it must be: one quantum more would not fit, or the width is the full one.
        assert width == r.DEFAULT_COLUMN_CHUNK or need / width * (width + 64) > card.bytes / 2


def test_only_the_automatic_width_of_a_deep_column_is_cut(adapter, card, monkeypatch):
    whole = adapter()
    for nz in (64, 128, 178):           # the paired kernels keep no cubes
        assert r._fitting_ordinary_chunk(whole, r.FUSED_FAST_COLUMN_CHUNK, nz + 13, 256) == r.FUSED_FAST_COLUMN_CHUNK
        assert r._fitting_ordinary_chunk(whole, r.DEFAULT_COLUMN_CHUNK, nz + 13, 256) == r.DEFAULT_COLUMN_CHUNK
    assert r._fitting_ordinary_chunk(adapter(column_chunk=4000), 4000, 313, 256) == 4000
    card.capturing = True
    assert r._fitting_ordinary_chunk(whole, r.DEFAULT_COLUMN_CHUNK, 313, 256) == r.DEFAULT_COLUMN_CHUNK
    card.capturing = False
    with monkeypatch.context() as m:
        m.setenv("GPUWM_RRTMGP_COLUMN_CHUNK", "3125")
        assert r._fitting_ordinary_chunk(whole, r.DEFAULT_COLUMN_CHUNK, 313, 256) == r.DEFAULT_COLUMN_CHUNK
    assert card.asked == 0
    card.bytes = None                   # a card that cannot be asked
    assert r._fitting_ordinary_chunk(whole, r.DEFAULT_COLUMN_CHUNK, 313, 256) == r.DEFAULT_COLUMN_CHUNK
    card.bytes = 2**30
    assert r._fitting_ordinary_chunk(whole, r.DEFAULT_COLUMN_CHUNK, 313, 256) < 1024


def test_a_width_the_user_asked_for_stays_his_in_a_window(adapter, monkeypatch):
    for own in (4000, r.FUSED_FAST_COLUMN_CHUNK):
        window = _window(adapter(column_chunk=own))
        assert window.column_chunk == own and r._ordinary_column_chunk(window, 313) == own
    monkeypatch.setenv("GPUWM_RRTMGP_COLUMN_CHUNK", "5000")
    window = _window(adapter())
    assert window.column_chunk == 5000 and r._ordinary_column_chunk(window, 313) == 5000


@pytest.mark.parametrize("layers,fast_form", ((191, True), (192, False)))
def test_the_unit_follows_the_bound(fast, monkeypatch, layers, fast_form):
    from gpuwm.core import kernels, physics_fast
    monkeypatch.setattr(physics_fast, "get_kernel", lambda unit, name, defines: ("fast", defines))
    monkeypatch.setattr(kernels, "get_kernel_int_defines", lambda unit, name, defines: ("ordinary", defines))
    form, defines = r._rte_kernel("rrtmgp_sw_2stream_pair", layers)
    assert (form == "fast") is fast_form and ("RRTMGP_MAX_LAYERS", layers) in defines


def _run(**changes):
    from gpuwm.config import RunConfig
    base = dict(nx=100, ny=100, nz=300, dx=100.0, dy=100.0, dt=0.5, ztop=16000.0,
                run_seconds=60.0, ra_physics=4)
    return RunConfig(**{**base, **changes})


def test_the_line_counts_model_levels(fast):
    line = r.ordinary_solver_line(_run(), TOP)
    assert line.startswith("above 178 levels with this model top the radiation takes its ordinary kernels")
    assert "above 166 levels" in r.ordinary_solver_line(_run(), 10000.0)
    assert r.ordinary_solver_line(_run(nz=178), TOP) == ""
    assert r.ordinary_solver_line(_run(nz=179), TOP)
    assert r.ordinary_solver_line(_run(ra_physics=0), TOP) == ""


def test_the_early_images_leave_the_unit_that_cannot_compile(fast, monkeypatch):
    from gpuwm import early_physics
    asked = []
    monkeypatch.setattr(early_physics, "final_request", lambda label, *a: asked.append(label) or label)
    experiment = SimpleNamespace(vertical=SimpleNamespace(p_top=TOP))
    for nz, labels in ((178, ["rrtmgp_lw", "rrtmgp_sw"]), (179, ["rrtmgp_sw"]), (191, [])):
        asked.clear()
        list(early_physics._radiation(experiment, _run(nz=nz), nz))
        assert asked == labels, nz
