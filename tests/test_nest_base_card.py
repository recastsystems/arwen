"""The base state of a nest born or moved: the card's words are the host route's, and a tiled state takes that route."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import constants
from gpuwm.core.grid import make_vertical_coord


def _case(ny=57, nx=43, nz=50, hypsometric=2, seed=3):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:ny, 0:nx]
    coord = make_vertical_coord(nz, stretch=2.0, hybrid_opt=2)
    cfg = SimpleNamespace(nz=nz, ny=ny, nx=nx, terrain_opt=1, hypsometric_opt=hypsometric, base_temp=290.0)
    own = 900.0 + 700.0 * np.sin(x / 7.0) * np.cos(y / 9.0) + rng.normal(0.0, 40.0, (ny, nx))
    return coord, cfg, np.maximum(own, 0.0), 700.0 + 500.0 * np.sin((x + 3) / 8.0) * np.cos(y / 9.5)


def _parent(coord, cfg, terrain, p_top):
    from gpuwm.ingest.real import _make_real_base
    base = _make_real_base(coord, terrain, p_top, cfg.base_temp, cfg.hypsometric_opt)
    return tuple(np.asarray(value, np.float32) for value in (base.terrain_z, base.mub, base.phb))


def _host_route(coord, cfg, terrain, captures, p_top, **blend):
    from gpuwm.ingest import host_arrays, nest_init
    from gpuwm.ingest.real import _make_real_base
    fine = _make_real_base(coord, terrain, p_top, cfg.base_temp, cfg.hypsometric_opt)
    state = SimpleNamespace(**{name: np.zeros(value.shape, np.float32) for name, value in zip(("ht", "mub2d", "phb"), captures)},
                            thp=np.zeros(1, np.float32))
    blended = nest_init._blend_terrain_triple(state, captures, fine, **blend)
    base = nest_init._base_from_blended(cfg, coord, p_top, blended)
    return base, host_arrays.geopotential_parts(base.phb, constants.G)


@pytest.mark.parametrize("hypsometric, blend", [
    (2, dict(spec_bdy_width=5, blend_width=5)), (1, dict(spec_bdy_width=5, blend_width=5)),
    (2, dict(spec_bdy_width=1, blend_width=0)),
    (2, dict(spec_bdy_width=5, blend_width=5, domain_shape=(80, 71), origin=(20, 0)))])
def test_card_words_are_the_host_routes(hypsometric, blend):
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no card")
    from gpuwm.core.nest_base import blended_base

    p_top = 5000.0
    coord, cfg, terrain, ground = _case(hypsometric=hypsometric)
    captures = _parent(coord, cfg, ground, p_top)
    want, (stored, residual, heights, thinnest) = _host_route(coord, cfg, terrain, captures, p_top, **blend)
    got = blended_base(coord, terrain, tuple(map(cp.asarray, captures)), p_top=p_top, base_temp=cfg.base_temp,
                       hypsometric_opt=hypsometric, **blend)
    for name, reference in (("terrain_z", want.terrain_z), ("mub", want.mub), ("pb", want.pb), ("thb", want.thb), ("alb", want.alb)):
        assert getattr(got, name).get().tobytes() == np.asarray(reference, np.float32).tobytes(), name
    assert got.phb.stored.get().tobytes() == stored.tobytes()
    assert got.phb.residual.get().tobytes() == residual.tobytes()
    profile, least = got.phb.host()
    assert profile.tobytes() == heights.tobytes() and least == thinnest


def test_card_split_is_the_hosts():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no card")
    from gpuwm.core.nest_base import split_profile
    from gpuwm.ingest import host_arrays

    coord, cfg, terrain, _ = _case()
    phb = _parent(coord, cfg, terrain, 5000.0)[2]
    odd = phb.copy()
    odd[7, 3, 4] = odd[6, 3, 4]
    odd[8, 3, 4] = odd[5, 3, 4]
    for value in (phb, odd, phb.astype(np.float64) * 1.0000001):
        stored, residual, heights, thinnest = host_arrays.geopotential_parts(value.astype(np.float64), constants.G)
        split = split_profile(cp.asarray(value))
        profile, least = split.host()
        assert split.stored.get().tobytes() == stored.tobytes()
        assert split.residual.get().tobytes() == residual.tobytes()
        assert profile.tobytes() == heights.tobytes() and least == thinnest


def test_card_refuses_the_columns_the_host_refuses():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("no card")
    from gpuwm.core.nest_base import blended_base

    coord, cfg, terrain, ground = _case()
    captures = tuple(map(cp.asarray, _parent(coord, cfg, ground, 5000.0)))
    terrain[11, 12] = 90000.0
    assert blended_base(coord, terrain, captures, p_top=5000.0, base_temp=cfg.base_temp, hypsometric_opt=2,
                        spec_bdy_width=5, blend_width=5) is None


def test_a_state_in_host_memory_keeps_the_host_route():
    from gpuwm.ingest.nest_init import _blended_base_on_card
    coord, cfg, terrain, _ = _case(ny=8, nx=9)
    state = SimpleNamespace(thp=np.zeros((cfg.nz, 8, 9), np.float32))
    assert _blended_base_on_card(state, cfg, coord, 5000.0, terrain, spec_bdy_width=5, blend_width=5) is None
