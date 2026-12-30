"""One tile buffer serves windows of other terrain: the 0-1, 0-2 and 0-3 km helicity maxima must have their levels in each.

THE BREAKAGE THIS PREVENTS: the count of levels was taken from the first window a buffer served and kept for all later ones.
Over high ground the model's levels lie closer together, so a buffer that began over the sea left out the top of the bands there:
UP_HELI_MAX03 was 0.0246 in tiles and 0.0187 undivided in one cell of the Sierra Nevada (255 x 120 x 50 at 3 km, 29 Dec 2026).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.core import uh_layers
from gpuwm.core.constants import G

NZ, NY, NX, TOP = 50, 16, 18, 10000.0
SEA, HIGH = 0.0, 4200.0
CFG = SimpleNamespace(nz=NZ, ny=NY, nx=NX, dx=3000.0, dy=3000.0, uh_layers=1, gsd_diagnostics=0)


def _window(ground, held, xp=np):
    """A rotating updraft over level ground at ``ground`` metres; ``held`` is the scratch of the buffer it is loaded into."""
    y, x = np.mgrid[0:NY + 1, 0:NX + 1].astype(np.float32)
    swirl = lambda y, x: np.exp(-((y - 8.0) ** 2 + (x - 9.0) ** 2) / 9.0)
    stack = lambda plane, n: xp.asarray(np.repeat(plane[None], n, 0).astype(np.float32))
    level = lambda n, value: xp.full(n, value, np.float32)
    agl = (TOP - ground) * np.arange(NZ + 1, dtype=np.float32) / NZ
    return SimpleNamespace(
        u=stack(-8.0 * (y[:NY] + 0.5 - 8.0) * swirl(y[:NY] + 0.5, x[:NY]), NZ),
        v=stack(8.0 * (x[:, :NX] + 0.5 - 9.0) * swirl(y[:, :NX], x[:, :NX] + 0.5), NZ),
        w=stack(20.0 * swirl(y[:NY, :NX] + 0.5, x[:NY, :NX] + 0.5), NZ + 1),
        php=xp.zeros((NZ + 1, NY, NX), np.float32), ht=xp.full((NY, NX), ground, np.float32),
        phb=xp.asarray(np.broadcast_to(((ground + agl) * G)[:, None, None], (NZ + 1, NY, NX)).astype(np.float32)),
        msfu=xp.ones((NY, NX + 1), np.float32), msfv=xp.ones((NY + 1, NX), np.float32), f=xp.full((NY, NX), 8.0e-5, np.float32),
        dn=level(NZ, -1.0 / NZ), dnw=level(NZ, -1.0 / NZ), fnm=level(NZ, 0.5), fnp=level(NZ, 0.5), cf1=1.5, cf2=-0.5, cf3=0.0,
        _tile_buffer=True, existing_scratch=held.get,
        scratch=lambda shape, name: held.setdefault(name, xp.zeros(shape, np.float32)))


def _levels_read(ground):
    """Vorticity levels the deepest band reads: every layer whose top lies at or below 3 km, and the level above the last."""
    tops = (TOP - ground) * np.arange(1, NZ + 1) / NZ
    return int(np.count_nonzero(tops <= 3000.0)) + 1


@pytest.mark.parametrize("grounds", [(SEA, HIGH), (HIGH, SEA), (SEA, SEA, HIGH)], ids=["sea first", "high first", "high third"])
def test_every_window_of_a_buffer_has_the_levels_its_bands_read(grounds):
    held = {}
    for ground in grounds:
        state = _window(ground, held)
        levels = uh_layers._levels(state, CFG)
        assert _levels_read(ground) <= levels <= NZ, f"ground at {ground:.0f} m"
        # The depth of the work plane carries the count to the next window, as in uh_layers.update.
        plane = state.scratch((levels + uh_layers._spare(NY * NX), NY, NX), uh_layers._RV_SLOT)
        assert plane.shape[0] >= levels


def _maxima(ground, held, xp):
    state = _window(ground, held, xp)
    for suffix, _, _ in uh_layers.BANDS:
        state.scratch((NY, NX), f"up_heli_max{suffix}")[...] = 0.0
    uh_layers.update(state, CFG)
    return {suffix: np.array(getattr(plane, "get", lambda: plane)())
            for suffix, plane in ((s, state.existing_scratch(f"up_heli_max{s}")) for s, _, _ in uh_layers.BANDS)}


@pytest.mark.gpu
@requires_gpu
def test_a_buffer_that_began_over_the_sea_gives_the_numbers_of_a_fresh_one():
    import cupy as cp
    held = {}
    _maxima(SEA, held, cp)
    after_sea, fresh, host = _maxima(HIGH, held, cp), _maxima(HIGH, {}, cp), _maxima(HIGH, {}, np)
    for suffix, values in fresh.items():
        assert values.max() > 10.0, suffix
        np.testing.assert_allclose(values, host[suffix], rtol=1e-4, atol=1e-4, err_msg=suffix)
        np.testing.assert_array_equal(after_sea[suffix], values, err_msg=suffix)
