"""The implicit solve of a list of scalars (kernels/ieva.cu, ieva_update_list) writes the words of the solve one by one."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("binary32", ["0", "all"])
@pytest.mark.parametrize("carried", ["none", "one face", "few", "all"])
def test_a_list_ends_in_the_words_of_the_solve_one_by_one(monkeypatch, carried, binary32):
    """THE BREAKAGES THIS PREVENTS: a column that is gathered twice or not at all, a scalar solved with another one's
    column, a row left out within reach of an implicit flux, a zero column whose sign or whose values that are not finite
    are lost, and an outer row that is moved."""
    from types import SimpleNamespace
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core import ieva
    from gpuwm.wrf_exact import ENABLED
    if ENABLED:
        pytest.skip("strict numerics keeps the binary64 words")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_BINARY32", binary32)
    monkeypatch.setattr(ieva, "_FLUX_FORM", True)
    nz, ny, nx = 21, 29, 47
    rng = np.random.default_rng(3)
    f = lambda a: cp.asarray(np.ascontiguousarray(a, dtype=np.float32))
    work = {}
    state = SimpleNamespace(
        p=f(np.zeros((nz, ny, nx))), rdnw=f(-nz * (1 + 0.1 * rng.random(nz))), c1h=f(np.linspace(1.0, 0.1, nz)),
        c2h=f(np.linspace(0.0, 5e3, nz)), msft=f(1.0 + 0.05 * rng.random((ny, nx))), has_msf=True,
        scratch=lambda shape, slot: work.setdefault(slot, cp.full(shape, cp.nan, cp.float32)))
    flux = 400.0 * rng.standard_normal((nz + 1, ny, nx))
    if carried == "none":
        flux[:] = 0.0
    elif carried == "one face":
        flux *= np.arange(nz + 1)[:, None, None] == rng.integers(0, nz + 1, (ny, nx))
    elif carried == "few":
        flux *= rng.random((nz + 1, ny, nx)) < 0.004
    flux[0] = flux[-1] = 0.0
    rows = []
    for index in range(142):
        q = 1e-3 * rng.random((nz, ny, nx)) * (rng.random((nz, ny, nx)) < (0.0, 0.02, 0.5, 1.0)[index % 4])
        odd = rng.random((nz, ny, nx)) < 0.002
        if index % 5 == 1:
            q[odd] = rng.choice([-1e-4, -0.0, np.nan, np.inf, -np.inf, 3e36, 1e-42], odd.sum())
        rows.append(q)
    mu = f(8.5e4 + 2e3 * rng.random((ny, nx)))
    start, want, got = f(np.stack(rows)), f(np.stack(rows)), f(np.stack(rows))
    for q in want:
        ieva.solve_updated(state, q, f(flux), mu, 6.0, ring=1)
    ieva.solve_updated_rows(state, list(got), f(flux), mu, 6.0, ring=1)
    assert bool((want.view(cp.uint32) != start.view(cp.uint32)).any()) is (carried != "none")
    a, b = want.view(cp.uint32), got.view(cp.uint32)
    same = (a == b) | (cp.isnan(want) & cp.isnan(got))
    assert bool(same.all()), f"{int((~same).sum())} words in scalars {sorted(set(cp.nonzero(~same)[0].tolist()))[:12]}"
