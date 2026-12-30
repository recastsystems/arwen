"""Guard gas packing and all short remainders independently of GPU availability."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import regional_speed, rrtmg_fast
from gpuwm.core import rrtmgp as rte


def _driver_fill(grid, block, args):
    """Serial reference of rrtmgp_gas_vmr_fill, including override order."""
    water, ozone, index, values, dst, scale, wet, ox, nt, count, nslots = args
    assert grid[0] * block[0] >= count * nslots
    view = dst[:count*nslots].reshape(count, nslots)
    view.fill(0.)
    view[:, wet] = water.ravel()[:count] * scale
    view[:, ox] = ozone[:count]
    for k in range(nt):
        view[:, index[k]] = values[k]


@pytest.mark.parametrize("columns,layers", [(1, 4), (1, 50), (7, 62), (31, 64), (32, 65),
                                             (33, 74), (255, 77), (256, 81),
                                             (257, 93), (19, 105), (3, 128)])
@pytest.mark.parametrize("loan", [False, True])
def test_packed_profile_preserves_every_word(columns, layers, loan):
    rng = np.random.default_rng(417)
    wet = rng.random((columns, layers), dtype="f4")
    wet.ravel()[:5] = [0., -0., 1.e-40, 1.e-35, 0.02][:wet.size]
    ozone = rng.random(wet.size) * 1.e-7
    index = np.array([2, 4, 4, 19, 16], dtype="i4")
    values = np.array([4.2e-4, 1.5e-6, 1.9e-6, -0., 0.], dtype="f4")
    scale = rte.DTYPE(.028964 / .018016)
    storage = np.full((columns, layers, 20), np.nan, dtype="f4") if loan else None
    packed = rte._fill_compact_vmr(np, _driver_fill, wet, ozone, index, values, storage).values
    assert packed.size == 20 + wet.size * 2
    if loan:
        assert np.shares_memory(storage, packed)
        assert np.isnan(storage.ravel()[packed.size:]).all()
    cube = np.empty((columns, layers, 20), dtype="f4")
    _driver_fill((cube.size,), (1,), (wet, ozone, index, values, cube.ravel(), scale,
                                      1, 3, len(values), wet.size, 20))
    for slot in range(20):
        a = (packed[20+(slot == 3)::2].reshape(wet.shape) if slot in (1, 3)
             else np.broadcast_to(packed[slot], wet.shape))
        np.testing.assert_array_equal(a.view("u4"), cube[..., slot].view("u4"))


def test_refuse_unsupported_gas_layouts_and_observers(monkeypatch):
    from copy import copy
    tab = copy(rte.load_gas_tables("lw"))
    tab.gas_index = dict(tab.gas_index)
    card = SimpleNamespace(compute_capability="120")
    backend = SimpleNamespace(cuda=SimpleNamespace(Device=lambda: card))
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(rte, "WRF_EXACT", False)
    def use(trace=(), n=62):
        return (rrtmg_fast.compact_vmr_defaults()
                and rte._compact_gases(tab, trace, n, backend))
    assert use() and use(((2, 0.),), 105)
    assert use(n=4) and use(n=49) and use(n=106) and use(n=128)
    assert not use(n=3) and not use(n=129)
    assert not use(((1, 0.),)) and not use(((3, 0.),))
    tab.gas_names = (*tab.gas_names, "other")
    assert tab.ngas == 20
    assert not use()
    tab.gas_names = tab.gas_names[:-1]
    assert tab.ngas == 19
    tab.gas_index["o3"] = 4
    assert not use()
    tab.gas_index["o3"] = 3
    card.compute_capability = "89"
    assert not use()
    card.compute_capability = "120"
    monkeypatch.setattr(rte, "WRF_EXACT", True)
    assert not use()
    monkeypatch.setattr(rte, "WRF_EXACT", False)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert not use()
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: False)
    assert not use()
