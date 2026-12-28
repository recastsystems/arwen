"""Only structural zeros with identical words share a device backing."""
import numpy as np
import pytest


@pytest.mark.parametrize("value", [0., -0., 1.])
def test_rejoin_only_verified_structural_zeros(value):
    from types import SimpleNamespace
    from tilestream.device_window import _rejoin_zeros
    cfg = SimpleNamespace(cu_physics=0, km_opt=4)
    def stack():
        return SimpleNamespace(ru=np.zeros((2, 4, 6), np.float32),
                               rv=np.zeros((2, 5, 5), np.float32),
                               **{name: np.zeros((2, 4, 5), np.float32)
                                  for name in ("rtheta", "rqv", "rqc")})
    c, r = stack(), stack()
    driver = SimpleNamespace(cumulus_tendencies=c, radiation_tendencies=r)
    r.rtheta.fill(12.)
    c.rqv[1, 2, 3] = value
    before = [x.tobytes() for row in (r, c) for x in vars(row).values()]
    _rejoin_zeros(driver, cfg, np)
    assert [x.tobytes() for row in (r, c) for x in vars(row).values()] == before
    assert not np.shares_memory(c.rtheta, r.rtheta)
    assert np.shares_memory(c.rqv, r.ru) == (np.float32(value).view(np.uint32) == 0)
