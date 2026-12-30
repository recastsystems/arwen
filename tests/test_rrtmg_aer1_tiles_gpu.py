"""aer_opt = 1 when one buffer serves several tiles of a streamed domain."""
from datetime import datetime

import numpy as np
import pytest

pytestmark = pytest.mark.gpu


def test_the_next_tile_of_a_buffer_gets_its_own_aerosol():
    import cupy as cp
    from gpuwm.core.rrtmg_legacy import RRTMGLegacyRadiation
    from test_rrtmg_legacy_wiring import _bundle, _env_from, _call, profile
    ny = nx = 2
    sahara = (np.full((ny, nx), 20., np.float32), np.full((ny, nx), 0., np.float32))
    pacific = (np.full((ny, nx), -20., np.float32), np.full((ny, nx), -10., np.float32))
    bundle = _bundle(profile.__wrapped__(), ny * nx, seed=20261004)

    def env_at(lat, lon):
        env = _env_from(bundle, np.arange(ny * nx), ny, nx, lat.ravel(), lon.ravel())
        env.state.elapsed_seconds = 0.0
        env.fields["glw"] = cp.full((ny, nx), cp.float32(300.))
        env.cfg.aer_opt, env.cfg.o3input, env.cfg.swint_opt = 1, 0, 0
        return env

    def adapter(lat, lon, env):
        return RRTMGLegacyRadiation(datetime(2026, 7, 2, 12), lat.copy(), lon.copy(),
                                    p_top=env.p_top, o3input=0, longwave=False, shortwave=True, aer_opt=1)
    env = env_at(*pacific)
    alone = _call(adapter(*pacific, env), env)
    env = env_at(*sahara)
    buffer = adapter(*sahara, env)
    before = cp.asnumpy(_call(buffer, env).aodtot)
    buffer.latitude_deg[...], buffer.longitude_deg[...] = pacific   # the gather, in place
    after = _call(buffer, env)
    print("AODTOT first tile", before.ravel()[0], "second tile", float(after.aodtot[0, 0]),
          "alone", float(alone.aodtot[0, 0]))
    assert np.array_equal(cp.asnumpy(after.aodtot), cp.asnumpy(alone.aodtot))
    assert np.array_equal(cp.asnumpy(after.swdown), cp.asnumpy(alone.swdown))
