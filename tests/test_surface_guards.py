"""Guards of the land surface (gpuwm.core.surface_guards): the skin cap, the calm-sun exchange and the energy sums."""
import math

import numpy as np
import pytest

from gpuwm import numerics
from gpuwm.core import surface_guards as guards


def test_switches_are_off_and_checked(monkeypatch):
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    for env in (guards.CAP_ENV, guards.EXCHANGE_ENV, guards.SUMS_ENV):
        monkeypatch.delenv(env, raising=False)
    assert guards.skin_cap() is None and guards.calm_sun_exchange() is None and guards.energy_sums()
    monkeypatch.setenv(guards.CAP_ENV, "350")
    monkeypatch.setenv(guards.EXCHANGE_ENV, "0.008")
    monkeypatch.setenv(guards.SUMS_ENV, "0")
    assert guards.skin_cap() == 350.0 and guards.calm_sun_exchange() == 0.008 and not guards.energy_sums()
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    for read in (guards.skin_cap, guards.calm_sun_exchange, guards.energy_sums):
        with pytest.raises(ValueError, match="refused under strict"):
            read()
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    for env, read, wrong in ((guards.CAP_ENV, guards.skin_cap, "500"), (guards.EXCHANGE_ENV, guards.calm_sun_exchange, "nan"),
                             (guards.CAP_ENV, guards.skin_cap, "hot"), (guards.SUMS_ENV, guards.energy_sums, "2")):
        monkeypatch.setenv(env, wrong)
        with pytest.raises(ValueError, match=env):
            read()


@pytest.fixture
def cp():
    cupy = pytest.importorskip("cupy")
    try:
        cupy.zeros(1)
    except Exception:
        pytest.skip("needs a CUDA card")
    return cupy


def test_the_cap_holds_counts_and_leaves_a_nan(cp, monkeypatch, capsys):
    monkeypatch.setattr(guards, "_COUNTS", {})
    tsk = np.full((7, 300), 290.0, np.float32)
    tslb = np.full((4, 7, 300), 285.0, np.float32)
    tsk[2, 5], tslb[1, 3, 9], tsk[4, 4], tsk[6, 299] = 404.0, 361.0, math.nan, 120.0
    fields = dict(tsk=cp.asarray(tsk), tslb=cp.asarray(tslb))
    want_tsk, want_tslb = tsk.copy(), tslb.copy()
    want_tsk[2, 5], want_tslb[1, 3, 9], want_tsk[6, 299] = 350.0, 350.0, guards.COLDEST
    for _ in range(2 * guards.LOOK_EVERY + 2):               # the first call holds, the others find nothing; the copy arrives meanwhile
        guards.limit_ground(fields, 350.0, grid_id=2)
        cp.cuda.Device().synchronize()
    np.testing.assert_array_equal(cp.asnumpy(fields["tsk"]), want_tsk)
    np.testing.assert_array_equal(cp.asnumpy(fields["tslb"]), want_tslb)
    got = guards.limited()[2]
    assert (got["above"], got["below"], got["highest_k"]) == (2, 1, 404.0) and got["column"] in ((2, 5), (3, 9))
    said = capsys.readouterr().err
    assert said.count("ground of 404.0 K, held at 350 K") == 1 and "d02" in said


def test_calm_sunlit_land_keeps_its_exchange(cp):
    n = 6
    #            calm noon, half sun, windy, snow, water, night
    fields = dict(swdown=[900, 200, 900, 900, 900, 0], xland=[1, 1, 1, 1, 2, 1], snow=[0, 0, 0, 5, 0, 0],
                  chs=[0.001, 0.001, 0.02, 0.001, 0.001, 0.001], chs2=[0.002] * n, cqs2=[0.02] * n)
    fields = {name: cp.asarray(np.array(value, np.float32).reshape(1, n)) for name, value in fields.items()}
    guards.keep_exchange(fields, 0.008)
    got = {name: cp.asnumpy(value).ravel() for name, value in fields.items()}
    np.testing.assert_allclose(got["chs"], [0.008, 0.004, 0.02, 0.001, 0.001, 0.001], rtol=1e-6)
    np.testing.assert_allclose(got["chs2"], [0.0104, 0.0052, 0.002, 0.002, 0.002, 0.002], rtol=1e-6)
    np.testing.assert_allclose(got["cqs2"], [0.02] * n, rtol=1e-6)
    guards.keep_exchange(dict(fields, swdown=None), 0.008)   # a run without sunshine keeps what it has
