"""Checks of the optional snow diagnostic independent of a forecast case."""
import numpy as np
import pytest

from gpuwm.core import constants as c
from gpuwm.core import snow_temperature


def test_mode_is_explicit(monkeypatch):
    monkeypatch.delenv("GPUWM_SNOW_T2", raising=False)
    assert snow_temperature.selection() == "native"
    monkeypatch.setenv("GPUWM_SNOW_T2", "bounded")
    assert snow_temperature.selection() == "bounded"
    monkeypatch.setenv("GPUWM_SNOW_T2", "log_profile")
    assert snow_temperature.selection() == "log_profile"
    monkeypatch.setenv("GPUWM_SNOW_T2", "stable_profile")
    assert snow_temperature.selection() == "stable_profile"
    monkeypatch.setenv("GPUWM_SNOW_T2", "bouned")
    with pytest.raises(ValueError, match="GPUWM_SNOW_T2"):
        snow_temperature.selection()


def _check(xp):
    # Inversion, lapse, in range, bare, water, ice, exactly isothermal,
    # missing air, missing T2, and one patch of thin snow.
    def a(*v):
        return xp.asarray(v, dtype=xp.float32)
    t2 = a(270, 271, 263, 291, 284, 282, 259, 247, np.nan, 249)
    fields = dict(t2=t2, th2=t2+xp.float32(12), psfc=xp.full_like(t2, 81400),
                  xland=a(1,1,1,1,2,1,1,1,1,1), xice=a(0,0,0,0,0,1,0,0,0,0),
                  tsk=a(260,268,260,270,275,268,261,255,264,251),
                  snow=a(2,2,2,0,1,2,1,5,3,.3), hfx=xp.full_like(t2, -21))
    old = {k: v.copy() for k,v in fields.items()}
    lowest = a(266,262,265,267,278,275,261,np.nan,262,264)
    snow_temperature.bound(fields,lowest,xp=xp)
    get = xp.asnumpy if xp is not np else np.asarray
    changed = [0,1,6,9]
    stable = [2,3,4,5,7,8]
    np.testing.assert_array_equal(get(t2)[changed],[266,268,261,251])
    for k in ("t2","th2"):
        np.testing.assert_array_equal(get(fields[k])[stable].view("u4"),
                                      get(old[k])[stable].view("u4"))
    for k in fields.keys()-{"t2","th2"}:
        np.testing.assert_array_equal(get(fields[k]),get(old[k]))
    np.testing.assert_allclose(get(fields["th2"])[changed],
        get(t2)[changed]*(c.P0/81400)**c.RCP, rtol=3e-7)
    once = get(t2).copy()
    snow_temperature.bound(fields,lowest,xp=xp)
    np.testing.assert_array_equal(get(t2),once)


def test_snow_only_and_consistent_potential_temperature():
    _check(np)


@pytest.mark.gpu
def test_snow_bound_device():
    _check(pytest.importorskip("cupy"))


def _check_output(xp):
    real = xp.float32
    a = lambda seq: xp.asarray(seq, dtype=real)
    fields = dict(tsk=a([250]*7), t2=a([252, 252, 252, 252, 252, 252, 263]),
                  th2=a([264]*7), snow=a([4,4,4,0,4,4,4]),
                  snowh=a([.04,.04,0,0,.04,.04,.04]), psfc=a([95000]*7),
                  swdown=a([0,200,0,0,0,0,200]), xland=a([1,1,1,1,2,1,1]),
                  xice=a([0]*7))
    air = a([260]*7)
    height = a([10,10,10,10,10,1,10])
    plain, _ = snow_temperature._diagnose(fields, air, xp=xp)
    t2, th2 = snow_temperature._diagnose(fields, air, xp=xp, height=height)
    view = xp.asnumpy if xp is not np else np.asarray
    np.testing.assert_array_equal(view(plain), [252]*6+[260])
    np.testing.assert_array_equal(view(t2)[1:], [252]*5+[260])
    expected = 250 + 10*np.log1p(2/.0001)/np.log1p(10/.0001)
    assert view(t2)[0] == pytest.approx(expected, abs=3.e-5)
    np.testing.assert_array_equal(view(th2)[1:6], [264]*5)
    np.testing.assert_array_equal(view(fields["t2"]), [252]*6+[263])
    np.testing.assert_array_equal(view(fields["th2"]), [264]*7)


def test_frame_bound_and_stable_profile_do_not_modify_the_model():
    _check_output(np)


@pytest.mark.gpu
def test_frame_profile_device():
    _check_output(pytest.importorskip("cupy"))


def _check_log_linear(xp):
    real = xp.float32
    def full(v):
        return xp.full(8, v, dtype=real)
    fields = dict(tsk=full(250), t2=full(252), th2=full(264), psfc=full(90000),
                  snow=full(4), snowh=full(.04), xland=full(1), xice=full(0),
                  swdown=full(0))
    view = xp.asnumpy if xp is not np else np.asarray
    air, height = full(260), full(10)
    def diag():
        return snow_temperature._diagnose(
            fields, air, xp=xp, height=height, stability=True)
    np.testing.assert_array_equal(view(diag()[0]), [252]*8)
    fields["rmol"] = xp.asarray([0, -1, .2, 2, 20, np.nan, .2, .2], dtype=real)
    fields["snow"][6] = real(0)
    fields["swdown"][7] = real(100)
    t2, th2 = diag()
    t = view(t2)
    def reference(r):
        return 250 + 10*(np.log1p(2/.0001) + 10*r)/(np.log1p(10/.0001) + 50*r)
    np.testing.assert_allclose(t[:5], [reference(r) for r in (0,0,.2,2,2)],
                               rtol=0., atol=3.e-5)
    assert 250 < t[3] < t[2] < t[0] < 260
    np.testing.assert_array_equal(t[5:], [252]*3)
    np.testing.assert_array_equal(view(th2)[5:], [264]*3)
    np.testing.assert_allclose(view(th2)[:5], t[:5]*(c.P0/90000)**c.RCP, rtol=3.e-7)
    np.testing.assert_array_equal(view(fields["t2"]), [252]*8)
    np.testing.assert_array_equal(view(fields["th2"]), [264]*8)


def test_stability_correction_limits_and_missing_values():
    _check_log_linear(np)


@pytest.mark.gpu
def test_stability_correction_device():
    _check_log_linear(pytest.importorskip("cupy"))
