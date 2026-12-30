"""nssl_snow_number on the card: the first step, a nest under another scheme, and what must not move."""
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu
from test_nssl2_snow_number import RHO, SNOW, _number


def _start(on, *, first=True, snow_number=0.0, shapes=(0.0, 1.0), cumulus=None):
    import cupy as cp
    from gpuwm.core.nssl2_driver_support import gather_initialize_and_sediment
    shape = (8, 4, 4)
    zero = lambda: cp.zeros(shape, cp.float32)
    full = lambda value: cp.full(shape, value, cp.float32)
    fields = dict(qv=full(1e-3), qc=zero(), qr=full(1e-4), qi=full(1e-5), qs=full(SNOW), qg=full(1e-4), qh=zero(),
                  qndrop=zero(), qnr=zero(), qni=zero(), qns=full(snow_number), qng=zero(), qnh=zero(), qnn=full(4e8),
                  qvolg=zero(), qvolh=zero())
    more = {} if cumulus is None else dict(cu_used=True, qscuten=full(cumulus))
    # A step so short that nothing falls: the workspace holds what the first step gave.
    work = gather_initialize_and_sediment(full(RHO), full(500.0), *fields.values(), 1.0e-6, temperature_k=full(260.0),
                                          first_step=first, shapes=shapes, snow_number_wrf470=on, **more)
    return {name: cp.asnumpy(work.field(name)) for name in fields}


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("shapes", [(0.0, 1.0), (2.5, 0.0)])
def test_the_first_step_gives_the_number_of_wrf_470(shapes):
    off, on = _start(False, shapes=shapes), _start(True, shapes=shapes)
    for start, intercept in ((off, 3.0e6), (on, 3.0e8)):
        np.testing.assert_allclose(start["qns"], _number(float(RHO), float(SNOW), intercept), rtol=2e-5)
    assert all(np.array_equal(off[name], on[name]) for name in off if name != "qns")


@pytest.mark.gpu
@requires_gpu
def test_a_number_that_is_there_and_a_later_step_are_left_alone():
    for case in (dict(first=False), dict(first=False, snow_number=5.0e3), dict(snow_number=5.0e3)):
        off, on = _start(False, **case), _start(True, **case)
        assert all(np.array_equal(off[name], on[name]) for name in off)


@pytest.mark.gpu
@requires_gpu
def test_the_snow_of_a_cumulus_scheme_keeps_its_number():
    cumulus = 100.0       # kg/kg per s over the step of 1e-6 s
    added = [_start(on, cumulus=cumulus)["qns"] - _start(on)["qns"] for on in (False, True)]
    for one in added:
        np.testing.assert_allclose(one, _number(float(RHO), 1.0e-4, 3.0e6), rtol=2e-3)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("on", [False, True])
def test_a_nest_under_another_scheme_gets_the_same_number(on):
    import cupy as cp
    from gpuwm.core.microphysics_transition import launch_mp8_to_mp18_parent_field
    shape = (6, 4, 4)
    full = lambda value: cp.full(shape, value, cp.float32)
    state = SimpleNamespace(alt=full(np.float32(1.0) / RHO), qv=full(1e-3), qc=full(0.0), qr=full(1e-4), qi=full(1e-5),
                            qs=full(SNOW), qg=full(1e-4), mub2d=cp.full((4, 4), 9e4, cp.float32),
                            mup=cp.zeros((4, 4), cp.float32), c1h=cp.ones(6, cp.float32), c2h=cp.zeros(6, cp.float32))
    out = cp.empty(shape, cp.float32)
    launch_mp8_to_mp18_parent_field(state, "qns", out=out, coupled=False, nssl_snow470=on)
    np.testing.assert_allclose(cp.asnumpy(out) * float(RHO), _number(float(RHO), float(SNOW), 3.0e8 if on else 3.0e6), rtol=1e-5)
