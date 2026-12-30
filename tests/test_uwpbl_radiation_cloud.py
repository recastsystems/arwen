"""The cloud fraction a radiation step leaves for the UW boundary layer."""
import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig


def _cfg(**kwargs):
    values = dict(nx=6, ny=4, nz=16, dx=9000., dy=9000., ztop=16000., dt=30., run_seconds=60.,
                  moist=True, mp_physics=6, sf_sfclay_physics=1, sf_surface_physics=2,
                  bl_pbl_physics=9, cudt_minutes=0.0, radt_minutes=1.0)
    values.update(kwargs)
    return RunConfig(**values)


def test_the_feedbacks_that_only_add_condensate_bring_no_fraction():
    """Grell-Freitas, Grell 3D: radiation gets their water, not a fraction."""
    from gpuwm.core.cloud_fraction import icloud_cu
    assert icloud_cu(_cfg(cu_physics=3, cu_rad_feedback=True)) == 1


def test_a_fraction_the_radiation_worked_out_is_copied():
    from gpuwm.core.uwpbl import uwpbl_radiation_cloud_fraction
    out = np.zeros((16, 4, 6), np.float32)
    uwpbl_radiation_cloud_fraction({}, _cfg(), out, fraction=np.full(out.shape, .25, np.float32))
    assert (out == .25).all()


@pytest.mark.gpu
def test_a_radiation_step_with_grell_freitas_feedback_leaves_uw_a_finite_fraction():
    """The absent fraction was copied, which filled the whole field with NaN."""
    import cupy as cp
    from gpuwm.core.physics import _prepare_atmosphere
    from test_restart import _physics_state
    state, cfg, driver = _physics_state(cp, dx=9000., dy=9000., ztop=16000., dt=30., mp_physics=6,
                                        bl_pbl_physics=9, cu_physics=3, cudt_minutes=0.0,
                                        cu_rad_feedback=True)
    driver._run_radiation(_prepare_atmosphere(state), state, cfg)
    fraction = driver.fields["uw_cldfra"]
    assert cp.isfinite(fraction).all()
    assert 0.0 < float(fraction.max()) <= 1.0
