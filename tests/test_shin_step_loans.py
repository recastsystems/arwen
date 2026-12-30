"""Post-RK resident storage, including the real HAILCAST width test."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import child_memory, regional_speed, step_scratch as ss
from test_child_workspace import door, mapped, measured_mode, plan  # noqa: F401
from test_shin_noah_child_price import fast_child, suite  # noqa: F401


def _slots(c):
    return {i.name: i for i in plan(c).estimate.domains[0].items}


def test_late_bind_does_not_need_a_pbl_or_land_block(fast_child):
    c = suite(hailcast_opt=1)
    e = plan(c).estimate
    loans = {name: owner for name, owner, shape in e.shin_epilogue}
    assert loans == {"hail_temperature": "ru_t", "hail_height": "rv_t",
                     "hail_density": "rw_t", "hail_column_workspace": "rph_t",
                     "mp_theta_m_qv_before": "rph_t"}
    assert e.shared_block_bytes == 0
    items = _slots(c)
    assert sum(child_memory._up(items[k].nbytes) for k in loans) == 390209536
    assert "hail_zero" not in loans
    assert not getattr(plan(mapped()).estimate, "shin_epilogue", ())


@pytest.mark.parametrize("width,height,fits", [
    (50, 60, False), (240, 280, False), (280, 240, False),
    (546, 400, False), (547, 400, True)])
def test_hail_overflow_is_private_and_other_views_remain_disjoint(
        width, height, fits, fast_child):
    c = suite(nx=width, ny=height, nz=20, hailcast_opt=1)
    items = _slots(c)
    layout = ss.shin_epilogue_layout(c, items)
    def empty(k):
        return np.empty(items[k].shape, dtype=np.float32)
    s = SimpleNamespace(p=empty("p"), _scratch={"hail_zero": empty("hail_zero")})
    for key in ("ru_t", "rv_t", "rw_t", "rph_t"):
        setattr(s, key, empty(key))
    for key in ("hail_temperature", "hail_height", "hail_density", "hail_column_workspace"):
        s._scratch[key] = empty(key)
    old = s._scratch.copy()
    ss.bind_shin_epilogue(s, layout)
    hail = []
    for key, owner, shape in layout:
        view = s._scratch[key]
        assert view.shape == shape and view.flags.c_contiguous
        assert np.shares_memory(view, getattr(s, owner))
        if key.startswith("hail_"):
            assert all(not np.shares_memory(view, other) for other in hail)
            hail.append(view)
    assert s._scratch["hail_zero"] is old["hail_zero"]
    # HAILCAST stores seven sets of all nz levels for each active thread.
    assert (items["hail_column_workspace"].nbytes <= s.rph_t.nbytes) == fits
    if not fits:
        assert s._scratch["hail_column_workspace"] is old["hail_column_workspace"]
    else:
        assert np.shares_memory(s._scratch["mp_theta_m_qv_before"],
                                s._scratch["hail_column_workspace"])
    before = s._scratch.copy()
    s.rv_t = s.rv_t[:, :, ::-1]
    with pytest.raises(ValueError, match="hail_height"):
        ss.bind_shin_epilogue(s, layout)
    assert all(s._scratch[k] is v for k, v in before.items())


def test_loan_disabled_without_fast_storage(fast_child, monkeypatch):
    cfg = suite()
    for predicate, value in (("fast_defaults_active", False), ("_mode_now", "strict"),
                             ("_adjoint_attached", True), ("wrf_exact_requested", True)):
        with monkeypatch.context() as m:
            m.setattr(regional_speed, predicate, lambda *a: value)
            assert not getattr(plan(cfg).estimate, "shin_epilogue", ())
    items = _slots(cfg)
    assert ss.shin_epilogue_layout(replace(cfg, nested=True), items) == ()
    assert len(ss.shin_epilogue_layout(replace(cfg, hailcast_opt=0),
                                       _slots(replace(cfg, hailcast_opt=0)))) == 1
