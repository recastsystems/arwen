"""Fixed mixing and transport are on opposite sides of acoustics."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import child_memory as cm, step_scratch as ss
from test_child_workspace import door, measured_mode, plan  # noqa: F401
from test_shin_noah_child_price import fast_child, suite  # noqa: F401


@pytest.mark.parametrize("nx,ny", [(72, 45), (45, 72)])
def test_only_reseeded_acoustic_owners(fast_child, nx, ny):
    cfg = suite(nx=nx, ny=ny)
    e = plan(cfg).estimate
    layout = e.shin_scalars
    fields = {k: v for k, v, _ in layout}
    assert fields == dict(smag_km="p_pp", smag_kh="p_pp_old", pd_scale="al_pp",
                          moist_rq_t="p_pp", pd_divlow="p_pp_old")
    items = {i.name: i for i in e.domains[0].items}
    for changes in (dict(km_opt=3), dict(diff_opt=2), dict(moist_adv_opt=2),
                    dict(hmix_k_diag=1), dict(m_opt=1)):
        assert not ss.shin_scalar_layout(replace(cfg, **changes), items)
    owners = {k: np.empty(items[k].shape, np.float32) for k in (*set(fields.values()), "ww_pp")}
    s = SimpleNamespace(_scratch={}, **owners)
    ss.bind_shin_epilogue(s, layout)
    for group in (("smag_km", "smag_kh", "pd_scale"), ("moist_rq_t", "pd_divlow", "pd_scale")):
        for i, slot in enumerate(group):
            view = s._scratch[slot]
            assert view.shape == items[slot].shape
            assert np.shares_memory(view, owners[fields[slot]])
            assert not np.shares_memory(view, s.ww_pp)
            view.fill(i + 5)
        assert all(np.all(s._scratch[k] == i + 5) for i, k in enumerate(group))
    # A reshape view must not be the identity marker for the RUC driver.
    assert s._scratch["smag_km"] is not s.p_pp


def test_shin_scalar_credits_exactly_five_slots(fast_child, monkeypatch):
    cfg = suite(sf_surface_mosaic=1, hailcast_opt=1, nwp_diagnostics=1)
    e = plan(cfg).estimate
    monkeypatch.setattr(ss, "shin_scalar_layout", lambda *_: ())
    private = plan(cfg).estimate
    for key in ("history", "checkpoint", "ordinary", "radiation"):
        assert getattr(private, key) - getattr(e, key) == 5 * cm._up(4 * cfg.nx * cfg.ny * cfg.nz)
    assert e.reserve == private.reserve
    assert e.non_pool_device_bytes == private.non_pool_device_bytes
