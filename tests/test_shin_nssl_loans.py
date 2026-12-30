"""MP18 hook identity and admission on late-bound Shin-Hong children."""
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from gpuwm.core import child_memory as cm, nssl2_default_hooks as hooks
from gpuwm.core import step_scratch as ss
from test_child_workspace import door, measured_mode, plan  # noqa: F401
from test_shin_noah_child_price import fast_child, suite  # noqa: F401


@pytest.mark.parametrize("hail", [0, 1])
def test_shin_production_hooks_rebound_as_a_unit(hail, monkeypatch):
    c = suite(nx=45, ny=60, nz=20, hailcast_opt=hail)
    e = plan(c).estimate
    layout = e.shin_nssl
    assert {k: v for k, v, _ in layout} == {
        "nssl2_fused_temperature": "ru_t",
        "nssl2_primary_ice_target": "rv_t", "nssl2_nucond_ss": "rw_t"}
    items = {i.name: i for i in e.domains[0].items}
    def empty(key):
        return np.empty(items[key].shape, np.float32)
    s = SimpleNamespace(p=empty("p"), w=empty("w"), physics=SimpleNamespace(),
                        ru_t=empty("ru_t"), rv_t=empty("rv_t"), rw_t=empty("rw_t"),
                        _scratch={})
    def scratch(shape, key):
        if key not in s._scratch:
            s._scratch[key] = np.empty(shape, np.float32)
        return s._scratch[key]
    s.scratch = scratch
    make = hooks.make_nssl2_production_binding
    old = s.physics.nssl2_binding = make(s, 1.2, nssl_cccn=4.e8)
    with monkeypatch.context() as m:
        def fail(*a, **kw):
            raise RuntimeError("rebind failed")
        m.setattr(hooks, "make_nssl2_production_binding", fail)
        with pytest.raises(RuntimeError, match="rebind failed"):
            ss.bind_shin_nssl(s, layout)
    old.validate(s, 1.2)
    ss.bind_shin_nssl(s, layout)
    new = s.physics.nssl2_binding
    assert new is not old
    assert new.workspace.state is old.workspace.state
    assert new.hooks.nucond_qvexcess is new.hooks._ss_consumer
    assert any(cell.cell_contents is new.nucond_scratch
               for cell in new.hooks.nucond_qvexcess.__closure__)
    assert new.nssl_cccn == old.nssl_cccn and new.shapes == old.shapes
    new.validate(s, 1.2)
    retired = [weakref.ref(a) for a in (old.fused_gs.temperature_k,
               old.fused_gs.primary_ice_target_m3, old.nucond_scratch)]
    del old
    assert all(ref() is None for ref in retired)
    for field, owner, shape in layout:
        assert np.shares_memory(s._scratch[field], getattr(s, owner))
        assert s._scratch[field].shape == s.p.shape == shape
    assert not ss.shin_nssl_layout(dict(items, ru_t=items["mup"]))
    assert not ss.shin_nssl_layout(dict(items, nssl2_nucond_ss=None))


def test_charge_initial_binding_and_all_unbound_paths(monkeypatch, fast_child):
    cfg = suite(hailcast_opt=1, sf_surface_mosaic=1, nwp_diagnostics=1)
    shared = plan(cfg).estimate
    credit = 3 * cm._up(4 * cfg.nx * cfg.ny * cfg.nz)
    monkeypatch.setattr(ss, "shin_nssl_layout", lambda *_: ())
    private = plan(cfg).estimate
    assert not private.shin_nssl
    for k in ("ordinary", "radiation", "history", "checkpoint"):
        assert getattr(private, k) - getattr(shared, k) == credit
    # Analysis is after rebind. On this grid history plus the two DA
    # volumes dominates the independent constructor charge.
    assert shared.initialization == shared.history + 2 * (credit // 3)
    assert private.initialization - shared.initialization == credit
    assert private.reserve == shared.reserve
    assert private.non_pool_device_bytes == shared.non_pool_device_bytes
