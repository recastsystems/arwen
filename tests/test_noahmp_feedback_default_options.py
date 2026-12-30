"""A two-way Noah-MP nest at the default options feeds the scheme's own fields back, as WRF's Registry says.

The nest fed back SNOW, SNOWH and CANWAT, but not the snow layers and the canopy water they are the sum of: the parent
stopped with "Water budget problem in NOAHMP LSM", or went on with snow that did not belong to its layers.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core.nest_interp import feedback_parent_bounds, register_nest
from gpuwm.core.nest_physics_feedback import FEEDBACK_OPERATORS, feedback_physics
from gpuwm.core.noahmp_nest import default_feedback_operators, feedback_fields

LAYERS = {"tsnoxy": 3, "snicexy": 3, "snliqxy": 3, "zsnsoxy": 7, "tslb": 4, "smois": 4, "sh2o": 4}


def _pair(parent=(4, {}), child=(4, {})):
    run = lambda scheme, options: SimpleNamespace(sf_surface_physics=scheme, spec_zone=1, **options)
    return SimpleNamespace(cfg=SimpleNamespace(run=run(*child)), parent=SimpleNamespace(cfg=SimpleNamespace(run=run(*parent))))


def test_the_rows_are_the_registrys_and_only_for_two_default_noahmp_domains():
    rows = default_feedback_operators(_pair())
    assert set(rows) == set(feedback_fields()) and rows["isnowxy"] == "ipick" and rows["snicexy"] == "pick"
    assert not {"taussxy", "smcwtdxy", "rechxy"} & set(rows), "the Registry gives these no feedback flag"
    for name in set(rows) & set(FEEDBACK_OPERATORS):
        assert rows[name] == FEEDBACK_OPERATORS[name], name
    for other in (_pair(parent=(2, {})), _pair(child=(3, {})), _pair(child=(4, {"opt_btr": 2})), _pair((4, {"dveg": 2}), (4, {"dveg": 2}))):
        assert default_feedback_operators(other) == {}


@pytest.mark.parametrize("bounded", [False, True])
def test_the_parents_snow_is_the_water_in_its_own_layers_after_a_feedback(bounded):
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(41)
    reg = register_nest(nri=3, nrj=3, i_parent_start=5, j_parent_start=5, child_nx=36, child_ny=33, parent_nx=24, parent_ny=23)

    def ground(ny, nx):
        fields = {name: rng.random((*((LAYERS[name],) if name in LAYERS else ()), ny, nx)).astype("f4") for name in feedback_fields()}
        fields["isnowxy"] = -rng.integers(0, 4, (ny, nx)).astype("i4")
        for level in range(3):
            for name in ("snicexy", "snliqxy"):
                fields[name][level][fields["isnowxy"] > level - 3] = 0
        fields["snow"] = fields["snicexy"].sum(0) + fields["snliqxy"].sum(0)
        fields["canwat"] = fields["canliqxy"] + fields["canicexy"]
        return fields

    parent, child = ground(23, 24), ground(33, 36)
    p, c = ({name: value.copy() if bounded else cp.asarray(value) for name, value in fields.items()} for fields in (parent, child))

    def state(fields):
        if bounded:
            return SimpleNamespace(_streamed_domain=SimpleNamespace(store={"fields/" + name: value for name, value in fields.items()}))
        return SimpleNamespace(physics=SimpleNamespace(fields=fields))

    node = _pair()
    node.state, node.parent.state = state(c), state(p)
    coupler = SimpleNamespace(registrations={"m": reg}, feedback_sync_bytes=0, _transaction_chunk_shape=lambda: (8, 9))
    done = feedback_physics(coupler, node)
    assert set(feedback_fields()) <= set(done)
    p = {name: value if bounded else cp.asnumpy(value) for name, value in p.items()}
    ilo, ihi, jlo, jhi = feedback_parent_bounds(reg, spec_zone=1)
    window = (slice(jlo, jhi + 1), slice(ilo, ihi + 1))
    donor = (slice((jlo - 4) * 3 + 1, (jhi - 4) * 3 + 2, 3), slice((ilo - 4) * 3 + 1, (ihi - 4) * 3 + 2, 3))
    for name in feedback_fields():
        np.testing.assert_array_equal(p[name][(..., *window)], child[name][(..., *donor)], err_msg=name)
        outside = np.ones((23, 24), bool)
        outside[window] = False
        np.testing.assert_array_equal(p[name][..., outside], parent[name][..., outside], err_msg=name)
    np.testing.assert_allclose(p["snow"], p["snicexy"].sum(0) + p["snliqxy"].sum(0), atol=1e-5)
    np.testing.assert_allclose(p["canwat"], p["canliqxy"] + p["canicexy"], atol=1e-6)
