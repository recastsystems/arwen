"""Carried physics uses the same restriction in resident and bounded stores."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core.nest_physics_feedback import feedback_physics
from gpuwm.core.nest_interp import register_nest


@pytest.mark.parametrize("ratio", [2, 3])
def test_bounded_physics_matches_resident_restriction(ratio):
    cp = pytest.importorskip("cupy")
    rng = np.random.default_rng(309)
    nx, ny, cx, cy = 24, 23, 12 * ratio, 11 * ratio
    reg = register_nest(nri=ratio, nrj=ratio, i_parent_start=5,
                        j_parent_start=5, child_nx=cx, child_ny=cy,
                        parent_nx=nx, parent_ny=ny)
    parent = {"t2": rng.normal(size=(ny, nx)).astype("f4"),
              "smois": rng.random((4, ny, nx), dtype="f4"),
              "ivgtyp": rng.integers(1, 25, (ny, nx), dtype="i4")}
    child = {"t2": rng.normal(size=(cy, cx)).astype("f4"),
             "smois": rng.random((4, cy, cx), dtype="f4"),
             "ivgtyp": rng.integers(1, 25, (cy, cx), dtype="i4")}

    def run(bounded):
        p = {k: (v.copy() if bounded else cp.asarray(v)) for k, v in parent.items()}
        c = {k: (v.copy() if bounded else cp.asarray(v)) for k, v in child.items()}

        def state(fields):
            if bounded:
                return SimpleNamespace(_streamed_domain=SimpleNamespace(
                    store={"fields/" + k: v for k, v in fields.items()}))
            return SimpleNamespace(physics=SimpleNamespace(fields=fields))

        node = SimpleNamespace(state=state(c), parent=SimpleNamespace(state=state(p)),
                               cfg=SimpleNamespace(run=SimpleNamespace(spec_zone=1)))
        coupler = SimpleNamespace(registrations={"m": reg}, feedback_sync_bytes=0,
                                  _transaction_chunk_shape=lambda: (8, 9))
        feedback_physics(coupler, node)
        return {k: v if bounded else cp.asnumpy(v) for k, v in p.items()}, coupler

    resident, _ = run(False)
    bounded, coupler = run(True)
    for name in parent:
        np.testing.assert_array_equal(resident[name].view("u4"), bounded[name].view("u4"))
        assert np.any(resident[name] != parent[name])
        np.testing.assert_array_equal(resident[name][..., :3, :], parent[name][..., :3, :])
    assert coupler.feedback_sync_bytes > 0


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("names", [("f_ice_phy", "f_rain_phy", "f_rimef_phy"), ("f_ice", "f_rain", "f_rimef")])
def test_the_ferrier_fractions_go_back_with_the_masses(names, streamed):
    """Registry.EM_COMMON gives F_ICE_PHY, F_RAIN_PHY and F_RIMEF_PHY the feedback flag. Ferrier-Aligo's went back;
    Eta Ferrier's, held under the Registry's own names, stayed the parent's beside the nest's masses."""
    cp = pytest.importorskip("cupy")
    reg = register_nest(nri=3, nrj=3, i_parent_start=5, j_parent_start=5, child_nx=36, child_ny=33,
                        parent_nx=24, parent_ny=23)
    place = (lambda v: np.full(v[0], v[1], "f4")) if streamed else (lambda v: cp.full(v[0], v[1], "f4"))

    def state(shape, value):
        held = {name: place((shape, value)) for name in names}
        if streamed:
            return SimpleNamespace(_streamed_domain=SimpleNamespace(store={"state/" + k: v for k, v in held.items()}))
        return SimpleNamespace(physics=SimpleNamespace(fields={}), **held)

    parent, child = state((4, 23, 24), 0.25), state((4, 33, 36), 0.75)
    node = SimpleNamespace(state=child, parent=SimpleNamespace(state=parent),
                           cfg=SimpleNamespace(run=SimpleNamespace(spec_zone=1)))
    coupler = SimpleNamespace(registrations={"m": reg}, feedback_sync_bytes=0, _transaction_chunk_shape=lambda: (8, 9))
    assert set(feedback_physics(coupler, node)) == {"f_ice_phy", "f_rain_phy", "f_rimef_phy"}
    for name in names:
        value = parent._streamed_domain.store["state/" + name] if streamed else cp.asnumpy(getattr(parent, name))
        np.testing.assert_allclose(value[:, 10, 10], 0.75, rtol=1.0e-6)     # the mean of nine cells
        assert value[:, 1, 1].tolist() == [0.25] * 4


@pytest.mark.parametrize("start_ticks, nest_only", [(0, False), (0, True), (600, False), (600, True)])
@pytest.mark.parametrize("streamed", [False, True])
def test_a_parents_cumulus_rain_is_not_counted_beside_its_nests_rain(streamed, start_ticks, nest_only):
    """A nest without a cumulus scheme has no convective rain, and its RAINNC is all the rain: WRF averages its zero
    RAINC into the parent. The parent kept its own, so RAINC + RAINNC held the rain under the nest twice. A nest that
    starts later holds the parent's RAINC of before its start in its own RAINNC, unless it keeps nest-only totals."""
    from gpuwm.core.nest_interp import feedback_parent_bounds

    reg = register_nest(nri=3, nrj=3, i_parent_start=5, j_parent_start=5, child_nx=36, child_ny=33,
                        parent_nx=24, parent_ny=23)
    own = np.random.default_rng(5).random((23, 24), dtype="f4") + 1
    rain, emptied = own.copy(), np.full((23, 24), 2, "i4")
    if streamed:
        parent = SimpleNamespace(_streamed_domain=SimpleNamespace(
            store={"scratch/cu_rainc": rain, "scratch/i_rainc": emptied}))
    else:
        parent = SimpleNamespace(physics=SimpleNamespace(fields={}, rainc=rain), _scratch={"i_rainc": emptied})
    child = SimpleNamespace(physics=SimpleNamespace(fields={}, rainc=None),
                            _scratch={"mp_rainnc": np.zeros((33, 36), "f4")})
    node = SimpleNamespace(state=child, parent=SimpleNamespace(
        state=parent, cfg=SimpleNamespace(run=SimpleNamespace())),
        clock=SimpleNamespace(spec=SimpleNamespace(start_ticks=start_ticks)),
        cfg=SimpleNamespace(run=SimpleNamespace(spec_zone=1, nest_accumulation_archive=nest_only)))
    coupler = SimpleNamespace(registrations={"m": reg}, feedback_sync_bytes=0,
                              _transaction_chunk_shape=lambda: (8, 9))
    committed = feedback_physics(coupler, node)
    want, counts = own.copy(), np.full((23, 24), 2, "i4")
    emptied_here = start_ticks == 0 or not nest_only
    if emptied_here:
        ilo, ihi, jlo, jhi = feedback_parent_bounds(reg, spec_zone=1)
        want[jlo:jhi + 1, ilo:ihi + 1] = 0
        counts[jlo:jhi + 1, ilo:ihi + 1] = 0
    # A nest born later with nest-only totals brings no rain from before its birth: the parent's own stays.
    assert ("rainc" in committed) == emptied_here
    np.testing.assert_array_equal(rain, want)
    np.testing.assert_array_equal(emptied, counts)
