"""Masked feedback keeps native pickups, integers and bounded carrier owners."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core.nest_interp import (
    copy_fcni, copy_fcnm, feedback_parent_bounds, feedback_pick_window,
    register_nest)
from gpuwm.verify.npref import np_copy_fcni, np_copy_fcnm


@pytest.mark.gpu
@pytest.mark.parametrize('ratio', [2, 3, 4, 5])
@pytest.mark.parametrize('stagger', ['', 'x', 'y'])
@pytest.mark.parametrize('dtype', [np.float32, np.int32, np.int64])
def test_windowed_masked_feedback_matches_full_native_pick(ratio, stagger, dtype):
    import cupy as cp
    reg = register_nest(nri=ratio, nrj=ratio, i_parent_start=4,
                        j_parent_start=4, child_nx=6*ratio,
                        child_ny=6*ratio, parent_nx=16, parent_ny=16,
                        stagger=stagger)
    # Multiple leading axes exercise mosaic/soil carriers. Large INTEGER
    # values detect an accidental trip through REAL32.
    pshape = (2, 3, reg.nyp, reg.nxp)
    cshape = (2, 3, reg.nyc, reg.nxc)
    p = np.arange(np.prod(pshape), dtype=dtype).reshape(pshape)
    c = np.arange(np.prod(cshape), dtype=dtype).reshape(cshape)
    if dtype != np.float32:
        p += 2**25
        c += 2**25 + (2**40 if dtype == np.int64 else 0)
    else:
        p *= np.float32(.001)
        c *= np.float32(.007)
    mirror = np_copy_fcnm if dtype == np.float32 else np_copy_fcni
    expected = mirror(p.reshape((-1, *p.shape[-2:])),
                      c.reshape((-1, *c.shape[-2:])),
                      i_parent_start=4, j_parent_start=4, nri=ratio, nrj=ratio,
                      xstag=bool(reg.xstag), ystag=bool(reg.ystag)).astype(dtype).reshape(pshape)
    full, bounded = cp.asarray(p), cp.asarray(p)
    child = cp.asarray(c)
    kernel = copy_fcnm if dtype == np.float32 else copy_fcni
    kernel(full, child, reg)
    ilo, ihi, jlo, jhi = feedback_parent_bounds(reg)
    for j in range(jlo, jhi+1, 2):
        for i in range(ilo, ihi+1, 2):
            win = (slice(j, min(j+2, jhi+1)), slice(i, min(i+2, ihi+1)))
            donor = feedback_pick_window(reg, win)
            packed = cp.ascontiguousarray(child[(...,)+donor])
            result = cp.empty(p.shape[:-2] + (win[0].stop-j, win[1].stop-i), dtype)
            kernel(result, packed, reg, parent_window=win, child_window=donor)
            bounded[(...,)+win] = result
    np.testing.assert_array_equal(cp.asnumpy(full), expected)
    np.testing.assert_array_equal(cp.asnumpy(bounded), expected)


@pytest.mark.gpu
@pytest.mark.parametrize('bounded', [False, True])
def test_coupler_feedback_updates_canonical_soil_and_integer_carriers(bounded):
    import cupy as cp
    from test_nest_coupler import _DeviceState, _nodes
    from test_nest_bounded_operands import _host_facade
    from gpuwm.core.nest import NestCoupler
    from gpuwm.core.model import FeedbackScratch
    from gpuwm.core.nest_operands import NestWindowSource

    parent, child = _nodes()
    for index, node in enumerate((parent, child)):
        ny, nx = node.state.mup.shape
        fields = {'smois': np.full((4, ny, nx), .2+index*.3, np.float32),
                  'ivgtyp': np.full((ny, nx), 2**25+index+1, np.int32)}
        node.state = _host_facade(node.state) if bounded else _DeviceState(node.state, cp)
        if bounded:
            node.state._streamed_domain.store.update({'fields/'+k: v for k, v in fields.items()})
            slots = {}
            def scratch(shape, slot, dtype=None, slots=slots):
                if slot not in slots:
                    slots[slot] = cp.empty(shape, dtype or np.float32)
                return slots[slot]
            node.state.scratch = scratch
        else:
            node.state.physics = SimpleNamespace(fields={k: cp.asarray(v) for k, v in fields.items()})
    child.clock.ticks = parent.clock.ticks
    coupler = NestCoupler(child, feedback=1, smooth_option=0)
    coupler.feedback_prepare(child, FeedbackScratch())
    coupler.feedback_commit(child)
    reg = coupler.registrations['m']
    ilo, ihi, jlo, jhi = feedback_parent_bounds(reg)
    for name, value, original in [('smois', .5, .2), ('ivgtyp', 2**25+2, 2**25+1)]:
        actual = cp.asnumpy(NestWindowSource(parent.state).array('fields/'+name))
        expected = np.full_like(actual, original)
        expected[..., jlo:jhi+1, ilo:ihi+1] = value
        np.testing.assert_array_equal(actual, expected)
        assert name in coupler.surface_feedback_fields
    assert coupler.transition_receipt()['surface_feedback_fields'] == list(coupler.surface_feedback_fields)


@pytest.mark.gpu
@pytest.mark.parametrize('streamed_endpoint', ['parent', 'child', 'both'])
@pytest.mark.parametrize('smooth_option', [0, 1, 2])
@pytest.mark.parametrize('exact, start', [(True, False), (False, False), (False, True)])
def test_base_feedback_matches_resident_for_canonical_endpoints(
        monkeypatch, streamed_endpoint, smooth_option, exact, start):
    import cupy as cp
    from gpuwm import wrf_exact
    from gpuwm.core.state import DomainState
    from gpuwm.core.nest import NestCoupler
    from gpuwm.core.model import FeedbackScratch
    from gpuwm.core.nest_operands import NestWindowSource
    from test_nest_coupler import _DeviceState, _nodes
    from test_nest_bounded_operands import _host_facade

    monkeypatch.setattr(wrf_exact, 'ENABLED', exact)
    outputs = []
    for bounded in (False, True):
        parent, child = _nodes()
        rng = np.random.default_rng(3179)
        for index, node in enumerate((parent, child)):
            host = node.state
            nz, ny, nx = host.thp.shape
            host.phb = (np.arange(nz+1, dtype=np.float32)[:, None, None]*30000
                        + rng.random((nz+1, ny, nx), dtype=np.float32)*30)
            host.ht = rng.random((ny, nx), dtype=np.float32)*900
            for name in ('pb', 'alb', 'al', 'p', 'alt', 'p_perturbation', 'dphb_resid'):
                setattr(host, name, rng.random((nz, ny, nx), dtype=np.float32))
            streams = bounded and (streamed_endpoint == 'both' or
                                   streamed_endpoint == ('parent' if index == 0 else 'child'))
            node.state = _host_facade(host) if streams else _DeviceState(host, cp)
            if streams:
                # Strict lazily allocated pressure belongs to the canonical store.
                owner = node.state._streamed_domain
                assert 'state/p_perturbation' in owner.store
                assert 'setup/p_perturbation' not in owner._geography
                slots = {}
                def scratch(shape, slot, dtype=None, slots=slots):
                    if slot not in slots:
                        slots[slot] = cp.empty(shape, dtype or np.float32)
                    return slots[slot]
                node.state.scratch = scratch
            else:
                node.state.set_base_geopotential = lambda phb, state=node.state: DomainState.set_base_geopotential(state, phb)
        child.clock.ticks = parent.clock.ticks
        coupler = NestCoupler(child, feedback=1, smooth_option=smooth_option)
        untouched = {name: np.array(NestWindowSource(parent.state).array(name).get()
                                    if not bounded or streamed_endpoint == 'child'
                                    else NestWindowSource(parent.state).array(name))
                     for name in ('mub2d', 'phb', 'ht')}
        coupler.feedback_prepare(child, FeedbackScratch())
        coupler.feedback_commit(child, start=start)
        source = NestWindowSource(parent.state)
        # The parent's base under the nest is the nest's: its terrain is there.
        for name, was in untouched.items():
            moved = (cp.asnumpy(source.array(name)) != was).any()
            assert moved == (name != 'ht' or not exact), name
        outputs.append({name: cp.asnumpy(source.array(name)) for name in
                        ('mub2d', 'pb', 'alb', 'phb', 'ht', 'dphb_resid', 'p', 'alt')})
        assert all(isinstance(value, np.ndarray) for value in parent.state._setup_feedback_base.values())
        assert parent.state._feedback_base_children == {'2': [4, 4]}
        before = {key: value.copy() for key, value in outputs[-1].items()}
        coupler.feedback_prepare(child, FeedbackScratch())
        coupler.feedback_commit(child)
        for name, expected in before.items():
            np.testing.assert_array_equal(cp.asnumpy(source.array(name)), expected)
    for name in outputs[0]:
        np.testing.assert_array_equal(outputs[0][name].view(np.uint32),
                                      outputs[1][name].view(np.uint32), err_msg=name)


def _three_levels():
    """d01 <- d02 <- d03 on the card, each with a base on its own terrain."""
    import cupy as cp
    from types import SimpleNamespace

    from gpuwm.core.state import DomainState
    from test_nest_coupler import _DeviceState, _clock, _nodes, _run, _State

    d01, d02 = _nodes()
    d02.clock.ticks = d01.clock.ticks
    cfg = SimpleNamespace(grid_id=3, parent_id=2, parent_grid_ratio=3,
                          i_parent_start=8, j_parent_start=9,
                          run=_run(30, 30, nested=True, grid_id=3))
    d03 = SimpleNamespace(cfg=cfg, state=_State(cfg.run), parent=d02,
                          clock=_clock(3, 2, step_ticks=1, dt=1.0))
    d03.clock.ticks = d01.clock.ticks

    def based(node, seed):
        rng = np.random.default_rng(seed)
        host = _State(node.cfg.run)
        nz, ny, nx = host.thp.shape
        host.ht = rng.random((ny, nx), dtype=np.float32)*900
        host.phb = (np.arange(nz+1, dtype=np.float32)[:, None, None]*30000
                    + 9.81*host.ht).astype(np.float32)
        host.mub2d = (90000 - 10*host.ht).astype(np.float32)
        for name in ('pb', 'alb', 'al', 'p', 'alt', 'dphb_resid'):
            setattr(host, name, rng.random((nz, ny, nx), dtype=np.float32))
        state = _DeviceState(host, cp)
        state.set_base_geopotential = lambda phb: DomainState.set_base_geopotential(state, phb)
        return state

    for seed, node in enumerate((d01, d02, d03)):
        node.state = based(node, seed)
    return d01, d02, d03, based


@pytest.mark.gpu
@pytest.mark.parametrize('exact', [False, True])
def test_a_nest_inside_a_nest_reaches_the_outer_grids_base(monkeypatch, exact):
    """WRF restricts the base at every feedback, innermost first.

    A nest that starts (or moves) inside d02 changes d02's base after d02 has
    fed d01 once, so d01 stood on d02's own terrain for the whole run; and a
    d02 rebuilt by a move never got the base of the nest it carried.
    """
    import cupy as cp
    from gpuwm import wrf_exact
    from gpuwm.core.model import FeedbackScratch
    from gpuwm.core.nest import NestCoupler

    monkeypatch.setattr(wrf_exact, 'ENABLED', exact)
    d01, d02, d03, based = _three_levels()
    outer = NestCoupler(d02, feedback=1, smooth_option=0)
    inner = NestCoupler(d03, feedback=1, smooth_option=0)

    def feed(coupler, node, start=False):
        coupler.feedback_prepare(node, FeedbackScratch())
        coupler.feedback_commit(node, start=start)

    def restricted(node, name):
        parent, reg = node.parent.state, outer.registrations['m']
        want = cp.asnumpy(getattr(parent, name)).copy()
        fine = cp.asnumpy(getattr(node.state, name))
        r = 3
        i0, j0 = node.cfg.i_parent_start, node.cfg.j_parent_start
        for cj in range(j0, j0 + 30//r - 2):
            for ci in range(i0, i0 + 30//r - 2):
                fj, fi = (cj + 1 - j0)*r, (ci + 1 - i0)*r
                want[cj, ci] = fine[fj:fj+r, fi:fi+r].mean(dtype=np.float64)
        return want

    feed(outer, d02, start=True)       # d02 starts
    feed(inner, d03, start=True)       # d03 starts inside it
    feed(inner, d03)                   # the first step's feedbacks, inner first
    feed(outer, d02)
    np.testing.assert_allclose(cp.asnumpy(d02.state.mub2d), restricted(d03, 'mub2d'), rtol=2e-7)
    np.testing.assert_allclose(cp.asnumpy(d01.state.mub2d), restricted(d02, 'mub2d'), rtol=2e-7)

    # d02 moves with d03 inside it: a new state on its own base, d03 where it was in it.
    d02.state = based(d02, 17)
    inner.relocate()
    feed(inner, d03)
    np.testing.assert_allclose(cp.asnumpy(d02.state.mub2d), restricted(d03, 'mub2d'), rtol=2e-7)


# --- lakes -----------------------------------------------------------------------------------------------------------

def _coupler_over(parent_fields, child_fields, *, model=None, nests=None):
    from gpuwm.core.nest import NestCoupler

    def state(fields, lake):
        return SimpleNamespace(physics=SimpleNamespace(fields=fields, lake=lake))
    coupler = object.__new__(NestCoupler)
    coupler.child_node = SimpleNamespace(
        state=state(child_fields, nests), parent=SimpleNamespace(state=state(parent_fields, model)))
    coupler.registrations = {"m": register_nest(nri=3, nrj=3, i_parent_start=4, j_parent_start=4, child_nx=18, child_ny=18,
                                                parent_nx=16, parent_ny=16)}
    coupler.placement_generation, coupler._lakes_brought = 0, None
    return coupler


def _lakes(ny, nx, *, columns):
    fields = {name: np.zeros((ny, nx), np.float32) for name in ("lakemask", "landmask", "xland")}
    if columns:
        fields |= {"lake_columns": np.zeros((7, ny, nx), np.float32), "lake_static": np.zeros((3, ny, nx), np.float32)}
    return fields


@pytest.mark.parametrize("parents, nests, fed", [
    (False, False, {"lakemask", "landmask", "xland"}),
    (True, True, {"lakemask", "landmask", "xland", "lake_columns", "lake_static"}),
    (False, True, {"lakemask", "landmask", "xland"}),
    (True, False, {"landmask", "xland"})])
def test_the_masks_go_up_with_the_ground_and_a_lake_with_its_water(parents, nests, fed):
    """THE BREAKAGE THIS PREVENTS: XLAND of the nest came up and LAKEMASK did not (WRF: Registry.EM:8-9, registry.lake).

    A parent with the lake model keeps its own lakes under a nest without one: that nest has no water to give them."""
    coupler = _coupler_over(_lakes(16, 16, columns=parents), _lakes(18, 18, columns=nests))
    plan = coupler._surface_feedback_plan()
    assert {name for name, *_ in plan} == fed
    assert {operator for _name, _key, operator, _stagger in plan} == {"copy_fcnm"}


def test_the_parents_lake_model_lists_its_cells_anew_where_a_nest_brought_lakes():
    told = []
    model = SimpleNamespace(invalidate_columns=lambda: told.append(True))
    coupler = _coupler_over({}, {}, model=model, nests=object())
    coupler.surface_feedback_fields = ("xland",)
    coupler._tell_the_parents_lakes()
    assert told == []
    coupler.surface_feedback_fields = ("lakemask", "xland")
    for _feedback in range(3):
        coupler._tell_the_parents_lakes()
    assert len(told) == 1                         # counting cells holds the host up: not at every feedback
    coupler.placement_generation += 1
    coupler._tell_the_parents_lakes()
    inner = SimpleNamespace(coupler=SimpleNamespace(_lakes_brought=None))
    coupler.child_node.children = [inner]
    coupler._tell_the_parents_lakes()
    inner.coupler._lakes_brought = (1,)           # a nest inside the nest brought it other lakes
    for _feedback in range(2):
        coupler._tell_the_parents_lakes()
    assert len(told) == 4


@pytest.mark.gpu
def test_a_lake_of_the_nest_becomes_a_lake_of_the_parent_with_its_column():
    """THE BREAKAGE: the cell became water in XLAND, but neither the land model nor the lake model stepped it, and its
    fluxes stood still at the values of its last step on land.  Its file went on calling it land in LANDMASK and LU_INDEX."""
    import cupy as cp
    from test_nest_coupler import _DeviceState, _nodes
    from gpuwm.core.lake import LAKE_STATE_WORDS, LAKE_STATIC_WORDS, LakeModel
    from gpuwm.core.model import FeedbackScratch
    from gpuwm.core.nest import NestCoupler
    from gpuwm.io.wrfout import PerDomainWrfoutWriters

    parent, child = _nodes()
    for node, lake in ((parent, 0.0), (child, 1.0)):
        ny, nx = node.state.mup.shape
        node.state = _DeviceState(node.state, cp)
        fields = {"lakemask": cp.full((ny, nx), lake, cp.float32), "landmask": cp.full((ny, nx), 1 - lake, cp.float32),
                  "xland": cp.full((ny, nx), 1 + lake, cp.float32), "lake_latitude": cp.zeros((ny, nx), cp.float32),
                  "ivgtyp": cp.full((ny, nx), 5 + 12*lake, cp.int32),
                  "lake_columns": cp.full((LAKE_STATE_WORDS, ny, nx), 270 + 5*lake, cp.float32),
                  "lake_static": cp.full((LAKE_STATIC_WORDS, ny, nx), lake, cp.float32)}
        model = LakeModel(*[None]*7)
        model.refresh_columns(fields)
        node.state.physics = SimpleNamespace(fields=fields, lake=model)
    fields, model = parent.state.physics.fields, parent.state.physics.lake
    assert model.column_count == 0
    writers = object.__new__(PerDomainWrfoutWriters)
    writers._metadata_by_grid_id = {parent.cfg.grid_id: {"LANDMASK": np.ones(fields["xland"].shape, np.float32),
                                                         "LU_INDEX": np.full(fields["xland"].shape, 5, np.float32)}}
    parent.children = [child]
    child.clock.ticks = parent.clock.ticks
    coupler = child.coupler = NestCoupler(child, feedback=1, smooth_option=0)
    coupler.feedback_prepare(child, FeedbackScratch())
    coupler.feedback_commit(child)
    ilo, ihi, jlo, jhi = feedback_parent_bounds(coupler.registrations["m"])
    want = np.zeros(fields["lakemask"].shape, bool)
    want[jlo:jhi+1, ilo:ihi+1] = True
    for name, there in (("lakemask", 1), ("landmask", 0), ("xland", 2), ("ivgtyp", 17)):
        np.testing.assert_array_equal(cp.asnumpy(fields[name]) == there, want)
    words = writers._fixed_words(parent)
    np.testing.assert_array_equal(words["LANDMASK"], np.where(want, 0, 1))
    np.testing.assert_array_equal(words["LU_INDEX"], np.where(want, 21, 5))
    model.refresh_columns(fields)
    np.testing.assert_array_equal(cp.asnumpy(model.indices), np.flatnonzero(want))
    assert float(model.columns.min()) == 275 and float(model.static.min()) == 1
