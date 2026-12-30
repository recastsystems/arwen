"""A reconstruction replaces allocation ownership without replacing the stepper."""
import gc
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import streaming


def test_moved_store_digest_reads_prognostic_keys_and_detects_poison():
    from gpuwm.core.streamed_relocation import StreamedChildReconstruction
    from gpuwm.ensemble.state_sha import live_state_sha256
    arrays = {"thp": np.zeros((2, 3, 4), np.float32),
              "mup": np.ones((3, 4), np.float32)}
    stream = SimpleNamespace(store={f"state/{key}": value.copy() for key, value in arrays.items()})
    stream.read_store = lambda: stream.store
    state = SimpleNamespace(_streamed_domain=stream)
    before = StreamedChildReconstruction.state_digest(state)
    assert before == live_state_sha256(SimpleNamespace(**arrays))
    stream.store["state/thp"][0, 0, 0] = 999.
    assert StreamedChildReconstruction.state_digest(state) != before


def owner(*, closed=False, nx=8):
    run = SimpleNamespace(cfg=SimpleNamespace(nx=nx, ny=8, nz=4), closed=closed,
                          store={"scratch/test": np.ones((8, nx))}, drain=lambda: None)
    state = SimpleNamespace()
    return streaming.StreamedDomain(run, streaming.StreamingDecision(True, "test"), state=state)


def test_rebind_keeps_stepper_and_new_canonical_store():
    old, new = owner(closed=True), owner()
    old_state = old.state
    new_state = new.state
    new_run = new.tiled_run
    old.steps = 37
    old._frame = object()
    old.rebind_after_reconstruction(new, state=new_state)
    assert old.tiled_run is new_run
    assert old.store is new_run.store
    assert old.steps == 37
    assert old.state is new_state
    assert new_state._streamed_domain is old
    assert not hasattr(old_state, "_streamed_domain")
    assert old._frame is None
    assert new.tiled_run is None
    with pytest.raises(streaming.StreamingRefused, match="not the one"):
        old(old_state, new_run.cfg)


def test_the_rivers_of_a_rebuilt_domain_read_the_stepper_that_goes_on():
    """Red before: they kept the consumed replacement, and a tree filtered in tiles wrote no river files."""
    old, new = owner(closed=True), owner()
    new._rivers = rivers = SimpleNamespace(owner=new)
    old.rebind_after_reconstruction(new, state=new.state)
    assert old._rivers is rivers and rivers.owner is old
    assert rivers.owner.complete_store("the files of the rivers") is old.tiled_run.store


@pytest.mark.parametrize("old_closed,new_closed,nx,match", [
    (False, False, 8, "close the outgoing"),
    (True, True, 8, "open and unconsumed"),
    (True, False, 9, "never domain extent"),
])
def test_rebind_refuses_invalid_transfer_without_mutation(old_closed, new_closed, nx, match):
    old, new = owner(closed=old_closed), owner(closed=new_closed, nx=nx)
    before, after = old.tiled_run, new.tiled_run
    with pytest.raises(streaming.StreamingRefused, match=match):
        old.rebind_after_reconstruction(new, state=new.state)
    assert old.tiled_run is before
    assert new.tiled_run is after


def test_replacement_drain_failure_leaves_transfer_uncommitted():
    old, new = owner(closed=True), owner()
    before, after = old.tiled_run, new.tiled_run
    def fail():
        raise RuntimeError("drain failed")
    after.drain = fail
    with pytest.raises(RuntimeError, match="drain failed"):
        old.rebind_after_reconstruction(new, state=new.state)
    assert old.tiled_run is before
    assert new.tiled_run is after


def test_store_child_builder_binds_the_live_node(monkeypatch):
    from gpuwm.core import nest_stream
    node = SimpleNamespace(parent=object())
    bundle = SimpleNamespace(boundaries=None, template=object(), store={}, scalars={}, geography={})
    hook, factory = object(), object()
    monkeypatch.setattr(nest_stream, "make_nest_tile_hook", lambda actual: hook if actual is node else None)
    monkeypatch.setattr(streaming, "prepared_tile_state_factory", lambda *a, **kw: factory)
    monkeypatch.setattr(streaming, "attach", lambda *a, **kw: kw)
    monkeypatch.setattr(streaming, "streamed_store_inventory", lambda: object())
    result = streaming.store_domain_builder(bundle, node=node)(None, SimpleNamespace(), None)
    assert result["tile_hook"] is hook
    assert result["tile_state_factory"] is factory
    assert result["store"] is bundle.store
    bundle.boundaries = object()
    with pytest.raises(streaming.StreamingRefused, match="also carry tabulated"):
        streaming.store_domain_builder(bundle, node=node)(None, SimpleNamespace(), None)


def _block():
    """The reservation a placement is built in, with nothing of an earlier place left in it."""
    return SimpleNamespace(budget_bytes=512, activate=nullcontext, left=lambda: 0, pieces=(), give_back=lambda: True)


def test_a_moved_store_has_the_window_of_the_follower_inside_it(monkeypatch):
    """d02 is held in a host store and moves; d03 inside it follows rotation.
    The store built at the new place holds d03's window, as the first did;
    without it d03's next look stopped the forecast."""
    from gpuwm.core import nest_accumulation
    from gpuwm.core.streamed_relocation import StreamedChildReconstruction
    from gpuwm.ingest import reconstruction_store

    held = {"state/thp": 0, "scratch/uh_follow_window": 0, "scratch/uh_follow_window.d03": 0}
    stream = SimpleNamespace(
        store=held, decision=SimpleNamespace(store="host", tile_nx=8, tile_ny=4, halo=0),
        _reconstruction_reservation=_block())

    def prepare(initialized, slab_domain, window):
        initialized.prepared = True
    prepare.precipitation_archive = {}

    def build(initializer, domain, parent, *, prepare, **_kwargs):
        store = {}
        slab = SimpleNamespace(state=SimpleNamespace(
            scratch=lambda shape, slot: store.setdefault("scratch/" + slot, np.zeros(shape))))
        prepare(slab, domain, None)
        assert slab.prepared
        return SimpleNamespace(template=None, store=store, geography={}, scalars={}, receipt={})

    monkeypatch.setattr(reconstruction_store, "store_from_reconstruction", build)
    monkeypatch.setattr(nest_accumulation, "install", lambda *_args: None)
    monkeypatch.setattr(StreamedChildReconstruction, "_facade", staticmethod(
        lambda template, cfg, store, *_args, **_kwargs: SimpleNamespace(store=store)))
    move = StreamedChildReconstruction(
        stream, initializer=SimpleNamespace(prepare_footprint=lambda *_args: SimpleNamespace(
            grid=None, static_fields=None)),
        preparer=SimpleNamespace(prepare_windows=lambda *_args: prepare),
        device_budget_bytes=512, host_budget_bytes=512)
    stream.store = {}                   # the outgoing owner is closed first
    moved = move.initialize(SimpleNamespace(run=SimpleNamespace(nx=8, ny=6)),
                            SimpleNamespace(state=SimpleNamespace()))
    assert {name: plane.shape for name, plane in moved.state.store.items()} == {
        "scratch/uh_follow_window.d03": (6, 8)}


def test_a_moved_store_nest_keeps_its_previous_moist_theta(monkeypatch):
    """use_theta_m = 1 converts the next step's heating with t_1 (thp0). A nest
    held in a host store lost it at a move; one held whole kept it."""
    import contextlib
    import sys
    from gpuwm.core import diagnostics
    from gpuwm.core.nest_relocation import Placement, plan_relocation, transplant_overlap
    from gpuwm.core.streamed_relocation import StreamedChildReconstruction
    from gpuwm.ingest import reconstruction_store
    from tilestream import driver, gather, global_inventory, harness, physics_inventory, spec

    def fields(value):
        return SimpleNamespace(use_theta_m=1, thp=np.full((2, 4, 6), value, np.float32),
                               thp0=np.full((2, 4, 6), value - .5, np.float32))
    old, new = fields(3.), fields(9.)
    new.thp0[...] = -7.
    stream = SimpleNamespace(template=object(), store={}, _geography={}, scalars={})
    move = object.__new__(StreamedChildReconstruction)
    move.stream = stream
    monkeypatch.setattr(StreamedChildReconstruction, "_facade", staticmethod(lambda *a, **k: old))
    source = move.capture_source(SimpleNamespace(
        cfg=SimpleNamespace(run=SimpleNamespace(use_theta_m=1)), state=object()))
    plan = plan_relocation(placement_from=Placement(2, 4, 4), placement_to=Placement(2, 6, 4),
                           parent_grid_ratio=1, child_nx=6, child_ny=4)
    transplant_overlap(source_state=source, target_state=new, plan=plan)

    store = {"state/thp0": new.thp0}
    # No card is opened: the store pass asks CuPy only to drain the device.
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(
        runtime=SimpleNamespace(deviceSynchronize=lambda: None))))
    monkeypatch.setattr(diagnostics, "update_diagnostics", lambda *a: None)
    monkeypatch.setattr(streaming, "prepared_tile_state_factory", lambda *a, **k: lambda cfg: new)
    monkeypatch.setattr(streaming, "streamed_store_inventory", lambda: lambda state: store)
    monkeypatch.setattr(driver, "geography_scalars", lambda geography: {})
    monkeypatch.setattr(driver, "_pin_scheme_geography", lambda tile: None)
    monkeypatch.setattr(global_inventory, "global_keys", lambda store: ())
    monkeypatch.setattr(harness, "tile_config", lambda *a: None)
    monkeypatch.setattr(physics_inventory, "set_carrier_scalars", lambda *a: None)
    monkeypatch.setattr(spec, "plan_tiles", lambda **k: [SimpleNamespace(cnx=6, cny=4)])
    monkeypatch.setattr(gather, "gather_tile", lambda *a, **k: None)
    monkeypatch.setattr(gather, "scatter_tile", lambda *a, **k: None)
    reservation = object.__new__(reconstruction_store.ReconstructionReservation)
    reservation.budget_bytes, reservation.pool = 512, SimpleNamespace(used_bytes=lambda: 0)
    reservation.activate = contextlib.nullcontext
    reconstruction_store.rederive_reconstructed_store(
        SimpleNamespace(store=store, template=None, geography={}, scalars={}),
        SimpleNamespace(nx=6, ny=4, nz=2, hypsometric_opt=2),
        reservation=reservation, tile_nx=6, tile_ny=4)
    np.testing.assert_array_equal(new.thp0[..., :4], 2.5)
    np.testing.assert_array_equal(new.thp0[..., 4:], -7.)


def test_a_move_lets_the_placement_before_it_go(monkeypatch):
    """The run keeps the record of the store a nest was started from. It shows the nest's present place, and no
    array of an earlier place is left in host memory."""
    from gpuwm.core import nest_stream
    from gpuwm.core.streamed_relocation import StreamedChildReconstruction
    from gpuwm.core.streamed_state import CanonicalStoreState

    cfg = SimpleNamespace(nx=8, ny=6, nz=4)
    decision = streaming.StreamingDecision(True, "test", store="host")

    def placement(value):
        return SimpleNamespace(
            store={"state/thp": np.full((4, 6, 8), value), "scratch/rain": np.full((6, 8), value)},
            geography={"setup/msfu": np.full((6, 9), value)}, scalars={}, template=SimpleNamespace(),
            boundaries=None, base=None, receipt={"place": value})

    def view(bundle):
        return CanonicalStoreState(bundle.template, cfg, store=bundle.store, geography=bundle.geography,
                                   scalars=bundle.scalars, inventory={}, geography_inventory={})

    def attach(_state, cfg, decision, *, store, geography, template, scalars, **_kwargs):
        run = SimpleNamespace(cfg=cfg, closed=False, store=store, drain=lambda: None)
        run.close = lambda: vars(run).update(closed=True, store={})
        return streaming.StreamedDomain(run, decision, geography=geography, template=template, scalars=scalars)

    monkeypatch.setattr(nest_stream, "make_nest_tile_hook", lambda node: None)
    monkeypatch.setattr(streaming, "prepared_tile_state_factory", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(streaming, "streamed_store_inventory", lambda: None)
    monkeypatch.setattr(streaming, "attach", attach)

    kept = placement(0.0)
    node = SimpleNamespace(parent=object(), cfg=SimpleNamespace(run=cfg), clock=None, state=view(kept),
                           coupler=SimpleNamespace(_build_registrations=dict, let_tables_go=lambda: None))
    started = node.state
    stream = streaming.store_domain_builder(kept, node=node)(None, cfg, decision)
    stream._state, node.state._streamed_domain = node.state, stream
    for value in (1.0, 2.0):
        before = [weakref.ref(array) for array in (*kept.store.values(), *kept.geography.values())]
        move = StreamedChildReconstruction(
            stream, initializer=SimpleNamespace(prepare_footprint=print),
            preparer=SimpleNamespace(prepare_windows=print), device_budget_bytes=512, host_budget_bytes=512)
        read = []
        stream.tiled_run.step_ledger = SimpleNamespace(drain=lambda run=stream.tiled_run: read.append(run.closed))
        move.release_outgoing(node)
        assert read == [False], "the checks of the last step are read, and before its owner closes"
        move.bundle, move.reservation = placement(value), _block()
        node.state = view(move.bundle)
        move.commit(node)
        gc.collect()
        assert all(array() is None for array in before)
        assert (stream.store["state/thp"] == value).all() and stream.store is kept.store
        assert (kept.geography["setup/msfu"] == value).all() and stream.template is kept.template
        assert kept.receipt == {"place": 0.0}
    assert started is not node.state
