"""Repeatedly reuse the same packed slot as the owned sides change."""
from dataclasses import replace

import numpy as np
import pytest

from gpuwm.core import streaming as st
from gpuwm.ingest import lateral_bc as bc
from tilestream import spec
from test_boundary_time_law import _host_state


def _source(nonlinear):
    rng = np.random.default_rng(710)
    frame = {key: rng.normal(size=shape) for key, shape in
             {"mu": (1, 60, 60), "phi": (3, 60, 60), "theta": (2, 60, 60), "u": (2, 60, 61), "v": (2, 61, 60)}.items()}
    frames = [{name: v + i for name, v in frame.items()} for i in range(3)]
    b = bc.build_lateral_boundaries(frames, [0, 15, 30], spec_bdy_width=3, relax_zone=2)
    if not nonlinear:
        return b
    intervals = []
    for iv in b.intervals:
        f = iv.fields["theta"]
        sides = {}
        for k in ("west", "east", "south", "north"):
            v = getattr(f, k)
            law = bc.RationalTimeLaw(np.full(v.value.shape, .02),
                                     np.full(v.value.shape, .001))
            sides[k] = replace(v, time_law=law)
        intervals.append(replace(iv, fields={**iv.fields, "theta": bc.FieldBoundary(**sides)}))
    return replace(b, intervals=tuple(intervals))


def _compare(a, b):
    assert a.fields.keys() == b.fields.keys()
    for name in a.fields:
        for k in ("west", "east", "south", "north"):
            x, y = getattr(a.fields[name], k), getattr(b.fields[name], k)
            assert (x.time_law is None) == (y.time_law is None)
            pairs = [(x.value, y.value), (x.tendency, y.tendency)]
            if x.time_law is not None:
                pairs.extend((getattr(x.time_law, key), getattr(y.time_law, key))
                             for key in ("quadratic", "denominator_rate"))
            for p, q in pairs:
                assert p.flags.c_contiguous and p.shape == q.shape
                np.testing.assert_array_equal(p.view(np.uint32), q.view(np.uint32))


@pytest.mark.parametrize("nonlinear", [False, True])
def test_corner_edge_interior_and_move_reuse(nonlinear):
    specs = spec.plan_tiles(60, 60, 20, 20, 3, False, balance_edges=True)
    b = _source(nonlinear)
    tables = st.tile_boundary_tables(b, specs)
    sizes = st._tile_forcing_sizes(tables)
    assert sizes[0] > sizes[1] > sizes[4] == 0
    state = _host_state()
    bc.attach_streaming_lateral_boundaries(state, tables[0], packed_upload=True)
    slot = state._lateral_boundary_device
    for tile, index in ((0, 0), (1, 0), (4, 0), (8, 0), (5, 1), (4, 1), (0, 1)):
        fresh = _host_state()
        bc.attach_streaming_lateral_boundaries(fresh, tables[tile])
        interval = tables[tile].intervals[index]
        dense = bc._resident_interval(fresh, interval)
        bc._reload_streaming_external_interval(state, interval)
        active = slot.intervals[0]
        assert slot._forcing_prefix.size == sizes[tile]
        _compare(active, dense)
        packed = np.empty(sizes[tile], np.float32)
        bc._pack_tile_interval(packed, active, interval)
        np.testing.assert_array_equal(packed.view(np.uint32), slot._forcing_prefix.view(np.uint32))
        _compare(bc._evaluate_device_interval(state, active, 4.)[0],
                 bc._evaluate_device_interval(fresh, dense, 4.)[0])


def test_snapshot_and_poison_seams_are_never_omitted():
    specs = spec.plan_tiles(60, 60, 20, 20, 3, False, balance_edges=True)
    b = _source(False)
    poison = st.tile_boundary_tables(b, specs, seam="poison")
    assert not hasattr(poison[4].intervals[0], "zero_seams")
    full, = bc.boundary_storage_shapes(poison[4], streaming=True)["lbc_forcing_tables"]
    assert st._tile_forcing_sizes(poison) == [full] * 9
    snap = dict(mu=np.ones((1, 60, 60)), phi=np.ones((3, 60, 60)), theta=np.ones((2, 60, 60)), u=np.ones((2, 60, 61)), v=np.ones((2, 61, 60)))
    own = st.tile_boundary_tables(b, specs, seam="self", snapshot=snap)
    assert not hasattr(own[4].intervals[0], "zero_seams")
    assert st._tile_forcing_sizes(own) == [full] * 9


def test_even_an_omitted_side_has_to_fit():
    b = _source(False)
    ts = spec.plan_tiles(60, 60, 20, 20, 3, False, balance_edges=True)
    tables = st.tile_boundary_tables(b, ts)
    state = _host_state()
    bc.attach_streaming_lateral_boundaries(state, tables[0], edge_bank=True)
    iv = tables[4].intervals[0]
    bad = bc.inert_boundary_table((2, 1, 3))
    fields = dict(iv.fields)
    fields["theta"] = replace(fields["theta"], west=bc.SideBoundary(bad, bad))
    malformed = replace(iv, fields=fields)
    object.__setattr__(malformed, "zero_seams", iv.zero_seams)
    with pytest.raises(RuntimeError, match="layout changed"):
        bc._reload_streaming_external_interval(state, malformed)


def test_reused_bank_remembers_edge_slices_without_overwriting_ring_radius(monkeypatch):
    import sys
    from types import SimpleNamespace
    from gpuwm.core import regional_speed

    b = _source(False)
    iv = b.intervals[0]
    source = replace(iv, fields={**iv.fields, "qc": iv.fields["theta"]})
    b = replace(b, intervals=(source,))
    tiles = spec.plan_tiles(60, 60, 20, 20, 3, False, balance_edges=True)
    tables = st.tile_boundary_tables(b, tiles)
    state = _host_state()
    bc.attach_streaming_lateral_boundaries(state, tables[0], edge_bank=True)
    slot = state._lateral_boundary_device
    stream = SimpleNamespace(ptr=99, is_capturing=lambda: False)
    fake = SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: stream),
                           copyto=np.copyto, asarray=np.asarray, float32=np.float32)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(bc, "WRF_EXACT", False)
    monkeypatch.setattr(bc, "ring_cell_radius", lambda cfg: 0)
    radii = []
    monkeypatch.setattr(bc, "_held_host_sides", lambda src, r: radii.append(r) or {})
    sizes = st._tile_forcing_sizes(tables)
    state._host_setup_state = False
    cells = {}
    # Reuse the same cell on opposite, equally sized corners. The source
    # interval and radius do not change, while the proper edge roles do.
    for tile in [0, 0, 8, 8, 4, 4, 8, 0]:
        interval = tables[tile].intervals[0]
        slot.active_host_interval_id = None
        slot._forcing_cell = cells.setdefault(sizes[tile], [
            np.empty(sizes[tile], np.float32), None, None, None])
        got = bc._held_resident_interval(state, SimpleNamespace(), interval)
        fresh = _host_state()
        bc.attach_streaming_lateral_boundaries(fresh, tables[tile])
        _compare(got, fresh._lateral_boundary_device.intervals[0])
    assert slot._cache_hits == 4
    assert radii == [0] * 8


def test_host_row_consumed_only_when_the_event_completes():
    from types import SimpleNamespace
    b = _source(True)
    tiles = spec.plan_tiles(60, 60, 20, 20, 3, False, balance_edges=True)
    tables = st.tile_boundary_tables(b, tiles)
    state = _host_state()
    bc.attach_streaming_lateral_boundaries(state, tables[0], packed_upload=True)
    slot = state._lateral_boundary_device
    memory = np.zeros(st._tile_forcing_sizes(tables)[0], np.float32)
    row = bc._ForcingHostRow(memory)
    received, queued, expected = [], [], []
    def drain():
        received.extend(buf.copy() for buf in queued)
        queued.clear()
    runtime = SimpleNamespace(memcpyHostToDevice=1,
                              memcpyAsync=lambda *args: queued.append(memory))
    event = SimpleNamespace(synchronize=drain, record=lambda stream: None)
    cp = SimpleNamespace(cuda=SimpleNamespace(Event=lambda **kw: event, runtime=runtime))
    packed = SimpleNamespace(data=SimpleNamespace(ptr=1))
    for tile, index, stream in ((0, 0, 2), (0, 0, 2), (8, 0, 2), (8, 1, 4), (0, 1, 4)):
        iv = tables[tile].intervals[index]
        bc._reload_streaming_external_interval(state, iv)
        expected.append(slot._forcing_prefix.copy())
        row.upload(cp, packed, slot.intervals[0], iv, SimpleNamespace(ptr=stream))
    drain()
    assert len(received) == len(expected) == 5
    for got, want in zip(received, expected):
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize("tile", [0, 1, 4])
def test_initial_unused_raw_words_are_finite_for_the_health_scan(tile):
    tables = st.tile_boundary_tables(
        _source(False), spec.plan_tiles(60, 60, 20, 20, 3, False, balance_edges=True))
    state = _host_state()
    scratch = state.scratch
    def poisoned(shape, slot):
        a = scratch(shape, slot)
        a.fill(np.nan)
        return a
    state.scratch = poisoned
    bc.attach_streaming_lateral_boundaries(state, tables[tile], packed_upload=True)
    slot = state._lateral_boundary_device
    raw = state._scratch["lbc_forcing_tables"]
    assert np.isfinite(raw).all()
    assert np.all(raw[slot._forcing_prefix.size:].view(np.uint32) == 0)


def test_the_edges_come_with_the_window_and_the_step_sends_none(monkeypatch):
    # Breakage: the tables went up inside the step, behind the other window's copies, and the step stood 8 to 15 ms.
    from types import SimpleNamespace as NS
    specs = spec.plan_tiles(60, 60, 20, 20, 3, False, balance_edges=True)
    tables = st.tile_boundary_tables(_source(False), specs)
    clock = bc.StateClock(5.)
    cfg = NS(specified=True, nested=False, dx=3000.)
    hook = st.make_tile_hook(tables, external_clock=clock, packed_upload=True, cfg=cfg)
    state = _host_state()
    hook(state, specs[0], 0, None)
    slot, sent = state._lateral_boundary_device, []
    original = bc._reload_streaming_external_interval
    monkeypatch.setattr(bc, "_reload_streaming_external_interval",
                        lambda s, interval: (sent.append(interval), original(s, interval))[1])
    # The clock crosses into the second interval between the window's way up and its step the last time.
    for tile, at, of_step in ((1, 0., 0.), (4, 5., 5.), (8, 10., 10.), (0, 10., 15.)):
        clock.elapsed_seconds = at
        hook(state, specs[tile], tile, None)
        assert [iv is tables[tile].interval_at(at) for iv in sent] == [True]
        clock.elapsed_seconds = of_step
        interval, _ = bc._served_external_interval(state, slot)
        served = bc._held_resident_interval(state, cfg, interval)
        assert len(sent) == (1 if at == of_step else 2)
        sent.clear()
        fresh = _host_state()
        bc.attach_streaming_lateral_boundaries(fresh, tables[tile])
        bc._reload_streaming_external_interval(fresh, interval)
        sent.clear()
        _compare(served, fresh._lateral_boundary_device.intervals[0])
