"""The windows of two buffers read one copy of the domain's edge data on the card, word for word what each would load."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

from gpuwm.ingest import edge_copy, lateral_bc as bc  # noqa: E402
from test_boundary_time_law import _host_state  # noqa: E402
from test_edge_store import case, fast  # noqa: E402, F401


def _card_state(tables, edges=None):
    state, pool = _host_state(), {}
    state.scratch = lambda shape, slot: pool[slot] if slot in pool else pool.setdefault(slot, cp.zeros(shape, cp.float32))
    state._scratch, state._host_setup_state = pool, False
    bc.attach_streaming_lateral_boundaries(state, tables, edge_bank=edges is not None)
    state._lateral_boundary_device._forcing_cell = edges
    return state


@pytest.mark.parametrize("radius", [0, 4])
@pytest.mark.parametrize("nonlinear", [False, True])
def test_two_buffers_read_the_one_copy(fast, monkeypatch, radius, nonlinear):  # noqa: F811
    monkeypatch.setattr(bc, "ring_cell_radius", lambda cfg: radius)
    tables = case(nonlinear)
    edges = edge_copy.DomainEdges(cp, tables.domain.intervals[0])
    streams = [cp.cuda.Stream(), cp.cuda.Stream()]
    pair = [_card_state(tables[0], edges) for _ in streams]
    alone = _card_state(tables[0])
    seen = []
    for index in (0, 0, 1, 0):
        for tile in range(9):
            state, stream = pair[tile % 2], streams[tile % 2]
            slot, interval = state._lateral_boundary_device, tables[tile].intervals[index]
            with stream:
                slot.active_host_interval_id = None
                slot.packed_forcing[:slot.packed_forcing.size - slot._zero_tail] = cp.nan
                got = bc._held_resident_interval(state, None, interval)
                seen.append((tile, index, {name: a.copy() for name, a in edge_copy._named(got)}))
    for stream in streams:
        stream.synchronize()
    assert any(part[1] is not None for part in edges.parts.values()), "the batch of copies was not used"
    for tile, index, got in seen:
        interval = tables[tile].intervals[index]
        alone.lateral_boundaries = tables[tile]
        alone._lateral_boundary_device.active_host_interval_id = None
        want = dict(edge_copy._named(bc._held_original(alone, None, interval)))
        assert got.keys() == want.keys()
        for name in want:
            np.testing.assert_array_equal(got[name].get().view(np.uint32), want[name].get().view(np.uint32), str((tile, name)))


def test_a_restored_forecast_loads_the_edge_data_again(fast, monkeypatch):  # noqa: F811
    """`gpuwm go --restart` of a domain in tiles ended with "'DomainEdges' object does not support item assignment"."""
    monkeypatch.setattr(bc, "ring_cell_radius", lambda cfg: 0)
    tables = case(False)
    edges = edge_copy.DomainEdges(cp, tables.domain.intervals[0])
    state = _card_state(tables[0], edges)
    slot, interval = state._lateral_boundary_device, tables[0].intervals[0]

    def served():
        slot.active_host_interval_id = None
        return {name: a.get() for name, a in edge_copy._named(bc._held_resident_interval(state, None, interval))}

    with cp.cuda.Stream():
        before = served()
        edges.packed.fill(cp.nan)
        assert any(np.isnan(a).any() for a in served().values())      # Served from the copy on the card.
        own = [cp.zeros(1), object(), object(), 7]
        edge_copy.forget([edges, own])
        assert own[1:] == [None, None, 7]
        after = served()
    for name, a in before.items():
        np.testing.assert_array_equal(after[name], a, str(name))
