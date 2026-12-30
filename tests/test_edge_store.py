"""One copy of a domain's edge data serves every window the words it would load itself."""
from dataclasses import replace
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import edge_store, regional_speed, streaming as st
from gpuwm.ingest import edge_copy, lateral_bc as bc
from tilestream import gather, spec
from test_boundary_time_law import _host_state
from test_tile_edge_forcing import _compare, _source


def case(nonlinear=False):
    """Nine windows of 60 x 60 cells over two edge times, with two hydrometeors whose rings are held."""
    b = _source(nonlinear)
    b = replace(b, intervals=tuple(
        replace(iv, fields={**iv.fields, "qc": iv.fields["mu"], "qr": iv.fields["phi"]}) for iv in b.intervals))
    return st.tile_boundary_tables(b, spec.plan_tiles(60, 60, 20, 20, 3, False, balance_edges=True))


def ring(interval, radius):
    """Stand-in tables of a held ring: a function of the radius and the domain's own tables."""
    return {(name, side, item): np.asarray(getattr(getattr(interval.fields[name], side), item) * (2. + radius), np.float32)
            for name in ("qc", "qr") for side in edge_copy.SIDES for item in ("value", "tendency")}


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(bc, "WRF_EXACT", False)
    monkeypatch.setattr(bc, "_held_host_sides", ring)
    monkeypatch.setattr(bc, "_served_ring_motion", lambda *a: None)


@pytest.fixture
def host(fast, monkeypatch):
    """NumPy under the card's names, and what the streams were told in order."""
    log = []

    class Stream(SimpleNamespace):
        def is_capturing(self):
            return False

        def wait_event(self, event):
            log.append((self.ptr, "waits for", event.last))

    class Event:
        last = None

        def __init__(self, **kw):
            pass

        def record(self, stream):
            self.last = (stream.ptr, len(log))
            log.append((stream.ptr, "marks"))

    now = SimpleNamespace(stream=Stream(ptr=1))
    cp = SimpleNamespace(empty=np.empty, asarray=np.asarray, copyto=np.copyto, float32=np.float32, log=log,
                         on=lambda ptr: setattr(now, "stream", Stream(ptr=ptr)),
                         cuda=SimpleNamespace(Event=Event, get_current_stream=lambda: now.stream,
                                              runtime=SimpleNamespace(memcpyDeviceToDevice=3)))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    monkeypatch.setattr(gather._DeviceWindows, "build", lambda copies: None)
    return cp


def buffers(tables, edges, count=2):
    out = []
    for _ in range(count):
        state = _host_state()
        bc.attach_streaming_lateral_boundaries(state, tables[0], edge_bank=True)
        state._host_setup_state = False
        state._lateral_boundary_device._forcing_cell = edges
        out.append(state)
    return out


def visit(state, interval, cfg=None):
    slot = state._lateral_boundary_device
    slot.active_host_interval_id = None
    slot.packed_forcing[:slot.packed_forcing.size - slot._zero_tail] = np.nan
    return bc._held_resident_interval(state, cfg, interval)


@pytest.mark.parametrize("radius", [0, 4])
@pytest.mark.parametrize("nonlinear", [False, True])
def test_every_window_reads_its_part_of_the_one_copy(host, monkeypatch, radius, nonlinear):
    monkeypatch.setattr(bc, "ring_cell_radius", lambda cfg: radius)
    tables, loads = case(nonlinear), []
    upload = bc._upload_field_sides
    edges = edge_copy.DomainEdges(host, tables.domain.intervals[0])
    pair = buffers(tables, edges)
    monkeypatch.setattr(bc, "_upload_field_sides", lambda *a: loads.append(a[1] is edges.device) or upload(*a))
    for index in (0, 0, 1, 0):
        for tile in range(9):
            host.on(1 + tile % 2)
            interval = tables[tile].intervals[index]
            got = visit(pair[tile % 2], interval)
            alone = _host_state()
            bc.attach_streaming_lateral_boundaries(alone, tables[tile])
            _compare(got, bc._held_original(alone, None, interval))
    # Sent from the computer's memory once an edge time, whatever the number of windows.
    assert loads.count(True) == 3
    assert edges.packed.nbytes == 4 * sum(a.size for _, a in edge_copy._named(tables.domain.intervals[0]))


def test_two_streams_wait_for_the_load_and_the_load_for_them(host, monkeypatch):
    monkeypatch.setattr(bc, "ring_cell_radius", lambda cfg: 4)
    tables = case()
    pair = buffers(tables, edge_copy.DomainEdges(host, tables.domain.intervals[0]))
    host.log.clear()
    for index in (0, 1):
        for tile in (0, 1):
            host.on(1 + tile)
            visit(pair[tile], tables[tile].intervals[index])
    assert host.log == [
        (1, "marks"), (1, "marks"),                       # loaded, and read
        (2, "waits for", (1, 0)), (2, "marks"),           # the other stream reads after the load
        (1, "waits for", (2, 3)), (1, "marks"), (1, "marks"),   # the next load after that reading
        (2, "waits for", (1, 5)), (2, "marks")]


def test_a_moved_ring_rewrites_the_ring_alone(host, monkeypatch):
    tables, loads = case(), []
    piece = SimpleNamespace(now=0)
    monkeypatch.setattr(bc, "_served_ring_motion", lambda *a: object())
    monkeypatch.setattr(bc, "_ring_piece", lambda *a: piece.now)
    monkeypatch.setattr(bc, "_moving_host_sides", lambda interval, n: ring(interval, 10 + n))
    edges = edge_copy.DomainEdges(host, tables.domain.intervals[0])
    state, = buffers(tables, edges, 1)
    upload = bc._upload_field_sides
    monkeypatch.setattr(bc, "_upload_field_sides", lambda *a: loads.append(a[1] is edges.device) or upload(*a))
    for piece.now in (0, 1, 2):
        for tile in (0, 1, 8):
            interval = tables[tile].intervals[0]
            alone = _host_state()
            bc.attach_streaming_lateral_boundaries(alone, tables[tile])
            _compare(visit(state, interval), bc._held_original(alone, None, interval))
    assert loads.count(True) == 1


def test_a_load_that_fails_is_not_served_to_the_next_window(host, monkeypatch):
    monkeypatch.setattr(bc, "ring_cell_radius", lambda cfg: 0)
    tables = case()
    edges = edge_copy.DomainEdges(host, tables.domain.intervals[0])
    state, = buffers(tables, edges, 1)
    upload = bc._upload_field_sides

    def broken(xp, device, interval):
        upload(xp, device, interval)
        if device is edges.device:
            raise MemoryError
    visit(state, tables[0].intervals[0])
    monkeypatch.setattr(bc, "_upload_field_sides", broken)
    with pytest.raises(MemoryError):
        visit(state, tables[0].intervals[1])
    monkeypatch.setattr(bc, "_upload_field_sides", upload)
    alone = _host_state()
    bc.attach_streaming_lateral_boundaries(alone, tables[1])
    _compare(visit(state, tables[1].intervals[0]), bc._held_original(alone, None, tables[1].intervals[0]))


# -- the choice ------------------------------------------------------------------------------------------------------


def rates(link):
    from tilestream.autoplan import TransferRates
    return TransferRates(h2d=link, d2h=link, h2d_pitch=link, d2h_pitch=link, h2d_seam=link, d2h_seam=link, duplex=2 * link)


@pytest.fixture
def words(monkeypatch):
    from gpuwm.core import child_memory
    monkeypatch.setattr(child_memory, "child_side_words", lambda cfg: (21560 * cfg.ny, 21560 * cfg.nx))
    return SimpleNamespace


@pytest.fixture
def domain():
    from gpuwm.config import RunConfig
    return RunConfig(nx=700, ny=630, nz=49, dx=600., dy=600., ztop=2e4, dt=3., run_seconds=60., specified=True)


def test_the_way_follows_the_link_and_not_the_number_of_windows(words, domain):
    for shape in ((140, 210, 5, 3, 160, 230, 18, 1.2), (70, 90, 10, 7, 106, 126, 18, 1.9)):
        slow, fast = (edge_store.choices(domain, shape, 2, rates(link)) for link in (12., 46.))
        assert slow[0].way == fast[0].way == edge_store.DOMAIN
        sent = [next(row for row in rows if row.way == edge_store.SENT) for rows in (slow, fast)]
        assert sent[0].card_bytes == sent[1].card_bytes == 0 and sent[0].step_ms > 2 * sent[1].step_ms
        assert slow[0].card_bytes == edge_store.whole_blocks(4 * 2 * 21560 * (700 + 630))


def test_a_window_that_keeps_its_buffer_needs_no_store(words, domain):
    assert edge_store.choices(domain, (350, 630, 2, 1, 370, 630, 18, 1.06), 2, rates(12.)) == [
        edge_store.EdgeStore(edge_store.SENT, 0, 0.)]


def test_near_the_fastest_the_smaller_store_is_taken():
    assert edge_store.pick([(100., 500), (100.9, 0), (101.1, 0)]) == (100.9, 0)
    assert edge_store.pick([(100., 500), (102., 0)]) == (100., 500)


def test_no_plan_keeps_every_window_s_part_by_itself(words, domain):
    """450 x 369 in four windows of 242 x 201 took that way for 0.3 % of a step."""
    small = domain.__class__(**{**vars(domain), "nx": 450, "ny": 369, "dx": 3000., "dy": 3000., "dt": 15.})
    for link in (12., 26., 46.):
        ways = [row.way for row in edge_store.choices(small, (225, 185, 2, 2, 242, 201, 16, 1.17), 1, rates(link))]
        assert ways == [edge_store.DOMAIN, edge_store.SENT]
