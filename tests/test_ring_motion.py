"""The root's hydrometeor ring moved with the wind between forcing frames.

Hourly frames catch a convective cell at an edge point for minutes.  Served
linear in time it stood there for the hour and streamed in as a straight
band; the 25 km median cap that stopped the bands cut every cell narrower
than half the stretch, about 40% of HRRR's cloud at a 3 km edge.  The ring
now takes what the wind brings to each ring point between the frames
(gpuwm.ingest.lateral_bc.RingMotion).
"""
from __future__ import annotations

from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from gpuwm.ingest import lateral_bc as lb

DX = 3000.0
HOUR = 3600.0


@pytest.fixture
def fast(monkeypatch):
    from gpuwm import numerics
    monkeypatch.setattr(numerics, "peek", lambda: "fast")
    monkeypatch.delenv("GPUWM_RING_MOTION", raising=False)
    monkeypatch.setattr(lb, "WRF_EXACT", False)


def _rates(nz, length, inward_columns_per_hour, along_columns_per_hour=0.0):
    rate = np.full((nz, length), inward_columns_per_hour / HOUR)
    return rate, np.full((nz, length), along_columns_per_hour / HOUR)


def _frame(bands, rates):
    """Every side dry but the west, which carries ``bands`` and ``rates``."""
    nz, length = rates[0].shape
    still = (np.zeros((nz, length)), np.zeros((nz, length)))
    return {side: ((bands, rates) if side == "west" else ({}, still))
            for side in lb._RING_SIDES}


def _band(nz, length, depth, cells):
    band = np.zeros((nz, length, depth), np.float32)
    for (rows, columns, value) in cells:
        band[:, rows, columns] = value
    return band


def _ring_from_bands(start, end, width):
    """The two frames' ring tables, (levels, along, rows) west layout."""
    return start[..., :width], end[..., :width]


def _served_mean(start, end, knots):
    """Time mean of the piecewise-linear ring over the interval."""
    pieces = len(knots) + 1
    return (0.5 * (start + end) + knots.sum(axis=0)) / pieces


def test_a_cell_that_crosses_the_edge_in_the_hour_comes_in_when_the_wind_brings_it(fast):
    """A cell outside the domain at one frame and 6-8 columns in at the next
    (10 m/s inward at 3 km): neither frame has it on the ring, so the linear
    ring and the held ring serve nothing and the cell never enters.  The
    moved ring passes it through the ring rows in the minutes the wind
    carries it across."""
    nz, length, depth, width = 2, 60, 24, 5
    a = _band(nz, length, depth, [])
    b = _band(nz, length, depth, [(slice(40, 43), slice(6, 9), 2e-3)])
    rates = _rates(nz, length, 12.0)
    knots = lb.ring_motion_knots(_frame({"qr": a}, rates), _frame({"qr": b}, rates),
                                 HOUR, width, 6)[("qr", "west")]
    start, end = _ring_from_bands(a, b, width)
    assert not start.any() and not end.any()           # what the old ring had
    # Row 0 sees it at s = 2/6 (column 8) and 3/6 (column 6).
    np.testing.assert_allclose(knots[1:3, :, 40:43, 0], 2e-3, rtol=1e-6)
    assert not knots[:, :, :38].any() and not knots[:, :, 45:].any()
    served = _served_mean(start, end, knots)
    assert served[..., 40:43, 0].min() > 0.2 * 2e-3


def test_a_cell_caught_at_the_edge_moves_on_instead_of_standing_there(fast):
    """A cell on the ring at one frame and 12 columns in at the next: the
    linear ring served it at the edge point for the whole hour (a fixed
    source, half the cell's mass on time mean), which streamed in as a
    straight band.  Moved, it leaves the outer row in the first piece."""
    nz, length, depth, width = 2, 60, 24, 5
    a = _band(nz, length, depth, [(slice(20, 23), slice(0, 3), 3e-3)])
    b = _band(nz, length, depth, [(slice(20, 23), slice(12, 15), 3e-3)])
    rates = _rates(nz, length, 12.0)
    knots = lb.ring_motion_knots(_frame({"qs": a}, rates), _frame({"qs": b}, rates),
                                 HOUR, width, 6)[("qs", "west")]
    start, end = _ring_from_bands(a, b, width)
    linear = 0.5 * (start + end)
    moved = _served_mean(start, end, knots)
    assert linear[0, 21, 0] == pytest.approx(1.5e-3)
    assert 0.0 < moved[0, 21, 0] < 0.2 * linear[0, 21, 0]
    # At s = 1/6 the cell (columns 2-4 then) is on the inner rows.
    np.testing.assert_allclose(knots[0, 0, 21, 2:5], 3e-3, rtol=1e-6)
    assert knots[2:, 0, 21, :].max() == 0.0


def test_a_cell_going_out_is_read_from_the_earlier_frame(fast):
    """Outflow: the ring is read upwind in the earlier frame, which is inside."""
    nz, length, depth, width = 1, 30, 24, 5
    a = _band(nz, length, depth, [(slice(10, 12), slice(6, 8), 1e-3)])
    b = _band(nz, length, depth, [])
    rates = _rates(nz, length, -12.0)                  # 10 m/s outward
    knots = lb.ring_motion_knots(_frame({"qc": a}, rates), _frame({"qc": b}, rates),
                                 HOUR, width, 6)[("qc", "west")]
    # Row 0 at s = 3/6 reads column 6 of the earlier frame.
    np.testing.assert_allclose(knots[2, 0, 10:12, 0], 1e-3, rtol=1e-6)


def test_a_wide_deck_comes_in_whole_and_along_the_edge_it_slides(fast):
    """Broken cloud, which the median cap thinned, comes in as the source has
    it; wind along the edge slides a cell along it."""
    nz, length, depth, width = 1, 80, 24, 5
    column = np.arange(length)
    deck = np.broadcast_to(((column % 4 != 0) * 3e-4)[None, :, None],
                           (nz, length, depth)).astype(np.float32)
    rates = _rates(nz, length, 6.0)
    knots = lb.ring_motion_knots(_frame({"qc": deck}, rates), _frame({"qc": deck}, rates),
                                 HOUR, width, 6)[("qc", "west")]
    np.testing.assert_allclose(knots, np.broadcast_to(deck[..., :width], knots.shape))
    cell = _band(nz, length, depth, [(slice(30, 32), slice(0, 24), 1e-3)])
    moved = _band(nz, length, depth, [(slice(42, 44), slice(0, 24), 1e-3)])
    slide = lb.ring_motion_knots(_frame({"qr": cell}, _rates(nz, length, 0.0, 12.0)),
                                 _frame({"qr": moved}, _rates(nz, length, 0.0, 12.0)),
                                 HOUR, width, 6)[("qr", "west")]
    np.testing.assert_allclose(slide[2, 0, 36:38, 0], 1e-3, rtol=1e-6)   # half way


def test_the_south_and_north_knots_keep_their_table_layout(fast):
    nz, length, depth, width = 1, 40, 24, 5
    a = _band(nz, length, depth, [(slice(5, 7), slice(0, 2), 1e-3)])
    rates = _rates(nz, length, 6.0)
    frame = {side: ({"qr": a}, rates) for side in lb._RING_SIDES}
    knots = lb.ring_motion_knots(frame, frame, HOUR, width, 4)
    assert knots[("qr", "west")].shape == (3, nz, length, width)
    assert knots[("qr", "south")].shape == (3, nz, width, length)
    np.testing.assert_array_equal(knots[("qr", "south")],
                                  np.swapaxes(knots[("qr", "west")], -1, -2))


def test_band_rates_point_inward_on_every_side():
    """10 m/s from the west at 3 km: 12 columns an hour into the domain at the
    west edge, out of it at the east, along the south and north edges."""
    nz, ny, nx, b = 2, 30, 40, 8
    u = np.full((nz, ny, nx + 1), 10.0)
    v = np.zeros((nz, ny + 1, nx))
    rates = lb._band_rates(u, v, None, b, DX)
    per_hour = {side: (inward[0, 0] * HOUR, along[0, 0] * HOUR)
                for side, (inward, along) in rates.items()}
    assert per_hour["west"] == pytest.approx((12.0, 0.0))
    assert per_hour["east"] == pytest.approx((-12.0, 0.0))
    assert per_hour["south"] == pytest.approx((0.0, 12.0))
    assert per_hour["north"] == pytest.approx((0.0, 12.0))
    assert rates["west"][0].shape == (nz, ny) and rates["south"][0].shape == (nz, nx)
    v = np.full((nz, ny + 1, nx), -5.0)
    rates = lb._band_rates(np.zeros_like(u), v, 2.0 * np.ones((ny, nx)), b, DX)
    assert rates["north"][0][0, 0] * HOUR == pytest.approx(12.0)
    assert rates["south"][0][0, 0] * HOUR == pytest.approx(-12.0)


def test_the_plan_is_on_by_default_and_off_where_the_held_ring_stays(fast, monkeypatch):
    from gpuwm import numerics
    cfg = SimpleNamespace(dx=DX, spec_bdy_width=5, lbc_hydrometeor_envelope_km=25.0)
    plan = lb.ring_motion_plan(cfg)
    assert plan == lb.RingMotionPlan(24, DX)
    assert lb.ring_motion_plan(SimpleNamespace(dx=2250.0)).columns == 32
    assert lb.ring_motion_plan(
        SimpleNamespace(dx=DX, lbc_hydrometeor_envelope_km=0.0)) is None
    monkeypatch.setenv("GPUWM_RING_MOTION", "off")
    assert lb.ring_motion_plan(cfg) is None
    monkeypatch.delenv("GPUWM_RING_MOTION")
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    assert lb.ring_motion_plan(cfg) is None
    assert lb.ring_motion_off_reason(cfg) == "strict numerics"


def _interval_with_motion(knots_west, start_west, end_west, pieces):
    nz, length, width = start_west.shape
    sides = {}
    for side in lb._RING_SIDES:
        if side == "west":
            sides[side] = lb.SideBoundary(start_west, (end_west - start_west) / HOUR)
        else:
            zero = np.zeros((nz, width, length) if side in ("south", "north")
                            else (nz, length, width), np.float32)
            sides[side] = lb.SideBoundary(zero, zero)
    interval = lb.BoundaryInterval(0.0, HOUR, {"qr": lb.FieldBoundary(**sides)})
    return lb.attach_ring_motion(interval, lb.RingMotion(
        pieces, MappingProxyType({("qr", "west"): knots_west})))


def test_each_piece_is_served_on_the_line_the_kernels_read():
    """value + t * tendency, with t from the interval start as every boundary
    kernel reads it, meets the piece's two knots."""
    rng = np.random.default_rng(3)
    nz, length, width, pieces = 2, 12, 5, 6
    start = rng.random((nz, length, width), np.float32) * 1e-3
    end = rng.random((nz, length, width), np.float32) * 1e-3
    knots = rng.random((pieces - 1, nz, length, width), np.float32) * 1e-3
    interval = _interval_with_motion(knots, start, end, pieces)
    points = [start, *knots, start + HOUR * ((end - start) / HOUR)]
    span = HOUR / pieces
    lb.reset_hydrometeor_ring_ledger()
    for piece in range(pieces):
        tables = lb._moving_host_sides(interval, piece)
        value, tendency = tables[("qr", "west", "value")], tables[("qr", "west", "tendency")]
        for t, want in ((piece * span, points[piece]), ((piece + 1) * span, points[piece + 1])):
            np.testing.assert_allclose(value + np.float32(t) * tendency, want,
                                       rtol=2e-4, atol=1e-8)
        assert not tables[("qr", "east", "value")].any()


def test_the_forecast_serves_the_piece_its_clock_is_in_and_records_it(fast, monkeypatch):
    """The resident tables are rewritten as the clock enters each piece; the
    run record says the ring was moved and how much of the source it took."""
    rng = np.random.default_rng(5)
    nz, length, width, pieces = 1, 10, 5, 6
    start = rng.random((nz, length, width), np.float32) * 1e-3
    end = rng.random((nz, length, width), np.float32) * 1e-3
    knots = rng.random((pieces - 1, nz, length, width), np.float32) * 1e-3
    interval = _interval_with_motion(knots, start, end, pieces)
    device = {"qr": SimpleNamespace(**{
        side: SimpleNamespace(value=np.array(getattr(interval.fields["qr"], side).value),
                              tendency=np.array(getattr(interval.fields["qr"], side).tendency),
                              time_law=None)
        for side in lb._RING_SIDES})}
    resident = SimpleNamespace(ring_held=set(), external_reload_count=0,
                               streaming_external=False, clock=None)
    state = SimpleNamespace(_lateral_boundary_device=resident, _host_setup_state=True,
                            elapsed_seconds=0.0)
    monkeypatch.setattr(lb, "_resident_interval", lambda s, iv: SimpleNamespace(fields=device))
    cfg = SimpleNamespace(dx=DX)
    lb.reset_hydrometeor_ring_ledger()
    for elapsed, piece in ((0.0, 0), (650.0, 1), (1300.0, 2), (3599.0, 5)):
        state.elapsed_seconds = elapsed
        lb._held_resident_interval(state, cfg, interval)
        want = lb._moving_host_sides(interval, piece)
        np.testing.assert_array_equal(device["qr"].west.value, want[("qr", "west", "value")])
        np.testing.assert_array_equal(device["qr"].west.tendency,
                                      want[("qr", "west", "tendency")])
        assert len([key for key in resident.ring_held if key[:2] == (id(interval), 0)]) == 1
    receipt = lb.hydrometeor_ring_receipt(cfg, ("qr",))
    assert receipt["moved_intervals"] == 1
    assert receipt["rule"].startswith("moved with the wind")
    assert 0.0 < receipt["served_fraction_of_source"]["qr"] < 3.0


def test_strict_numerics_serve_the_held_ring_byte_for_byte(monkeypatch):
    """An interval carrying a moved ring is held, as before, under strict numerics."""
    from gpuwm import numerics
    monkeypatch.setattr(numerics, "peek", lambda: "strict")
    nz, length, width = 1, 40, 5
    start = np.zeros((nz, length, width), np.float32)
    start[:, 10:12] = 2e-3                        # one narrow cell: the cap cuts it
    interval = _interval_with_motion(np.ones((5, nz, length, width), np.float32),
                                     start, start, 6)
    assert lb._served_ring_motion(SimpleNamespace(), SimpleNamespace(dx=DX), interval) is None
    held = lb._held_host_sides(interval, lb.ring_cell_radius(SimpleNamespace(dx=DX)))
    assert not held[("qr", "west", "value")].any()


class _FakeState:
    """Enough of a DomainState for StateBoundaryFrames.add_state."""

    def __init__(self, qr, u, v):
        self.qr, self.u, self.v = qr, u, v
        nz, ny, nx = qr.shape
        self.mup = np.zeros((ny, nx), np.float32)
        self.msft = np.ones((ny, nx), np.float32)
        self.has_msf = False


def test_the_builder_moves_the_ring_and_the_prepared_cache_keeps_it(fast, monkeypatch, tmp_path):
    """Two frames through StateBoundaryFrames: the interval carries the moved
    ring, and a prepared cache written and read back carries the same knots."""
    nz, ny, nx = 2, 40, 50
    qr0 = np.zeros((nz, ny, nx), np.float32)
    qr1 = np.zeros((nz, ny, nx), np.float32)
    qr1[:, 20:23, 6:9] = 2e-3                     # came in from the west
    u = np.full((nz, ny, nx + 1), 10.0, np.float32)
    v = np.zeros((nz, ny + 1, nx), np.float32)

    def items(state):
        yield "u", np.zeros((nz, ny, nx + 1), np.float32)
        yield "v", np.zeros((nz, ny + 1, nx), np.float32)
        yield "mu", np.zeros((1, ny, nx), np.float32)
        yield "qr", state.qr

    monkeypatch.setattr(lb, "_coupled_device_field_names", lambda s: ("mu", "qr", "u", "v"))
    monkeypatch.setattr(lb, "_coupled_device_field_items", items)
    plan = lb.ring_motion_plan(SimpleNamespace(dx=DX, spec_bdy_width=5))
    frames = lb.StateBoundaryFrames(spec_bdy_width=5, motion=plan)
    frames.add_state(_FakeState(qr0, u, v), index=0)
    frames.add_state(_FakeState(qr1, u, v), index=1)
    interval = frames.interval(0, (0.0, HOUR))
    motion = lb.interval_ring_motion(interval)
    assert motion is not None and motion.pieces == 6
    knots = motion.knots[("qr", "west")]
    assert knots[1:3, :, 20:23, 0].min() > 1e-3
    assert ("qr", "east") not in motion.knots           # dry band on both frames
    assert frames.retained_bytes > 0
    held = lb.StateBoundaryFrames(spec_bdy_width=5)
    held.add_state(_FakeState(qr0, u, v), index=0)
    held.add_state(_FakeState(qr1, u, v), index=1)
    assert lb.interval_ring_motion(held.interval(0, (0.0, HOUR))) is None

    from gpuwm.ingest import prepared_cache as pc
    row = {"start_seconds": 0.0, "end_seconds": HOUR, "fields": sorted(interval.fields),
           pc.RING_MOTION_PIECES_KEY: motion.pieces}
    arrays = {f"lbc/0/qr/west/{pc.RING_MOTION_KEY}": knots}
    bare = lb.BoundaryInterval(0.0, HOUR, interval.fields)
    read = pc.read_ring_motion(row, bare, 0, arrays.__contains__, arrays.__getitem__)
    np.testing.assert_array_equal(read.ring_motion.knots[("qr", "west")], knots)
    with pytest.raises(pc.PreparedCacheCorruptError):
        pc.read_ring_motion({**row, pc.RING_MOTION_PIECES_KEY: 3}, bare, 0,
                            arrays.__contains__, arrays.__getitem__)


def test_an_hrrr_side_strip_as_deep_as_the_band_reads_what_the_whole_domain_reads(fast):
    """The HRRR preparer initializes only four side strips per hour; made as
    deep as the band, a strip gives the west band and winds the whole
    domain gives, and the interval built from two hours carries the moved
    ring."""
    rng = np.random.default_rng(11)
    nz, ny, nx = 2, 40, 50
    cfg = SimpleNamespace(dx=DX, spec_bdy_width=5)
    depth = lb.ring_motion_band_columns(cfg, ny, nx)
    assert depth == 19
    assert lb.ring_motion_band_columns(cfg, 1059, 1799) == 24
    assert lb.ring_motion_band_columns(cfg, 10, 10) is None
    qr = rng.random((nz, ny, nx)) * 1e-3
    whole = _FakeState(qr, rng.random((nz, ny, nx + 1)) * 20 - 10,
                       rng.random((nz, ny + 1, nx)) * 20 - 10)
    strip = _FakeState(qr[..., :depth], whole.u[..., :depth + 1], whole.v[..., :depth])
    full = lb.ring_bands({"qr": qr, "theta": qr}, whole, depth, DX)
    west = lb.ring_bands({"qr": qr[..., :depth]}, strip, depth, DX, ("west",))
    assert set(west) == {"west"} and set(full) == set(lb._RING_SIDES)
    np.testing.assert_array_equal(west["west"][0]["qr"], full["west"][0]["qr"])
    for got, want in zip(west["west"][1], full["west"][1]):
        np.testing.assert_allclose(got, want)
    zero = np.zeros((nz, ny, 5), np.float32)
    sides = {side: lb.SideBoundary(zero if side in ("west", "east") else
                                   np.zeros((nz, 5, nx), np.float32),
                                   zero if side in ("west", "east") else
                                   np.zeros((nz, 5, nx), np.float32))
             for side in lb._RING_SIDES}
    interval = lb.BoundaryInterval(0.0, HOUR, {"qr": lb.FieldBoundary(**sides)})
    assert lb.attach_moved_ring(interval, full, None, 5) is interval
    assert lb.interval_ring_motion(interval) is None
    moved = lb.attach_moved_ring(interval, full, full, 5)
    assert lb.interval_ring_motion(moved).pieces == 6
    assert lb.interval_ring_motion(moved).knots[("qr", "west")].shape == (5, nz, ny, 5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("side", lb._RING_SIDES)
def test_the_rust_ring_equals_the_numpy_statements_it_replaced(dtype, side):
    """Knots bit for bit, the band's mean wind to its last digits, on every
    side, with winds past the band, a dry frame and a two-column edge."""
    from gpuwm.ingest import host_arrays
    from tests import numpy_references as ref

    rng = np.random.default_rng(17)
    nz, ny, nx = 3, 46, 58
    u = (rng.random((nz, ny, nx + 1)) * 90 - 45).astype(dtype)
    v = (rng.random((nz, ny + 1, nx)) * 90 - 45).astype(dtype)
    msft = (0.9 + 0.2 * rng.random((ny, nx))).astype(dtype)
    for factor in (None, msft):
        got = lb._band_rates(u, v, factor, 19, DX, (side,))[side]
        want = ref.ring_band_wind(*(None if part is None else part.astype(np.float64) for part in (u, v, factor)),
                                  19, DX, side)
        for one, other in zip(got, want):
            np.testing.assert_allclose(one, other, rtol=1e-12, atol=1e-18)
    length = ny if side in ("west", "east") else nx
    a, b = (np.where(rng.random((nz, length, 19)) < 0.5, rng.random((nz, length, 19)) * 1e-3, 0).astype(np.float32)
            for _ in range(2))
    winds = [(rng.random((nz, length)) * 60 - 30) / HOUR for _ in range(4)]
    for first, second in ((a, b), (a, None), (None, b)):
        got = host_arrays.ring_knots(first, second, winds, side, HOUR, 5, 6)
        want = ref.ring_knots(first, second, winds, side, HOUR, 5, 6)
        assert got.dtype == np.float32 and got.tobytes() == want.tobytes()
    thin = [wind[:, :2] for wind in winds]
    assert (host_arrays.ring_knots(a[:, :2, :5], b[:, :2, :5], thin, side, HOUR, 5, 6).tobytes()
            == ref.ring_knots(a[:, :2, :5], b[:, :2, :5], thin, side, HOUR, 5, 6).tobytes())


def test_a_checkpoint_keeps_which_intervals_were_moved():
    """A run resumed from a checkpoint states the rule its earlier intervals had."""
    nz, length, width = 1, 12, 5
    start = np.full((nz, length, width), 1e-3, np.float32)
    interval = _interval_with_motion(np.full((5, nz, length, width), 1e-3, np.float32), start, start, 6)
    lb.reset_hydrometeor_ring_ledger()
    lb._moving_host_sides(interval, 0)
    saved = lb.hydrometeor_ring_checkpoint()
    lb.reset_hydrometeor_ring_ledger()
    assert lb.hydrometeor_ring_receipt(SimpleNamespace(dx=DX), ("qr",))["moved_intervals"] == 0
    import json
    lb.reset_hydrometeor_ring_ledger(json.loads(json.dumps(saved)))
    receipt = lb.hydrometeor_ring_receipt(SimpleNamespace(dx=DX), ("qr",))
    assert receipt["moved_intervals"] == 1 and receipt["rule"].startswith("moved with the wind")
    assert receipt["served_fraction_of_source"]["qr"] == pytest.approx(1.0)
    assert lb.hydrometeor_ring_checkpoint() == saved
    lb.reset_hydrometeor_ring_ledger()


def test_an_interval_is_priced_with_its_knots(fast):
    """A forecast holds the knots of every interval it loads, so the price of
    an interval names them: six ten-minute pieces to an hour, five knots."""
    nz, ny, nx = 2, 40, 50
    snapshot = {"mu": np.zeros((1, ny, nx)), "qr": np.zeros((nz, ny, nx)), "qv": np.zeros((nz, ny, nx))}
    cfg = SimpleNamespace(dx=DX, spec_bdy_width=5)
    prices = []
    for motion in (None, lb.ring_motion_plan(cfg), lb.ring_motion_plan(cfg, (0.0, 3 * HOUR))):
        frames = lb.StateBoundaryFrames(spec_bdy_width=5, motion=motion)
        frames.add_snapshot(snapshot, index=0)
        prices.append(frames.interval_host_bytes)
    ring = nz * 5 * 2 * (ny + nx)
    assert prices[1] - prices[0] == 5 * 4 * ring
    assert prices[2] - prices[0] == 17 * 4 * ring


def test_the_plan_says_what_the_ring_will_do(fast, monkeypatch):
    cfg = SimpleNamespace(dx=DX, specified=True, nested=False)
    assert "the wind carries them" in lb.hydrometeor_ring_plan(cfg, ("qc", "qr"), HOUR)["sentence"]
    monkeypatch.setenv("GPUWM_RING_MOTION", "off")
    assert "capped" in lb.hydrometeor_ring_plan(cfg, ("qc", "qr"), HOUR)["sentence"]


def test_a_tile_never_brings_back_an_earlier_piece(fast, monkeypatch):
    """Tiles keep a copy of their forcing on the card and put it back at their
    turn.  The copy holds one piece of the moved ring: at the next piece it is
    written anew, not put back."""
    cp = pytest.importorskip("cupy")
    calls = []
    fake = SimpleNamespace(ptr=7, is_capturing=lambda: False)
    monkeypatch.setattr(cp.cuda, "get_current_stream", lambda: fake)
    monkeypatch.setattr(cp, "copyto", lambda target, source: np.copyto(target, source))
    from gpuwm.core import regional_speed as rs
    monkeypatch.setattr(rs, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(rs, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(lb, "WRF_EXACT", False)
    nz, length, width = 1, 12, 5
    start = np.zeros((nz, length, width), np.float32)
    knots = np.stack([np.full_like(start, (k + 1) * 1e-3) for k in range(5)])
    source = _interval_with_motion(knots, start, start, 6)
    windows = [lb.BoundaryInterval(0.0, HOUR, source.fields) for _ in range(2)]
    for window in windows:
        object.__setattr__(window, "ring_window", (source, {}))
    live = np.zeros(4, np.float32)
    cells = [[np.zeros(4, np.float32), None, None, None] for _ in windows]
    resident = SimpleNamespace(packed_forcing=live, active_host_interval_id=None, external_reload_count=0,
                               ring_held=set(), intervals=("tables",), clock=None)
    state = SimpleNamespace(_lateral_boundary_device=resident, elapsed_seconds=0.0)

    def written(s, cfg, interval):
        tile = next(k for k, window in enumerate(windows) if window is interval)
        piece = lb._ring_piece(s, resident, source, source.ring_motion)
        calls.append((tile, piece))
        live[...] = 10 * tile + piece
        resident.active_host_interval_id = id(interval)
        resident.external_reload_count += 1
        return "tables"

    monkeypatch.setattr(lb, "_held_original", written)
    cfg = SimpleNamespace(dx=DX)
    for elapsed in (0.0, 300.0, 700.0, 900.0):
        for tile in (0, 1):
            state.elapsed_seconds = elapsed
            resident.active_host_interval_id, resident._forcing_cell = None, cells[tile]
            assert lb._held_resident_interval(state, cfg, windows[tile]) == "tables"
            assert live[0] == 10 * tile + int(elapsed // 600)
    assert calls == [(0, 0), (1, 0), (0, 1), (1, 1)]     # once per tile and piece, put back between
    lb.reset_hydrometeor_ring_ledger()


def _with_motion(boundaries, name):
    """``boundaries`` with a two-piece moved ring on field ``name`` of every interval."""
    for number, interval in enumerate(boundaries.intervals):
        table = interval.fields[name].west.value
        lb.attach_ring_motion(interval, lb.RingMotion(2, MappingProxyType(
            {(name, "west"): np.full((1, *table.shape), number + 0.5, np.float32)})))
    return boundaries


def test_a_forecast_restored_from_its_prepared_cache_gets_the_moved_ring(monkeypatch, tmp_path):
    """Until a real run showed the held ring in its record, the restore a forecast starts from read
    the interval tables without the knots written beside them."""
    from gpuwm.ingest.prepared_cache import restore_prepared_cache
    from tests import test_exact_theta_routes as routes
    build = lb.build_state_lateral_boundaries
    monkeypatch.setattr(lb, "build_state_lateral_boundaries", lambda *a, **k: _with_motion(build(*a, **k), "qv"))
    path, run, _, _, static, _ = routes._prepared_cache(tmp_path)
    restored = restore_prepared_cache(path, expected_identity={"source": "routes"}, cfg=run, static=static,
                                      array_module=np)
    motion = lb.interval_ring_motion(restored.boundaries.intervals[0])
    assert motion is not None and motion.pieces == 2
    assert set(np.unique(motion.knots[("qv", "west")])) == {np.float32(0.5)}


def test_a_cache_extended_by_an_hour_keeps_both_hours_moved_rings(tmp_path):
    from gpuwm.ingest import prepared_cache as pc
    from tests import test_prepared_cache as caches
    prior, suffix, extended = caches._extension_identities()
    for name, identity, (initial, met, boundaries), sealed in (
            ("prior", prior, caches._fixture(), True), ("suffix", suffix, caches._suffix_fixture(), False)):
        pc.write_prepared_cache(tmp_path / name, identity=identity, initial_result=initial, met=met,
                                boundaries=_with_motion(boundaries, "u"),
                                **({"sealed_forcing_extension": True} if sealed else {}))
    pc.extend_prepared_cache(
        tmp_path / "extended", predecessor=tmp_path / "prior", suffix=tmp_path / "suffix", identity=extended,
        metadata={"forcing_hours": [0, 1, 2]},
        source_manifest_extension=caches._manifest_extension(prior, extended),
        bridge_manifest_extension=caches._bridge_extension(prior, suffix, extended))
    reader = pc.PreparedCacheReader(tmp_path / "extended", expected_identity=extended)
    rows = reader.header["metadata"]["lbc"]["intervals"]
    assert [row[pc.RING_MOTION_PIECES_KEY] for row in rows] == [2, 2]
    assert all(f"lbc/{hour}/u/west/{pc.RING_MOTION_KEY}" in reader.arrays for hour in (0, 1))


def test_a_digital_filter_reads_the_held_ring_and_the_forecast_after_it_the_moved_one(fast, monkeypatch):
    """The filter's backward pass reads the first interval's line up to an hour before its start.  On the
    first ten-minute piece's slope a cell leaving the edge came out at seven times its own rain there."""
    nz, length, width, pieces = 1, 40, 5, 6
    start = np.full((nz, length, width), 1e-3, np.float32)
    interval = _interval_with_motion(np.zeros((pieces - 1, *start.shape), np.float32), start, start, pieces)
    device = {"qr": SimpleNamespace(**{side: SimpleNamespace(
        value=np.array(getattr(interval.fields["qr"], side).value),
        tendency=np.array(getattr(interval.fields["qr"], side).tendency), time_law=None) for side in lb._RING_SIDES})}
    resident = SimpleNamespace(ring_held=set(), external_reload_count=0, streaming_external=False, clock=None)
    state = SimpleNamespace(_lateral_boundary_device=resident, _host_setup_state=True)
    monkeypatch.setattr(lb, "_resident_interval", lambda s, iv: SimpleNamespace(fields=device))
    cfg, west = SimpleNamespace(dx=DX), device["qr"].west
    lb.reset_hydrometeor_ring_ledger()

    def serve(elapsed):
        state.elapsed_seconds = elapsed
        lb._held_resident_interval(state, cfg, interval)
        return west.value + np.float32(elapsed) * west.tendency

    state._dfi_boundary_start = -HOUR
    for elapsed in (0.0, -HOUR, 1800.0):
        np.testing.assert_allclose(serve(elapsed), start, rtol=1e-6)
    del state._dfi_boundary_start
    assert serve(300.0).max() == pytest.approx(5e-4, rel=1e-4)      # half way to the first knot, which is dry
    assert lb.hydrometeor_ring_receipt(cfg, ("qr",))["moved_intervals"] == 1
    state._dfi_boundary_start = -HOUR
    np.testing.assert_allclose(serve(0.0), start, rtol=1e-6)
    del state._dfi_boundary_start
    assert serve(300.0).max() == pytest.approx(5e-4, rel=1e-4)
    lb.reset_hydrometeor_ring_ledger()


def test_every_preparation_with_source_clouds_builds_the_moved_ring():
    """An ensemble member prepared from a shared posted source was built without the motion its control had."""
    import ast
    from pathlib import Path
    import gpuwm
    root = Path(gpuwm.__file__).parent
    held = {"ingest/preparation_prewarm.py", "warm_kernels.py"}     # compile kernels, no forecast
    without = set()
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "StateBoundaryFrames(" in text:
            for node in ast.walk(ast.parse(text)):
                if (isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None))
                        == "StateBoundaryFrames" and not any(word.arg == "motion" for word in node.keywords)):
                    without.add(path.relative_to(root).as_posix())
    assert without == held


def test_each_packed_member_gets_the_piece_its_clock_is_in(fast):
    """THE BREAKAGE THIS PREVENTS: members of an ensemble that share a card had one line an hour for the clouds and rain
    at their edges, where a member alone has a line for each ten minutes: other clouds at the edges, and with them
    another forecast."""
    from gpuwm.config import RunConfig
    from gpuwm.ensemble.batch_boundaries import MemberBoundaryTables

    nz, ny, nx, width = 4, 14, 16, 5
    rng = np.random.default_rng(3)
    shapes = {"u": (nz, ny, nx + 1), "v": (nz, ny + 1, nx), "theta": (nz, ny, nx), "phi": (nz + 1, ny, nx),
              "mu": (ny, nx), "qv": (nz, ny, nx), "qc": (nz, ny, nx), "qr": (nz, ny, nx)}

    def boundaries(moved):
        made = lb.build_lateral_boundaries(
            [{name: rng.random(shape) + 1.0 for name, shape in shapes.items()} for _ in range(3)],
            [0.0, 3600.0, 7200.0], spec_bdy_width=width)
        for interval in made.intervals if moved else ():
            lb.attach_ring_motion(interval, lb.RingMotion(6, MappingProxyType({
                (name, side): rng.random((5, *getattr(interval.fields[name], side).value.shape)).astype(np.float32)
                for name in ("qc", "qr") for side in ("west", "east", "south", "north")})))
        return made

    members = boundaries(True), boundaries(True), boundaries(False)     # one whose source brought no moved ring
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, ztop=16000.0, dt=20.0, run_seconds=7200.0, moist=True,
                    mp_physics=8, specified=True, spec_bdy_width=width, spec_zone=1, relax_zone=4)
    tables = MemberBoundaryTables.from_prepared(members, cfg, array_module=np, available_bytes=2**30)
    radius = lb.ring_cell_radius(cfg)
    for elapsed, interval, piece in ((0.0, 0, 0), (580.0, 0, 0), (600.0, 0, 1), (3580.0, 0, 5), (3600.0, 1, 0),
                                     (5400.0, 1, 3), (20.0, 0, 0)):     # the last: a run that starts again
        chosen = tables.select(SimpleNamespace(elapsed_seconds=elapsed, dt_fp32=np.float32(20.0),
                                               dtbc_launch_fp32=np.float32(elapsed % 3600.0)))
        assert chosen.interval == interval
        for member, source in enumerate(members):
            alone = (lb._held_host_sides(source.intervals[interval], radius) if member == 2
                     else lb._moving_host_sides(source.intervals[interval], piece))
            assert len(alone) == 16
            for (name, side, item), table in alone.items():
                assert tables.value(chosen, name, side, item)[member].tobytes() == table.tobytes(), (elapsed, member, name, side)
    assert [row.pieces for ledger in tables.ring_ledgers[:2] for row in ledger.values()] == [6] * 4
    assert not any(isinstance(row, lb._MovedRow) for row in tables.ring_ledgers[2].values())
