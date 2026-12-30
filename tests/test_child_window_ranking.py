"""The speed model only ranks legal host windows of automatic children."""
from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import arwen_plus, streaming as st
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from tilestream import autoplan as ap
from test_child_workspace import DEVICE, FREE, door, mapped, plan  # noqa: F401
from test_whole_nssl_pricing import measured_mode  # noqa: F401


@pytest.fixture(autouse=True)
def fast_child(door, monkeypatch):
    # Run the same configuration selection as the command, independently
    # of any arithmetic choices a previous test made in this process.
    monkeypatch.delenv("ARWEN_PLUS", raising=False)
    with arwen_plus.offline_child_scope():
        arwen_plus.settle_child(mapped())
        yield


def child(nx, ny, diagnostics):
    cfg = mapped(nx=nx, ny=ny, nwp_diagnostics=int(diagnostics),
                 uh_layers=int(diagnostics))
    if diagnostics and hasattr(cfg, "enable_severe_diagnostics"):
        cfg = replace(cfg, enable_severe_diagnostics=True)
    return cfg


def test_resident_price_precedes_layout_ranking(monkeypatch):
    def unexpected(*args, **kw):
        pytest.fail("resident admission must not try a tiled layout")

    monkeypatch.setattr(ap, "fill_room", unexpected)
    assert plan(mapped()).mode == "resident"
    assert plan(child(699, 630, True)).mode == "resident"
    assert plan(child(750, 630, False)).mode == "resident"


@pytest.mark.parametrize("nx, ny", [(750, 630), (750, 660), (800, 700), (840, 840),
                                     (924, 840), (1000, 900)])
@pytest.mark.parametrize("diagnostics", [False, True])
def test_auto_prefetch_geometry_and_budget(nx, ny, diagnostics):
    cfg = child(nx, ny, diagnostics)
    p = plan(cfg)
    d = p.decision
    if not diagnostics and (nx, ny) == (750, 630):
        assert not d.stream
        return
    assert d.stream and d.store == "host"
    assert d.nbuffers == 2 or d.detail["card_home_bytes"] > 0       # One buffer keeps the busiest fields on the card.
    # 4 substeps, the limiter's cell, and with the severe diagnostics the two cells the gust reads beyond it.
    assert d.halo == 10 + 6 + 1 + (2 if diagnostics else 0)
    assert 0 < d.resident_bytes <= d.budget_bytes
    assert d.detail["predicted_ms"] > 0
    machine = ap.Machine(FREE, 62 * 2**30, device_profile=DEVICE)
    with mynn_pricing_memory(total_bytes=16_611_278_848, free_bytes=FREE):
        env = st.streamed_envelope(cfg, p.options, machine=machine,
                                   decision=d, resident_estimate=p.estimate)
    assert env.peak_vram_bytes == d.resident_bytes
    assert env.pinned_bytes <= machine.host_budget_bytes
    assert (env.window_nx, env.window_ny) == d.detail["balanced_window"]


@pytest.mark.parametrize("nx,ny,diagnostics", [(750, 660, False), (750, 630, True)])
def test_neighbouring_grids_take_the_same_time(nx, ny, diagnostics):
    cost = []
    for x in (nx - 3, nx, nx + 3):
        d = plan(child(x, ny, diagnostics)).decision
        assert d.stream and d.ntiles >= 2
        cost.append(d.detail["predicted_ms"])
    assert max(cost) < 1.05 * min(cost)


def test_serial_fallback_must_respect_redundancy_and_price():
    cfg = child(750, 660, False)
    machine = ap.Machine(FREE, 62 * 2**30, device_profile=DEVICE)
    # 3x1 fits once, twice needs more VRAM. 2x2 exceeds the caller's
    # explicit redundancy ceiling, so the serial plan remains useful.
    with mynn_pricing_memory(total_bytes=16_611_278_848, free_bytes=FREE):
        p = dp.price_child(cfg, st.StreamingOptions(mode="auto", max_redundancy=1.09),
                           machine=machine, basis=dp.MEASURED_BASIS, profile=DEVICE,
                           parent_top_pa=6000., forcing_intervals=1)
    d = p.decision
    assert d.stream and d.nbuffers == 1 and d.redundancy <= 1.09
    assert d.resident_bytes <= d.budget_bytes


#: An RTX 5070 Ti on its own link, and the same card on a link of 12 GB/s.
FAST = ap.TransferRates(45., 21., 45., 21., 17.5, 4.8, 30., 610.)
SLOW = replace(FAST, h2d=12., d2h=12., h2d_pitch=12., d2h_pitch=12.)


def test_score_accounts_for_both_directions_and_pipeline_fill():
    shape = (250, 330, 3, 2, 272, 346, 16, 1.141)
    def cost(nbuff, up, down, rates=FAST, **kw):
        return ap._nest_host_ms(shape, 49, nbuff, up, down, rates, **kw)

    assert cost(2, 3.9e9, 2.6e9) < cost(1, 3.9e9, 2.6e9)
    assert cost(1, 4.9e9, 2.6e9) > cost(1, 3.9e9, 2.6e9) and cost(1, 3.9e9, 3.6e9) > cost(1, 3.9e9, 2.6e9)
    assert cost(2, 3.9e9, 2.6e9, SLOW) > cost(2, 3.9e9, 2.6e9)
    # What the home on the card takes over is copied there, far faster than over the link.
    assert cost(2, 0, 0, SLOW, on_card=6.5e9) < cost(2, 3.9e9, 2.6e9, SLOW)


@pytest.mark.parametrize("nbuff", [1, 2])
@pytest.mark.parametrize("shape", [(700, 630, 1, 1, 700, 630, 0, 1.), (350, 210, 2, 3, 370, 234, 18, 1.18),
                                   (234, 210, 3, 3, 258, 234, 18, 1.23), (88, 74, 8, 9, 124, 110, 18, 2.2)])
def test_no_layout_is_estimated_faster_than_the_columns_it_computes(shape, nbuff):
    """The whole nest took 252 ms a step on this card.  Windows compute its columns and the overlaps again."""
    columns = shape[2] * shape[3] * shape[4] * shape[5] / 441_000
    whole = ap._nest_solve_ms((700, 630, 1, 1, 700, 630, 0, 1.), 49, FAST)
    assert whole == pytest.approx(252, rel=.02)
    assert ap._nest_host_ms(shape, 49, nbuff, 0, 0, FAST) >= ap.SIDE_BY_SIDE * whole * columns
