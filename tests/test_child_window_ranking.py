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

    monkeypatch.setattr(ap, "_offline_choices", unexpected)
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
    assert d.stream and d.store == "host" and d.nbuffers == 2
    assert d.halo == (18 if diagnostics else 16)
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
def test_neighbouring_valid_grids_keep_an_overlapped_schedule(nx, ny, diagnostics):
    cost = []
    for x in (nx - 3, nx, nx + 3):
        d = plan(child(x, ny, diagnostics)).decision
        assert d.nbuffers == 2 and d.ntiles > 3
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


def test_score_accounts_for_both_directions_and_pipeline_fill():
    shape = (250, 330, 3, 2, 272, 346, 16, 1.141)
    def cost(nbuff, size, duplex):
        return ap._offline_step_ms(shape, 49, nbuff, size, duplex=duplex)

    assert cost(2, 7e9, True) < cost(1, 7e9, True)
    assert cost(2, 7e9, True) < cost(2, 7e9, False)
    assert cost(2, 9e9, True) > cost(2, 7e9, True)
