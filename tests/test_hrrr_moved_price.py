"""A moved native ring keeps deeper donors and extra knot storage."""
from dataclasses import replace

from gpuwm.ingest import lateral_bc, preparation_price as cost


def test_moved_band_prices_wide_workers_and_hourly_knots(monkeypatch):
    from test_hrrr_preparation_priced import _hrrr_experiment
    from tools.hrrr_single_domain_benchmark import native_preparation_price

    cfg = replace(_hrrr_experiment(1200, 1000, 49, 48).root.run,
                  dx=3000., dy=3000., lbc_hydrometeor_envelope_km=25.)
    seen = []
    original = cost._strip_config
    def observe(cfg, width):
        seen.append(width)
        return original(cfg, width)
    monkeypatch.setattr(cost, "_strip_config", observe)
    monkeypatch.setattr(lateral_bc, "ring_motion_off_reason", lambda c: None)

    def price(chained):
        return native_preparation_price(cfg, forcing_times=49, prepare_workers=2,
                                       host_return=True, chained=chained).native_batches
    moved = price(False)
    assert seen[-1] == 24
    assert price(True).host_bytes < moved.host_bytes
    monkeypatch.setattr(lateral_bc, "ring_motion_off_reason", lambda c: "held")
    held = price(False)
    assert seen[-1] == cfg.spec_bdy_width
    assert moved.device_bytes >= held.device_bytes
    assert moved.host_bytes > held.host_bytes
