"""The two DA volumes are analysis work, separate from the PBL call."""
from dataclasses import replace

import pytest

from gpuwm.core import child_memory as cm
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from gpuwm.downscale_pricing import PRICING_EPOCH
from gpuwm.experiment import experiment_from_run_config
from test_shin_noah_child_price import fast_child, suite  # noqa: F401
from test_child_workspace import DEVICE, FREE, door, measured_mode, plan  # noqa: F401


@pytest.mark.parametrize("nwp", [0, 1])
def test_shin_analysis_lifetime(nwp, fast_child):
    cfg = suite(sf_surface_mosaic=1, nwp_diagnostics=nwp, uh_layers=nwp,
                enable_severe_diagnostics=bool(nwp))
    exp = experiment_from_run_config(cfg, PRICING_EPOCH)
    p = plan(cfg, free=int(15.2 * 2**30))
    assert p.mode == "resident"
    e = p.estimate
    assert isinstance(e, cm.ChildWorkspaceEstimate)
    domain, = e.domains
    da = {"da_nssl_rho", "da_nssl_t"}
    slots = tuple(i for i in domain.items if i.name not in da)
    assert len(slots) == len(domain.items) - 2
    mass = cm._up(4 * cfg.nx * cfg.ny * cfg.nz)
    assert e.initialization >= e.history + 2 * mass
    assert e.reserve >= 256 * 2**20 and e.non_pool_device_bytes >= 693 * 2**20
    # A ledger without those two ephemeral entries has exactly the same
    # persistent state and step high water. Recreate the general estimate.
    from gpuwm.core.preflight import estimate_experiment
    with mynn_pricing_memory(total_bytes=16_611_278_848, free_bytes=FREE):
        full = estimate_experiment(exp, profile=DEVICE, forcing_intervals=1)
        stripped = replace(full, domains=(replace(domain, items=slots),))
        other = cm.estimate_workspace(exp, stripped, DEVICE, top_pa=6000.)
    assert e.backing_bytes == other.backing_bytes
    assert e.ordinary == other.ordinary
