"""Only zero, read-only components can get the cold resident price."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import child_memory as cm
from test_shin_noah_child_price import fast_child, suite  # noqa: F401
from test_child_workspace import door, measured_mode  # noqa: F401


def held(cfg):
    rates = {stack: SimpleNamespace() for stack in
             ("cumulus_tendencies", "radiation_tendencies")}
    for stack, name, shape in cm.held_rate_shapes(cfg.nx, cfg.ny, cfg.nz):
        setattr(rates[stack], name, np.zeros(shape, np.float32))
    rates["radiation_tendencies"].rtheta = np.ones((cfg.nz, cfg.ny, cfg.nx), np.float32)
    return SimpleNamespace(**rates)


@pytest.mark.parametrize("mosaic", [0, 1])
@pytest.mark.parametrize("value", [0., -0., 1.e-39, np.nan])
def test_rejoin_uses_exact_words(mosaic, value):
    cfg = suite(nx=24, ny=30, sf_surface_mosaic=mosaic)
    driver = held(cfg)
    active = driver.radiation_tendencies.rtheta
    driver.cumulus_tendencies.rtheta.flat[-1] = value
    words = driver.cumulus_tendencies.rtheta.tobytes()
    share = not np.float32(value).view(np.uint32)
    assert cm.rejoin_held_rates(driver, cfg, np) == share
    assert driver.radiation_tendencies.rtheta is active
    assert driver.cumulus_tendencies.rtheta.tobytes() == words
    owners = set()
    for stack, name, shape in cm.held_rate_shapes(cfg.nx, cfg.ny, cfg.nz):
        a = getattr(getattr(driver, stack), name)
        assert a.shape == shape and a.flags.c_contiguous
        assert not np.shares_memory(a, active)
        owners.add(a.ctypes.data)
    assert len(owners) == (1 if share else 9)


def test_restore_evidence_and_replacement(tmp_path, fast_child):
    cfg = suite(nx=51, ny=54)
    path = tmp_path / f"gpuwmrst_d{cfg.grid_id:02d}_2011-05-24_21_46_00.npz"
    driver = held(cfg)
    fields = {f"driver/{k}/{m}": v for k, stack in vars(driver).items()
              for m, v in vars(stack).items()}
    assert not dp.verified_zero_rates(cfg, None, tmp_path)
    assert not dp.verified_zero_rates(cfg, "latest", tmp_path)
    np.savez_compressed(path, **fields)
    assert dp.verified_zero_rates(cfg, path, tmp_path)
    assert dp.verified_zero_rates(cfg, "latest", tmp_path)
    driver.radiation_tendencies.rqv.flat[-1] = -0.
    np.savez(tmp_path / "replace.npz", **fields)
    (tmp_path / "replace.npz").replace(path)
    assert not dp.verified_zero_rates(cfg, "latest", tmp_path)
    del fields["driver/radiation_tendencies/rqv"]
    np.savez(path, **fields)
    assert not dp.verified_zero_rates(cfg, path, tmp_path)

@pytest.mark.parametrize("mosaic", [0, 1])
def test_verified_restore_reprices_the_run_but_keeps_the_build(mosaic, fast_child):
    from gpuwm.core import streaming
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
    from tilestream import autoplan
    from test_child_workspace import FREE, DEVICE
    cfg = suite(sf_surface_mosaic=mosaic)
    machine = autoplan.Machine(FREE, 62 * 2**30, device_profile=DEVICE)

    def plan(**kw):
        return dp.price_child(cfg, streaming.StreamingOptions(mode="auto"),
                              machine=machine, basis=dp.MEASURED_BASIS,
                              profile=DEVICE, parent_top_pa=6000., **kw)

    with mynn_pricing_memory(total_bytes=16_611_278_848, free_bytes=FREE):
        cold = plan()
        private = plan(restoring=True)
        restored = plan(restoring=True, rejoin_rates=True)
    assert restored.peak_envelope_bytes == cold.peak_envelope_bytes
    assert restored.mode == cold.mode == "resident"
    assert restored.estimate.initialization == private.estimate.initialization
    assert private.estimate.private_rate_bytes == cm.private_rate_bytes(cfg)
    assert restored.options.resident_snapshot_bytes == (
        cold.options.resident_snapshot_bytes + cm.private_rate_bytes(cfg))
    assert restored.estimate.private_rate_bytes == 0
