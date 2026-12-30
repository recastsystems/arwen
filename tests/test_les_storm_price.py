"""The price of a whole large-eddy storm nest follows the arrays it holds and the stack of the card."""
import pytest
from dataclasses import replace
from gpuwm.core import preflight, arwen_plus
from gpuwm.core.les_child_memory import LesChildWorkspaceEstimate
from test_les_child_memory import DEVICE, _estimate, _fast
from test_les_diagnostic_ccn import _storm, automatic


def _price(cfg, restoring=False):
    with arwen_plus.offline_child_scope():
        arwen_plus.settle_child(cfg)
        return _estimate(cfg, restoring=restoring)


@pytest.mark.parametrize("levels", [49, 64, 80, 81, 96, 128, 129, 160])  # this price holds the paired radiation: 178 levels at most
def test_a_storm_nest_is_charged_what_it_holds(monkeypatch, automatic, _fast, levels):
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: DEVICE)
    c = _storm(nz=levels)
    start = _price(c)
    restored = _price(c, restoring=True)
    # Arrays that the step lends are held once.
    assert isinstance(start, LesChildWorkspaceEstimate) and start.alias_bytes > 20 * 4 * c.nx * c.ny * levels
    assert start.reserve >= 128 * 4 * c.nx * c.ny + 3 * 4 * c.nx * c.ny * (levels + 1)
    assert restored.peak_envelope_bytes == start.peak_envelope_bytes + restored.restored_zero_bytes
    predicted = _price(replace(c, nssl_ccn_on=-1))
    assert isinstance(predicted, LesChildWorkspaceEstimate) and predicted.alias_bytes == start.alias_bytes
    assert start.peak_envelope_bytes <= predicted.peak_envelope_bytes < 1.05 * start.peak_envelope_bytes
    for change in (dict(nssl_ccn_on=1), dict(km_opt=3), dict(bl_pbl_physics=5),
                   dict(nssl_cccn=1234.), dict(nx=461), dict(nz=321)):
        assert not isinstance(_price(replace(c, **change, whole_nest=None)), LesChildWorkspaceEstimate)
    monkeypatch.setenv("GPUWM_LES_FAST", "0")
    assert not isinstance(_price(c), LesChildWorkspaceEstimate)


MIB = 1 << 20


HRRR = dict(zadvect_implicit=1, relax_zone=20, spec_bdy_width=21, use_theta_m=0, v_mom_adv_order=5, v_sca_adv_order=5)


@pytest.mark.parametrize("nx, nz, pool, settings", [
    (400, 80, 9279, {}), (450, 64, 9379, {}), (400, 80, 9717, dict(nssl_ccn_on=0)), (400, 80, 10257, HRRR), (450, 64, 10317, HRRR)])
@pytest.mark.parametrize("card", [70, 128, 170])
def test_the_price_stays_above_the_reading_on_every_card(monkeypatch, automatic, _fast, nx, nz, pool, settings, card):
    """Pool of a whole nest after 20 steps with radiation in every tenth, read on a card of 128 processors."""
    profile = replace(DEVICE, multiprocessor_count=card)
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: profile)
    cfg = _storm(**{**dict(nx=nx, ny=nx, nz=nz, nssl_ccn_on=-1, enable_severe_diagnostics=True), **settings})
    with arwen_plus.offline_child_scope():
        arwen_plus.settle_child(cfg)
        price = _estimate(cfg, profile=profile)
    assert isinstance(price, LesChildWorkspaceEstimate)
    held = (price.peak_envelope_bytes - price.non_pool_device_bytes) / MIB
    assert 1.03 * pool < held < 1.15 * pool, held / pool
    # Through 64 levels the hail solver needs no stack of its own.
    assert price.non_pool_device_bytes / MIB < (1200 if nz <= 64 else 4700)
