"""Offline inventory and admission for Thompson aerosol-aware children."""
from dataclasses import replace

import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.core import arwen_plus as ap, child_memory as cm, preflight as pf, streaming
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from tilestream.autoplan import Machine
from test_child_workspace import DEVICE, FREE, MIB, door, mapped  # noqa: F401
from test_whole_nssl_pricing import measured_mode  # noqa: F401


@pytest.fixture(autouse=True)
def numerics_choice_given_back(monkeypatch):
    """A switch asked for by name fixes the numerics of the process; the next test file makes its own choice."""
    from gpuwm import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")


def aerosol(**changes):
    cfg = mapped(
        nx=700, ny=630, mp_physics=28, thompson_version="wrf_39_noaa",
        bl_mynn_version="gsd_41", mynn_sfclay_variant="gsl_wrf39",
        bl_mynn_mixscalars=0, bl_mynn_tkeadvect=False, scalar_pblmix=1,
        use_theta_m=0, diff_opt=2, km_opt=4, diff_6th_slopeopt=1,
        moist_cq=True, v_mom_adv_order=5, v_sca_adv_order=5, zadvect_implicit=1,
        ra_physics=0, ra_lw_physics=4, ra_sw_physics=4, ra_rrtmg_variant="rrtmg_legacy",
        time_step_sound=6, spec_bdy_width=21, spec_zone=1, relax_zone=20, mosaic_lu=1, mosaic_soil=1,
        sf_lake_physics=1, nwp_diagnostics=1, uh_layers=1, aer_opt=3, gwd_opt=3)
    return replace(cfg, **changes)


def price(cfg, *, profile=DEVICE, free=FREE, total=16_611_278_848, restoring=False):
    with ap.offline_child_scope(), mynn_pricing_memory(total_bytes=total, free_bytes=free):
        ap.settle_child(cfg)
        p = dp.price_child(cfg, streaming.StreamingOptions(mode="auto"),
                           machine=Machine(free, 62 * 2**30, device_profile=profile),
                           basis=dp.MEASURED_BASIS, profile=profile,
                           parent_top_pa=6000., forcing_intervals=1, restoring=restoring)
        assert not p.pricing_error
        return p


@pytest.mark.parametrize("mode,peak", [("0", 21500), ("1", 24896)])
def test_whole_legacy_envelope_includes_observed_peaks(monkeypatch, mode, peak):
    monkeypatch.setenv(ap.ENV, mode)
    profile = pf.DeviceLocalMemoryProfile(
        "target", 170, 1536, compile_platform=("120", "13.4.92"))
    p = price(aerosol(), profile=profile, total=32 << 30, free=30 << 30)
    e = p.estimate
    assert isinstance(e, cm.ChildWorkspaceEstimate)
    assert e.peak_envelope_bytes >= peak * MIB
    assert e.peak_envelope_bytes < 30 << 30
    assert p.mode == "resident"
    assert e.reserve >= 3 * 4 * 50 * 630 * 700
    assert e.shared_block_bytes > 0 and e.solver_bytes > 0


def test_select_whole_or_ranked_windows(monkeypatch):
    monkeypatch.delenv(ap.ENV, raising=False)
    cfg = aerosol()
    p = price(cfg)
    assert isinstance(p.estimate, cm.ChildWorkspaceEstimate)
    assert p.decision.stream and p.decision.halo >= 21
    assert p.decision.resident_bytes <= p.budget_bytes
    assert p.decision.nbuffers in (1, 2)
    assert p.estimate.forcing_bytes >= 4 * cm.child_forcing_words(cfg)
    small = replace(cfg, nx=300, ny=270)
    assert price(small).mode == "resident"
    assert price(small, restoring=True).peak_envelope_bytes > price(small).peak_envelope_bytes


@pytest.mark.parametrize("change", [
    dict(zadvect_implicit_variant="wrf_legacy"), dict(bl_mynn_version="wrf_461"),
    dict(ra_sw_physics=0), dict(v_mom_adv_order=3), dict(mix_full_fields=True),
])
def test_other_configurations_keep_general_inventory(monkeypatch, change):
    monkeypatch.delenv(ap.ENV, raising=False)
    p = price(aerosol(nx=132, ny=126, **change))
    assert not isinstance(p.estimate, cm.ChildWorkspaceEstimate)
