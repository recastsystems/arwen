"""Selection of the dry theta, fifth-order aerosol child on review and restart."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm import numerics
from gpuwm.core import arwen_plus as ap
from test_downscale_arwen_plus import active, as_a_main_domain, child, clean, ordinary  # noqa: F401


def point(**changes):
    cfg = child(
        mp_physics=28, thompson_version="wrf_39_noaa", use_theta_m=0,
        bl_mynn_version="gsd_41", mynn_sfclay_variant="gsl_wrf39",
        scalar_pblmix=1, bl_mynn_mixscalars=0, bl_mynn_tkeadvect=False,
        ra_physics=0, ra_lw_physics=4, ra_sw_physics=4, ra_rrtmg_variant="rrtmg_legacy",
        h_mom_adv_order=5, v_mom_adv_order=5, v_sca_adv_order=5,
        zadvect_implicit=1, mix_full_fields=False, diff_opt=2, km_opt=4, diff_6th_opt=2,
        diff_6th_form="noaa_wrf39", diff_6th_slopeopt=1, diff_6th_factor=0.12,
        diff_6th_factor2=0.04, spec_zone=1, relax_zone=20, spec_bdy_width=21,
        num_soil_layers=9, mosaic_lu=1, mosaic_soil=1, sf_lake_physics=1)
    return replace(cfg, **changes)


EXPECTED = {"ARWEN_PLUS_ACOUSTIC", "ARWEN_PLUS_MIXING", "ARWEN_PLUS_SCALARS", "ARWEN_PLUS_LAND", "ARWEN_PLUS_RADIATION"}


@pytest.mark.parametrize("disable", [None, *sorted(EXPECTED)])
def test_automatic_point_child_honours_each_disabled_part(monkeypatch, disable):
    cfg = point()
    if disable is not None:
        monkeypatch.setenv(disable, "0")
    expected = EXPECTED - {disable}
    for inherited in (None, ap.DEFAULT_WORD):
        if inherited:
            monkeypatch.setenv(ap.ENV, inherited)
        with ap.offline_child_scope():
            ap.settle_child(replace(cfg))
            assert active(cfg) == expected
            assert ap._child_set(cfg)[0] == EXPECTED
            assert not ap.on("ARWEN_PLUS_TEMPO", cfg)
            with ap.priced_for(SimpleNamespace(domains=(cfg,))):
                assert active(cfg) == expected
                slots = ap.scratch_slots(cfg)
                assert ("arwen_plus_scalar_frame" in slots) == ("ARWEN_PLUS_SCALARS" in expected)
                assert ("arwen_plus_phiw" in slots) == ("ARWEN_PLUS_MIXING" in expected)


@pytest.mark.parametrize("setting", ["off", "strict", "exact", "no_defaults"])
def test_point_child_numerics_guards(monkeypatch, setting):
    if setting == "off":
        monkeypatch.setenv(ap.ENV, "0")
    elif setting == "strict":
        monkeypatch.setenv("GPUWM_NUMERICS", "strict")
        monkeypatch.setattr(numerics, "_mode", "strict")
    elif setting == "exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    else:
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    with ap.offline_child_scope():
        cfg = point()
        ap.settle_child(cfg)
        assert not active(cfg)
        assert not ap.scratch_slots(cfg)


@pytest.mark.parametrize("change", [
    dict(use_theta_m=1, obs_nudge_opt=1), dict(obs_nudge_opt=1), dict(specified=False)])
def test_a_neighbour_no_main_domain_is_like_stays_ordinary(change):
    cfg = point(**change)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        ordinary(cfg)


def test_the_row_stays_under_the_variable_step():
    cfg = point(use_adaptive_time_step=True)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert active(cfg) == EXPECTED and ap.settled_aerosol_child(cfg)


@pytest.mark.parametrize("change", [
    dict(mp_physics=8), dict(diff_opt=1), dict(km_opt=1),
    dict(h_mom_adv_order=3), dict(h_sca_adv_order=3), dict(v_mom_adv_order=3),
    dict(mix_full_fields=True), dict(v_sca_adv_order=3), dict(zadvect_implicit=0), dict(diff_6th_opt=0),
    dict(diff_6th_slopeopt=0), dict(diff_6th_form="wrf"), dict(moist_adv_opt=3),
    dict(ra_rrtmg_variant="rte-rrtmgp"), dict(ra_sw_physics=0), dict(ra_lw_physics=0),
    dict(bl_mynn_version="wrf_461"), dict(sf_sfclay_physics=1), dict(sf_surface_physics=2),
    dict(thompson_version="wrf_461"), dict(scalar_pblmix=0), dict(cu_physics=1),
    dict(bl_mynn_mixscalars=1), dict(bl_mynn_tkeadvect=True), dict(damp_opt=0),
])
def test_unnamed_neighbours_take_a_main_domains_parts(change):
    """Outside the row nothing of the row is left: neither its shorter list of parts nor its order of terms."""
    cfg = point(**change)
    expected = as_a_main_domain(cfg)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert expected and active(cfg) == expected
        assert not ap.settled_aerosol_child(cfg) and ap.opened_nest(cfg)


def test_automatic_point_child_price_matches_forced_choice(monkeypatch):
    from gpuwm.core import child_memory as cm, preflight as pf
    from test_aerosol_child_price import price
    from gpuwm.core import rrtmg_fast
    monkeypatch.setattr(pf, "envelope_platform", lambda *a, **k: "linux")
    monkeypatch.setattr(rrtmg_fast, "enabled", lambda **kw: True)
    c = replace(point(), nx=700, ny=630, dx=300., dy=300., dt=1.5, aer_opt=3,
                gwd_opt=3, nwp_diagnostics=1, uh_layers=1, time_step_sound=6)
    profile = pf.DeviceLocalMemoryProfile(
        "target", 170, 1536, compile_platform=("120", "13.4.92"))
    params = dict(profile=profile, total=32 << 30, free=30 << 30)
    automatic = price(c, **params).estimate
    assert isinstance(automatic, cm.ChildWorkspaceEstimate)
    monkeypatch.setenv(ap.ENV, "1")
    for part in ap.PARTS.keys() - EXPECTED:
        monkeypatch.setenv(part, "0")
    forced = price(c, **params).estimate
    assert automatic.peak_envelope_bytes == forced.peak_envelope_bytes
    assert automatic.shared_block_bytes == forced.shared_block_bytes
    monkeypatch.setenv(ap.ENV, "0")
    ordinary_price = price(c, **params).estimate
    assert ordinary_price.peak_envelope_bytes < automatic.peak_envelope_bytes


@pytest.mark.parametrize("cut", ["ARWEN_PLUS_MIXING", "ARWEN_PLUS_SCALARS"])
def test_missing_row_part_is_absent_from_execution_and_inventory(monkeypatch, cut):
    cfg = point()
    selected, schemes = ap._child_set(cfg)
    rows = tuple((parts - {cut}, filters) if filters is schemes else (parts, filters)
                 for parts, filters in ap._CHILD_SETS)
    monkeypatch.setattr(ap, "_CHILD_SETS", rows)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert active(cfg) == selected - {cut}
        assert not ap.on(cut)
        with ap.priced_for(SimpleNamespace(domains=(cfg,))):
            assert active(cfg) == selected - {cut}
            slots = ap.scratch_slots(cfg)
            assert ("arwen_plus_phiw" in slots) == (cut != "ARWEN_PLUS_MIXING")
            assert ("arwen_plus_scalar_frame" in slots) == (cut != "ARWEN_PLUS_SCALARS")
    assert ap._CHILD_PARTS is None


def test_point_reports_ordinary_mynn_for_the_child():
    with ap.offline_child_scope():
        cfg = point()
        ap.settle_child(cfg)
        assert not ap.on("ARWEN_PLUS_MYNN")
        assert not ap.on("ARWEN_PLUS_ADVECTION")
        assert not ap.on("ARWEN_PLUS_RK3_SLOW")
        assert "another domain" not in ap.domain_line(cfg)
