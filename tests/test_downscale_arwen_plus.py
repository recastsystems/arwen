"""ArWen+ admission for a standalone child, shared by review and execution."""

import os
from types import SimpleNamespace

import pytest

from gpuwm import numerics
from gpuwm.config import RunConfig
from gpuwm.core import arwen_plus as ap, regional_speed


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for key in (ap.ENV, *ap.PARTS, *ap.CONFLICTS, "GPUWM_FWD_SPEED_ALL", "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(ap, "_SAID", set())
    monkeypatch.setattr(ap, "_DOMAINS", [])
    monkeypatch.setattr(ap, "_SETTLED", [])
    monkeypatch.setattr(ap, "_RUN_OFF", set())


def child(**changes):
    values = dict(nx=450, ny=369, nz=49, dx=3000., dy=3000., ztop=20000.,
                  dt=15., run_seconds=3600., specified=True, nested=False,
                  mp_physics=8, use_theta_m=1, moist=True, moist_cq=True,
                  h_sca_adv_order=5, diff_opt=1, km_opt=4, damp_opt=3,
                  bl_pbl_physics=5, sf_sfclay_physics=5, sf_surface_physics=3,
                  ra_physics=4, ra_rrtmg_variant="rte-rrtmgp")
    return RunConfig(**{**values, **changes})


def active(cfg):
    return {part for part in ap.PARTS if ap.on(part, cfg)}


def ordinary(cfg):
    assert ap._word(ap.ENV) is False  # unset alone still permits the mapped UV kernels
    assert not active(cfg)
    assert not any(ap.on(part) or ap.moist_part(part, cfg) for part in ap.PARTS)
    assert not ap.scratch_slots(cfg)
    assert not ap.plan_words()
    assert ap.default_record()["on"] is False


@pytest.mark.parametrize("initial", [None, ap.DEFAULT_WORD])
def test_dry_child_requires_opt_in_in_review_and_runner(monkeypatch, initial):
    cfg = child(use_theta_m=0)
    if initial:
        monkeypatch.setenv(ap.ENV, initial)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        ordinary(cfg)
        with ap.priced_for(SimpleNamespace(domains=(cfg,))):
            ordinary(cfg)
        with ap.offline_child_scope():
            ap.settle_child(cfg)
            ordinary(cfg)
    assert os.environ.get(ap.ENV) == initial
    assert not ap._SETTLED


@pytest.mark.parametrize("by_option", [False, True])
def test_dry_child_explicit_request_is_honoured(monkeypatch, by_option):
    cfg = child(use_theta_m=0)
    with ap.environment_scope():
        if by_option:
            from gpuwm.cli import build_parser
            args = build_parser().parse_args(["downscale", "parent", "--out", "child", "--arwen-plus"])
            ap.take_argument(args)
        else:
            monkeypatch.setenv(ap.ENV, "yes")
        with ap.offline_child_scope():
            ap.settle_child(cfg)
            assert ap.asked()
            assert active(cfg) == (set(ap.DYNAMICS) - {"ARWEN_PLUS_MIXING"}) | {"ARWEN_PLUS_LAND"}
            assert os.environ["GPUWM_FWD_SPEED_ALL"] == "1"
    assert ap.ENV not in os.environ


@pytest.mark.parametrize("mp", [8, 18])
def test_checked_moist_child_stays_fast_and_honours_opt_out(monkeypatch, mp):
    cfg = child(mp_physics=mp)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert os.environ[ap.ENV] == ap.DEFAULT_WORD
        assert active(cfg) == set(ap.DYNAMICS) | {"ARWEN_PLUS_LAND"}
        assert not ap.on("ARWEN_PLUS_MYNN")
        assert not ap.on("ARWEN_PLUS_RADIATION")
    monkeypatch.setenv(ap.ENV, "0")
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        ordinary(cfg)


def shinhong(**changes):
    return child(**{**dict(mp_physics=18, bl_pbl_physics=11, sf_sfclay_physics=1, sf_surface_physics=2,
                           num_soil_layers=4, sf_surface_mosaic=1, mosaic_cat=3), **changes})


@pytest.mark.parametrize("mosaic", [0, 1])
def test_shinhong_noah_child_takes_the_fused_dynamics_and_leaves_ruc_off(monkeypatch, mosaic):
    cfg = shinhong(sf_surface_mosaic=mosaic)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert os.environ[ap.ENV] == ap.DEFAULT_WORD
        assert active(cfg) == set(ap.DYNAMICS)
        assert not ap.moist_part("ARWEN_PLUS_LAND", cfg)
    monkeypatch.setenv(ap.ENV, "0")
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        ordinary(cfg)


@pytest.mark.parametrize("change", [
    dict(mp_physics=8), dict(sf_surface_physics=3, num_soil_layers=9, sf_surface_mosaic=0),
    dict(sf_surface_physics=4, sf_surface_mosaic=0), dict(bl_pbl_physics=1), dict(sf_urban_physics=1),
    dict(v_sca_adv_order=5, v_mom_adv_order=5), dict(zadvect_implicit=1),
])
def test_child_physics_between_the_checked_sets_runs_the_ordinary_path(change):
    cfg = shinhong(**change)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        ordinary(cfg)


@pytest.mark.parametrize("change", [
    dict(moist_adv_opt=4), dict(scalar_adv_opt=3), dict(v_sca_adv_order=5),
    dict(zadvect_implicit=1), dict(bl_pbl_physics=1), dict(sf_surface_physics=2),
    dict(ra_rrtmg_variant="rrtmg_legacy"), dict(cu_physics=16), dict(obs_nudge_opt=1),
    dict(mp_physics=28), dict(chem_sets="smoke"), dict(use_adaptive_time_step=True),
])
def test_unverified_moist_combinations_are_not_silently_opted_in(change):
    cfg = child(**change)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        ordinary(cfg)


def test_imported_child_keeps_the_callers_fast_default_scope(monkeypatch):
    monkeypatch.delenv("GPUWM_FAST_DEFAULTS")
    with ap.offline_child_scope():
        ap.settle_child(child())
        assert not ap.requested()
        assert not regional_speed.fast_defaults_active()
    assert "GPUWM_FAST_DEFAULTS" not in os.environ
