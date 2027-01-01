"""Directional host copies for a standalone NSSL root with GSD 4.1 and RRTMGP."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from tilestream import card_home, suite_transfers as suites


@pytest.fixture
def root(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    return RunConfig(
        nx=1200, ny=960, nz=49, ztop=20000., dx=3000., dy=3000., dt=15., run_seconds=3600.,
        specified=True, moist=True, mp_physics=18, nssl_ccn_on=0, use_theta_m=1, km_opt=4, diff_opt=1,
        bl_pbl_physics=5, bl_mynn_version="gsd_41", sf_sfclay_physics=5, mynn_sfclay_variant="gsl_wrf39",
        sf_surface_physics=3, num_soil_layers=9, seaice_prognostic=False, ra_physics=4,
        ra_rrtmg_variant="rte-rrtmgp", radt=3., ra_call_offset=-1,
        nwp_diagnostics=1, uh_layers=1, enable_severe_diagnostics=True)


def test_multiple_cards_need_their_own_transfer_record(root):
    assert suites.suite_for(root) is suites.NSSL_GSD41
    assert suites.suite_for(root, cards=(0, 1)) is None


# Keep the expected dependencies separate from the production transfer list.
_CARRIED = {"fields/qke", "fields/el_pbl", "fields/qc_bl", "fields/cldfra_bl", "fields/hfx", "fields/ust",
            "fields/pblh", "state/thp0", "state/qnn", "state/h_diabatic", "acoustic/ww_pp", "scratch/refl_10cm",
            "scratch/sv_ltg_ema", "scratch/sv_ltg_dvar", "scratch/refd_max", "scratch/hailcast_wup_mask"}
_FRESH = {"fields/qsq", "fields/tsq", "fields/cov", "fields/sh3d", "fields/sm3d", "fields/qi_bl", "state/p",
          "fields/p_hyd", "driver/pbl_tendencies/ru", "fields/exch_m", "fields/u10", "scratch/sv_uh03"}
_RADII = {"state/effc", "state/effi", "state/effs"}
_RATES = {"fields/glw", "fields/swdown", "driver/radiation_tendencies/rtheta"}
_LIGHT = {"diag/rthraten", "driver/rthratenlw", "fields/coszen", "fields/swddir"}
_FIXED = {"scratch/diff1_theta_initial", "fields/landmask"}
_ALL = _CARRIED | _FRESH | _RADII | _RATES | _LIGHT | _FIXED


@pytest.mark.parametrize("source", ["auto", "forcing"])
def test_prices_and_overlap_agree_with_ordinary_transfers(root, source):
    cfg = replace(root, lake_state_source=source)
    assert suites.suite_for(cfg) is suites.NSSL_GSD41
    up, down = card_home.moves(cfg)
    assert up & _ALL == _FRESH | _RADII | _LIGHT
    assert down & _ALL == _FRESH | _RADII | _LIGHT | _FIXED | _RATES
    assert suites.SuiteInventory(dict).likely_skipped_keys(cfg) & _ALL == up & down & _ALL


@pytest.mark.parametrize("change", [
    dict(nssl_ccn_on=1), dict(bl_mynn_version="wrf_461"), dict(mynn_sfclay_variant="wrf_461"),
    dict(bl_mynn_mixlength=2), dict(bldt=3.), dict(seaice_prognostic=True), dict(spp_pbl=1),
    dict(use_theta_m=0), dict(enable_severe_diagnostics=False), dict(nested=True), dict(swint_opt=1),
])
def test_other_schemes_and_cadences_do_not_use_this_list(root, change):
    assert suites.suite_for(replace(root, **change)) is None


def transfers(take, root, step, *, reader=False, radiation=False, store=None):
    physics = SimpleNamespace(eclipse=None, surface_pbl_due_override=None, radt_minutes=root.radt,
                              call_counts={"radiation": 1})
    tile = SimpleNamespace(physics=physics)
    run = SimpleNamespace(pre_step_hook=None, store=store or {}, tiles=[tile])
    clock = {"domain_start_offset": 75., "elapsed_seconds": 75. + (step - 1) * root.dt,
             "call_counts": {"radiation": 1}}
    with take.sweep(run, root, None, clock, publish_ephemeral=reader):
        src, up = dict.fromkeys(_ALL), dict.fromkeys(_ALL)
        take.select_transfers("gather", tile, src, up, None)
        assert src.keys() == up.keys()
        if take.inputs:
            assert take.interior_only & _CARRIED == {"scratch/refd_max"}
        physics.call_counts["radiation"] += int(radiation)
        src, down = dict.fromkeys(_ALL), dict.fromkeys(_ALL)
        take.select_transfers("scatter", tile, src, down, None)
        assert src.keys() == down.keys()
    assert not take.inputs and not take.outputs and not take.interior_only
    return set(up), set(down)


def test_ordinary_reader_preradiation_and_resumed_steps(root):
    take = suites.SuiteInventory(dict)
    assert transfers(take, root, 1, radiation=True) == (_ALL, _ALL)
    assert transfers(take, root, 2) == (_CARRIED | _FIXED | _RATES, _CARRIED)
    assert take.behind & _ALL == _FRESH | _RADII
    assert transfers(take, root, 3, reader=True) == (_CARRIED | _FIXED | _RATES | _RADII,
                                                    _CARRIED | _FRESH | _RADII)
    assert not take.behind
    # Radiation at step 12 consumes the sizes produced one step earlier.
    assert transfers(take, root, 11) == (_CARRIED | _FIXED | _RATES | _RADII, _CARRIED | _RADII)
    assert take.behind & _ALL == _FRESH
    assert transfers(take, root, 12, radiation=True) == (_CARRIED | _FIXED | _RATES | _RADII,
                                                        _CARRIED | _RATES | _LIGHT)
    take.invalidate()
    assert not take.behind
    assert transfers(take, root, 13) == (_ALL, _ALL)


def test_a_negative_zero_on_resume_keeps_the_original_words(root):
    take = suites.SuiteInventory(dict)
    store = {name: np.zeros(1, np.float32) for name in suites.NSSL_GSD41.zero}
    transfers(take, root, 1, store=store)
    assert take.zeros == suites.NSSL_GSD41.zero
    take.invalidate()
    store["driver/cumulus_tendencies/ru"][0] = -0.
    transfers(take, root, 2, store=store)
    assert not take.zeros


def test_multirate_microphysics_does_not_use_this_list(root, monkeypatch):
    monkeypatch.setenv("GPUWM_MULTIRATE_PHYSICS", "1")
    assert suites.suite_for(root) is None
