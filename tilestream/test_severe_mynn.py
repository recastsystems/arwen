"""CPU checks for the severe MYNN/RUC transfer contract."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm.config import RunConfig
from gpuwm.core import regional_speed
from tilestream import physics_inventory as inventory


def _scratch(*names):
    return frozenset("scratch/" + name for name in names)


# Keep these lists independent of the selector. A missing plane must be
# observable even if both production transfer dictionaries change together.
_CURRENT = _scratch(
    "sv_uh25", "sv_uh03", "sv_gust10", "sv_ltg_lpi", "sv_ltg_rate",
    "sv_hail_diam_2d",
)
_WINDOW = _scratch(
    "wspd10max", "w_up_max", "w_dn_max", "w_mean", "grpl_max", "refd_max",
    "hail_maxk1", "hail_max2d", "hail_maxk1_run", "hail_max2d_run",
    "up_heli_max", "up_heli_max01", "up_heli_max02", "up_heli_max03",
    "sv_uh25_min", "sv_uh03_min", "sv_uh02_min", "sv_max_gust10",
    "sv_ltg_max", "sv_ltg_jump", "sv_hail_diam_max", "sv_mslp_min", "sv_mslp_max",
)
# Preserve the filtered lightning state on neighbouring columns as well as the interior.
_FULL = _scratch("sv_ltg_ema", "sv_ltg_dvar", "hailcast_wup_mask", "hailcast_wdur")
_FRESH = {
    "driver/pbl_tendencies/ru", "driver/pbl_tendencies/rv",
    "driver/pbl_tendencies/rtheta", "driver/pbl_tendencies/rqv",
    "driver/pbl_tendencies/rqc", "driver/pbl_tendencies/rqi",
    "fields/exch_h", "fields/exch_m", "fields/u10", "fields/v10",
    "fields/tsq", "fields/cov", "fields/sh3d", "fields/sm3d", "fields/el_pbl",
    "fields/ruc_infiltr", "fields/ruc_smelt", "fields/ruc_runoff1",
    "fields/ruc_runoff2", "fields/psfc", "fields/sr",
}
_INOUT = {"fields/hfx", "fields/qfx", "fields/ust", "fields/qsfc",
          "fields/znt", "fields/mol", "fields/ustm", "fields/qke", "fields/qsq"}
_RADII = {"state/effc", "state/effi", "state/effs"}
_CLOUD = {"fields/cldfra_bl", "fields/qc_bl", "fields/qi_bl"}


@pytest.fixture(params=[8, 18])
def severe(request, monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    return RunConfig(
        nx=700, ny=630, nz=49, ztop=20000., dx=300., dy=300., dt=1.5,
        grid_id=2, specified=True, nested=False, run_seconds=900.,
        output_interval_s=60., restart_interval_s=900., time_step_sound=4,
        moist=True, use_theta_m=1, mp_physics=request.param,
        thompson_version="wrf_461", nssl_ccn_on=0,
        nwp_diagnostics=1, enable_severe_diagnostics=True, uh_layers=1,
        sf_surface_physics=3, num_soil_layers=9, isfflx=1,
        bl_pbl_physics=5, bl_mynn_version="wrf_461", bl_mynn_closure=2.6,
        bl_mynn_mixlength=1, bl_mynn_cloudpdf=2, bl_mynn_tkeadvect=False,
        sf_sfclay_physics=5, mynn_sfclay_variant="wrf_461",
        bldt=0., km_opt=4, diff_opt=1, cu_physics=0, physics_order="wrf",
        ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1,
        ra_rrtmg_variant="rte-rrtmgp", radt=3., ra_call_offset=-1,
    )


def test_severe_duplex_groups(severe):
    assert inventory._mynn_severe(severe)
    assert not inventory._standalone_mynn(severe)
    assert inventory._standalone_transfers(severe, severe=True)
    assert not inventory._standalone_transfers(severe)
    skipped = inventory.StepInventory.likely_skipped_keys(severe)
    assert _CURRENT <= skipped
    assert not skipped & (_WINDOW | _FULL)


@pytest.mark.parametrize("change", [
    dict(uh_layers=0), dict(enable_severe_diagnostics=False),
    dict(gsd_diagnostics=1), dict(nested=True), dict(use_adaptive_time_step=True),
    dict(bl_pbl_physics=1), dict(bl_mynn_version="gsd_41"),
    dict(sf_surface_physics=2), dict(sf_sfclay_physics=1), dict(cu_physics=1),
    dict(mp_physics=10), dict(afwa_diag_opt=1),
])
def test_incomplete_or_unsupported_package_stays_dense(severe, change):
    cfg = replace(severe, **change)
    assert not inventory._standalone_mynn(cfg)
    assert not inventory._standalone_transfers(cfg, severe=True)


def test_a_sea_that_follows_the_forcing_adds_its_fields_and_no_more(severe):
    from gpuwm.core.sea_windows import CARRIERS
    sea = replace(severe, sst_update=1)
    assert inventory._standalone_transfers(sea, severe=True) and not inventory._standalone_transfers(sea)
    skipped = inventory.StepInventory.likely_skipped_keys
    assert skipped(sea) == skipped(severe) - CARRIERS
    assert _CURRENT <= skipped(sea)
    selector = inventory.StepInventory(dict)
    tile, sweep = _sweep(sea, selector, 7)
    with sweep:
        keys = _CURRENT | _INOUT | CARRIERS
        for direction in ("gather", "scatter"):
            assert _kept(selector, tile, direction, keys) == _INOUT | CARRIERS


def test_other_microphysics_variants_stay_dense(severe):
    if severe.mp_physics == 8:
        alternate = replace(severe, thompson_version="wrf_44")
    else:
        alternate = replace(severe, nssl_ccn_on=1)
    assert not inventory._mynn_severe(alternate)
    assert not inventory._standalone_transfers(alternate, severe=True)



def test_protected_modes_stay_dense(severe, monkeypatch):
    from gpuwm import wrf_exact
    assert inventory._standalone_transfers(severe, severe=True)
    assert not inventory._standalone_mynn(severe)
    for name, value in (("GPUWM_FAST_DEFAULTS", "0"), ("GPUWM_NUMERICS", "strict")):
        with monkeypatch.context() as m:
            m.setenv(name, value)
            assert not inventory._standalone_transfers(severe, severe=True)
    with monkeypatch.context() as m:
        m.setattr(wrf_exact, "ENABLED", True)
        assert not inventory._standalone_transfers(severe, severe=True)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert not inventory._standalone_transfers(severe, severe=True)


def _sweep(cfg, selector, step, *, publish=False, frame=False, force_rad=False):
    stage = SimpleNamespace(
        eclipse=None, surface_pbl_due_override=None, mynn_sfclay_sea_result=None,
        radt_minutes=cfg.radt, call_counts={"radiation": 1},
    )
    tile = SimpleNamespace(physics=stage)
    run = SimpleNamespace(pre_step_hook=None, store={}, tiles=[tile])
    control = SimpleNamespace(values={"force_radiation_next_step": force_rad})
    scalars = {"domain_start_offset": 75., "elapsed_seconds": 75. + (step - 1) * cfg.dt,
               "call_counts": {"radiation": 1, "ysu": step - 1}}
    return tile, selector.sweep(run, cfg, control, scalars,
                                refl_due=frame, publish_ephemeral=publish)


def _kept(selector, tile, direction, fields):
    src = dict.fromkeys(fields)
    dst = dict.fromkeys(fields)
    selector.select_transfers(direction, tile, src, dst, None)
    assert src.keys() == dst.keys()
    return set(src)


@pytest.mark.parametrize("publish,frame", [
    (False, False),  # ordinary step
    (True, False),   # checkpoint or health survey between frames
    (True, True),    # history alarm
])
@pytest.mark.parametrize("active", [False, True])
def test_severe_planes_and_pbl_lifetimes(severe, publish, frame, active, monkeypatch):
    monkeypatch.setenv("GPUWM_WINDOW_EDGE_FIELDS", "1" if active else "0")
    selector = inventory.StepInventory(dict)
    tile, sweep = _sweep(severe, selector, 40 if frame else 7, publish=publish, frame=frame)
    with sweep:
        assert selector.interior_only == _WINDOW
        carriers = _WINDOW | _FULL | _CURRENT | _FRESH | _INOUT
        assert _kept(selector, tile, "gather", carriers) == _WINDOW | _FULL | _INOUT
        expected = carriers if publish else _WINDOW | _FULL | _INOUT
        assert _kept(selector, tile, "scatter", carriers) == expected
        # Of these two a window takes the domain's outermost cells and sends them back for a reader only.
        ringed = {"acoustic/ww_pp", inventory.REFL_KEY}
        assert selector.edge_only == selector.edge_keys(severe) == (ringed if active else set())
        assert not ringed & selector.inputs
        assert _kept(selector, tile, "gather", ringed) == ringed
        assert _kept(selector, tile, "scatter", ringed) == (ringed if publish or not active else set())
    assert not selector.interior_only
    assert not selector.inputs and not selector.outputs


@pytest.mark.parametrize("step,forced,incoming,outgoing", [
    (7, False, set(), set()),
    (119, False, _RADII, _RADII | _CLOUD),
    (120, False, _RADII | _CLOUD, set()),
    (7, True, _RADII | _CLOUD, _RADII | _CLOUD),
])
def test_radiation_inputs_and_forced_refresh(severe, step, forced, incoming, outgoing):
    selector = inventory.StepInventory(dict)
    tile, sweep = _sweep(severe, selector, step, force_rad=forced)
    with sweep:
        keys = _RADII | _CLOUD | _FULL
        assert _kept(selector, tile, "gather", keys) == incoming | _FULL
        assert _kept(selector, tile, "scatter", keys) == outgoing | _FULL
