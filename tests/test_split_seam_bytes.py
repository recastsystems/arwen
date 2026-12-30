"""Processor checks for a split run's two RK3 boundaries and post-step seam."""
from contextlib import nullcontext
from importlib.util import find_spec
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tilestream import harness, stage_exchange


@pytest.mark.parametrize("ns,reach", [(4, 9), (6, 10), (8, 11), (10, 12)])
@pytest.mark.parametrize("boundary,fiction", [
    ({}, 0), (dict(specified=True), 1), (dict(nested=True, spec_zone=3), 3),
])
@pytest.mark.parametrize("cu,trigger,extra", [(0, 2, 0), (1, 1, 0), (1, 2, 2)])
def test_first_stages_radius(ns, reach, boundary, fiction, cu, trigger, extra):
    cfg = NS(time_step_sound=ns, cu_physics=cu, kfeta_trigger=trigger,
             nwp_diagnostics=1, gsd_diagnostics=1, enable_severe_diagnostics=True,
             moist_adv_opt=1, **boundary)
    assert harness.first_stages_halo_radius(cfg) == reach + fiction + extra


def test_odd_sound_step_count():
    with pytest.raises(ValueError, match="must be even"):
        harness.first_stages_halo_radius(NS(time_step_sound=5))


@pytest.fixture
def stage(monkeypatch):
    run = NS(cfg=NS(time_step_sound=4, specified=True), halo=10, hosts=None,
             tiles=[NS(tke=None), NS(tke=None)], devices=[0, 1],
             compute_streams=[Mock(), Mock()], copy_streams=[Mock(), Mock()],
             unpack_streams=[Mock(), Mock()], batched_seam_copies=False)
    cuda = NS(Device=nullcontext, Event=Mock)
    monkeypatch.setitem(sys.modules, "cupy", NS(cuda=cuda))
    exchange = stage_exchange.StageExchange(run)
    # A real barrier would hang this single thread if a skipped stage met it.
    exchange._pre = Mock(broken=False)
    exchange._post = Mock(broken=False)
    return exchange


@pytest.mark.parametrize("reason", ["strict", "hosts", "tke", "short", "rk2"])
def test_keep_first_exchange(stage, reason):
    run = stage.run
    if reason == "hosts":
        run.hosts = (0, 1)
    if reason == "tke":
        run.tiles[1].tke = 0
    if reason == "short":
        run.halo = 9
    if reason == "rk2":
        run.cfg.rk_ord = 2
    stage.reset(strict=reason == "strict")
    stage.exchange(rank=1, istage=0)
    stage.stepped[1].record.assert_called_once_with(run.compute_streams[1])
    stage._pre.wait.assert_called_once()
    stage._post.wait.assert_called_once()
    assert stage.report()["exchanges_skipped"] == 0


def test_first_exchange_follows_live_clock(stage):
    for ns, skip in [(4, True), (6, False), (4, True)]:
        stage.run.cfg = NS(time_step_sound=ns, nested=True)
        stage.reset(strict=False)
        assert stage.skip_first is skip


def test_skip_touches_no_event_or_barrier_and_counts_once(stage, monkeypatch):
    stage.reset(strict=False)
    for rank in (1, 0):
        stage.exchange(rank, istage=0)
    for event in stage.stepped:
        event.record.assert_not_called()
    stage._pre.wait.assert_not_called()
    stage._post.wait.assert_not_called()
    assert stage.report()["exchanges_skipped"] == 1
    assert stage.report()["exchanges"] == 0

    # Stage 2 must still build the channels on the first step.
    monkeypatch.setattr(stage_exchange, "stage_arrays", lambda tile: {})
    stage._build = Mock()
    stage.phases = []
    for rank in (1, 0):
        stage.exchange(rank, istage=1)
    stage._build.assert_called_once()
    assert stage._pre.wait.call_count == stage._post.wait.call_count == 2
    assert stage.report()["exchanges_skipped"] == stage.report()["exchanges"] == 1


@pytest.fixture(scope="module")
def seam():
    # A reduced checkout omits two history registries imported by streaming.
    # Use streaming's real reflectivity key in both checkouts.
    with pytest.MonkeyPatch.context() as patch:
        for module, registry in (("gpuwm.core.output_diagnostics", "PERSISTENT"),
                                 ("gpuwm.core.hail", "HISTORY")):
            if find_spec(module) is None:
                patch.setitem(sys.modules, module, NS(**{registry: ()}))
        from tilestream import seam_carriers
        return seam_carriers


# Pin the audited names independently of the group used by off_seam.
COLUMN_FIELDS = """
    acrunoff albbcksol albedo albsol br br_sea canwat cd cd_sea cda cda_sea ch ch_sea
    chklowq chs chs2 chs2_sea chs_sea ck ck_sea cka cka_sea cldfra_bl coszen cov cpm
    cpm_sea cqs2 cqs2_sea dew dz8w1 el_pbl emiss fh flhc flhc_sea flqc flqc_sea fm glw
    grdflx gsw gz1oz0 gz1oz0_sea hfx hfx_sea keepfr3dflag ktop_plume lai lh lh_sea
    maxmf maxwidth mol mol_sea precipfr psfc psih psih_sea psim psim_sea q2_sea qc_bl
    qcg qfx qfx_sea qgh qgh_sea qi_bl qke qsfc qsfc_sea qsg qsq qstar qstar_sea qv1
    qvg rainbl regime_sea reslin rhosnf rib rmol rmol_sea ruc_infiltr ruc_runoff1
    ruc_runoff2 ruc_smelt sfcevp sfcexc sfcprs sfctmp sh2o sh3d sm3d smcrel smfr3d
    smois smstav smstot snopcx snotime snow snowc snowfallac snowh soilt1 sr sstsk
    swddif swddir swddni swdown swnorm
    t2_sea th2_sea tke_pbl tsk tsk_save tsk_sea tslb tsnav tsq u10_sea ust ust_sea
    ustm ustm_sea v10_sea wspd wspd_sea wstar wstar_sea z0 znt znt_sea zol zol_sea
    ztop_plume
""".split()
COLUMNS = ["driver/rthratenlw", "driver/rthratensw"] + [
    f"fields/{field}" for field in COLUMN_FIELDS]
KEEP = ["state/u", "state/qke", "driver/pending_rainbl",
        "fields/surface_raincv", "fields/surface_rainshv", "fields/surface_rainncv",
        "fields/surface_snowncv", "fields/surface_graupelncv", "fields/surface_hailncv"]


def column_config(**overrides):
    cfg = NS(bl_pbl_physics=5, sf_sfclay_physics=5, sf_surface_physics=3,
             ra_lw_physics=4, ra_sw_physics=4, ra_rrtmg_variant="rte-rrtmgp",
             mp_physics=8, bldt=0, cu_physics=0, shcu_physics=0,
             sf_ocean_physics=0, sf_urban_physics=0, sf_lake_physics=0,
             ifire=0, chem_sets="", bl_mynn_tkeadvect=0, bl_mynn_mixscalars=0,
             scalar_pblmix=0, slope_rad=0, topo_shading=0, cloud_shadow_3d=0)
    vars(cfg).update(overrides)
    return cfg


@pytest.mark.parametrize("mp", [8, 18])
def test_column_carriers(seam, mp):
    cfg = column_config(mp_physics=mp)
    assert seam.COLUMN_PHYSICS == set(COLUMNS)
    assert not any(name.startswith("state/") for name in seam.COLUMN_PHYSICS)
    assert "driver/pending_rainbl" not in seam.COLUMN_PHYSICS
    assert seam.seam_carriers(cfg, COLUMNS + KEEP, strict=False) == KEEP
    assert seam.off_seam(cfg, KEEP + ["fields/qke"], strict=False) == {"fields/qke"}


@pytest.mark.parametrize("key,value", [
    ("bl_pbl_physics", 1), ("sf_sfclay_physics", 91), ("sf_surface_physics", 2),
    ("ra_lw_physics", 0), ("ra_sw_physics", 0), ("ra_rrtmg_variant", "rrtmg_legacy"),
    ("mp_physics", 28), ("bldt", 0.5), ("cu_physics", 1), ("shcu_physics", 1),
    ("sf_ocean_physics", 1), ("sf_urban_physics", 1), ("sf_lake_physics", 1),
    ("ifire", 1), ("chem_sets", "on"), ("bl_mynn_tkeadvect", 1),
    ("bl_mynn_mixscalars", 1), ("scalar_pblmix", 1), ("slope_rad", 1),
    ("topo_shading", 1), ("cloud_shadow_3d", 1),
])
def test_one_changed_option_keeps_every_column_carrier(seam, key, value):
    cfg = column_config(**{key: value})
    assert seam.seam_carriers(cfg, COLUMNS, strict=False) == COLUMNS


def test_strict_or_sea_ice_keeps_every_column_carrier(seam):
    cfg = column_config()
    assert seam.seam_carriers(cfg, COLUMNS, strict=True) == COLUMNS
    names = COLUMNS + ["fields/ice_thickness"]
    assert seam.seam_carriers(cfg, names, strict=False) == names


def test_missing_options(seam):
    assert seam.seam_carriers(NS(), COLUMNS, strict=False) == COLUMNS
    cfg = NS(bl_pbl_physics=5, sf_sfclay_physics=5, sf_surface_physics=3,
             ra_lw_physics=4, ra_sw_physics=4, ra_rrtmg_variant="rte-rrtmgp",
             mp_physics=18)
    assert seam.seam_carriers(cfg, COLUMNS, strict=False) == []


def test_the_combined_radiation_option_counts_too(seam):
    cfg = column_config(ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1)
    assert seam.seam_carriers(cfg, COLUMNS + KEEP, strict=False) == KEEP
    cfg = column_config(ra_physics=5, ra_lw_physics=-1, ra_sw_physics=-1)
    assert seam.seam_carriers(cfg, COLUMNS, strict=False) == COLUMNS
