"""The pinned Noah store owns carried rows across rotating tile buffers."""
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.core import streaming
from tilestream import physics_inventory as inventory
from tilestream.seam_carriers import CUMULUS_TENDENCIES, PBL_EVERY_STEP, SHARED_ZERO


@pytest.fixture
def cfg(monkeypatch):
    from gpuwm import numerics, wrf_exact
    from gpuwm.core import regional_speed

    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    monkeypatch.setattr(numerics, "_mode", None)        # read from this test's environment, not an earlier test's
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    x = RunConfig(nx=69, ny=66, nz=49, dx=300., dy=300., ztop=20000.,
                  dt=1.2, run_seconds=120., specified=True, cu_physics=0,
                  mp_physics=18, sf_surface_physics=2, sf_sfclay_physics=1,
                  bl_pbl_physics=11, num_soil_layers=4, isfflx=1,
                  ra_physics=4, ra_rrtmg_variant="rte-rrtmgp", radt=1.,
                  ra_call_offset=-1, bldt=0.)
    return SimpleNamespace(**vars(x))


@pytest.mark.parametrize("guard", ["exact", "strict", "disabled", "adjoint"])
def test_numerics_fall_back(monkeypatch, cfg, guard):
    from gpuwm import wrf_exact
    from gpuwm.core import regional_speed

    assert inventory._standalone_shin(cfg)
    if guard == "exact":
        monkeypatch.setattr(wrf_exact, "ENABLED", True)
    elif guard == "strict":
        monkeypatch.setenv("GPUWM_NUMERICS", "strict")
    elif guard == "disabled":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    else:
        monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: True)
    assert not inventory._standalone_transfers(cfg)


@pytest.mark.parametrize("version", ["wrf_481", "wrf_480"])
def test_both_generations_of_the_rewrite_take_the_nest_route(cfg, version):
    from gpuwm.core import arwen_plus, child_memory

    cfg.shinhong_version = version
    assert inventory._standalone_shin(cfg)
    assert child_memory._shin_noah(cfg)
    assert any(version in schemes.get("shinhong_version", ()) for _, schemes in arwen_plus._CHILD_SETS)


@pytest.mark.parametrize("key,value", [
    ("mp_physics", 8), ("sf_sfclay_physics", 5), ("sf_surface_physics", 3),
    ("shinhong_version", "wrf_461"), ("fractional_seaice", 1),
    ("shinhong_scu_mixing", True), ("sf_surface_mosaic", 2),
    ("isfflx", 0), ("bldt", 1.), ("nwp_diagnostics", 1),
    ("nested", True), ("specified", False), ("hmix_k_diag", True),
    ("sf_lake_physics", 1), ("topo_shading", 1), ("spp_lsm", 1),
    ("surface_energy_diag", True), ("physics_order", "split"),
])
def test_only_audited_schemes(cfg, key, value):
    assert inventory._standalone_shin(cfg)
    assert not inventory._standalone_mynn(cfg)
    setattr(cfg, key, value)
    assert not inventory._standalone_transfers(cfg)


def _transfers(cfg, step=8, *, publish=False, trigger=False, override=None,
               corrupt=False, hook=None, also=()):
    keys = CUMULUS_TENDENCIES | SHARED_ZERO | set(also)
    store = {k: np.zeros((2, 3), np.float32) for k in keys}
    if corrupt:
        store["driver/cumulus_tendencies/ru"][0, 0] = -0.0
    physics = SimpleNamespace(
        mynn_sfclay_sea_result=None, eclipse=None, radiation_due_override=None, surface_pbl_due_override=override,
        force_radiation_next_step=False, carriers_need_producer_refresh=False,
        call_counts={"radiation": 2 + int(trigger)}, radt_minutes=1.)
    tile = SimpleNamespace(physics=physics)
    run = SimpleNamespace(store=store, tiles=[tile], pre_step_hook=hook)
    clock = dict(elapsed_seconds=(step-1)*cfg.dt, call_counts={"radiation": 2})
    plan = inventory.StepInventory(dict)
    probes = {"fields/" + k for k in (
        "tke_pbl", "el_pbl", "exch_m", "exch_h", "kpbl", "pblh", "mosaic_cat_index",
        "landusef2", "smcrel", "smois_mosaic", "sh2o_mosaic", "tslb_mosaic",
        "snotime", "snow", "embck", "snoalb", "fm", "fh", "hfx", "qfx",
        "qsfc", "znt", "ust", "ustm", "mol", "zol", "chklowq", "psfc")}
    probes |= {"state/effc", "state/e_sgs", "driver/pending_rainbl",
               "driver/radiation_tendencies/rtheta", inventory.REFL_KEY, "state/p"}
    probes |= PBL_EVERY_STEP | set(also)
    with plan.sweep(run, cfg, None, clock, publish_ephemeral=publish, refl_due=publish):
        incoming = outgoing = dict.fromkeys(probes)
        incoming = incoming.copy()
        plan.select_transfers("gather", tile, incoming, incoming.copy(), None)
        plan.select_transfers("scatter", tile, outgoing, outgoing.copy(), None)
        zeros = set(plan.zeros or ())
    assert not plan.inputs and not plan.outputs
    return set(incoming), set(outgoing), zeros


@pytest.mark.parametrize("mosaic", [0, 1])
def test_step_and_publication(cfg, mosaic):
    cfg.sf_surface_mosaic = mosaic
    assert inventory._standalone_shin(cfg)
    incoming, outgoing, zeros = _transfers(cfg)
    assert zeros == CUMULUS_TENDENCIES | SHARED_ZERO
    carried = {"fields/" + k for k in (
        "smcrel", "pblh", "hfx", "qfx", "znt", "qsfc", "mol", "ust", "ustm", "zol",
        "snow", "snotime", "tslb_mosaic", "sh2o_mosaic", "smois_mosaic")}
    assert carried | {"state/e_sgs", "driver/pending_rainbl"} <= incoming & outgoing
    new = PBL_EVERY_STEP | {"fields/exch_h", "fields/exch_m", "fields/kpbl",
                            "fields/fm", "fields/fh", "fields/chklowq", "fields/psfc"}
    assert not new & (incoming | outgoing)
    assert {"fields/snoalb", "fields/mosaic_cat_index", "fields/landusef2"} <= incoming - outgoing
    assert ("fields/embck" in outgoing) == bool(mosaic)
    incoming, outgoing, _ = _transfers(cfg, publish=True)
    assert new <= outgoing - incoming
    assert not {"fields/el_pbl", "fields/tke_pbl"} & (incoming | outgoing)
    assert {inventory.REFL_KEY, "state/effc"} <= incoming & outgoing
    assert "state/p" in outgoing


def test_held_radiation_and_preceding_step(cfg):
    rate = "driver/radiation_tendencies/rtheta"
    x, y, _ = _transfers(cfg, 48)
    assert rate in x - y and "state/effc" not in x | y
    x, y, _ = _transfers(cfg, 49)
    assert "state/effc" in x & y
    x, y, _ = _transfers(cfg, 50, trigger=True)
    assert "state/effc" in x and rate in y


def test_ineligible_sweep_and_noncanonical_zeros(cfg):
    x, y, z = _transfers(cfg, override=False, corrupt=True)
    assert PBL_EVERY_STEP | {"fields/fm", "fields/exch_m", "fields/psfc"} <= x & y
    assert not z
    x, y, z = _transfers(cfg, hook=object())
    assert x == y and not z and "fields/el_pbl" in x


def test_shared_workspace_guard(monkeypatch, cfg):
    monkeypatch.delenv("GPUWM_SHARE_TILE_WORKSPACE", raising=False)
    args = dict(store="host", write_mode="ring", nbuffers=2, window_cols=120000, ntiles=6)
    assert streaming.shared_tile_workspace_enabled(cfg, **args)
    for key, value in (("store", "device"), ("nbuffers", 1), ("write_mode", "shadow"),
                       ("ntiles", 1), ("window_cols", 1000)):
        assert not streaming.shared_tile_workspace_enabled(cfg, **{**args, key: value})


def test_balancing_keeps_the_nssl_radii_in_the_shin_skip_set(cfg):
    skipped = inventory.StepInventory.likely_skipped_keys(cfg)
    assert {"state/effc", "state/effi", "state/effs"} <= skipped
    assert {"fields/tke_pbl", "fields/el_pbl"} <= skipped


@pytest.mark.parametrize("suite", ["shin", "mynn"])
def test_ice_that_melts_goes_home_with_every_field_it_changes(cfg, suite):
    """The categories of a melted column stayed in the buffer, and the next gather made it ice again."""
    from gpuwm.ocean.seaice import CROSSING_FIELDS
    if suite == "mynn":
        full = RunConfig(nx=69, ny=66, nz=49, dx=3000., dy=3000., ztop=20000., dt=12., run_seconds=120.,
                         specified=True, cu_physics=0, mp_physics=8, sf_surface_physics=3, sf_sfclay_physics=5,
                         bl_pbl_physics=5, num_soil_layers=9, ra_physics=4, ra_rrtmg_variant="rte-rrtmgp", radt=1.)
        cfg = SimpleNamespace(**vars(full))
        assert inventory._standalone_mynn(cfg)
    crossing = {"fields/" + key for key in CROSSING_FIELDS}
    _, still, _ = _transfers(cfg, also=crossing)
    assert not {"fields/xland", "fields/ivgtyp", "fields/isltyp", "fields/tmn", "fields/vegfra"} & still
    incoming, outgoing, _ = _transfers(cfg, also=crossing | {"fields/ice_volume"})
    assert crossing <= incoming & outgoing
