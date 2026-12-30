"""Transfer-only checks for the dry GSD 4.1 standalone root."""
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.core import regional_speed as speed
from tilestream import physics_inventory as pi
from tilestream import seam_carriers as seam


@pytest.fixture
def root(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(speed, "_adjoint_attached", lambda: False)
    return RunConfig(nx=1200, ny=1000, nz=49, ztop=20000., dx=3000., dy=3000., dt=15.,
                     run_seconds=900., grid_id=1, moist=True, use_theta_m=0,
                     specified=True, nested=False, mp_physics=8, thompson_version="wrf_461",
                     sf_surface_physics=3, num_soil_layers=9, isfflx=1,
                     bl_pbl_physics=5, sf_sfclay_physics=5, bl_mynn_version="gsd_41",
                     km_opt=4, diff_opt=2, nwp_diagnostics=1, cu_physics=0,
                     ra_physics=0, ra_lw_physics=4, ra_sw_physics=4, ra_rrtmg_variant="rte-rrtmgp")


def fixture():
    stage = NS(eclipse=None, surface_pbl_due_override=None, call_counts={"radiation": 5})
    tile = NS(physics=stage)
    names = seam.CUMULUS_TENDENCIES | seam.SHARED_ZERO
    arrays = {name: np.zeros((4, 7), dtype="f4") for name in names}
    return NS(tiles=[tile], store=arrays, pre_step_hook=None)


@pytest.mark.parametrize("mode", ["strict", "exact", "disabled", "observer"])
def test_root_respects_proof_modes(root, mode, monkeypatch):
    from tilestream.thompson_transfers import eligible
    assert eligible(root) and not pi._standalone_mynn(root)
    if mode == "disabled":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    if mode == "strict":
        monkeypatch.setattr(speed, "_mode_now", lambda: "strict")
    if mode == "exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    if mode == "observer":
        monkeypatch.setattr(speed, "_adjoint_attached", lambda: True)
    assert not eligible(root)


@pytest.mark.parametrize("option", [dict(cu_physics=1), dict(bldt=1.0),
                                    dict(bl_mynn_version="wrf_461"), dict(nested=True),
                                    dict(use_theta_m=1), dict(mp_physics=18), dict(swint_opt=1)])
def test_other_setups_keep_their_existing_inventory(root, option):
    from tilestream.thompson_transfers import eligible
    assert not eligible(replace(root, **option))


@pytest.mark.parametrize("bits", [0, 0x80000000, 0x7fc01234, 1, 0x7f800000])
def test_held_rates_checked_as_words_and_rechecked_on_restart(root, bits):
    from tilestream.thompson_transfers import RootInventory
    take, run = RootInventory(dict), fixture()
    names = frozenset(run.store)
    with take.sweep(run, root, None, {}):
        assert names <= take.inputs and names <= take.outputs
    assert not take.inputs and not take.outputs
    run.store["driver/radiation_tendencies/rv"].view("u4")[-1, -1] = bits
    take.invalidate()
    with take.sweep(run, root, None, {}):
        assert bool(names & take.inputs) == (bits == 0)
        assert bool(names & take.outputs) == (bits == 0)
        assert pi.REFL_KEY not in take.inputs | take.outputs
    run.pre_step_hook = object()
    with take.sweep(run, root, None, {}):
        assert not take.inputs and not take.outputs and take.zeros is None


@pytest.mark.parametrize("forced", [True, False])
@pytest.mark.parametrize("published", [True, False])
def test_radiation_uses_call_count_and_retains_forcing(root, forced, published):
    from tilestream.thompson_transfers import RootInventory
    take, run = RootInventory(dict), fixture()
    stage = run.tiles[0].physics
    source = dict.fromkeys(pi._RADIATION_OUTPUTS | pi._RAD_ONLY_2D_IO |
                           pi._RAD_HELD_2D_OUT | {"driver/radiation_tendencies/rtheta"})
    flags = NS(values={"force_radiation_next_step": forced})
    with take.sweep(run, root, flags, {"call_counts": {"radiation": 5}},
                    publish_ephemeral=published):
        assert pi._RADIATION_OUTPUTS <= take.inputs
        assert "driver/radiation_tendencies/rtheta" not in take.inputs
        assert "fields/glw" not in take.inputs
        assert "fields/swdown" not in take.inputs
        stage.call_counts["radiation"] += int(forced)
        a, b = dict(source), dict(source)
        take.select_transfers("scatter", run.tiles[0], a, b, None)
        assert a == b == (source if forced else {})


@pytest.mark.parametrize("override", [None, True, False])
def test_fresh_pbl_inputs_only_on_due_step(root, override):
    from tilestream.thompson_transfers import RootInventory
    take, run = RootInventory(dict), fixture()
    flags = NS(values={"surface_pbl_due_override": override})
    rates = seam.PBL_EVERY_STEP | {"fields/exch_h", "fields/exch_m"}
    with take.sweep(run, root, flags, {}, publish_ephemeral=False):
        assert (rates <= take.inputs) == (override is not False)
        assert not rates & take.outputs
        assert pi._EOS_OUTPUTS <= take.inputs
        assert not pi._EOS_OUTPUTS & take.outputs
        assert not {"fields/tsq", "fields/qc_bl", "fields/qi_bl", "fields/qsq",
                    "fields/cldfra_bl", "acoustic/ww_pp", pi.REFL_KEY} & (take.inputs | take.outputs)


def test_zero_refusal_and_missing_counters_keep_forcing(root):
    from tilestream.thompson_transfers import RootInventory
    take, run = RootInventory(dict), fixture()
    run.store.clear()
    with take.sweep(run, root, None, {}):
        assert not (seam.CUMULUS_TENDENCIES | seam.SHARED_ZERO) & take.inputs
        assert not pi._RADIATION_OUTPUTS & take.inputs
        assert not pi._RADIATION_OUTPUTS & take.outputs
