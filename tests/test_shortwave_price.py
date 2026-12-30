"""Fixed-CCN RUC roots use paired storage without changing physics."""
from dataclasses import replace

import pytest

from gpuwm.core import preflight, regional_speed
from test_thompson_tile_price import model


@pytest.fixture
def fast_root(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(preflight, "host_platform", lambda: "linux")
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)

    def make(mp=18, **edits):
        raw = model(mp_physics=mp, nssl_ccn_on=0 if mp == 18 else -1,
                    bl_mynn_version="wrf_461", mynn_sfclay_variant="wrf_461",
                    use_theta_m=1, diff_opt=1, v_mom_adv_order=3, v_sca_adv_order=3,
                    ra_physics=4, ra_lw_physics=-1, ra_sw_physics=-1,
                    nwp_diagnostics=0, enable_severe_diagnostics=False, uh_layers=0)
        cfg = replace(raw.cfg, **edits)
        exp = replace(raw.experiment, domains=(replace(raw.domain_config, run=cfg),))
        return replace(raw, experiment=exp, domain=exp.root, options=exp.tiles,
                       profile=replace(raw.profile, compile_platform=("120", "13.4.92")))
    return make


@pytest.mark.parametrize("mp", [8, 18])
@pytest.mark.parametrize("z", [49, 64, 65, 80])
@pytest.mark.parametrize("xy", [(73, 401), (241, 233), (227, 355)])
def test_solver_bound_and_tier(fast_root, mp, z, xy):
    from gpuwm.core.child_memory import _radiation

    m = fast_root(mp, nz=z, nwp_diagnostics=1, radt=1., dt=5.)
    assert m.paired_moist
    x, y = xy
    cfg = replace(m.cfg, nx=x, ny=y)
    domain = m._domain(x, y, tile_buffer=True)
    raw = preflight.kernel_local_memory_bytes(m.experiment, profile=m.profile)
    local = m.fixed_terms()["local_memory_bytes"]
    assert local == raw     # One rule for the stack, in tiles and whole (test_shallow_nssl_stack.py).
    terms = m.buffer_terms(x*y*z, xy)
    assert terms["radiation_named_storage_bytes"] + terms["step_transient_bytes"] >= _radiation(
        cfg, m.experiment.vertical.p_top, allow_loan=False)
    assert terms["resident_bytes"] > domain.resident_bytes


@pytest.mark.parametrize("variant", [
    dict(nssl_hail_on=0), dict(nssl_density_on=0), dict(nssl_ccn_on=1),
    dict(km_opt=2), dict(nested=True), dict(ra_physics=0, ra_lw_physics=0, ra_sw_physics=4),
])
def test_not_other_packages(fast_root, variant):
    assert not fast_root(**variant).paired_moist


def test_bare_auto_has_the_prepared_planning_context(fast_root):
    from gpuwm.core import streaming
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
    from tilestream.autoplan import Machine

    for mp in (8, 18):
        root = fast_root(mp)
        raw = streaming.StreamingOptions(mode="auto")
        exp = replace(root.experiment, tiles=streaming.OFF)
        prepared = replace(exp, tiles=raw)
        free = int(15.23 * 2**30)
        machine = Machine(free, 62 * 2**30, device_profile=root.profile)
        with mynn_pricing_memory(total_bytes=16*2**30, free_bytes=free):
            direct = streaming.cold_single_domain_decision(exp, machine=machine, options=raw)
            bound = streaming.cold_single_domain_decision(prepared, machine=machine)
        assert direct.stream and bound.stream and direct.nbuffers == bound.nbuffers
        assert direct.detail["balanced_window"] == bound.detail["balanced_window"]
        assert direct.resident_bytes == bound.resident_bytes
        assert direct.ntiles == bound.ntiles
        assert raw.resident_context is None and exp.tiles is streaming.OFF


@pytest.mark.parametrize("gate", ["strict", "exact", "off", "other"])
def test_keep_unbound_fallback(fast_root, gate, monkeypatch):
    from gpuwm.core import streaming
    from tilestream.autoplan import Machine

    root = fast_root(8)
    exp = root.experiment
    if gate == "strict":
        monkeypatch.setattr(regional_speed, "_mode_now", lambda: "strict")
    elif gate == "off":
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    elif gate == "exact":
        monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    else:
        exp = fast_root(8, mp_physics=10).experiment
    raw = streaming.StreamingOptions(mode="auto")
    machine = Machine(15*2**30, 62*2**30, device_profile=root.profile)
    monkeypatch.setattr(streaming, "decide", lambda cfg, opts, **kw: opts)
    assert streaming.cold_single_domain_decision(
        exp, machine=machine, options=raw, estimate=object()) is raw


@pytest.mark.parametrize("mp", [8, 18])
@pytest.mark.parametrize("known", [False, True])
def test_explicit_cap_preserved_on_declined_root(fast_root, mp, known):
    from gpuwm.core import streaming
    from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
    from tilestream.autoplan import Machine

    m = fast_root(mp)
    cap = 11 << 30
    opts = streaming.StreamingOptions(mode="auto", vram_budget_bytes=cap)
    free = 15 << 30
    profile = m.profile if known else replace(m.profile, compile_platform=None)
    device = Machine(free, 62 << 30, device_profile=profile)
    bare = replace(m.experiment, tiles=streaming.OFF)
    prepared = replace(bare, tiles=opts)
    with mynn_pricing_memory(total_bytes=16 << 30, free_bytes=free):
        direct = streaming.cold_single_domain_decision(bare, machine=device, options=opts)
        bound = streaming.cold_single_domain_decision(prepared, machine=device)
    assert direct.stream and bound.stream
    assert direct.budget_bytes == bound.budget_bytes <= cap
    assert direct.resident_bytes == bound.resident_bytes <= direct.budget_bytes
    assert direct.detail["balanced_window"] == bound.detail["balanced_window"]
    assert (direct.ntiles, direct.nbuffers) == (bound.ntiles, bound.nbuffers)
    assert opts.resident_context is None
