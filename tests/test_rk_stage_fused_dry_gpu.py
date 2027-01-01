"""The explicit stage of potential temperature in three launches (gpuwm/core/rk_stage_fused_dry.py).

THE BREAKAGE THIS PREVENTS: a held rate, a boundary column or a carried flux of the joined stage that rounds, or is
taken, otherwise than the nine launches it replaces, which would move every HRRR forecast.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]

FIFTH = dict(v_sca_adv_order=5, v_mom_adv_order=5)
IMPLICIT = dict(zadvect_implicit=1)
NEST = dict(specified=False, nested=True, grid_id=2)

#: name: (cloud scheme, settings, cells east-west and south-north, the stages of a step that are joined)
ROWS = {
    "third order": (10, {}, (48, 40), [0, 1, 2]),
    "fifth order, implicit": (10, FIFTH | IMPLICIT, (48, 40), [0, 1]),
    "third order, implicit": (10, IMPLICIT, (65, 33), [0, 1]),      # the settings of the runner's files
    "fifth order, blocks end at the edge": (8, FIFTH, (64, 32), [0, 1, 2]),
    "u fifth, theta third": (28, dict(v_mom_adv_order=5), (63, 41), [0, 1, 2]),
    "no damping of w, w relaxed": (10, dict(w_damping=0, relax_w=True), (50, 37), [0, 1, 2]),
    "w relaxed and damped": (10, dict(relax_w=True), (50, 37), [0, 1, 2]),
    "hail, water summed by the scheme": (18, FIFTH, (45, 38), [0, 1, 2]),
    "no held rate, rigid lid": (8, dict(km_opt=0, km_opt_zero_acknowledgement="no-horizontal-mixing-operator-v1", diff_6th_opt=0,
                                        bl_pbl_physics=0, sf_sfclay_physics=0, sf_surface_physics=0, ra_lw_physics=0, ra_sw_physics=0,
                                        top_lid=True), (48, 40), [0, 1, 2]),
    "rigid lid": (10, dict(top_lid=True), (48, 40), [0, 1, 2]),
    "spectral bins, whose water changes places between the stages": (30, {}, (48, 40), [0, 1, 2]),
    "nest": (10, dict(NEST, w_damping=0), (48, 40), [0, 1, 2]),
    "nest, fifth order, implicit": (28, dict(FIFTH, **NEST, zadvect_implicit=1), (45, 38), [0, 1]),
    "nest, hail": (18, dict(NEST), (50, 37), [0, 1, 2]),
}


@pytest.fixture(autouse=True)
def _fast_process(monkeypatch):
    from gpuwm import numerics
    from gpuwm.core import dycore
    if dycore.WRF_EXACT:
        pytest.skip("strict numerics keeps the ordinary launches")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("ARWEN_PLUS", "1")


def _config(mp, more, cells, levels=30):
    from tilestream import harness, suite_gate
    return harness.make_config(*cells, levels, periodic=False, **{
        **suite_gate.SUITES[f"mp{mp}"], "mp_physics": mp, "diff_opt": 2, "km_opt": 4, "diff_6th_opt": 2,
        "diff_6th_factor": 0.12, "h_sca_adv_order": 5, "h_mom_adv_order": 5, "damp_opt": 3, "zdamp": 5000.0, "dampcoef": 0.2,
        "w_damping": 1, "terrain_opt": 1, "hybrid_opt": 2, "specified": True, "bl_pbl_physics": 1, "sf_sfclay_physics": 1,
        "sf_surface_physics": 2, "num_soil_layers": 4, "use_theta_m": 0, **more})


def _steps(cfg, count=2):
    from gpuwm.core.dycore import step
    from test_arwen_plus_line_gpu import _on_a_map
    from tilestream import step_record
    state = step_record.mixed_state(cfg)
    _on_a_map(state)
    for _ in range(count):
        step(state, cfg)
    return state


def _arrays(state):
    import cupy as cp
    return {name: cp.asnumpy(value) for name, value in vars(state).items() if isinstance(value, cp.ndarray)}


@pytest.mark.parametrize("name", ROWS)
def test_a_step_ends_in_the_same_words(name, monkeypatch):
    from gpuwm.core import rk_stage_fused_dry
    mp, more, cells, stages = ROWS[name]
    cfg = _config(mp, more, cells)
    ran, prepare = [], rk_stage_fused_dry.prepare

    def watched(*args):
        launch = prepare(*args)
        if launch is None:
            return None

        def seen(*operands):
            ran.append(operands[-1])
            launch(*operands)
        vars(seen).update(vars(launch))
        return seen

    monkeypatch.setattr(rk_stage_fused_dry, "prepare", watched)
    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", "0")
    old = _arrays(_steps(cfg))
    assert not ran
    monkeypatch.delenv("GPUWM_RK_STAGE_FUSED")
    state = _steps(cfg)
    new = _arrays(state)
    assert ran == 2 * stages, rk_stage_fused_dry.refuses(state, cfg)
    assert old.keys() == new.keys() and np.isfinite(new["w"]).all() and np.abs(new["w"]).max() > 0
    wrong = {key: int((a.view(np.uint8) != new[key].view(np.uint8)).sum()) for key, a in old.items()
             if a.tobytes() != new[key].tobytes()}
    assert not wrong


@pytest.mark.parametrize("more, why", [
    (dict(use_theta_m=1), "use_theta_m"), (dict(moist_adv_opt=4, scalar_adv_opt=4), "WENO"), (dict(momentum_adv_opt=3), "WENO"),
    (dict(h_sca_adv_order=3), "ARWEN_PLUS_ADVECTION")])
def test_what_it_does_not_hold_keeps_its_launches(more, why):
    from gpuwm.core import rk_stage_fused_dry
    cfg = _config(10, more, (48, 40))
    state = _steps(cfg, 1)
    assert why in rk_stage_fused_dry.refuses(state, cfg)


def test_a_scheme_nobody_has_run_keeps_its_launches():
    """Its water species are those of mp 28, so only the list of schemes holds it back."""
    import dataclasses
    from gpuwm.core import rk_stage_fused_dry
    cfg = _config(28, {}, (48, 40))
    state = _steps(cfg, 1)
    assert rk_stage_fused_dry.refuses(state, cfg) is None
    assert "mp_physics = 29" in rk_stage_fused_dry.refuses(state, dataclasses.replace(cfg, mp_physics=29))


@pytest.mark.parametrize("mp, more", [
    (8, {}), (18, dict(w_damping=0)), (28, dict(diff_opt=1)),
    pytest.param(8, dict(FIFTH, dx=1000., dy=1000.), id="fifth-thompson"),
    pytest.param(18, dict(FIFTH, dx=1000., dy=1000.), id="fifth-nssl"),
])
def test_a_nest_of_moist_theta_takes_the_other_joined_stage_with_the_same_words(mp, more, monkeypatch):
    """Nests were turned away by ``rk_stage_fused`` until its gate and its frame knew their w."""
    import cupy as cp
    from gpuwm.core import rk_stage_fused
    if cp.cuda.Device().compute_capability != "120":
        pytest.skip("the joined stage of moist theta is built for sm_120 only")
    cfg = _config(mp, dict(NEST, use_theta_m=1, **more), (48, 40))
    taken, prepare = [], rk_stage_fused.prepare
    monkeypatch.setattr(rk_stage_fused, "prepare", lambda *a: taken.append(prepare(*a)) or taken[-1])
    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", "0")
    old = _arrays(_steps(cfg))
    assert taken == [None, None]
    monkeypatch.delenv("GPUWM_RK_STAGE_FUSED")
    new = _arrays(_steps(cfg))
    assert len(taken) == 4 and None not in taken[2:], "the nest kept its ordinary launches"
    assert old.keys() == new.keys() and np.isfinite(new["w"]).all() and np.abs(new["w"]).max() > 0
    assert not [key for key, a in old.items() if a.tobytes() != new[key].tobytes()]


@pytest.mark.parametrize("vsca, vmom, implicit", [(5, 5, 0), (5, 5, 1), (5, 3, 1), (3, 5, 0)])
def test_mapped_moist_advection_uses_the_vertical_order_of_each_wind(vsca, vmom, implicit, monkeypatch):
    """Compare a nest's step with and without mapped transport. Theta and w use vsca, u and v use vmom."""
    import cupy as cp
    from gpuwm.core import arwen_plus_advection

    monkeypatch.setenv("GPUWM_RK_STAGE_FUSED", "0")
    more = dict(NEST, use_theta_m=1, dx=1000., dy=1000., v_sca_adv_order=vsca, v_mom_adv_order=vmom,
                zadvect_implicit=implicit)
    full = vsca == vmom == 5 and not implicit
    cfg = _config(8, more, (210, 210) if full else (48, 40), levels=49 if full else 30)
    taken, launch = [], arwen_plus_advection.launch_moist

    def advance(enabled):
        def attempt(*args, **kw):
            taken.append(enabled and launch(*args, **kw))
            return taken[-1]

        monkeypatch.setattr(arwen_plus_advection, "launch_moist", attempt)
        state = _steps(cfg, count=1)
        return {key: cp.asnumpy(getattr(state, key)) for key in ("u", "v", "w", "thp", "mup", "php", "qv",
                                                                 "ru_t", "rv_t", "rw_t", "rth_t")}

    old = advance(False)
    assert taken == [False] * 3
    taken.clear()
    new = advance(True)
    assert taken == [True] * 3
    assert np.isfinite(new["w"]).all() and np.abs(new["w"]).max() > 0
    assert not [key for key, a in old.items() if a.tobytes() != new[key].tobytes()]


@pytest.mark.parametrize("mp, more", [(10, dict(zadvect_implicit=1)), (18, dict(w_damping=0)), (28, FIFTH)])
def test_a_nest_of_dry_theta_takes_the_mapped_acoustic_columns_with_the_same_words(mp, more, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: a nest with moist theta had these columns and the same nest with dry theta did not."""
    from gpuwm.core import acoustic_columns
    cfg = _config(mp, dict(NEST, emdiv=0.01, **more), (50, 37))
    ran, mapped, holds = [], acoustic_columns._mapped, acoustic_columns._mapped_domain
    monkeypatch.setattr(acoustic_columns, "_mapped", lambda *a, **k: ran.append(1) or mapped(*a, **k))
    monkeypatch.setattr(acoustic_columns, "_mapped_domain", lambda cfg: False)
    old = _arrays(_steps(cfg))
    assert not ran
    monkeypatch.setattr(acoustic_columns, "_mapped_domain", holds)
    new = _arrays(_steps(cfg))
    assert ran
    assert np.isfinite(new["w"]).all() and np.abs(new["w"]).max() > 0
    assert old.keys() == new.keys()
    assert not [key for key, a in old.items() if a.tobytes() != new[key].tobytes()]
