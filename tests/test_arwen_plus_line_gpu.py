"""The line "ArWen+ on d01" names the parts that run (gpuwm/core/arwen_plus.py, ``domain_line``).

THE BREAKAGE (30 Dec 2026): an HRRR suite with moist theta was said to take the joined advection.  Its vertical order
is 5, the joined moist form has the third order only, and every step advected with the ordinary kernels.  A scheme
with more scalars than a joined launch holds was said to take the joined scalar transport, and nothing said it did not.

Each row steps a small domain twice on the card, asks the launches themselves whether they ran, and compares that with
the line.  A part that does not run has to be among the ordinary kernels with the setting that keeps it there.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]

MOIST = dict(use_theta_m=1)
FIFTH = dict(v_sca_adv_order=5, v_mom_adv_order=5)
IMPLICIT = dict(zadvect_implicit=1)

#: name: (cloud scheme, settings, the parts that stay ordinary and the word their reason has to hold)
ROWS = {
    "moist, third order": (10, MOIST, {}),
    "moist, fifth order, implicit": (10, MOIST | FIFTH | IMPLICIT, {"advection": "v_sca_adv_order = 5"}),
    # The joined Runge-Kutta stage advects in the fifth vertical order too (gpuwm.core.rk_stage_fused, 30 Dec 2026).
    "moist, fifth order": (10, MOIST | FIFTH, {"scalar transport": "zadvect_implicit = 0"}),
    "moist, u and v fifth order": (10, MOIST | dict(v_mom_adv_order=5), {}),
    "moist, fifth order, WENO scalars": (10, MOIST | FIFTH | dict(moist_adv_opt=4, scalar_adv_opt=4),
                                         {"advection": "v_sca_adv_order = 5", "scalar transport": "moist_adv_opt = 4"}),
    "moist, scalars fifth order": (10, MOIST | dict(v_sca_adv_order=5) | IMPLICIT,
                                   {"advection": "v_sca_adv_order = 5", "scalar transport": "v_sca_adv_order = 5"}),
    "moist, third order, implicit": (10, MOIST | IMPLICIT, {"scalar transport": "zadvect_implicit = 1"}),
    "moist, WENO scalars": (10, MOIST | dict(moist_adv_opt=4, scalar_adv_opt=4), {"scalar transport": "moist_adv_opt = 4"}),
    "moist Thompson, fifth order": (8, MOIST | FIFTH | IMPLICIT, {"advection": "v_sca_adv_order = 5"}),
    "moist, many scalars": (56, MOIST, {"scalar transport": "scalars (it takes 16)"}),
    "moist, Eta Ferrier": (95, MOIST, {"scalar transport": "mp_physics = 95"}),
    "dry, fifth order, implicit": (10, FIFTH | IMPLICIT, {}),
    "dry, third order": (10, {}, {}),
    "dry, monotonic scalars": (10, dict(scalar_adv_opt=2), {"scalar transport": "scalar_adv_opt = 2"}),
    "dry, eight tracers": (10, dict(tracer_opt=2), {"scalar transport": "18 scalars (it takes 16)"}),
    "dry, WENO scalars, implicit": (10, dict(moist_adv_opt=3, scalar_adv_opt=3) | IMPLICIT,
                                    {"scalar transport": "zadvect_implicit = 1"}),
}
SPIED = ("advection", "mixing", "slow tendencies", "scalar transport")


def _config(mp, more):
    from tilestream import harness, suite_gate
    suite = dict(suite_gate.SUITES["mp5" if mp == 95 else f"mp{mp}"], mp_physics=mp)
    if mp == 95:
        suite.update(ra_lw_physics=1, ra_sw_physics=1)
    return harness.make_config(48, 40, 30, periodic=False, **{
        **suite, "diff_opt": 2, "km_opt": 4, "diff_6th_opt": 2, "diff_6th_factor": 0.12, "h_sca_adv_order": 5,
        "h_mom_adv_order": 5, "damp_opt": 3, "zdamp": 5000.0, "dampcoef": 0.2, "w_damping": 1, "terrain_opt": 1,
        "hybrid_opt": 2, "specified": True, "bl_pbl_physics": 1, "sf_sfclay_physics": 1, "sf_surface_physics": 2,
        "num_soil_layers": 4, **more})


def _on_a_map(state):
    """Map factors from 0.97 to 1.03 and the earth turning as at 40 north: the joined launches ask for both."""
    ny, nx = state.msft.shape
    f = lambda shape, dy=0.0, dx=0.0: (1.0 + 0.03 * np.sin((np.arange(shape[0])[:, None] + dy) / 31.0)
                                       * np.cos((np.arange(shape[1])[None] + dx) / 43.0))
    state.set_map_coriolis(msft=f((ny, nx)), msfu=f(state.msfu.shape, 0, -0.5), msfv=f(state.msfv.shape, -0.5),
                           f=np.full((ny, nx), 9.37e-5), e=np.full((ny, nx), 1.12e-4))


@pytest.fixture(autouse=True)
def _fast_process(monkeypatch):
    """The arithmetic of a forecast: with strict numerics, the battery's own, every launch is an ordinary one."""
    from gpuwm import numerics
    from gpuwm.core import dycore
    if dycore.WRF_EXACT:
        pytest.skip("strict numerics refuses the switch")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")


@pytest.fixture
def ran(monkeypatch):
    """The parts whose joined launches really ran."""
    from gpuwm.core import (arwen_plus_advection, arwen_plus_mixing, arwen_plus_rk3_slow, rk_stage_fused, rk_stage_fused_dry, scalar_pack)
    seen = set()

    def spy(module, name, part, took=lambda answer: True):
        launch = getattr(module, name)

        def spied(*args, **kwargs):
            answer = launch(*args, **kwargs)
            if took(answer):
                seen.add(part)
            return answer
        monkeypatch.setattr(module, name, spied)

    spy(arwen_plus_advection, "launch", "advection", bool)
    spy(arwen_plus_advection, "launch_moist", "advection", bool)
    spy(rk_stage_fused, "prepare", "advection", lambda answer: answer is not None)
    spy(rk_stage_fused_dry, "prepare", "advection", lambda answer: answer is not None)
    spy(scalar_pack, "advance", "scalar transport")
    spy(arwen_plus_mixing, "compute_smag_hd_fast", "mixing")
    for name in ("get_kernel", "moist_kernel"):
        spy(arwen_plus_rk3_slow, name, "slow tendencies")
    return seen


@pytest.mark.parametrize("name", ROWS)
def test_the_line_names_what_runs(name, ran, monkeypatch):
    from gpuwm.core import arwen_plus
    from gpuwm.core.dycore import step
    from tilestream import step_record
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("ARWEN_PLUS", "1")
    mp, more, ordinary = ROWS[name]
    cfg = _config(mp, more)
    state = step_record.mixed_state(cfg)
    _on_a_map(state)
    line = arwen_plus.domain_line(cfg)
    for _ in range(2):
        step(state, cfg)
    head, _, tail = line.partition("; ordinary kernels: ")
    named = {part for part in SPIED if part in head.partition(": ")[2].split(", ")}
    assert named == ran, line
    assert set(SPIED) - named == set(ordinary), line
    for part, word in ordinary.items():
        why = re.search(rf"(?:^|; ){part} \((.*?)\)(?:;|$)", tail)
        assert why and word in why.group(1), line


def test_every_scheme_moves_the_scalars_the_line_counts():
    from gpuwm.core import arwen_plus, moist
    from gpuwm.table_assets import MissingTableAssets
    from tilestream import harness, step_record, suite_gate
    counted, wrong = 0, {}
    for mp, count in arwen_plus._SCHEME_SCALARS.items():
        for more in ({}, dict(bl_pbl_physics=5, sf_sfclay_physics=5, bl_mynn_tkeadvect=True)):
            cfg = harness.make_config(16, 16, 12, periodic=False, **{**suite_gate.SUITES[f"mp{mp}"], "specified": True, **more})
            try:
                state = step_record.mixed_state(cfg)
            except MissingTableAssets:
                continue
            counted += 1
            if arwen_plus._scalars(cfg) != len(moist.moist_species(state)):
                wrong[mp, bool(more)] = (arwen_plus._scalars(cfg), moist.moist_species(state))
    assert not wrong and counted > 40
