"""A step whose launches are settled writes every word of a step whose host works everything out (gpuwm.core.settled)."""
import dataclasses
import hashlib

import numpy as np
import pytest

from tests.conftest import requires_gpu

cp = pytest.importorskip("cupy")
pytestmark = [pytest.mark.gpu, requires_gpu]

CASES = {
    "hrrr": ("thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1", dict(dt=15.0, dx=3000.0, dy=3000.0, radt=15.0)),
    "nssl": ("nssl2-mp18-ysu-mm5-noah-kf-rrtmg-legacy-wrf-comparison-candidate-v1",
             dict(dt=1.5, dx=300.0, dy=300.0, radt=5.0, cu_physics=0, km_opt=4)),
    "hail": ("thompson-mp28-mynn-gsd41-mynn-ruc-rrtmg-legacy-v1",
             dict(dt=15.0, dx=3000.0, dy=3000.0, radt=15.0, mp_physics=18, ruc_hail_melt=True)),
}


#: The fields replaced on the way.  The surface layer of the NSSL suite keeps its last result beside ``ust`` and reads
#: it there, settled or not, so that field is not one to replace from outside.
FIELDS = {"hrrr": ("tsk", "ust", "qke", "smois"), "nssl": ("tsk", "smois"), "hail": ("tsk", "smois")}


def _forecast(case):
    """A 24 x 24 x 49 domain of one suite with constant boundaries: (state, one step)."""
    from gpuwm import kernel_prewarm, warm_kernels as W
    from gpuwm.config import validate_run_config
    from gpuwm.core import arwen_plus
    from gpuwm.core.dycore import step
    from gpuwm.core.grid import make_base_state, make_vertical_coord
    from gpuwm.core.health_ledger import HealthLedger, deferring
    from gpuwm.core.moist import init_moist_balanced
    profile, words = CASES[case]
    cfg = validate_run_config(dataclasses.replace(
        W._profile_config(profile, 49), specified=True, nx=24, ny=24, clock_dt=0.0, run_seconds=3600.0,
        output_interval_s=3600.0, w_damping=1, damp_opt=3, zdamp=5000.0, dampcoef=0.2, epssm=0.5, emdiv=0.01,
        nwp_diagnostics=1, uh_layers=1, hybrid_opt=2, etac=0.2, h_sca_adv_order=5, smdiv=0.1, spec_zone=1,
        relax_zone=4, use_theta_m=0, **words))
    arwen_plus.settle_default(kernel_prewarm.single_domain_experiment(cfg))
    coord = make_vertical_coord(cfg.nz, hybrid_opt=cfg.hybrid_opt, etac=cfg.etac)
    state = init_moist_balanced(cfg, coord, make_base_state(coord, W._theta, p_surf=cfg.p_surf, ztop=cfg.ztop), W._vapour)
    grid = (cfg.ny, cfg.nx)

    def one(*shape):
        return np.full(shape, 1.01, np.float32)
    state.set_map_coriolis(
        msft=one(*grid), msfu=one(cfg.ny, cfg.nx + 1), msfv=one(cfg.ny + 1, cfg.nx), f=np.full(grid, 1e-4, np.float32),
        e=np.full(grid, 1e-4, np.float32), sina=np.zeros(grid, np.float32), cosa=np.ones(grid, np.float32))
    glw, _ = W.synthetic_downward_longwave(cfg)
    here = {f"{scheme}_{name}": value for scheme in ("radiation", "noahmp") for name, value in (
        ("start_time", W._VALID_TIME), ("latitude", np.full(grid, W._LATITUDE)), ("longitude", np.full(grid, W._LONGITUDE)))}
    driver = W._initialize_column_physics(
        state, cfg, **here, **W._synthetic_mosaic_fractions(cfg, grid), **W._synthetic_orographic_static(cfg, grid),
        **({} if glw is None else {"glw": glw}))
    W._seed_monthly_leaf_area(driver, cfg, grid)
    W._attach_constant_boundaries(state, cfg)
    ledger = HealthLedger(label="d01")
    if case == "hail":
        # Hail on the ground in every second column: the land step reads it from an array made in that step.
        fields = state.physics.fields
        fields["snow"][:, ::2] += 4.0
        fields["snowh"][:, ::2] += 4.0 / 450.0
        fields["ruc_hail_pack"][:, ::2] = 2.0

    def advance():
        with deferring(ledger):
            step(state, cfg, refl_10cm_due=False)
        ledger.poll()
    return state, advance


def _words(state) -> dict:
    """A digest of every array of the state, its scratch and its physics, by name."""
    found = {}
    for home, owner in (("state", vars(state)), ("scratch", state._scratch), ("fields", state.physics.fields)):
        for name, value in owner.items():
            if isinstance(value, cp.ndarray):
                found[home, name] = hashlib.sha256(cp.asnumpy(value).tobytes()).hexdigest()
    return found


def _land_steps_kept() -> int:
    from gpuwm.core import ruc_fused
    return sum(len(work.settled) for work in ruc_fused._WORKSPACES.values())


def _run(case, *, steps=8):
    from gpuwm.core import ruc_fused
    for work in ruc_fused._WORKSPACES.values():
        work.settled.clear()
    state, advance = _forecast(case)
    for number in range(steps):
        if number == 5:
            # What a settled launch must notice: arrays that moved, their old places full of numbers of no use.
            for name in ("u", "thp", "ph_pp", "qv", "mup"):
                old = getattr(state, name)
                setattr(state, name, old.copy())
                old.fill(np.nan)
            fields = state.physics.fields
            for name in FIELDS[case]:
                if name in fields:
                    old = fields[name]
                    fields[name] = old.copy()
                    old.fill(np.nan if old.dtype.kind == "f" else 0)
        advance()
    cp.cuda.get_current_stream().synchronize()
    return _words(state)


@pytest.mark.parametrize("case", sorted(CASES))
def test_settled_launches_write_the_words_of_launches_worked_out_each_step(monkeypatch, case):
    from gpuwm.core import settled
    from gpuwm import numerics
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    again = []
    issue = settled.Launches.again
    monkeypatch.setattr(settled.Launches, "again", lambda self, *a: again.append(1) or issue(self, *a))
    kept = _run(case)
    # The boundary layer and the land each issue their settled stretch on most of the eight steps.
    assert len(again) >= 8 or case != "hrrr", "too few stretches were settled: the comparison below would prove little"
    # A land step with hail may not be kept: its launches name the hail array of their own step.
    assert bool(_land_steps_kept()) == (case == "hrrr")
    with monkeypatch.context() as inner:
        inner.setattr(settled, "answers", dict)
        inner.setattr(settled, "domain", lambda state: {})
        again.clear()
        worked_out = _run(case)
        assert not again
    assert set(kept) == set(worked_out) and len(kept) > 100
    assert [name for name in kept if kept[name] != worked_out[name]] == []
