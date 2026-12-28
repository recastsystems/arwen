"""The members' start change on a card: its size and shape, its balance, and the same words for one member and a roster."""
import numpy as np
import pytest

pytestmark = pytest.mark.gpu
_NAMES = ("u", "v", "thp", "qv", "php", "p", "al", "alt")


def _changed_members(cfg, cp, **options):
    """What each seed adds to the parent, and the parent."""
    from gpuwm.ensemble.batch_perturbation import initialize_member_winds
    from test_ensemble_start_change import SEEDS, start_state
    names = ("u", "v", "thp", "qv", "php")
    parent = start_state(cfg, cp)
    parent = {name: getattr(parent, name).get() for name in names}
    changes, receipts = [], []
    for index, seed in enumerate(SEEDS):
        state = start_state(cfg, cp)
        receipts.append(initialize_member_winds(state=state, cfg=cfg, member_indices=(index,), seeds=(seed,),
                                                phase="after_physics_before_step", **options))
        changes.append({name: getattr(state, name).get().astype(np.float64) - parent[name] for name in names})
    return parent, changes, receipts


@pytest.mark.parametrize("theta_m, size", [(0, 0.5), (1, 0.5), (0, 1.5)])
def test_every_member_gets_a_smooth_turning_wind_of_the_stated_size(theta_m, size):
    """THE BREAKAGES THIS PREVENTS (23 Dec 2026): a constant wind, which the edges sweep out in two hours; and a size no
    test looked at (a wind ten times too large, never from the east, or equal in u and v passed them all)."""
    cp = pytest.importorskip("cupy")
    from test_ensemble_start_change import run_config, start_state
    cfg = run_config(use_theta_m=theta_m)
    parent, changes, receipts = _changed_members(cfg, cp, amplitude=size)
    if theta_m:                                                                           # compare dry temperature
        base = start_state(cfg, cp).thb.get().reshape(cfg.nz, 1, 1).astype(np.float64)
        dry = lambda thp, qv: (base + thp) / (1 + 461.6 / 287.0 * qv)
        for row in changes:
            row["thp"] = dry(parent["thp"] + row["thp"], parent["qv"] + row["qv"]) - dry(parent["thp"], parent["qv"])
            row["thp"][:, [0, -1]] = row["thp"][:, :, [0, -1]] = 0
    inner = (slice(None), slice(6, -6), slice(6, -6))
    size_of = lambda name, scale=1.0: np.sqrt(np.mean([(row[name][inner] / scale) ** 2 for row in changes]))
    assert 0.8 * size < size_of("u") < 1.2 * size and 0.8 * size < size_of("v") < 1.2 * size
    assert 0.8 * size / 3 < size_of("thp") < 1.2 * size / 3                               # K
    assert 0.8 * size / 30 < size_of("qv", parent["qv"][inner]) < 1.2 * size / 30         # share of the vapour
    for name in ("u", "v"):
        values = np.stack([row[name][inner] for row in changes])
        assert abs(values.mean()) < 0.2 * size                                            # as often east as west
        assert 0.35 < (values > 0).mean() < 0.65
        assert np.mean(np.diff(values, axis=3) ** 2) < 0.05 * np.mean(values ** 2)        # smooth, not another at each point
    for row, receipt in zip(changes, receipts):
        divergence = np.diff(row["u"], axis=2) / cfg.dx + np.diff(row["v"], axis=1) / cfg.dy
        turning = np.diff(row["v"], axis=2)[:, 1:-1] / cfg.dx - np.diff(row["u"], axis=1)[:, :, 1:-1] / cfg.dy
        assert np.abs(divergence[inner]).max() < 0.02 * np.abs(turning[inner]).max()
        assert not np.allclose(row["u"][:, :, :50], row["v"][:, :50, :50], atol=0.1 * size)
        assert np.abs(row["php"][1:][inner]).max() > 0 and np.all(row["php"][0] == 0)     # heights follow, ground stays
        for name in row:                                                                  # the edges stay the parent's
            for rim in (row[name][:, 0], row[name][:, -1], row[name][:, :, 0], row[name][:, :, -1]):
                assert np.all(rim == 0)
        given = receipt["members"][0]["increment_rms"]
        assert given["u"] == pytest.approx(np.sqrt(np.mean(row["u"] ** 2)), rel=1e-3)
    assert receipts[0]["amplitude_m_s"] == size and receipts[0]["theta_k"] == pytest.approx(size / 3)
    assert abs(np.corrcoef(changes[0]["u"].ravel(), changes[1]["u"].ravel())[0, 1]) < 0.6


def test_on_a_wide_domain_the_wind_is_not_one_for_the_domain():
    """The edges sweep a constant wind out in two hours: most of the change must turn within the domain."""
    cp = pytest.importorskip("cupy")
    from test_ensemble_start_change import run_config
    cfg = run_config(nx=300, ny=300, nz=10)
    _, changes, _ = _changed_members(cfg, cp)
    for name in ("u", "v"):
        values = np.stack([row[name] for row in changes])
        assert np.sqrt(np.mean(values.mean(axis=(2, 3)) ** 2)) < 0.35 * np.sqrt(np.mean(values ** 2))


def test_the_heights_keep_the_pressure_of_a_warmer_column():
    """Warmed at fixed heights a column jumps by 4 hPa for 1 K; with its heights integrated again it does not."""
    cp = pytest.importorskip("cupy")
    from gpuwm.core.diagnostics import update_diagnostics
    from gpuwm.ensemble.batch_perturbation import initialize_member_winds
    from test_ensemble_start_change import run_config, start_state
    cfg = run_config()
    state = start_state(cfg, cp)
    update_diagnostics(state, cfg.hypsometric_opt)
    before, heights = state.p.get().astype(np.float64), state.php.copy()
    initialize_member_winds(state=state, cfg=cfg, member_indices=(0,), seeds=(40,), phase="after_physics_before_step", amplitude=1.5)
    balanced = np.abs(state.p.get() - before).max()
    state.php[...] = heights
    update_diagnostics(state, cfg.hypsometric_opt)
    assert balanced < 0.2 * np.abs(state.p.get() - before).max()


@pytest.mark.parametrize("ny, nx, nz", [(20, 24, 8), (218, 274, 49), (150, 900, 60)])
@pytest.mark.parametrize("tiled", [False, True])
def test_the_change_asks_for_no_more_card_memory_than_is_priced(ny, nx, nz, tiled):
    cp = pytest.importorskip("cupy")
    from types import SimpleNamespace
    from gpuwm.core.diagnostics import update_diagnostics
    from gpuwm.da.hydrostatic import LOADING_MASSES
    from gpuwm.ensemble import batch_perturbation as B
    from test_ensemble_start_change import run_config, start_state
    cfg = run_config(ny=ny, nx=nx, nz=nz)
    state = start_state(cfg, cp)
    update_diagnostics(state, cfg.hypsometric_opt)
    if tiled:
        held = {name: getattr(state, name) for name in B.WRITTEN + B.COLUMNS + LOADING_MASSES + ("p_perturbation",)
                if getattr(state, name, None) is not None}
        state = SimpleNamespace(**{name: value.get() if value.ndim > 1 else value for name, value in held.items()},
                                tiled=True, p_top=state.p_top, use_theta_m=state.use_theta_m)
        del held
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    before = pool.total_bytes()
    B.initialize_member_winds(state=state, cfg=cfg, member_indices=(0,), seeds=(40,), phase="after_physics_before_step")
    assert pool.total_bytes() - before <= B.start_change_peak_bytes(cfg)


def _prepared(cfg, members, cp):
    from gpuwm.core.device_inventory import state_array_shapes
    from gpuwm.core.diagnostics import update_diagnostics
    from gpuwm.ensemble.batch_diagnostics import diagnostics_specs
    from gpuwm.ensemble.batch_state import PreparedHostMember
    from test_ensemble_start_change import start_state
    shapes, result = state_array_shapes(cfg), []
    for member in range(members):
        state = start_state(cfg, cp)
        state.u += np.float32(member)
        update_diagnostics(state, cfg.hypsometric_opt)
        arrays = {name: getattr(state, name).get() for name in shapes}
        arrays.update({spec.name: np.zeros(spec.shape, spec.dtype) for spec in diagnostics_specs(cfg)})
        scalars = {name: value for name, value in vars(state).items() if name not in shapes and name not in {
            "physics", "lateral_boundaries", "_scratch", "_scratch_arena", "_host_setup_state", "_phb_host"}}
        clock = {"ticks": 0, "step_ticks": 12, "tick_den": 1, "run_ticks": 0, "step_count": 0,
                 "dt_fp32": np.float32(12.0), "dtbc_fp32": np.float32(0)}
        result.append(PreparedHostMember(cfg, arrays, scalars, clock, phb_host=state._phb_host.copy()))
    return tuple(result)


@pytest.mark.parametrize("members", [1, 4])
def test_the_start_change_of_a_roster_is_that_of_every_member_alone(members):
    cp = pytest.importorskip("cupy")
    from gpuwm.ensemble.batch_diagnostics import diagnostics_specs
    from gpuwm.ensemble.batch_perturbation import initialize_member_winds
    from gpuwm.ensemble.batch_state import SHARED_STATE_CANDIDATES, BatchedDomainState
    from gpuwm.ensemble.seeds import member_seed
    from test_ensemble_start_change import run_config
    cfg = run_config(nx=24, ny=20, nz=8)
    inputs = _prepared(cfg, members, cp)
    make = lambda chosen: BatchedDomainState.from_prepared(
        chosen, array_module=cp, extra_specs=diagnostics_specs(cfg), available_bytes=4 << 30,
        shared_fields=tuple(sorted(SHARED_STATE_CANDIDATES & inputs[0].arrays.keys())))
    seeds = tuple(member_seed(7284, index) for index in range(members))
    batch = make(inputs)
    before = {name: getattr(batch, name).get() for name in _NAMES}
    initialize_member_winds(state=batch, cfg=cfg, member_indices=tuple(range(members)), seeds=seeds,
                            phase="after_physics_before_step")
    for index, seed in enumerate(seeds):
        alone = make(inputs[index:index + 1])
        initialize_member_winds(state=alone, cfg=cfg, member_indices=(index,), seeds=(seed,),
                                phase="after_physics_before_step")
        for name in _NAMES:
            assert batch.member_view(name, index).tobytes() == alone.member_view(name, 0).tobytes(), name
            assert batch.member_view(name, index).tobytes() != before[name][index].tobytes(), name
