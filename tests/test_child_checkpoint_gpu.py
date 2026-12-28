"""An in-flight child checkpoint cannot observe its following dynamics step."""
import pytest
from conftest import requires_gpu

pytestmark = [requires_gpu, pytest.mark.gpu]


def test_staged_child_checkpoint_owns_the_step_and_restarts(tmp_path):
    from dataclasses import replace
    from concurrent.futures import ThreadPoolExecutor

    import cupy as cp
    from gpuwm.core import dycore
    from gpuwm.io.checkpoint_staging import StagedSnapshot
    from gpuwm.io.restart import prepare_restart, restore_restart
    from gpuwm.verify.npref import random_acoustic_state

    def domain():
        state, cfg = random_acoustic_state(seed=125, nx=48, ny=35, nz=17)
        return state, replace(cfg, run_seconds=6 * cfg.dt)

    first, cfg = domain()
    dycore.step(first, cfg)
    sync = tmp_path / "first.npz"
    staged = tmp_path / "staged.npz"
    prepare_restart(sync, first, cfg, reproducible=True)()
    snapshot = StagedSnapshot()
    publish = prepare_restart(staged, first, cfg, staging=snapshot, reproducible=True)
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(publish)
        dycore.step(first, cfg)
        job.result()
    assert sync.read_bytes() == staged.read_bytes()
    resumed, cfg = domain()
    restore_restart(staged, resumed, cfg)
    dycore.step(resumed, cfg)
    for name in ("u", "v", "w", "php", "mup", "thp", "p", "al", "alt"):
        assert cp.array_equal(getattr(first, name).view("B"),
                              getattr(resumed, name).view("B")), name
