"""No checkpoint is made from a state behind a bad step, whichever way the checkpoint comes about."""
from datetime import datetime

import pytest
from conftest import requires_gpu

from gpuwm.stability_recovery import HEALTH_FAILURES

pytestmark = [pytest.mark.gpu, requires_gpu]

STEPS = 14


def _model(restart_every):
    from gpuwm.core.clock import build_schedule, resolve_clock
    from gpuwm.core.model import DomainNode, ExperimentState, ModelRuntimeStatus
    from gpuwm.experiment import DomainConfig, ExperimentConfig, VerticalConfig
    from tilestream import harness

    cfg = harness.make_config(16, 12, 4, dt=1., grid_id=1, run_seconds=float(STEPS))
    domain = DomainConfig(grid_id=1, parent_id=0, i_parent_start=1, j_parent_start=1, parent_grid_ratio=1,
                          parent_time_step_ratio=1, history_interval_s=float(STEPS), run=cfg, time_step=1)
    exp = ExperimentConfig(name="late-checkpoint", start_time=datetime(2026, 1, 1), run_seconds=float(STEPS),
                           vertical=VerticalConfig(eta_levels=(), p_top=0., hybrid_opt=0, etac=.2),
                           projection=None, restart_interval_s=float(restart_every), domains=(domain,))
    calendar = resolve_clock(exp, lbc_interval_s=1.)
    node = DomainNode(domain, None, harness.make_state(cfg), calendar.clocks()[1], None, [], None)
    model = ExperimentState(node, {1: node}, build_schedule(exp, calendar), None, "a" * 64)
    model._runtime_status = ModelRuntimeStatus()
    model._resumed = False
    model._resume_committed_history_grid_ids = frozenset()
    model._scratch_arena = model._dycore_state_workspace = model._io_manager = None
    model._last_checkpoint = None
    return exp, model


def _run(bad_step, value, *, restart_every=0, request_at=None, seam_at=None, refuse_at=None, tmp_path=None,
         monkeypatch=None):
    """``(error, outer steps behind which a checkpoint was made, outer step the run came to)``."""
    from gpuwm.core import dycore
    from gpuwm.core.model import execute_experiment
    from gpuwm.ingest.boundary_stream import SourceBehind
    from gpuwm.prepared_single_domain_forecast import _stop_at_seam

    exp, model = _model(restart_every)
    clock, made, count = model.root.clock, [], [0]
    if request_at is not None:
        from gpuwm.core.restart_request import RESTART_REQUEST_ENV
        request = tmp_path / "write-one"
        monkeypatch.setenv(RESTART_REQUEST_ENV, str(request))

    def step(state, cfg, **keywords):
        dycore.step(state, cfg, **keywords)
        count[0] += 1
        if count[0] == bad_step:
            state.u[(1, 5, 6) if value != value else ...] = value
        if count[0] == refuse_at:                             # what a guard of a radiation call does
            import cupy as cp
            model.late_verdicts.queue(cp.ones(1, cp.uint8), _refuse)
        if count[0] == request_at:
            request.touch()                                   # while this step is under way

    def checkpoint(tree, ticks):
        made.append(clock.step_count)

    def progress(*, outer_step, **_):
        if seam_at is not None and outer_step == seam_at:     # the next boundary file is late
            behind = SourceBehind({"model_elapsed_seconds": float(outer_step)})
            behind.at_seam = True
            raise behind

    try:
        execute_experiment(model, steppers={1: step}, experiment=exp, restart_handler=checkpoint,
                           progress_callback=progress, pool_trim_per_period=False)
    except Exception as error:
        if isinstance(error, SourceBehind):
            _stop_at_seam(error, model=model, node=model.root, exp=exp, schedule=model.schedule,
                          restart_handler=checkpoint, checkpoint_ticks={}, checkpoints=[None], seam_waits=None)
        return error, made, clock.step_count
    return None, made, clock.step_count


class Refused(ValueError):
    pass


def _refuse(host):
    raise Refused("a guard refused the columns of this call")


#: A wind of 600 m/s everywhere, which the model carries on and only the scan of the state refuses, and one value that is not
#: a number.
BAD = [600., float("nan")]


@pytest.mark.parametrize("value", BAD)
@pytest.mark.parametrize("bad_step", [7, 8, 9, 10])
def test_a_checkpoint_at_every_step_ends_before_the_bad_one(bad_step, value):
    error, made, _ = _run(bad_step, value, restart_every=1)
    assert isinstance(error, HEALTH_FAILURES) and made == list(range(1, bad_step))


@pytest.mark.parametrize("value", BAD)
@pytest.mark.parametrize("bad_step", [4, 5, 6, 7, 8, 9])
def test_a_rare_checkpoint_never_holds_a_bad_state(bad_step, value):
    """Steps 4 and 8 are scanned and read one step later; 5, 6, 7 and 9 lie between two scans."""
    error, made, came_to = _run(bad_step, value, restart_every=9)
    assert isinstance(error, HEALTH_FAILURES) and made == []
    assert came_to <= bad_step + 4


@pytest.mark.parametrize("value", BAD)
@pytest.mark.parametrize("bad_step, request_at", [(8, 8), (8, 9), (9, 9), (6, 7)])
def test_a_checkpoint_somebody_asks_for_never_holds_a_bad_state(bad_step, request_at, value, tmp_path, monkeypatch):
    error, made, _ = _run(bad_step, value, request_at=request_at, tmp_path=tmp_path, monkeypatch=monkeypatch)
    assert isinstance(error, HEALTH_FAILURES) and made == []


@pytest.mark.parametrize("value", BAD)
@pytest.mark.parametrize("bad_step, seam_at", [(8, 8), (8, 9), (9, 9), (9, 10), (5, 7)])
def test_the_checkpoint_of_a_run_that_waits_for_its_source_never_holds_a_bad_state(bad_step, seam_at, value):
    """THE BREAKAGE: such a run stops between two steps and its door writes the state as it stands, but a step that no
    scan, frame or checkpoint was due at had not been looked at."""
    error, made, _ = _run(bad_step, value, seam_at=seam_at)
    assert isinstance(error, HEALTH_FAILURES) and made == []


@pytest.mark.parametrize("due", [dict(restart_every=8), dict(restart_every=9), dict(seam_at=8), dict(seam_at=9)])
def test_no_checkpoint_is_made_while_a_guard_has_yet_to_be_read(due):
    error, made, came_to = _run(0, 0., refuse_at=8, **due)
    assert isinstance(error, Refused) and made == [] and came_to <= 9


def test_a_good_run_writes_every_checkpoint_it_is_asked_for(tmp_path, monkeypatch):
    from gpuwm.ingest.boundary_stream import SourceBehind

    assert _run(0, 0., restart_every=5) == (None, [5, 10], STEPS)
    error, made, _ = _run(0, 0., seam_at=9)
    assert isinstance(error, SourceBehind) and made == [9]
    assert _run(0, 0., request_at=6, tmp_path=tmp_path, monkeypatch=monkeypatch)[:2] == (None, [6])
