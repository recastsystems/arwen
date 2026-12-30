"""A nest in tiles that moves leaves nothing of the old place in the block it was built in, and moves without a wait.

After its first move the nest steps in the block of card memory its next place is built in. What the physics kept there
stayed, 12 to 26 MiB more at every move, and the search for who held it stood still for 76 to 152 s.
"""
from dataclasses import replace
import gc
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

#: Seconds, and parent cells east and north.
MOVES = ((6., 0, 1), (12., 2, 0), (18., 0, -1), (24., -1, 0))
#: What one move of this nest of 72 x 72 x 24 may take. It takes a second or two; the search took 76 s and more.
MOST_SECONDS = 30.
SUITES = {
    "mynn-ruc": dict(bl_pbl_physics=5, sf_sfclay_physics=5, sf_surface_physics=3, num_soil_layers=9),
    "ysu-noah": dict(bl_pbl_physics=1, sf_sfclay_physics=1, sf_surface_physics=2),
    "myj-noahmp": dict(bl_pbl_physics=2, sf_sfclay_physics=2, sf_surface_physics=4),
}
#: The scheme of the nest under a parent with Morrison, which has it where nothing is said.
for name, scheme in {"nssl2-mynn-ruc": 18, "thompson-ysu-noah": 8}.items():
    SUITES[name] = dict(SUITES[name.partition("-")[2]], mp_physics=scheme,
                        nest_microphysics_transition="mp-edge-mass-diagnosed-v1")


def _run(monkeypatch, suite, watch=None, buffers=2):
    import cupy as cp
    from test_nest_window_gpu import _real_window_case
    from gpuwm.core.model import execute_experiment
    from gpuwm.core.relocation_runner import RelocationRunner
    from gpuwm.core.streamed_relocation import StreamedChildReconstruction
    from gpuwm.core.streaming import prime_lazy_carriers, streamed_store_inventory
    from gpuwm.experiment import RelocationConfig
    from gpuwm.ingest.lateral_bc import bind_lateral_boundary_clock
    from gpuwm.runtime import PreparedTreeRelocationChildPreparer
    from tilestream import test_moving_nest as moving, test_nest_executor as executor, test_streamed_child

    monkeypatch.setattr(executor, "PARENT_DT", 6.)
    monkeypatch.setattr(test_streamed_child, "NBUFFERS", buffers)
    plain = moving.child_cfg
    monkeypatch.setattr(moving, "child_cfg", lambda *a, **k: replace(plain(*a, **k), **SUITES[suite]))
    initialize, _, parent, model = _real_window_case(
        monkeypatch, SUITES[suite].get("mp_physics", 10), size=72, complete_statics=True, return_model=True, forecast_steps=6)
    monkeypatch.setattr(moving, "child_cfg", plain)
    child = model.node(2)
    first = initialize(child.cfg, parent)
    child.state, child.grid = first.state, first.grid
    model._prepared_by_grid_id = {2: SimpleNamespace(static_fields=first.static_fields)}
    preparer = PreparedTreeRelocationChildPreparer(
        exp=executor.experiment(parent.cfg.run, child.cfg.run, steps=6), model=model)
    preparer._rebuild_driver(first, child.cfg, parent, {})
    prime_lazy_carriers(child.state, child.cfg.run)
    bind_lateral_boundary_clock(parent.state, parent.clock)
    steppers = {} if watch is None else test_streamed_child.stream_child(model)
    runner = RelocationRunner(
        config=RelocationConfig(enabled=True, grid_id=2),
        provider=lambda state, footprint, t, refinement=None: {at: (di, dj) for at, di, dj in MOVES}.get(float(t)),
        schedule=model.schedule, on_child_built=preparer, initializer=initialize,
        static_provenance=initialize.static_provenance, staging="host")
    if steppers:
        runner.streamed_reconstruction_factory = lambda node, **kw: watch(StreamedChildReconstruction(
            steppers[2], device_budget_bytes=512*2**20, host_budget_bytes=2**30, rows_per_slab=12, **kw))
    execute_experiment(model, steppers=steppers, relocation_runner=runner, validate_state=True, pool_trim_per_period=False)
    assert runner.moves_executed == len(MOVES)
    if steppers:
        source = {key: np.array(value) for key, value in steppers[2].store.items()}
        steppers[2].tiled_run.close()
    else:
        prime_lazy_carriers(child.state, child.cfg.run)
        source = {key: cp.asnumpy(value) for key, value in streamed_store_inventory()(child.state).items()}
    return source, [row["move_wall_seconds"] for row in runner.receipts if "move_wall_seconds" in row]


#: With one buffer, which a plan takes where the windows are large, the checks go to the domain's own ledger.
@pytest.mark.parametrize("suite,buffers", [
    ("mynn-ruc", 2), ("mynn-ruc", 1), ("nssl2-mynn-ruc", 1), ("ysu-noah", 2), ("thompson-ysu-noah", 1),
    ("myj-noahmp", 2), ("myj-noahmp", 1)])
def test_nothing_of_the_old_place_stays_and_no_move_waits(monkeypatch, capfd, suite, buffers):
    from gpuwm.core.streamed_relocation import OWNERS_ENV

    monkeypatch.setenv(OWNERS_ENV, "1")
    left, took = [], []

    def watch(move):
        release, start = move.release_outgoing, perf_counter()

        def watched(node):
            got = release(node)
            left.append((move.left_behind, move.left_owners))
            took.append(perf_counter() - start)
            return got
        move.release_outgoing = watched
        return move

    whole, _ = _run(monkeypatch, suite)
    gc.collect()
    tiles, walls = _run(monkeypatch, suite, watch, buffers)
    assert left == [(0, ())]*len(MOVES), left
    assert "nest move:" not in capfd.readouterr().err
    assert max(took) < MOST_SECONDS and all(wall < MOST_SECONDS for wall in walls), (took, walls)
    assert set(tiles) == set(whole)
    for key, value in whole.items():
        np.testing.assert_array_equal(tiles[key], value, err_msg=key)


def test_the_work_memory_of_a_closed_owners_streams_is_gone():
    """Outside any block too: each owner of tiles has streams of its own, and the old ones' tables stayed to the end."""
    import cupy as cp
    from gpuwm.core import mynn_pbl_runtime, ruc_gpu, ysu
    from gpuwm.core.kept_on_card import retire_stream

    def keys(table, address):
        return [key for key in table if isinstance(key, tuple) and address in key]

    device, stream = int(cp.cuda.Device().id), cp.cuda.Stream(non_blocking=True)
    with stream:
        ysu._borrow_ysu_workspace(1000)
        mynn_pbl_runtime._borrow_mynn_scalar_work(1000)
        mynn_pbl_runtime._deferred_validity_flags()
        ruc_gpu._sfctmp_scratch(64, 9)
    held = (ysu._YSU_WORKSPACE_CACHE, mynn_pbl_runtime._MYNN_SCALAR_WORK, mynn_pbl_runtime._DEFERRED_VALIDITY_FLAGS,
            ruc_gpu._SFCTMP_SCRATCH)
    address = int(stream.ptr)
    assert all(keys(table, address) for table in held)
    retire_stream(device, stream)
    assert not any(keys(table, address) for table in held)


def test_a_table_for_the_run_is_not_made_in_the_block():
    import cupy as cp
    from gpuwm.core.kept_on_card import for_the_run
    from gpuwm.core.ruc_gpu import _RUC_CONSTANT_CACHE, _constant_array
    from gpuwm.ingest.reconstruction_store import ReconstructionReservation

    block, words = ReconstructionReservation(2**20), np.arange(77, dtype=np.float32)*np.float32(np.random.default_rng().random())
    with block.activate():
        kept = _constant_array(words, dtype=np.float32)
        assert block.left() == 0
        with for_the_run():
            also = cp.zeros(100)
        assert block.left() == 0
        inside = cp.zeros(100)
        assert block.left() > 0
    assert any(entry[0] is kept for entry in _RUC_CONSTANT_CACHE.values())
    assert cp.asnumpy(kept).tobytes() == words.tobytes() and also.size == inside.size
    del inside
    assert block.left() == 0 and block.give_back()
