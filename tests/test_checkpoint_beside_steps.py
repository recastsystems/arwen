"""``gpuwm run`` steps on while a checkpoint is hashed and written.

Breakage this guards: with a nest or an adaptive clock, ``gpuwm run`` wrote
every due checkpoint on the thread that steps, and every route hashed the
setup and all boundary tables there (a day of hourly tables: hundreds of MB),
with the card idle for both.  What must not change with it: the file, its
fingerprints, the order after the history frames, and what a failure does.
"""
from __future__ import annotations

import ast
import inspect
import textwrap
import threading
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import runtime
from gpuwm import state_serialization_contract as contract
from gpuwm.io import restart
from gpuwm.io.checkpoint_staging import StagedSnapshot
from tests.test_restart import _PINNED_UNDER_MEASURED_CLOCK, _sealed_tree_fixture


@pytest.fixture
def tree(monkeypatch):
    return _sealed_tree_fixture(
        monkeypatch, forcing_count=2, run_seconds=3 * 3600.0, payload_seed=31,
        run_overrides=_PINNED_UNDER_MEASURED_CLOCK)


def _handler(outdir, start, writers, publisher, landed):
    """The scheduled route's own restart handler, bound without a forecast."""
    source = ast.parse(textwrap.dedent(inspect.getsource(runtime._run_built_experiment)))
    hook = next(node for node in ast.walk(source)
                if isinstance(node, ast.FunctionDef) and node.name == "restart_handler")
    env = dict(vars(runtime))
    env.update(
        exp=SimpleNamespace(start_time=start, run_seconds=3 * 3600.0, root=SimpleNamespace(grid_id=1)),
        writers=writers, outdir=outdir, checkpoints=publisher,
        progress_callback=None, step_log=SimpleNamespace(
            restart_written=lambda **row: landed.append(Path(row["path"]))),
        write_tree_restart=restart.write_tree_restart,
        reserve_checkpoint_memory=restart.reserve_checkpoint_memory,
        _checkpoint_work_bytes=lambda tree: 1)
    exec(compile(ast.Module(body=[hook], type_ignores=[]), runtime.__file__, "exec"), env)
    return env["restart_handler"]


def _writers(barrier):
    return SimpleNamespace(durability_barrier=barrier, drain=lambda: None)


# -- the scheduled route ------------------------------------------------------

def test_the_scheduled_route_steps_on_while_its_checkpoint_waits(tree, tmp_path):
    source, start = tree
    gate, landed = threading.Event(), []
    with runtime._checkpoint_writer() as publisher:
        handler = _handler(tmp_path, start, _writers(lambda: gate.wait), publisher, landed)
        handler(source, 3600)                     # returns with the frame not landed
        assert publisher._thread is not None and landed == []
        assert not list(tmp_path.glob("gpuwmrst_d01_*"))
        assert source._last_checkpoint is None
        gate.set()
    # The end of the run waited for the write.
    assert publisher._thread is None
    assert landed == [source._last_checkpoint] and landed[0].is_file()


def test_a_failed_write_stops_the_scheduled_route_at_its_next_checkpoint(tree, tmp_path):
    source, start = tree

    def lost():
        raise OSError("disk full")

    steps = []
    with pytest.raises(RuntimeError, match="checkpoint writer failed: OSError: disk full"):
        with runtime._checkpoint_writer() as publisher:
            handler = _handler(tmp_path, start, _writers(lambda: lost), publisher, [])
            for hour in (1, 2, 3):
                handler(source, hour * 3600)
                steps.append(hour)
    assert steps == [1]
    assert source._last_checkpoint is None and not list(tmp_path.glob("gpuwmrst_*"))


def test_a_failed_last_write_fails_the_run_that_ends_well(tree, tmp_path):
    source, start = tree

    def lost():
        raise OSError("disk full")

    with pytest.raises(RuntimeError, match="disk full"):
        with runtime._checkpoint_writer() as publisher:
            _handler(tmp_path, start, _writers(lambda: lost), publisher, [])(source, 3600)


def test_a_run_that_fails_lands_its_checkpoint_and_says_when_it_could_not(tree, tmp_path, capsys):
    source, start = tree
    slow = lambda: time.sleep(0.2)                                  # noqa: E731
    with pytest.raises(FloatingPointError, match="bad step"):
        with runtime._checkpoint_writer() as publisher:
            _handler(tmp_path, start, _writers(lambda: slow), publisher, [])(source, 3600)
            raise FloatingPointError("bad step")
    assert source._last_checkpoint.is_file()

    def lost():
        raise OSError("disk full")

    with pytest.raises(FloatingPointError, match="bad step"):
        with runtime._checkpoint_writer() as publisher:
            _handler(tmp_path, start, _writers(lambda: lost), publisher, [])(source, 7200)
            raise FloatingPointError("bad step")
    assert "disk full" in capsys.readouterr().err


def test_the_older_set_stays_until_the_newer_one_is_whole(tree, tmp_path, monkeypatch):
    """A run killed at any instant finds one whole set."""
    from gpuwm.resume import KEEP_CHECKPOINTS_ENV, discover_checkpoint_sets

    monkeypatch.setenv(KEEP_CHECKPOINTS_ENV, "1")
    source, start = tree
    gates = []

    def barrier():
        gates.append(threading.Event())
        return gates[-1].wait

    hours = lambda: [s.valid_time.hour for s in discover_checkpoint_sets(tmp_path)]  # noqa: E731
    with runtime._checkpoint_writer() as publisher:
        handler = _handler(tmp_path, start, _writers(barrier), publisher, [])
        handler(source, 3600)
        gates[0].set()
        handler(source, 7200)
        assert hours() == [1]
        gates[1].set()
    assert hours() == [2]


def test_the_scheduled_route_enters_the_writer_inside_its_history_writers():
    source = ast.parse(textwrap.dedent(inspect.getsource(runtime._run_built_experiment)))
    entered = [[ast.unparse(item.context_expr) for item in node.items]
               for node in ast.walk(source) if isinstance(node, ast.With)]
    assert [names[1:] for names in entered if names[0].startswith("PerDomainWrfoutWriters(")] \
        == [["_checkpoint_writer()"]]
    marks = {ast.unparse(node.targets[0]): ast.unparse(node.value)
             for node in ast.walk(source) if isinstance(node, ast.Assign)}
    assert marks["restart_handler.orders_history_itself"] == "True"
    assert marks["restart_handler.wait_durable"] == "checkpoints.wait"


# -- the setup hashed beside the steps ----------------------------------------

def _header_bytes(path):
    with np.load(path) as data:
        return data[restart._HEADER_KEY].tobytes()


@pytest.mark.parametrize("preserved", [False, True])
def test_the_staged_file_is_the_synchronous_one(tree, tmp_path, preserved):
    source, _ = tree
    for node in source.walk_parent_first():
        options = dict(reproducible=True, preserved_forcing_prefix=preserved and node.parent is None)
        name = f"d{node.cfg.grid_id}.npz"
        (tmp_path / "a").mkdir(exist_ok=True), (tmp_path / "b").mkdir(exist_ok=True)
        plain = restart.write_restart(tmp_path / "a" / name, node.state, node.cfg.run, **options)
        staged = restart.prepare_restart(tmp_path / "b" / name, node.state, node.cfg.run,
                                         staging=StagedSnapshot(), **options)()
        assert _header_bytes(plain) == _header_bytes(staged)
        assert b"beside the steps" not in _header_bytes(staged)
        with np.load(plain) as one, np.load(staged) as two:
            assert one.files == two.files
            assert all(one[key].tobytes() == two[key].tobytes() for key in one.files)


def test_the_stepping_thread_hashes_no_setup_and_the_writer_hashes_the_snapshot(
        tree, tmp_path, monkeypatch):
    source, _ = tree
    state, cfg = source.root.state, source.root.cfg.run
    wanted, threads = restart.setup_fingerprint(state), []
    real = contract._digest_array

    def recorded(*args):
        threads.append(threading.current_thread().name)
        return real(*args)

    monkeypatch.setattr(contract, "_digest_array", recorded)
    publish = restart.prepare_restart(tmp_path / "r.npz", state, cfg, staging=StagedSnapshot())
    assert threads == []
    # What the model does to its setup after the snapshot is not in the file.
    state.phb[...] += 1.0
    state.p_top = 4321.0
    writer = threading.Thread(target=publish, name="writer")
    writer.start()
    writer.join()
    assert set(threads) == {"writer"}
    assert restart.read_restart_header(tmp_path / "r.npz")["setup_fingerprint"] == wanted
    assert restart.setup_fingerprint(state) != wanted


def test_a_snapshot_names_the_preparation_under_an_evolved_base(tree):
    state = tree[0].root.state
    contract.retain_feedback_setup(state)
    contract.retain_feedback_geography(state)
    state._setup_thb = np.array(state.thb) + 1.0
    wanted = contract.setup_fingerprint(state), contract.setup_core_fingerprint(state)
    state.alb = np.array(state.alb) * 2.0
    snapshot = contract.SetupSnapshot(state, {
        name: np.array(value) for name, value in contract.setup_snapshot_arrays(state).items()})
    assert (contract.setup_fingerprint(snapshot), contract.setup_core_fingerprint(snapshot)) == wanted
    assert contract.lateral_boundary_prefix_identity(snapshot) == \
        contract.lateral_boundary_prefix_identity(state)


class _Series(tuple):
    """A streamed preparation: ``ready`` of its intervals exist, unsealed."""

    head_sha256 = "a" * 64
    ready = 1

    def ready_prefix(self):
        return self.ready

    def sealed(self):
        return False


def test_an_unsealed_preparation_is_recorded_as_it_was_at_the_snapshot(tree, tmp_path):
    import dataclasses

    state, cfg = tree[0].root.state, tree[0].root.cfg.run
    series = _Series(state.lateral_boundaries.intervals)
    state.lateral_boundaries = dataclasses.replace(state.lateral_boundaries, intervals=series)
    state.lateral_boundaries.__dict__["intervals"] = series
    state.elapsed_seconds = 0.0
    plain = restart.write_restart(tmp_path / "a.npz", state, cfg, reproducible=True)
    publish = restart.prepare_restart(tmp_path / "b.npz", state, cfg,
                                      staging=StagedSnapshot(), reproducible=True)
    series.ready = 2                                    # sealed further meanwhile
    publish()
    assert _header_bytes(plain) == _header_bytes(tmp_path / "b.npz")
    header = restart.read_restart_header(tmp_path / "b.npz")
    assert len(header["lateral_boundary_prefix"]["intervals"]) == 1


def test_a_series_that_names_itself_is_hashed_where_it_was():
    own = SimpleNamespace(setup_digest=lambda digest: "x")
    assert not restart._hashes_setup_later(
        SimpleNamespace(lateral_boundaries=SimpleNamespace(intervals=own)))
    assert restart._hashes_setup_later(SimpleNamespace(lateral_boundaries=None))
    assert restart._hashes_setup_later(
        SimpleNamespace(lateral_boundaries=SimpleNamespace(intervals=())))


def test_a_header_without_its_place_is_refused():
    raw = restart.restart_header_array({"setup_fingerprint": "already"})
    with pytest.raises(restart.RestartManifestError, match="0 places for setup_fingerprint"):
        restart._settled_header(raw, {"setup_fingerprint": "b" * 64}, reproducible=False)


# -- the slab each domain keeps -------------------------------------------------

class _Buffer:
    pinned = True

    def __init__(self, size):
        self.data = np.zeros(size, np.uint8)


def test_a_slab_is_locked_off_the_stepping_thread_and_lent_to_one_snapshot(monkeypatch):
    from gpuwm.io import child_buffer
    from gpuwm.io.checkpoint_staging import SlabReserve
    gate, made = threading.Event(), []

    def allocate(size, device):
        assert gate.wait(10)
        made.append((threading.current_thread().name, size, device))
        return _Buffer(size)

    monkeypatch.setattr(child_buffer.HostBuffer, "allocate", staticmethod(allocate))
    reserve = SlabReserve(4096, 0)                    # returns while it is locked
    assert made == []
    gate.set()
    first = reserve.take()                            # an early checkpoint waits for it
    assert made == [("gpuwm-checkpoint-memory", 4096, 0)]
    assert reserve.take() is None                     # its archive is still being written
    reserve.give_back()
    assert reserve.take() is first and len(made) == 1


def test_a_slab_the_host_refuses_never_fails_the_run(monkeypatch):
    from gpuwm.io import checkpoint_staging, child_buffer

    def refuse(size, device):
        raise RuntimeError("no memory to lock")

    said = []
    monkeypatch.setattr(child_buffer.HostBuffer, "allocate", staticmethod(refuse))
    monkeypatch.setattr(checkpoint_staging, "warn_fallback", said.append)
    assert checkpoint_staging.SlabReserve(4096, 0).take() is None
    assert len(said) == 1 and "no memory to lock" in said[0]


def test_a_snapshot_gives_its_slab_back_only_when_its_archive_is_written(monkeypatch):
    from gpuwm.io.checkpoint_staging import SlabReserve
    reserve = SlabReserve.__new__(SlabReserve)
    reserve._thread = threading.Thread(target=lambda: None)
    reserve._thread.start()
    reserve._lock, reserve._lent, reserve._buffer = threading.Lock(), False, _Buffer(64)
    stage = StagedSnapshot(slab=reserve)
    stage._reserved = reserve.take()
    stage.wait()                                      # the copy landed, the write has not
    assert reserve.take() is None
    stage.release()
    assert reserve.take() is not None


def test_the_executor_asks_for_the_memory_once_after_the_first_step():
    from gpuwm.core.restart_handler_traits import reserve_memory
    asked = []
    handler = lambda model, ticks: None                             # noqa: E731
    reserve_memory(handler, "tree")                   # a plain handler declares none
    handler.reserve_memory = asked.append
    reserve_memory(handler, "tree")
    assert asked == ["tree"]
