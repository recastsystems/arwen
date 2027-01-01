"""An ensemble member that loses stability goes back to its checkpoint and on with shorter steps, as a single run does."""
import json
from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import stability_retry
from gpuwm.core.health import StabilityGateError
from gpuwm.ensemble import step_back
from gpuwm.ensemble.runtime_context import MemberOutputCapture, current_capture, member_output_scope
from tests.test_ensemble_collector_resume_async import collector, spool
from tests.test_ensemble_prepared_execution import evidence, model, source, xp
from tests.test_ensemble_production_execution import GoingOn, inputs, session
from tests.test_stability_retry import _experiment, _gate


VALID = datetime(2024, 1, 1, 1)


@pytest.fixture(autouse=True)
def _fast_numerics(monkeypatch):
    """Strict numerics, the battery's own, never steps back: its steps are the reference."""
    monkeypatch.setattr("gpuwm.numerics.is_strict", lambda: False)


def _file(owner, member, words, valid=VALID):
    owner_spool = next(iter(owner.spools.values()))
    owner_spool.submit({"wind10": np.full((1, 2, 2), words, np.float32)}, member_ids=(member,), valid_time=valid,
                       array_module=np)
    return owner_spool.frames[str(valid)]


def _words(owner, frame):
    from gpuwm.netcdf_bridge import Dataset
    found = {}
    for pack in frame["packs"]:
        path = owner.root / pack["path"]
        with Dataset(path) as source_file:
            found[tuple(pack["member_ids"])] = float(np.asarray(source_file.variables["wind10"][:]).ravel()[0])
    return found


def _grow(owner, member, hour, *, value):
    """What an hour of ``member`` leaves in the collector's tables."""
    tick = hour * 3_600_000_000
    key = (1, 0, member, "geometry")
    owner.rain_history.setdefault(key, {})[tick] = np.full((2, 2), value, np.float32)
    owner.output_ticks.add((key, tick))
    owner.ice.history[key] = {"tick": tick, "ice": np.full((2, 2), value, np.float32)}
    owner.rain_relocations.append({"member_id": member, "hour": hour})
    return key


def test_a_waiting_hour_gives_the_members_words_back_and_takes_the_new_ones(tmp_path):
    owner = collector(tmp_path)
    spool(owner)
    held = owner.member_mark(0, 0.0)
    _file(owner, 0, 1.0)
    assert owner.member_take_back(0, held) == []
    assert not next(iter(owner.spools.values())).frames          # it was the only member of that hour
    frame = _file(owner, 0, 2.0)
    assert _words(owner, frame) == {(0,): 2.0} and frame["members_received"] == [0]


def test_the_other_members_words_stay_and_no_pack_is_written_over(tmp_path):
    owner = collector(tmp_path)
    owner.members = 3
    waiting = spool(owner)
    assert waiting.members == 3
    _file(owner, 0, 1.0)
    _file(owner, 1, 5.0)
    owner.member_take_back(0, None)
    frame = _file(owner, 0, 2.0)
    assert _words(owner, frame) == {(0,): 2.0, (1,): 5.0}
    assert len({pack["path"] for pack in frame["packs"]}) == 2


def test_a_drawn_hour_stays_and_the_second_submission_of_it_is_passed_over(tmp_path):
    owner = collector(tmp_path)
    waiting = spool(owner)
    _file(owner, 0, 1.0)
    waiting.frames[str(VALID)]["status"] = "complete"
    said = owner.member_take_back(0, None)
    assert said == [f"d01 {VALID}"]
    assert ("d01", str(VALID), 0) in owner.drawn_before and ("d01", str(VALID), 1) not in owner.drawn_before


def test_the_tables_of_the_member_are_those_of_its_checkpoint_and_no_others(tmp_path):
    owner = collector(tmp_path)
    mine, other = _grow(owner, 0, 1, value=1.0), _grow(owner, 1, 1, value=7.0)
    held = owner.member_mark(0, 3600.0)
    ice = owner.ice.history[mine]["ice"]
    _grow(owner, 0, 2, value=2.0)
    _grow(owner, 1, 2, value=8.0)
    owner.member_take_back(0, held)
    assert set(owner.rain_history[mine]) == {3_600_000_000} and len(owner.rain_history[other]) == 2
    assert owner.ice.history[mine]["ice"] is ice and owner.ice.history[mine]["tick"] == 3_600_000_000
    assert float(owner.ice.history[other]["ice"][0, 0]) == 8.0
    assert {row for row in owner.output_ticks if row[0] == mine} == {(mine, 3_600_000_000)}
    assert owner.rain_relocations == [{"member_id": 0, "hour": 1}, {"member_id": 1, "hour": 1}, {"member_id": 1, "hour": 2}]
    # A second failure goes back to the same mark: the first way back did not use it up.
    _grow(owner, 0, 2, value=3.0)
    owner.member_take_back(0, held)
    assert set(owner.rain_history[mine]) == {3_600_000_000}
    owner.member_take_back(0, None)
    assert mine not in owner.rain_history and mine not in owner.ice.history and other in owner.rain_history


def test_a_lost_total_does_not_reach_into_the_mark(tmp_path):
    from gpuwm.ensemble.ice_accretion import FIELDS
    owner = collector(tmp_path)
    key = (1, 0, 0, "geometry")
    owner.ice.history[key] = {name: np.ones((2, 2), np.float32) for name in FIELDS}
    held = owner.member_mark(0, 0.0)
    owner.ice.invalidate(key)
    assert all(np.isnan(owner.ice.history[key][name]).all() for name in FIELDS)
    owner.member_take_back(0, held)
    assert all((owner.ice.history[key][name] == 1.0).all() for name in FIELDS)


def test_a_checkpoint_behind_filed_hours_is_no_mark(tmp_path):
    """A member that goes on after a stop may have filed an hour past its checkpoint: only its start will do then."""
    owner = collector(tmp_path)
    _grow(owner, 0, 2, value=1.0)
    assert owner.member_mark(0, 3600.0) is None and owner.member_mark(0, 7200.0) is not None
    owner.cyclone_captures[0] = object()
    assert owner.member_mark(0, 7200.0) is None


class _Collector:
    def __init__(self):
        self.marks, self.back = [], []

    def submit(self, **row):
        pass

    def member_mark(self, member, seconds):
        self.marks.append((member, seconds))
        return {"at": seconds}

    def member_take_back(self, member, held):
        self.back.append((member, held))
        return []


def _run_member(runner, tmp_path, owner, monkeypatch, checkpoints=(), restart=None, **more):
    monkeypatch.setattr(stability_retry.StepRetry, "_checkpoints", lambda self: iter(
        [row for row in checkpoints if row[0] in self.written]))
    monkeypatch.setattr(stability_retry.StepRetry, "_seconds_of", staticmethod(
        lambda path: {str(p): s for s, p in checkpoints}.get(str(path), 0.0)))
    freed = []
    capture = MemberOutputCapture(owner.submit, 4)
    with member_output_scope(capture):
        result = step_back.run_member(runner, SimpleInputs(_experiment(nest=False)), output_directory=tmp_path,
            options={"restart": restart, "observer": None}, progress_key="observer", release=lambda: freed.append(1), **more)
    return result, freed


@dataclass(frozen=True)
class SimpleInputs:
    experiment: object


def test_a_member_goes_back_to_its_checkpoint_with_what_the_ensemble_held_then(tmp_path, monkeypatch):
    """Breakage: one unstable hour of one member ended the member, and every later map of the ensemble lacked it."""
    owner, calls, hour = _Collector(), [], (3600.0, tmp_path / "c1")

    def runner(member_inputs, *, output_directory, restart, observer):
        calls.append((float(member_inputs.experiment.dt_exact(1)), restart))
        if len(calls) == 1:
            stability_retry.checkpoint_written(3600.0, member_inputs.experiment.run_seconds)
            error = _gate()
            error.gpuwm_model_elapsed_seconds = 4000.0
            raise error
        return {"status": "PASS"}

    monkeypatch.setattr("gpuwm.prepared_single_domain_forecast._failure_clock", lambda error, other: 4000.0)
    result, freed = _run_member(runner, tmp_path, owner, monkeypatch, checkpoints=[hour])
    own = calls[0][0]
    assert result == {"status": "PASS"} and calls == [(own, None), (own / 2, tmp_path / "c1")] and freed == [1]
    assert owner.marks == [(4, 3600.0)] and owner.back == [(4, {"at": 3600.0})]
    assert json.loads((tmp_path / "evidence" / stability_retry.RECEIPT).read_text())["status"] == "RECOVERED"


def test_a_member_without_a_checkpoint_begins_again_and_gives_up_after_the_last_halving(tmp_path, monkeypatch):
    owner, calls = _Collector(), []

    def runner(member_inputs, **options):
        calls.append(float(member_inputs.experiment.dt_exact(1)))
        raise _gate()

    with pytest.raises(StabilityGateError) as ended:
        _run_member(runner, tmp_path, owner, monkeypatch)
    assert calls == [calls[0], calls[0] / 2, calls[0] / 4] and owner.back == [(4, None), (4, None)]
    # The ensemble's loop stands around a runner's own: it does not begin where that one gave up.
    assert not stability_retry.lost_stability(ended.value)


def test_strict_numerics_and_a_consumer_without_marks_keep_their_first_failure(tmp_path, monkeypatch):
    calls = []

    def runner(member_inputs, **options):
        calls.append(1)
        raise _gate()

    with pytest.raises(StabilityGateError):
        _run_member(runner, tmp_path, SimpleNamespace(submit=lambda **row: None), monkeypatch)
    monkeypatch.setattr("gpuwm.numerics.is_strict", lambda: True)
    with pytest.raises(StabilityGateError):
        _run_member(runner, tmp_path, _Collector(), monkeypatch)
    monkeypatch.setattr("gpuwm.numerics.is_strict", lambda: False)
    monkeypatch.setenv(stability_retry.ENV, "off")
    with pytest.raises(StabilityGateError):
        _run_member(runner, tmp_path, _Collector(), monkeypatch)
    assert calls == [1, 1, 1]


class _SteppingBack(GoingOn):
    def __init__(self):
        super().__init__()
        self.back = []

    def member_mark(self, member, seconds):
        return {}

    def member_take_back(self, member, held):
        self.back.append((member, held))
        return []


def test_the_session_brings_every_member_home(tmp_path, monkeypatch):
    monkeypatch.setattr(stability_retry, "halved", lambda exp, steps=None: exp)
    prepared, seen = inputs(), []
    prepared.experiment.root.grid_id = 1
    prepared.experiment.root.run.max_time_step, prepared.experiment.root.run.max_time_step_den = 2, 1
    prepared.experiment.dt_exact = lambda grid: 3
    owner = _SteppingBack()

    def runner(member_inputs, *, output_directory, **options):
        member = current_capture().member_id
        seen.append(member)
        if member == 1 and seen.count(1) == 1:
            raise _gate()
        return {"status": "PASS"}

    result = session(tmp_path, collector=owner).run_prepared(runner, prepared)
    assert result["status"] == "PASS" and result["members_completed"] == [0, 1, 2] and seen == [0, 1, 1, 2]
    assert owner.back == [(1, None)] and "members_not_completed" not in result


def test_a_pack_that_loses_stability_hands_every_member_to_its_own_runner():
    """Breakage: a native pack holds several members and one step for all; one lost member ended the whole ensemble."""
    from gpuwm.ensemble.native_forecast import _member_failure
    from gpuwm.ensemble.prepared_execution import execute_initialized_member_execution
    prepared, node = source()
    packed = SimpleNamespace(**vars(_plain_collector(4)))

    class Owner(_Collector):
        members, requests, tile_rows, keep_member_files = packed.members, packed.requests, 2, False
        memory_plan = staticmethod(packed.memory_plan)

    owner, said = Owner(), []
    restarted = []

    class Observer:
        def pack_restarting(self, members, reason):
            restarted.append(tuple(members))

    def native(inputs, wave, **kwargs):
        raise _member_failure(2, "member 2 integration produced a non-finite state at model step 3")

    def run(**more):
        return execute_initialized_member_execution(prepared, node, 4, owner, evidence=evidence(), array_module=xp(),
            model_factory=model, native_runner=native, progress_callback=Observer(), **more)

    assert run(on_lost=said.append) is None
    assert owner.back == [(member, None) for member in range(4)] and restarted == [(0, 1, 2, 3)]
    assert "member 2" in said[0] and "begins again by itself" in said[0]
    assert node.clock.ticks == 0
    with pytest.raises(RuntimeError, match="member 2"):
        run()                                    # a caller that cannot run a member by itself hears of it


def _plain_collector(members):
    from tests.test_ensemble_prepared_execution import collector as plain
    return plain(members)


def test_the_progress_of_a_pack_may_begin_again():
    from gpuwm.ensemble.progress import EnsembleProgressAdapter
    adapter = EnsembleProgressAdapter(None, member_ids=(0, 1), run_seconds=60.0)
    observer = adapter.callback_for_member(0)
    observer(model_elapsed_seconds=30.0, outer_step=10, member_ids=(0, 1))
    observer.pack_restarting((0, 1), "lost")
    adapter.callback_for_member(1)(model_elapsed_seconds=3.0, outer_step=1)
    assert [row["attempt"] for row in adapter.receipt()["members"]] == [2, 2]


def test_reaches_already_counted_are_not_counted_twice():
    from gpuwm.ensemble.nextgen_points import ReachAccumulator
    reaches = ReachAccumulator((0, 1), array_module=np)
    reaches.frames = {"01": {"members": {0, 1}}, "02": {"members": {0}}}
    kept = reaches.hours_of(1)
    reaches.frames["02"]["members"].add(1)
    reaches.take_back(1, kept)
    assert reaches.restored == {("02", 1)}


def test_a_storms_swaths_begin_again_with_the_run():
    from gpuwm.tc_accumulator import Capture
    capture = Capture({"grid_id": 1})
    assert MemberOutputCapture(capture, 0).steps_back
    assert capture.member_mark(0, 0.0) == {}
    capture.common, capture.fixes = object(), [1]
    assert capture.member_mark(0, 3600.0) is None
    capture.member_take_back(0, None)
    assert capture.common is None and capture.fixes == []


def test_the_memory_of_the_failed_attempt_is_free_for_the_next_one():
    """A member that went back was refused: its first attempt's arrays were free, but held by its own pool."""
    from gpuwm.ensemble import member_stream
    from gpuwm.ensemble.production import release_attempt, release_finished_member

    class Pool:
        def __init__(self, unused):
            self.unused, self.live = unused, 3

        def free_all_blocks(self):
            self.unused = 0

        def used_bytes(self):
            return self.live

        def total_bytes(self):
            return self.live + self.unused

    stream = SimpleNamespace(ptr=1, priority=0, synchronize=lambda: None)
    mine, neighbour, elsewhere = (member_stream.MemberCudaScope(device_id=card, member_id=member, stream=stream, pool=Pool(5))
                                  for member, card in ((0, 0), (1, 0), (2, 1)))
    array_module = SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: stream, get_allocator=lambda: mine.malloc))
    running, member_stream._RUNNING = member_stream._RUNNING, {0: [mine, neighbour], 1: [elsewhere]}
    try:
        models = [object()]
        release_finished_member(array_module, models)
        assert not models and mine.pool.unused == 5                       # what the check before the start could not see
        release_attempt(array_module, models)
        assert (mine.pool.unused, neighbour.pool.unused, elsewhere.pool.unused) == (0, 0, 5)
        assert mine.pool.live == neighbour.pool.live == 3
    finally:
        member_stream._RUNNING = running
    release_attempt(SimpleNamespace(cuda=SimpleNamespace(get_current_stream=lambda: stream, get_allocator=lambda: None)))
    release_attempt(None)
