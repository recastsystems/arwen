"""The list of what tiles need is made beside the preparation: one process, waited for, never made twice."""
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from tilestream import step_record

REAL = subprocess.Popen


@pytest.fixture
def child(monkeypatch):
    """Recordings run ``code`` instead of the real thing; the processes started, in order."""
    started = []

    def use(code):
        def popen(command, **kwargs):
            assert command[1:4] == ["-m", "tilestream.step_record", "--run"]
            started.append(REAL([sys.executable, "-c", code], **kwargs))
            return started[-1]
        monkeypatch.setattr(subprocess, "Popen", popen)
        return started
    yield use
    step_record.stop()


def test_nothing_runs_nothing_is_waited_for():
    assert step_record.finish() is None


def test_finish_waits_until_the_process_is_gone(child):
    started = child("import time; time.sleep(0.3)")
    step_record.begin(SimpleNamespace(a=1))
    assert started[0].poll() is None
    assert step_record.finish() is None
    assert started[0].returncode == 0 and step_record._running is None


@pytest.mark.parametrize("code, said", [
    ("import sys; print('first'); sys.exit('4.1 GiB of free card memory are too few')", "4.1 GiB"),
    ("raise RuntimeError('no step of the kind radiation')", "RuntimeError: no step of the kind radiation"),
    ("import sys; sys.exit(3)", "no message"),
])
def test_a_recording_that_fails_says_why(child, code, said):
    child(code)
    step_record.begin(SimpleNamespace())
    why = step_record.finish()
    assert why.startswith("the recording failed: ") and said in why


def test_a_recording_that_does_not_end_is_ended(child, monkeypatch):
    started = child("import time; time.sleep(60)")
    monkeypatch.setattr(step_record, "LONGEST", 0.3)
    step_record.begin(SimpleNamespace())
    assert "did not finish" in step_record.finish()
    assert started[0].returncode is not None


def test_stop_ends_it_at_once(child):
    started = child("import time; time.sleep(60)")
    step_record.begin(SimpleNamespace())
    began = time.monotonic()
    step_record.stop()
    assert time.monotonic() - began < 5 and started[0].returncode is not None


def test_make_takes_the_record_of_the_recording_that_runs(child, monkeypatch):
    started = child("pass")
    held = []
    monkeypatch.setattr(step_record, "find", lambda cfg: (held[0], None) if held else (None, "no record"))
    step_record.begin(SimpleNamespace())
    held.append({"kinds": {}})
    assert step_record.make(SimpleNamespace()) == ({"kinds": {}}, None)
    assert len(started) == 1


def test_make_records_once_more_for_another_suite(child, monkeypatch):
    started = child("pass")
    monkeypatch.setattr(step_record, "find", lambda cfg: (None, "no record"))
    step_record.begin(SimpleNamespace())
    assert step_record.make(SimpleNamespace()) == (None, "no record")
    assert len(started) == 2


@pytest.mark.parametrize("beside", [True, False])
def test_failed_recording_is_tried_once_per_suite_per_run(child, monkeypatch, beside):
    from dataclasses import replace
    from gpuwm.config import RunConfig
    from gpuwm.core import streaming

    started = child("raise SystemExit('no room for the recording')")
    monkeypatch.delenv(step_record.OFF_ENV, raising=False)
    monkeypatch.setattr(streaming, "host_duplex_enabled", lambda *a: True)
    monkeypatch.setattr(step_record, "known", lambda cfg: (None, None))
    monkeypatch.setattr(step_record, "find", lambda cfg: (None, "no record"))
    cfg = RunConfig(nx=449, ny=369, nz=49, dx=3000.0, dy=3000.0, ztop=16000.0, dt=15.0,
                    run_seconds=86400.0, moist=True, mp_physics=10, specified=True)
    size = 8 << 30
    decision = SimpleNamespace(nbuffers=2, detail={"host_claim_bytes": size})
    domains, decisions = [SimpleNamespace(grid_id=1, run=cfg)], {1: decision}
    if beside:
        assert step_record.begin_where_it_pays(domains, decisions)
    with streaming.tile_pool_scope():
        step_record.finish()  # prepared tree waits before measuring the free card
        assert not streaming.record_before_the_plan(domains, decisions)
        # Attachment gets the same suite in a fresh configuration and still has no list.
        same = replace(cfg, nx=450)
        row, why = step_record.make(same)
        assert row is None and "no room" in why
        assert len(started) == 1
        assert step_record.why_not(same, decision, size) == why
        step_record.make(replace(cfg, mp_physics=8))
        assert len(started) == 2
    with streaming.tile_pool_scope():
        step_record.make(cfg)
        assert len(started) == 3


def _domain(grid_id=1, nested=False, seconds=21600.0):
    return SimpleNamespace(grid_id=grid_id, run=SimpleNamespace(
        nested=nested, specified=not nested, open_x=False, open_y=False, mp_physics=8, bl_pbl_physics=5, ra_physics=4, run_seconds=seconds, dt=15.0))


@pytest.mark.parametrize("domain, decisions, known, begins", [
    (_domain(), {1: "tiles"}, (None, None), True),
    (_domain(), {}, (None, None), False),                    # it runs whole
    (_domain(nested=True), {1: "tiles"}, (None, None), True),
    (_domain(), {1: "tiles"}, (None, {"kinds": {}}), False),  # it has its lists
    (_domain(seconds=900.0), {1: "tiles"}, (None, None), False),  # too short
])
def test_it_begins_only_where_it_pays(child, monkeypatch, domain, decisions, known, begins):
    started = child("pass")
    decisions = {k: SimpleNamespace(detail={"host_claim_bytes": int(2.7e9)}, nbuffers=2) for k in decisions}
    monkeypatch.setattr(step_record, "known", lambda cfg: known)
    monkeypatch.setattr(step_record, "suite_key", lambda cfg: {})
    monkeypatch.setattr(step_record, "wanted", lambda cfg, decision, size, seconds, beside: step_record.pays(
        cfg.run_seconds / cfg.dt, size, seconds=seconds))
    assert step_record.begin_where_it_pays([domain], decisions) is begins
    assert len(started) == begins
    step_record.finish()


def test_a_run_waits_less_for_a_recording_beside_its_preparation():
    two_hours, store = 480, 2.7e9    # 3 km, 449 x 369 x 49
    assert not step_record.pays(two_hours, store)
    assert step_record.pays(two_hours, store, seconds=step_record.SECONDS_BESIDE)


def test_the_recorder_of_a_run_has_the_same_parts_shut(monkeypatch, tmp_path):
    """THE BREAKAGE THIS PREVENTS: a run turns parts of the fused steps off for itself (gpuwm.core.arwen_plus) and records
    in a process of its own.  That process was told that they are on, not which are off, so the list came from kernels
    that the run does not launch."""
    import shutil
    import subprocess

    from gpuwm.config import RunConfig
    from gpuwm.core import arwen_plus
    from tilestream import step_record

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    before = os.environ.get(arwen_plus.ENV), sorted(arwen_plus._RUN_OFF)
    asked = tmp_path / "run.pkl"

    class Process:
        """The recorder's process, held back: it is run below, as a process that has settled on nothing."""

        def __init__(self, command, **_):
            shutil.copy(command[-1], asked)

        def poll(self):
            return 0

    seen = {}

    def record(cfg, **_):
        seen.update(on=arwen_plus.requested(), off=sorted(arwen_plus._off()))
        return {}

    monkeypatch.setattr(subprocess, "Popen", Process)
    monkeypatch.setattr(step_record, "record", record)
    monkeypatch.setattr(step_record, "save", lambda row: None)
    monkeypatch.setattr(step_record, "Room", lambda cfg, limit: None)
    pool = SimpleNamespace(set_limit=lambda **_: None, total_bytes=lambda: 0, free_all_blocks=lambda: None)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(get_default_memory_pool=lambda: pool, cuda=SimpleNamespace(
        runtime=SimpleNamespace(memGetInfo=lambda: (2**33, 2**34)), memory=SimpleNamespace(OutOfMemoryError=MemoryError))))
    try:
        arwen_plus._hold(word="default", off=["ARWEN_PLUS_LAND"])
        step_record.begin(RunConfig(nx=96, ny=80, nz=10, dx=3000.0, dy=3000.0, ztop=16000.0, dt=20.0, run_seconds=0.0,
                                    moist=True, mp_physics=8, specified=True))
        step_record.stop()
        monkeypatch.setattr(arwen_plus, "_RUN_OFF", frozenset())     # a new process inherits the environment, not this
        step_record.main(["--run", str(asked)])
        assert seen == {"on": True, "off": ["ARWEN_PLUS_LAND"]}
    finally:
        arwen_plus._hold(word=before[0], off=before[1])
