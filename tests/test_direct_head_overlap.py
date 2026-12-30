"""Only hour one may run beside the head. Its files still follow the head."""
from contextvars import ContextVar
from threading import Barrier, Event
import time
from types import SimpleNamespace

import pytest

from gpuwm.ingest import cpu_backend, preparation_workers as policy
from gpuwm.ingest.boundary_stream import PreparedTreeWriter, read_head, segment_marker_path
from gpuwm.ingest.lateral_bc import StateBoundaryFrames
from gpuwm.ingest.prepared_cache import boundary_schedule

from test_boundary_stream import _initial, _met, _one_shot, _snapshots, _times
from test_direct_forcing_workers import Cpu


@pytest.fixture
def room(monkeypatch):
    monkeypatch.delenv(policy.FORCING_TIME_WORKERS_ENV, raising=False)
    monkeypatch.setenv(policy.PREPARATION_THREADS_ENV, "2")
    monkeypatch.setattr(cpu_backend, "_AUTOMATIC_WORKERS", {"2": (time.monotonic() + 60, 2)})
    monkeypatch.setattr(policy, "_process_peak_rss_bytes", lambda: 1 << 28)
    monkeypatch.setattr(policy, "host_available_bytes", lambda: 16 << 30)


def test_first_hour_during_head_publishes_serial_bytes_only_after_head(tmp_path, room, monkeypatch):
    snapshots = _snapshots(4)
    _, expected, boundaries, _ = _one_shot(tmp_path, snapshots)
    output, staging = tmp_path / "output", tmp_path / ".stage"
    staging.mkdir()
    writer = PreparedTreeWriter(staging=staging, output_root=output, chained=True,
                                identity={"source": "boundary-stream-test"})
    both = Barrier(2)
    entered = ContextVar("caller's preparation")
    entered.set("active")
    built, published = [], []

    class Frames(StateBoundaryFrames):
        def add_state(self, state, *, index):
            self.add_snapshot(state, index=index)

    frames = Frames()
    frames.add_state(snapshots[0], index=0)
    actual = writer._cache.write_head

    def store(**kwargs):
        assert cpu_backend.automatic_workers() == 1
        both.wait(timeout=5)
        return actual(**kwargs)

    monkeypatch.setattr(writer._cache, "write_head", store)

    def build(index, *, backend=None, defer_surface=None):
        assert entered.get() == "active"
        built.append(index)
        if index == 1:
            assert backend.host_step_workers == cpu_backend.automatic_workers() == 1
            both.wait(timeout=5)
            defer_surface.append(lambda: published.append(read_head(output)["head_sha256"]))
        else:
            assert segment_marker_path(output, 0).is_file()
            assert published == [writer.head_sha256]
        return None, SimpleNamespace(state=snapshots[index])

    try:
        ready = policy.write_direct_head(
            writer, build, Cpu(), independent=True, initial_result=_initial(), met=_met(),
            forcing=frames, lbc=boundary_schedule(boundaries), proof_head={})
        assert cpu_backend.automatic_workers() == 2
        assert writer.published and built == [1] and not published
        assert writer.forcing_admission["host"]["producer_priced_peak_bytes"] == 2 << 28
        run, workers = policy.direct_forcing_plan(ready, 4, Cpu(), writer)
        writer.stream_forcing_times(count=4, times=_times(4), build_forcing_time=run,
                                    forcing=frames, workers=workers)
        assert sorted(built) == [1, 2, 3]
        assert writer.seal_cache()["content_sha256"] == expected["content_sha256"]
    finally:
        writer._stop_heartbeat(final="sealed")


@pytest.mark.parametrize("reason", ["cuda", "ordered", "memory", "unknown", "serial", "cpu", "forecast"])
def test_overlap_refusals_keep_original_call(reason, room, monkeypatch):
    cpu = Cpu()
    published = []
    writer = SimpleNamespace(chained=reason == "forecast", forcing_admission={},
                             write_head=lambda **kw: published.append(kw))
    if reason == "cuda":
        cpu.name = "cuda"
    if reason == "cpu":
        cpu.host_step_workers = 1
    if reason == "serial":
        monkeypatch.setenv(policy.FORCING_TIME_WORKERS_ENV, "1")
    if reason in ("memory", "unknown"):
        monkeypatch.setattr(policy, "host_available_bytes", lambda: None if reason == "unknown" else 1)
    head = {"forcing": SimpleNamespace(interval_host_bytes=32 << 30), "lbc": {"schedule": [[0, 1]]}}
    build = object()
    assert policy.write_direct_head(writer, build, cpu, independent=reason != "ordered", **head) is build
    assert published == [head]


@pytest.mark.parametrize("head_fails", [False, True])
def test_head_failure_joins_worker_and_first_failure_waits_for_head(room, head_fails):
    joined = Event()

    def fail(index, **kw):
        joined.set()
        raise ValueError("hour one")

    def write_head(**kw):
        if head_fails:
            raise OSError("head write")

    writer = SimpleNamespace(chained=False, write_head=write_head)
    head = {"lbc": {"schedule": [[0, 1]]}, "independent": True}
    if head_fails:
        with pytest.raises(OSError, match="head write"):
            policy.write_direct_head(writer, fail, Cpu(), **head)
    else:
        ready = policy.write_direct_head(writer, fail, Cpu(), **head)
        with pytest.raises(ValueError, match="hour one"):
            ready(1)
    assert joined.is_set()
    assert cpu_backend.automatic_workers() == 2
