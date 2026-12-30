"""Direct preparation budgets, sequential owners and lazy GFS reads."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from gpuwm.ingest import preparation_workers as policy


class Cpu:
    name = "cpu"
    host_step_workers = 12

    def at_workers(self, workers):
        return SimpleNamespace(host_step_workers=workers)


def _build(index, *, backend):
    return index, backend.host_step_workers


def test_head_and_first_interval_keep_their_threads(monkeypatch):
    monkeypatch.delenv(policy.FORCING_TIME_WORKERS_ENV, raising=False)
    monkeypatch.setattr(policy, "_process_peak_rss_bytes", lambda: 10)
    monkeypatch.setattr(policy, "host_available_bytes", lambda: 80)
    writer = SimpleNamespace(chained=False)
    build, workers = policy.direct_forcing_plan(_build, 25, Cpu(), writer)
    assert workers == 4
    assert build(1) == (1, 12)
    assert build(2) == (2, 3)
    assert policy.direct_forcing_plan(_build, 4, Cpu(), writer)[1] == 2
    assert policy.direct_forcing_plan(_build, 3, Cpu(), writer) == (_build, 1)
    monkeypatch.setattr(policy, "host_available_bytes", lambda: None)
    assert policy.direct_forcing_plan(_build, 25, Cpu(), writer) == (_build, 1)


def test_ordered_sources_and_chained_reservations(monkeypatch):
    monkeypatch.setenv(policy.FORCING_TIME_WORKERS_ENV, "8")
    monkeypatch.setattr(policy, "_process_peak_rss_bytes", lambda: 10)
    writer = SimpleNamespace(chained=True, forcing_admission={
        "host": {"host_budget_bytes": 120, "producer_host_bytes": 10,
                 "forecast_host_bytes": 85}})
    assert policy.direct_forcing_plan(
        _build, 12, Cpu(), writer, independent=False) == (_build, 1)
    assert policy.direct_forcing_plan(_build, 12, Cpu(), writer)[1] == 3
    writer.chained = False
    build, workers = policy.direct_forcing_plan(_build, 12, Cpu(), writer)
    assert workers == 8
    assert build(5) == (5, 1)


def test_device_headroom_and_unchanged_bounded_route(monkeypatch):
    monkeypatch.delenv(policy.FORCING_TIME_WORKERS_ENV, raising=False)
    monkeypatch.setattr(policy, "_process_peak_rss_bytes", lambda: 10)
    monkeypatch.setattr(policy, "host_available_bytes", lambda: 500)
    monkeypatch.setattr(policy, "_device_free_bytes", lambda: 500)
    writer = SimpleNamespace(chained=True, forcing_admission={
        "budget_bytes": 120, "forecast_bytes": 70,
        "host": {"host_budget_bytes": 400, "producer_host_bytes": 10,
                 "forecast_host_bytes": 85}})
    backend = SimpleNamespace(name="cuda", host_step_workers=12,
        selection={"device_fit": {"need_bytes": 40}})
    assert policy.direct_forcing_plan(_build, 12, backend, writer) == (_build, 1)
    writer.chained = False
    backend.bounded_cuda = True
    assert policy.direct_forcing_plan(_build, 12, backend, writer) == (_build, 1)


def test_gfs_leads_decode_concurrently_without_sharing_the_lru_update(monkeypatch, tmp_path):
    from gpuwm import gfs_direct as gfs

    barrier = Barrier(2)

    def read(root, cycle, hour, *args, **kwargs):
        barrier.wait(timeout=5)
        return hour

    monkeypatch.setattr(gfs, "_bridge_snapshot", read)
    series = gfs._BridgeSnapshots(root=tmp_path, cycle=None, hours=range(8),
        levels_hpa=None, latitude=None, longitude=None, ny=2, nx=2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(series.__getitem__, range(8))) == list(range(8))
    assert len(series._cache) == gfs._SNAPSHOT_CACHE_LEADS
    assert series[-1] == 7


@pytest.mark.parametrize("free", [None, 70])
def test_named_cuda_count_still_requires_room_for_parallel_states(monkeypatch, free):
    monkeypatch.setenv(policy.FORCING_TIME_WORKERS_ENV, "8")
    monkeypatch.setattr(policy, "_device_free_bytes", lambda: free)
    backend = SimpleNamespace(name="cuda", host_step_workers=12,
                              selection={"device_fit": {"need_bytes": 40}})
    writer = SimpleNamespace(chained=False)
    assert policy.direct_forcing_plan(_build, 12, backend, writer) == (_build, 1)
