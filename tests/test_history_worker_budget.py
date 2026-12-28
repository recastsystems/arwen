"""Default history concurrency leaves room for the solver and products."""
import pytest
from gpuwm.io import wrfout
from gpuwm.ingest import preparation_workers


@pytest.mark.parametrize("allowed,quota,want", [
    (24, None, 12), (16, None, 12), (12, None, 9), (9, None, 8), (8, None, 8),
    (24, 12, 9), (12, 5, 5), (6, None, 6), (4, None, 4), (2, None, 2), (1, None, 1),
])
def test_default_uses_affinity_and_quota(monkeypatch, allowed, quota, want):
    monkeypatch.delenv(wrfout.HISTORY_COMPRESSION_THREADS_ENV, raising=False)
    monkeypatch.setattr(preparation_workers.os, "sched_getaffinity",
                        lambda _: set(range(allowed)), raising=False)
    monkeypatch.setattr(preparation_workers.sys, "platform", "linux")
    monkeypatch.setattr(preparation_workers, "cgroup_cpu_count", lambda: quota)
    assert wrfout._history_netcdf4_options()["threads"] == want


@pytest.mark.parametrize("configured", ["0", "1", "12", "32"])
def test_explicit_worker_count_wins(monkeypatch, configured):
    monkeypatch.setenv(wrfout.HISTORY_COMPRESSION_THREADS_ENV, configured)
    monkeypatch.setattr(preparation_workers, "cpu_budget",
                        lambda: pytest.fail("overridden budget was queried"))
    assert wrfout._history_netcdf4_options()["threads"] == int(configured)
