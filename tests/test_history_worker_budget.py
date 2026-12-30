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


@pytest.mark.parametrize("name,value,says", [
    ("GPUWM_HISTORY_COMPRESSION_LEVEL", "high", "a whole number from 1 to 9"),
    ("GPUWM_HISTORY_COMPRESSION_LEVEL", "0", "GPUWM_HISTORY_COMPRESSION=none"),
    ("GPUWM_HISTORY_COMPRESSION_LEVEL", "15", "a whole number from 1 to 9"),
    ("GPUWM_HISTORY_COMPRESSION_THREADS", "all", "0 for every processor"),
    ("GPUWM_HISTORY_COMPRESSION_THREADS", "-2", "0 for every processor"),
    ("GPUWM_HISTORY_QUEUE_BYTES", "8GiB", "8589934592"),
    ("GPUWM_HISTORY_COMPRESSION", "zstd", "deflate"),
])
def test_a_wrong_history_setting_stops_the_command_by_name(monkeypatch, capsys, name, value, says):
    """The forecast was prepared and stopped at its first frame: could not convert string to float: '8GiB'."""
    from gpuwm import cli
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as stop:
        cli.main(["run", "no-such-run.toml"])
    assert stop.value.code == 2
    said = capsys.readouterr().err
    assert name in said and says in said


def test_history_settings_left_empty_keep_the_defaults(monkeypatch):
    for name in ("GPUWM_HISTORY_COMPRESSION_LEVEL", "GPUWM_HISTORY_COMPRESSION_THREADS"):
        monkeypatch.delenv(name, raising=False)
    plain = wrfout._history_netcdf4_options()
    for name in ("GPUWM_HISTORY_COMPRESSION_LEVEL", "GPUWM_HISTORY_COMPRESSION_THREADS",
                 "GPUWM_HISTORY_QUEUE_BYTES"):
        monkeypatch.setenv(name, " ")
    wrfout.check_history_environment()
    assert wrfout._history_netcdf4_options() == plain and plain["deflate"] == 4


def test_a_run_without_compression_does_not_read_the_level(monkeypatch):
    monkeypatch.setenv("GPUWM_HISTORY_COMPRESSION", "none")
    monkeypatch.setenv("GPUWM_HISTORY_COMPRESSION_LEVEL", "0")
    wrfout.check_history_environment()
