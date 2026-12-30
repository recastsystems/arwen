"""A computer's clock is put right while a forecast runs, forward and back.  That is no fault of the forecast, and no time.

THE BREAKAGE: a rented computer's clock went back by 0.45 s between two steps.  The heartbeat of the second step carried an
earlier date than the first one's, and ``gpuwm go`` stopped the forecast ("updated_at_utc moved backward").
"""

import dataclasses
import json
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from gpuwm import cf_archive_fetch, clocks, nomads_governor, supervisor
from gpuwm.forecast_supervisor import ForecastHeartbeat, ForecastWatchdog
from gpuwm.ingest import boundary_stream

NOON = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)
#: How far a clock is set while a forecast runs: a time service's step, a wrong hour, a time zone, a battery that died.
JUMPS = [timedelta(seconds=-0.45), timedelta(hours=-1), timedelta(hours=-7), timedelta(days=-400),
         timedelta(seconds=0.45), timedelta(hours=1), timedelta(hours=7), timedelta(days=400)]


class _Computer:
    """A computer's two clocks: ``seconds`` that only go forward, and a ``date`` that can be set."""

    def __init__(self, monkeypatch):
        self.seconds, self.off = 50.0, timedelta(0)
        monkeypatch.setattr(supervisor, "utc_now", lambda: self.date().isoformat().replace("+00:00", "Z"))

    def __call__(self):
        return self.seconds

    def date(self):
        return NOON + timedelta(seconds=self.seconds) + self.off


@pytest.fixture
def computer(monkeypatch):
    return _Computer(monkeypatch)


@pytest.fixture
def forecast(tmp_path, computer):
    """``(watchdog, heartbeat, step)``: a forecast of 2 s a step that has made five, looked at every 2 s."""
    out = tmp_path / "run"
    out.mkdir()
    watchdog = ForecastWatchdog(["python", "-m", "probe", "--outdir", str(out)], clock=computer, utc_clock=computer.date)
    heartbeat = ForecastHeartbeat(watchdog.path, run_id=watchdog.run_id, config_sha256=watchdog.digest,
                                  started_at_utc=watchdog.started_at)

    def step(number, seconds=2.0):
        computer.seconds += seconds
        heartbeat(model_elapsed_seconds=60.0 * number, outer_step=number, last_durable_wrfout=None, last_checkpoint=None)
        return watchdog.check(os.getpid())

    for number in range(6):
        assert step(number) is None
    return watchdog, heartbeat, step


def _silent(watchdog, computer, seconds, every=30.0):
    """What the watchdog says while the worker writes nothing for ``seconds``, looked at ``every`` so many."""
    for _ in range(int(seconds / every)):
        computer.seconds += every
        if (reason := watchdog.check(os.getpid())) is not None:
            return reason
    return None


@pytest.mark.parametrize("jump", JUMPS, ids=str)
def test_a_clock_that_is_set_stops_no_forecast(forecast, computer, jump):
    watchdog, _, step = forecast
    computer.off = jump
    for number in range(6, 12):
        assert step(number) is None
    assert set(watchdog.history._values) == {2.0}           # the step across the jump took 2 s as well
    computer.off = timedelta(0)                             # and set again
    assert step(12) is None and watchdog.history.p99 == 2.0


@pytest.mark.parametrize("jump", [timedelta(0), *JUMPS], ids=str)
def test_a_hang_is_found_within_its_limit_whatever_the_date_does(forecast, computer, jump):
    watchdog, _, _ = forecast
    assert _silent(watchdog, computer, 450.0) is None
    computer.off = jump
    assert _silent(watchdog, computer, 450.0) is None       # 900 s, the limit
    assert "no progress for 930.0 s" in _silent(watchdog, computer, 30.0)


@pytest.mark.parametrize("behind, words", [
    ({"outer_step": 3}, "outer_step moved backward from 5 to 3"),
    ({"model_elapsed_seconds": 60.0}, "model_elapsed_seconds moved backward"),
    ({"status": "preparing:restore"}, "status moved backward from integrating"),
])
@pytest.mark.parametrize("jump", [timedelta(0), timedelta(hours=-1), timedelta(hours=1)], ids=str)
def test_a_forecast_that_goes_back_is_still_stopped(forecast, computer, jump, behind, words):
    watchdog, _, _ = forecast
    computer.off = jump
    supervisor.write_heartbeat(watchdog.path, dataclasses.replace(watchdog.last, updated_at_utc=supervisor.utc_now(), **behind))
    assert words in watchdog.check(os.getpid())


@pytest.mark.parametrize("phase", ["integrating", "writing:history-d01", "finalizing:synchronize-device"])
def test_a_computer_that_slept_did_not_hang(forecast, computer, phase):
    """The seconds count on while a Windows computer sleeps, and the forecast slept with it."""
    watchdog, heartbeat, _ = forecast
    heartbeat._write(phase)
    assert watchdog.check(os.getpid()) is None and _silent(watchdog, computer, 60.0) is None
    computer.seconds += 8 * 3600.0
    assert watchdog.check(os.getpid()) is None
    limit = 900.0 if phase == "integrating" else 120.0
    assert _silent(watchdog, computer, limit - 60.0) is None
    assert phase in _silent(watchdog, computer, 30.0)       # awake and silent: the limit it always had


def _waiting(computer, *, late):
    wait = {"on": "source", "lead": 6, "expected_at": None, "since_utc": "x", "late_at": (computer.date() + late).isoformat()}
    return lambda heartbeat: heartbeat._write("waiting:source", wait=wait)


def test_a_clock_set_forward_makes_no_lead_late(forecast, computer):
    watchdog, heartbeat, _ = forecast
    wait = _waiting(computer, late=timedelta(minutes=30))
    wait(heartbeat)
    assert watchdog.check(os.getpid()) is None
    computer.off = timedelta(hours=1)
    waited = 0.0
    while waited < 30 * 60.0 + supervisor.SOURCE_WAIT_GRACE_SECONDS:
        wait(heartbeat)
        assert watchdog.check(os.getpid()) is None, waited
        computer.seconds += 5.0
        waited += 5.0
    computer.seconds += 5.0
    wait(heartbeat)
    assert "past its late time" in watchdog.check(os.getpid())


def test_a_wait_first_seen_with_a_date_ahead_has_its_grace(forecast, computer):
    watchdog, heartbeat, _ = forecast
    wait = _waiting(computer, late=timedelta(minutes=30))
    computer.off = timedelta(hours=1)
    wait(heartbeat)
    assert watchdog.check(os.getpid()) is None
    computer.off = timedelta(0)             # put right a moment later: the lead has its half hour
    for _ in range(100):
        computer.seconds += 5.0
        wait(heartbeat)
        assert watchdog.check(os.getpid()) is None


# --- gpuwm run -------------------------------------------------------------------------------------------------------------

def _dated(steps, jump):
    """Script events of ``steps`` with the date set by ``jump`` in their middle."""
    return [{"status": "integrating", "step": step,
             "at": (NOON + timedelta(seconds=step) + (jump if step > steps // 2 else timedelta(0))).isoformat()}
            for step in range(1, steps + 1)]


@pytest.mark.parametrize("jump", JUMPS, ids=str)
def test_gpuwm_run_goes_on_when_the_clock_is_set(monkeypatch, tmp_path, jump):
    from test_supervisor import _install_scripted_supervisor

    config, _, processes = _install_scripted_supervisor(monkeypatch, tmp_path, [[
        *_dated(8, jump), {"status": "complete", "step": 9, "exit": 0, "at": (NOON + jump).isoformat()}]])
    result = supervisor.supervise_experiment(config, tmp_path / "out", max_restarts=0, poll_seconds=0.05)
    assert result.heartbeat.status == "complete" and not processes[0].terminated


@pytest.mark.parametrize("jump", [timedelta(hours=-1), timedelta(hours=1)], ids=str)
def test_gpuwm_run_finds_a_hang_within_its_limit(monkeypatch, tmp_path, jump):
    """With the step times of the dates, one step across a clock set forward by an hour made the limit ten hours."""
    from test_supervisor import _install_scripted_supervisor

    config, _, processes = _install_scripted_supervisor(monkeypatch, tmp_path, [_dated(8, jump)], clock_step=10.0)
    with pytest.raises(supervisor.SupervisorError, match="heartbeat became stale after 910.0 s"):
        supervisor.supervise_experiment(config, tmp_path / "out", max_restarts=0, poll_seconds=0.05)
    assert processes[0].terminated


# --- what other processes wrote: heartbeats, files of a run, the turn at a server --------------------------------------------

@pytest.fixture
def dates(monkeypatch, computer):
    """The two clocks of :mod:`gpuwm.clocks`, set by the test."""
    monkeypatch.setattr(clocks, "time", SimpleNamespace(monotonic=computer, time=lambda: computer.date().timestamp()))
    return lambda: computer.date().timestamp()


def test_nothing_is_old_at_first_sight(computer, dates):
    unrenewed, renewed = clocks.Unrenewed(confirm=45.0), dates()
    computer.off = timedelta(hours=1)
    assert unrenewed.seconds(renewed, renewed) == 0.0
    computer.seconds += 15.0
    renewed = dates()                                       # renewed as always: the new date, and new
    assert unrenewed.seconds(renewed, renewed) == 0.0
    for _ in range(3):
        computer.seconds += 15.0
        age = unrenewed.seconds(renewed, renewed)
    assert age == pytest.approx(45.0)
    computer.off += timedelta(hours=1)                      # seen unrenewed long enough: now its date is believed
    assert unrenewed.seconds(renewed, renewed) == pytest.approx(3645.0)


def test_what_a_dead_process_left_grows_old_though_the_clock_was_set_back(computer, dates):
    unrenewed, renewed = clocks.Unrenewed(confirm=45.0), dates()
    computer.off = timedelta(hours=-1)
    for _ in range(11):
        age = unrenewed.seconds(renewed, renewed)
        computer.seconds += 15.0
    assert age == 150.0


@pytest.mark.parametrize("jump", JUMPS, ids=str)
def test_a_file_written_since_is_never_taken_for_an_older_one(computer, dates, jump):
    began = clocks.Began()
    computer.seconds += 60.0
    before = dates()
    computer.off = jump
    computer.seconds += 60.0
    assert before >= began.since() and dates() >= began.since()
    assert began.counted_on() == began.date + 120.0
    assert (NOON - timedelta(days=500)).timestamp() < began.since()


def _head(tmp_path):
    stream = boundary_stream.stream_dir(tmp_path)
    (stream / boundary_stream.SEGMENTS_DIRNAME).mkdir(parents=True)
    head = {"schema": boundary_stream.HEAD_SCHEMA, "basis": {"cache": {"directory": "prepared-cache", "lbc": {
                "schedule": [[0, 3600], [3600, 7200]], "fields": ["u"], "spec_bdy_width": 5, "spec_zone": 1, "relax_zone": 4}}},
            "created_utc": "2026-12-30T12:00:00Z", "decision": {}}
    head["head_sha256"] = boundary_stream.head_sha256(head)
    (stream / boundary_stream.HEAD_NAME).write_text(json.dumps(head), encoding="utf-8")
    return stream / boundary_stream.PRODUCER_NAME, head


@pytest.mark.parametrize("jump", JUMPS, ids=str)
def test_a_forecast_at_a_seam_waits_on_while_its_preparation_beats(tmp_path, computer, dates, monkeypatch, jump):
    """THE BREAKAGE: the clock was set forward by an hour, and the beat before it said "silent for 3600 s"."""
    beat, head = _head(tmp_path)
    monkeypatch.setattr(boundary_stream.time, "time", dates)
    intervals = boundary_stream.StreamedIntervals(tmp_path, head=head, clock=computer)

    def look():
        beat.write_text(json.dumps({"pid": -1, "host": "elsewhere", "updated_epoch": written, "times_built": 1}), encoding="utf-8")
        intervals._producer_verdict(1)

    written = dates()
    look()
    computer.off = jump
    for second in range(300):
        if second % 15 == 14:
            written = dates()
        computer.seconds += 1.0
        look()
    with pytest.raises(boundary_stream.BoundaryProducerSilent, match="silent for 12[0-9] s"):
        for _ in range(125):                                # and one that really ended is still found
            computer.seconds += 1.0
            look()


def test_a_request_does_not_wait_for_a_date_that_was_set_back(tmp_path, monkeypatch):
    state, now, slept = tmp_path / "state", [1_000_000_000], []
    monkeypatch.setattr(nomads_governor, "state_path", lambda: state)
    monkeypatch.setattr(nomads_governor, "_now_ms", lambda: now[0])
    nomads_governor.write_state(state, now[0] + 3_600_000, now[0] + 3_600_000 + 60_000)     # an hour ahead, on hold a minute

    def sleep(seconds):
        slept.append(seconds)
        now[0] += int(seconds * 1000) + 1

    nomads_governor.pace(f"https://{nomads_governor.NOMADS_HOST}/x", sleeper=sleep)
    assert sum(slept) == pytest.approx(60.0, abs=1.0)


def test_a_hold_at_an_archive_is_never_longer_than_it_was(tmp_path, monkeypatch, computer, dates):
    monkeypatch.setattr(cf_archive_fetch, "_state_root", lambda: tmp_path)
    cf_archive_fetch.mark_cooldown("archive", 120.0, 429, dates)
    computer.off = timedelta(hours=-1)
    assert cf_archive_fetch.cooldown_left("archive", dates) == pytest.approx(120.0)


def test_what_a_run_of_a_roster_wrote_is_found_after_the_clock_was_set_back(tmp_path, computer, dates, monkeypatch):
    from gpuwm.ensemble import roster_door

    monkeypatch.setattr(roster_door, "_BEGAN", {})
    row = {"outdir": str(tmp_path), "log": "one.log", "started": None}

    def written(name):
        path = tmp_path / name
        path.write_text("{}", encoding="utf-8")
        os.utime(path, (dates(), dates()))
        computer.seconds += 60.0
        return path

    written("earlier.json")
    roster_door._BEGAN["one.log"] = clocks.Began()
    row["started"] = roster_door._BEGAN["one.log"].date
    first = written("first.json")
    computer.off = timedelta(seconds=-30)
    second = written("second.json")
    assert set(roster_door._of_this_launch(row, "*.json")) == {first, second}
