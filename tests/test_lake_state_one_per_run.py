"""An ensemble starts from one lake analysis: the first member's answer is every member's.

Breakage it prevents: each member asked the server for itself (ten members, ten downloads), so a day posted while the
members started, or a server that answered one member and not the next, gave one ensemble two lake states.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import sys
import threading

import pytest

import gpuwm.ingest.lake_state as obs

START = datetime(2026, 12, 22, 21, tzinfo=timezone.utc)
ROW = dict(id='lakes', research_only=False, licence='free', licence_url='', citation='', max_age_hours=72,
           analysis_hour=12)
FIELD = dict(name='water_temperature', url='https://example.invalid/{ymd}.nc')


class Server:
    """Answers by day; ``served`` may change between two requests, as a posting does."""

    def __init__(self, monkeypatch, *served, down=False):
        self.served, self.down, self.asked, self.lock = set(served), down, [], threading.Lock()
        self.after = None
        monkeypatch.setattr(obs, '_fetch_with_retries', self.fetch)

    def fetch(self, url, path, when, attempts, *, html_404_is_missing=False, tries=None):
        day = url.rsplit('/', 1)[1][:8]
        with self.lock:
            self.asked.append(day)
            outcome = 'down' if self.down else 'fetched' if day in self.served else 'missing'
        attempts.append(dict(time=when, outcome=outcome if outcome == 'fetched' else 'HTTP 404'))
        if outcome == 'fetched':
            path.write_text(day)
        if self.after:
            self.after()
        return outcome


def member(cache, start=START):
    attempts = []
    path, url = obs.acquire_field(ROW, FIELD, start, {}, cache, attempts)
    return path.read_text(), url, attempts


def test_a_day_posted_while_the_members_start_reaches_none_of_them(monkeypatch, tmp_path):
    server = Server(monkeypatch, '20261221')
    server.after = lambda: server.served.add('20261222')   # posted right after the first member was told "no such day"
    (tmp_path / 'cache').mkdir()
    # as it was: the second member gets the other day
    assert [member(tmp_path / 'cache')[0] for _ in range(2)] == ['20261221', '20261222']
    server.served, server.asked = {'20261221'}, []
    (tmp_path / 'other').mkdir()
    with obs.one_analysis_for(tmp_path / 'run'), ThreadPoolExecutor(10) as pool:
        days = list(pool.map(lambda _: member(tmp_path / 'other'), range(10)))
    assert {day for day, _, _ in days} == {'20261221'} and len({url for _, url, _ in days}) == 1
    assert server.asked == ['20261222', '20261221']        # one member asked, for all ten
    # each receipt still says that the newer day was not served, and that this member read the shared file
    assert all([a['outcome'] for a in attempts][:-1] == ['HTTP 404'] for _, _, attempts in days)
    assert sorted(attempts[-1]['outcome'] for _, _, attempts in days) == ['cached'] * 9 + ['fetched']
    assert obs.RUN_ENV not in os.environ


def test_a_server_that_was_down_for_the_first_member_is_down_for_all(monkeypatch, tmp_path):
    server = Server(monkeypatch, '20261222', down=True)
    with obs.one_analysis_for(tmp_path / 'run'):
        with pytest.raises(obs.LakeAnalysisUnavailable) as first:
            member(tmp_path)
        server.down = False
        attempts = []
        with pytest.raises(obs.LakeAnalysisUnavailable) as second:
            obs.acquire_field(ROW, FIELD, START, {}, tmp_path, attempts)
    assert str(first.value) == str(second.value) and attempts and server.asked == ['20261222']
    assert member(tmp_path)[0] == '20261222'               # another run asks anew


def test_a_member_of_an_earlier_cycle_shares_the_day_and_one_it_is_too_old_for_asks_for_itself(monkeypatch, tmp_path):
    server = Server(monkeypatch, '20261220')
    with obs.one_analysis_for(tmp_path / 'run'):
        assert member(tmp_path, START - timedelta(hours=6))[0] == '20261220'   # 15Z start, same newest day
        assert member(tmp_path)[0] == '20261220'
        assert server.asked == ['20261222', '20261221', '20261220']
        monkeypatch.setitem(ROW, 'max_age_hours', 36)      # now that day is too old for this member
        with pytest.raises(obs.LakeAnalysisUnavailable):
            member(tmp_path)
        monkeypatch.setitem(ROW, 'max_age_hours', 72)
        assert member(tmp_path)[0] == '20261220'           # and the run's answer stands


def test_a_run_that_goes_on_on_another_machine_fetches_the_same_day(monkeypatch, tmp_path):
    server = Server(monkeypatch, '20261221')
    for name in ('one', 'two', 'three'):
        (tmp_path / name).mkdir()
    with obs.one_analysis_for(tmp_path / 'run'):
        member(tmp_path / 'one')
        server.served.add('20261222')
        server.asked.clear()
        assert member(tmp_path / 'two')[0] == '20261221' and server.asked == ['20261221']
        server.served.discard('20261221')                  # no longer served anywhere: the newest there is
        assert member(tmp_path / 'three')[0] == '20261222'


def test_a_half_written_answer_is_asked_again(monkeypatch, tmp_path):
    Server(monkeypatch, '20261222')
    with obs.one_analysis_for(tmp_path / 'run'):
        member(tmp_path)
        note, = (tmp_path / 'run').glob('*.json')
        whole = note.read_text()
        note.write_text(whole[:20])
        assert member(tmp_path)[0] == '20261222' and json.loads(note.read_text())['url'] == json.loads(whole)['url']


def test_an_outer_runs_folder_stays(monkeypatch, tmp_path):
    monkeypatch.setenv(obs.RUN_ENV, str(tmp_path / 'roster'))
    with obs.one_analysis_for(tmp_path / 'card-1'):
        assert os.environ[obs.RUN_ENV] == str(tmp_path / 'roster')
    assert os.environ[obs.RUN_ENV] == str(tmp_path / 'roster')


def test_one_process_per_card_shares_the_answer_too(tmp_path):
    """Real processes and the real download code, from a folder that is posted to between them."""
    served, cache = tmp_path / 'served', tmp_path / 'cache'
    served.mkdir(); cache.mkdir()
    (served / '20261221.nc').write_bytes(b'CDF older day')
    code = ("import sys, json; from datetime import datetime, timezone; from pathlib import Path\n"
            "import gpuwm.ingest.lake_state as obs\n"
            f"row = {ROW!r}; field = dict(name='water_temperature', url={served.as_uri()!r} + '/{{ymd}}.nc')\n"
            "p, u = obs.acquire_field(row, field, datetime(2026, 12, 22, 21, tzinfo=timezone.utc), {}, Path(sys.argv[1]))\n"
            "print(u.rsplit('/', 1)[1])\n").replace('{{', '{').replace('}}', '}')
    env = {**os.environ, obs.RUN_ENV: str(tmp_path / 'run')}
    first = [subprocess.Popen([sys.executable, '-c', code, str(cache)], env=env, stdout=subprocess.PIPE, text=True)
             for _ in range(3)]
    assert {p.communicate(timeout=120)[0].strip() for p in first} == {'20261221.nc'}
    (served / '20261222.nc').write_bytes(b'CDF newer day')
    late = subprocess.run([sys.executable, '-c', code, str(cache)], env=env, capture_output=True, text=True, timeout=120)
    assert late.stdout.strip() == '20261221.nc', late.stderr
    env.pop(obs.RUN_ENV)
    alone = subprocess.run([sys.executable, '-c', code, str(cache)], env=env, capture_output=True, text=True, timeout=120)
    assert alone.stdout.strip() == '20261222.nc', alone.stderr
