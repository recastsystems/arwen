"""A lake server that opens no connection costs a start two short tries, then the stand-in is asked.

Breakage it prevents: opening a connection had the 30 s of an answer and its pauses of 5, 20 and 60 s.  GLERL's server took no
connections on 28 Dec 2026, and every start of a Great Lakes domain waited 65 to 74 s for it, 205 s at worst.
"""
import json
import http.server
import socket
import sys
import threading
import time
from types import SimpleNamespace
from urllib.error import URLError

import numpy as np
import pytest

import gpuwm.ingest.lake_state as obs
from test_lake_state_refusals import OLD, key, net   # noqa: F401  (net is the fixture)

LIMITS = dict(open_within_s=.4, tries=2, pause_s=.1, down_for_s=300)
SAID = 'connection not opened within 0.4 s'


@pytest.fixture(autouse=True)
def limits(monkeypatch):
    monkeypatch.setattr(obs, '_connection', lambda: LIMITS)


@pytest.fixture
def full():
    """A local address that accepts nothing: its queue is full, so a further connection is never answered."""
    if not sys.platform.startswith('linux'):
        pytest.skip('a full queue refuses a connection here')
    listening = socket.create_server(('127.0.0.1', 0), backlog=0)
    waiting = [socket.socket() for _ in range(4)]
    for s in waiting:
        s.setblocking(False); s.connect_ex(listening.getsockname())
    yield f'http://127.0.0.1:{listening.getsockname()[1]}'
    for s in (*waiting, listening):
        s.close()


@pytest.fixture
def mute():
    """An address that takes a connection and never says a word: no TLS, no answer."""
    listening = socket.create_server(('127.0.0.1', 0))
    yield f'127.0.0.1:{listening.getsockname()[1]}'
    listening.close()


@pytest.fixture
def served():
    """A server that answers after ``delay`` seconds with ``answers`` in turn (a status), then with the file."""
    class Handler(http.server.BaseHTTPRequestHandler):
        delay, answers, asked = 0., [], []
        def do_GET(self):
            Handler.asked.append(self.path); time.sleep(self.delay)
            status = Handler.answers.pop(0) if Handler.answers else 200
            self.send_response(status); self.end_headers(); self.wfile.write(b'CDF whole')
        def log_message(self, *args):
            pass
    Handler.answers, Handler.asked = [], []
    running = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    Handler.port = running.server_port; Handler.url = f'http://127.0.0.1:{running.server_port}'
    yield Handler
    running.shutdown(); running.server_close()


@pytest.fixture
def pauses(monkeypatch):
    waited = []
    monkeypatch.setattr(obs, 'time', SimpleNamespace(monotonic=time.monotonic, sleep=waited.append))
    return waited


def fetch(url, folder, **how):
    attempts, began = [], time.monotonic()
    outcome = obs._fetch_with_retries(url+'/day.nc', folder/'day.nc', 't', attempts, **how)
    return outcome, [a['outcome'] for a in attempts], time.monotonic()-began


def test_the_limits_are_in_the_source_table(monkeypatch):
    monkeypatch.undo()
    assert obs._connection() == dict(open_within_s=8, tries=2, pause_s=2, down_for_s=300)


@pytest.mark.parametrize('tries, said', [(None, SAID+', twice'), (2, SAID+', twice'), (1, SAID)])
def test_a_server_that_takes_no_connection_is_given_up_after_two_short_tries(full, tmp_path, pauses, tries, said):
    outcome, told, seconds = fetch(full, tmp_path, tries=tries)
    assert (outcome, told) == ('unreachable', [said]) and pauses == ([] if tries == 1 else [LIMITS['pause_s']])
    assert .35 < seconds < 2 and list(tmp_path.iterdir()) == []


def test_tls_that_never_comes_about_is_no_connection_either(mute, tmp_path):
    outcome, told, seconds = fetch('https://'+mute, tmp_path)
    assert (outcome, told) == ('unreachable', [SAID+', twice']) and .8 < seconds < 3


def test_an_open_connection_has_the_time_of_an_answer_and_all_retries(mute, served, tmp_path, monkeypatch, pauses):
    served.delay = 1.
    assert fetch(served.url, tmp_path)[:2] == ('fetched', ['fetched'])   # longer than a connection may take
    real, given = obs.urlopen, []
    def urlopen(request, timeout=None):
        given.append(timeout)
        return real(request, timeout=.7)
    monkeypatch.setattr(obs, 'urlopen', urlopen)
    outcome, told, seconds = fetch('http://'+mute, tmp_path)
    assert outcome == 'down' and len(told) == 4 and all('timed out' in t for t in told) and seconds > 2.7
    assert given == [30]*4 and pauses == list(obs.FETCH_RETRY_DELAYS)


def test_a_busy_server_is_asked_as_before(served, tmp_path, pauses):
    served.answers = [429, 503, 502]
    assert fetch(served.url, tmp_path)[:2] == ('fetched', ['HTTP 429', 'HTTP 503', 'HTTP 502', 'fetched'])
    assert pauses == list(obs.FETCH_RETRY_DELAYS)


def test_a_connection_that_opens_the_second_time_gives_the_file(served, tmp_path, monkeypatch, pauses):
    real, failed = obs.urlopen, []
    def urlopen(request, timeout=None):
        if not failed:
            failed.append(1)
            raise URLError(obs._NotOpened('timed out'))
        return real(request, timeout=timeout)
    monkeypatch.setattr(obs, 'urlopen', urlopen)
    assert fetch(served.url, tmp_path)[:2] == ('fetched', [SAID, 'fetched']) and pauses == [LIMITS['pause_s']]


def test_an_address_that_hangs_leaves_time_for_the_servers_next_one(full, served, tmp_path, monkeypatch):
    real = socket.getaddrinfo
    def getaddrinfo(host, port, *args, **kw):
        if host != 'lakes.test':
            return real(host, port, *args, **kw)
        return [real('127.0.0.1', p, type=socket.SOCK_STREAM)[0] for p in (int(full.rsplit(':', 1)[1]), served.port)]
    monkeypatch.setattr(socket, 'getaddrinfo', getaddrinfo)
    monkeypatch.setenv('no_proxy', '*')
    outcome, told, seconds = fetch('http://lakes.test', tmp_path)
    assert (outcome, told) == ('fetched', ['fetched']) and .15 < seconds < .4


def test_a_proxy_is_used_as_before(served, tmp_path, monkeypatch):
    monkeypatch.setenv('http_proxy', served.url); monkeypatch.delenv('no_proxy', raising=False)
    monkeypatch.delenv('NO_PROXY', raising=False)
    obs._opener.cache_clear()
    try:
        assert fetch('http://lakes.test', tmp_path)[0] == 'fetched' and served.asked == ['http://lakes.test/day.nc']
    finally:
        monkeypatch.undo(); obs._opener.cache_clear()


@pytest.fixture
def glerl_hangs(net, full, monkeypatch, tmp_path):
    """The start's servers, GLERL's at the address that accepts nothing; ``tried`` counts the connections asked of it."""
    monkeypatch.setattr(obs, '_connection', lambda: LIMITS)
    monkeypatch.setenv('GPUWM_LAKE_STATE_CACHE', str(tmp_path/'cache'))
    net.held = {key(b, OLD) for b in ('leofs', 'loofs', 'lmhofs', 'lsofs')}
    rows = json.loads(json.dumps(net.rows()).replace(net.base+'/erddap', full+'/erddap'))
    monkeypatch.setattr(obs, 'source_rows', lambda path=None: rows)
    through, net.tried = obs.urlopen, []
    def urlopen(request, timeout=None):
        if full in (request if isinstance(request, str) else request.full_url):
            net.tried.append(request)
        return through(request, timeout=timeout)
    monkeypatch.setattr(obs, 'urlopen', urlopen)
    return net


@obs.skips_analysis_on_resume
def start(domains):
    """The lake part of a start with so many domains, each with a cell in Erie and one in Superior."""
    return [obs.load_state('auto', OLD, np.array([42.2, 47.5]), np.array([-81.0, -87.5])) for _ in range(domains)]


def test_the_stand_in_is_asked_at_once_and_the_next_start_asks_again(glerl_hangs, tmp_path):
    for _ in range(2):
        glerl_hangs.tried.clear()
        began = time.monotonic()
        (values, receipt), = start(1)
        assert time.monotonic()-began < 3 and len(glerl_hangs.tried) == 4   # two fields, two tries each, at every start
        assert receipt['source'] == 'nos-great-lakes' and 'water_temperature' in values
        assert SAID+', twice' in json.dumps(receipt) and SAID+', twice' in obs.describe(receipt)
        assert not list((tmp_path/'cache').glob('*.refused.json'))   # being down is never written down


def test_the_other_domains_of_a_start_do_not_wait_for_it_again(glerl_hangs, monkeypatch):
    given = start(3)
    assert len(glerl_hangs.tried) == 4 and [r['source'] for _, r in given] == ['nos-great-lakes']*3
    assert 'opened no connection earlier in this start' in json.dumps(given[2][1])
    glerl_hangs.tried.clear()
    monkeypatch.setattr(obs, '_connection', lambda: dict(LIMITS, down_for_s=0))   # a nest born later asks for itself
    start(2)
    assert len(glerl_hangs.tried) == 8


def test_a_start_without_the_network_does_not_wait(pauses, monkeypatch, tmp_path):
    """Breakage it prevents: with GPUWM_OFFLINE=1 every slab of a Great Lakes domain slept 5, 20 and 60 s before it took the forcing's
    lakes, though no server had been asked."""
    from gpuwm import offline
    import http.client
    monkeypatch.setattr(http.client.HTTPConnection, 'connect', http.client.HTTPConnection.connect)
    monkeypatch.setenv(offline.ENV, '1'); offline.install()
    attempts = []
    assert obs._fetch_with_retries('https://example.invalid/day.nc', tmp_path/'day.nc', 'now', attempts) == 'unreachable'
    assert pauses == [] and len(attempts) == 1 and 'GPUWM_OFFLINE is set' in attempts[0]['outcome']
