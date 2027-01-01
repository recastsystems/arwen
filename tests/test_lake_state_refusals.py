"""A lake analysis the server has refused for good is not asked for again by the next start.

Breakage it prevents: a start of 20 May 2024 asked NOAA's lake-model store for eight times of day, one after another, 5 to
19 s with the card waiting, and every further start of the same case asked them all again (28 Dec 2026).
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import random
import subprocess
import sys
import threading
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
import pytest

import gpuwm.ingest.lake_state as obs

OLD = datetime(2024, 5, 20, 18, tzinfo=timezone.utc)
NOW = datetime(2026, 12, 28, 15, tzinfo=timezone.utc)
RECENT = datetime(2026, 12, 28, 13, tzinfo=timezone.utc)
SUPERIOR, ERIE = (np.array([47.5]), np.array([-87.5])), (np.array([42.2]), np.array([-81.0]))
GAP = 'Error {{\n    code=404;\n    message="Not Found: Your query produced no matching results. Query error: Start is {}=2026-12-27";\n}}\n'


def key(basin, stamp):
    return f'{basin}/netcdf/{stamp:%Y/%m/%d}/{basin}.t{stamp:%H}z.{stamp:%Y%m%d}.regulargrid.n006.nc'


class Net:
    """GLERL's ERDDAP and NOAA's store on one local port: ``held`` are the store's files, ``answers`` the exceptions."""

    def __init__(self):
        self.held, self.asked, self.answers, self.erddap, self.lock = set(), [], {}, 'less than the axis minimum', threading.Lock()
        net = self

        class Handler(BaseHTTPRequestHandler):
            def answer(self, code, body=b''):
                self.send_response(code); self.send_header('Content-Length', str(len(body))); self.end_headers()
                if self.command != 'HEAD':
                    self.wfile.write(body)

            def do_GET(self):
                path = unquote(self.path)
                kind = 'LIST' if 'list-type' in path else self.command
                with net.lock:
                    net.asked.append((kind, path.lstrip('/')))
                special = next((a for part, a in net.answers.items() if part in (kind, *path.split('/')) or part in path), None)
                if special is not None:
                    return self.answer(*special)
                if kind == 'LIST':
                    query = {k: v[0] for k, v in parse_qs(urlsplit(self.path).query).items()}
                    first = min((k for k in net.held if k > query['start-after'] and k.startswith(query['prefix'])), default=None)
                    inside = f'<KeyCount>1</KeyCount><Contents><Key>{first}</Key></Contents>' if first else '<KeyCount>0</KeyCount>'
                    return self.answer(200, f'<?xml version="1.0"?>\n<ListBucketResult>{inside}</ListBucketResult>'.encode())
                if path.startswith('/erddap'):
                    return self.answer(404, GAP.format(net.erddap).encode())
                if path.lstrip('/') in net.held:
                    return self.answer(200, b'CDF ' + path.encode())
                self.answer(404, f'<Error><Code>NoSuchKey</Code><Key>{path}</Key></Error>'.encode())
            do_HEAD = do_GET

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.base = f'http://127.0.0.1:{self.server.server_port}'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def rows(self):
        """The shipped table with all its servers on this port."""
        text = json.dumps(list(ROWS.values()))
        for host in ('noaa-nos-ofs-pds.s3.amazonaws.com', 'apps.glerl.noaa.gov', 'coastwatch.noaa.gov', 'www.star.nesdis.noaa.gov'):
            text = text.replace(f'https://{host}', self.base)
        return {row['id']: row for row in json.loads(text)}

    def of(self, *kinds):
        return [path for kind, path in self.asked if kind in kinds]


ROWS = obs.source_rows()


@pytest.fixture
def net(monkeypatch, tmp_path):
    net = Net()
    monkeypatch.setattr(obs, 'source_rows', lambda path=None: net.rows())
    monkeypatch.setattr(obs, '_now', lambda: net.now)
    monkeypatch.setattr(obs, 'FETCH_RETRY_DELAYS', (0., 0., 0.))
    monkeypatch.setattr(obs, 'decode_field', lambda path, row, field, when, lat, lon: (
        np.full(lat.shape, 280.), dict(field=field['name'], file=path.read_bytes().decode(), age_hours=6., covered_targets=lat.size,
                                       valid_time=when.isoformat())))
    monkeypatch.delenv(obs.COPY_ROOT_ENV, raising=False)
    monkeypatch.delenv(obs.RUN_ENV, raising=False)
    net.now = NOW
    yield net
    net.server.shutdown()
    net.server.server_close()


def tile(net, basin='lsofs'):
    row = next(t for t in obs.tile_rows(net.rows()['nos-great-lakes']) if t['field'][0]['dataset'] == basin)
    return row, row['field'][0]


def ask(net, start, cache, *, rule=True):
    """One field's request: the file's words, or None, and what the receipt gets."""
    row, field = tile(net)
    if not rule:
        field = {k: v for k, v in field.items() if k != 'refusal'}
    cache.mkdir(exist_ok=True)
    attempts, net.asked = [], []
    try:
        path, url = obs.acquire_field(row, field, start, {}, cache, attempts)
    except obs.LakeAnalysisUnavailable as error:
        return None, attempts, str(error)
    return (path.read_bytes(), path.name, url), attempts, ''


def test_the_second_start_of_an_old_case_asks_nobody(net, tmp_path):
    values, first = obs.load_state('auto', OLD, *SUPERIOR, cache=tmp_path)
    assert not values and first['status'] == 'forcing_fallback'
    # GLSEA's two fields and the store: one answer each and the store's listing, not eight times of day
    assert len(net.of('GET')) == 3 and len(net.of('LIST')) == 1 and net.of('HEAD') == []
    net.asked = []
    values, second = obs.load_state('auto', OLD, *SUPERIOR, cache=tmp_path)
    assert not values and second['status'] == 'forcing_fallback' and net.asked == []
    # the receipt still names every refused time and its answer, and says that it was remembered and since when
    assert set(first) == set(second)
    for name, attempts in second['fetch_attempts'].items():
        assert [(a['time'], a['outcome']) for a in attempts] == [(a['time'], a['outcome']) for a in first['fetch_attempts'][name]]
        assert all(a['remembered'] == '2026-12-28T15:00:00+00:00' and a['said'] for a in attempts)
        assert not any('remembered' in a for a in first['fetch_attempts'][name])
    line = obs.describe(second)
    assert 'lsofs.t18z' not in line and '2024-05-20T18:00:00Z HTTP 404 (remembered; asked 2026-12-28T15:00Z)' in line
    assert 'remembered' not in obs.describe(first)


def test_one_listing_settles_a_start_before_everything_the_store_holds(net, tmp_path):
    net.held = {key('lsofs', datetime(2026, 3, 2, h)) for h in (0, 6, 12, 18)}
    got, attempts, said = ask(net, OLD, tmp_path)
    assert got is None and [k for k, _ in net.asked] == ['GET', 'LIST']
    assert [a['time'][:13] for a in attempts] == [
        '2024-05-20T18', '2024-05-20T12', '2024-05-20T06', '2024-05-20T00', '2024-05-19T18', '2024-05-19T12',
        '2024-05-19T06', '2024-05-19T00', '2024-05-18T18']
    assert "2024-05-19T06:00:00Z not in the server's listing" in said
    assert 'the first file held after lsofs/netcdf/2024/05/18/ is lsofs/netcdf/2026/03/02/' in attempts[1]['said']
    assert len(list(tmp_path.glob('*.refused.json'))) == 9


def test_what_erddap_says_of_its_first_day_settles_the_days_before(net, tmp_path):
    row = net.rows()['glsea']
    field = next(f for f in row['field'] if f['name'] == 'ice_fraction')
    for words, requests in (('less than the axis minimum', 1), ('greater than the axis maximum', 2)):
        net.erddap, net.asked = words, []
        cache = tmp_path/words[:4]
        cache.mkdir()
        with pytest.raises(obs.LakeAnalysisUnavailable, match='2024-05-20T12:00:00Z HTTP 404, 2024-05-19T12:00:00Z HTTP 404'):
            obs.acquire_field(row, field, OLD, dict(south=1, north=2, west=3, east=4), cache)
        assert len(net.asked) == requests


@pytest.mark.parametrize('start, now', [(OLD, NOW), (RECENT, NOW)])
def test_whatever_is_served_the_same_file_wins_as_when_each_day_is_asked_in_turn(net, tmp_path, start, now):
    row, _ = tile(net)
    stamps = obs.analysis_stamps(row, start)
    draw = random.Random(7)
    cases = [set(), set(stamps), {stamps[0]}, {stamps[1]}, {stamps[-1]}] + [
        set(draw.sample(stamps, draw.randrange(1, 5))) for _ in range(25)]
    for number, served in enumerate(cases):
        other = {key('lsofs', s).replace('regulargrid', 'fields') for s in stamps} if number % 2 else set()
        net.held = {key('lsofs', s) for s in served} | other
        new, new_attempts, _ = ask(net, start, tmp_path/f'new{number}')
        requests = list(net.asked)
        old, old_attempts, _ = ask(net, start, tmp_path/f'old{number}', rule=False)
        assert new == old, served
        assert [a['time'] for a in new_attempts] == [a['time'] for a in old_attempts]
        again, again_attempts, _ = ask(net, start, tmp_path/f'new{number}')   # from the cache and the memory
        assert again == old and again_attempts[-1]['time'] == old_attempts[-1]['time']
        if stamps[0] in served:
            assert requests == [('GET', key('lsofs', stamps[0]))]


def test_a_start_of_today_asks_just_as_before(net, tmp_path):
    net.held = {key('lsofs', RECENT.replace(hour=6))}                      # 12Z is not posted yet
    got, _, _ = ask(net, RECENT, tmp_path)
    assert got and net.asked == [('GET', key('lsofs', RECENT.replace(hour=h))) for h in (12, 6)]
    assert list(tmp_path.glob('*.refused.json')) == []                     # it may be posted any minute
    net.held.add(key('lsofs', RECENT.replace(hour=12)))
    assert ask(net, RECENT, tmp_path)[0][2].endswith('lsofs.t12z.20261228.regulargrid.n006.nc')


def test_times_that_must_be_asked_are_asked_together(net, tmp_path, monkeypatch):
    """Two refusals of a recent day: the seven before are asked with HEAD at once, and only the newest there is is read."""
    net.held = {key('lsofs', RECENT.replace(day=27, hour=0)), key('lsofs', RECENT.replace(day=26, hour=18))}
    together, most = threading.Barrier(2, timeout=5), []
    real = obs.urlopen
    def urlopen(request, timeout=None):
        if not isinstance(request, str) and request.get_method() == 'HEAD':
            most.append(together.wait() is not None)                       # passes only when two are under way
        return real(request, timeout=timeout)
    monkeypatch.setattr(obs, 'urlopen', urlopen)
    got, attempts, _ = ask(net, RECENT, tmp_path)
    assert got[2].endswith('lsofs.t00z.20261227.regulargrid.n006.nc') and len(most) in (6, 7)
    assert [k for k, _ in net.asked].count('GET') == 3 and [k for k, _ in net.asked].count('LIST') == 1
    assert [a['outcome'] for a in attempts][-1] == 'fetched' and all(a['outcome'] == 'HTTP 404' for a in attempts[:-1])


@pytest.mark.parametrize('answer', [(503, b''), (429, b''), (500, b'NoSuchKey'), (403, b'<Code>AccessDenied</Code>'),
                                    (404, b'<!DOCTYPE html><html>NoSuchKey? gone too deep</html>'), (404, b''),
                                    (404, b'<Error><Code>NoSuchBucket</Code></Error>'), (200, b'not a data file')])
def test_only_the_servers_own_no_such_day_is_kept(net, tmp_path, answer):
    net.answers = {'lsofs': answer}
    assert ask(net, OLD, tmp_path)[0] is None and list(tmp_path.glob('*.refused.json')) == []
    net.answers, net.held = {}, {key('lsofs', OLD)}
    assert ask(net, OLD, tmp_path)[0][2].endswith(key('lsofs', OLD))       # and the next start gets its file


def test_a_server_that_cannot_be_reached_is_not_kept(net, tmp_path, monkeypatch):
    import socket
    from urllib.error import URLError
    for error in (URLError(socket.gaierror(-3, 'name')), URLError(TimeoutError('timed out')), URLError(ConnectionRefusedError(111, 'no'))):
        def urlopen(*args, **kw):
            raise error
        with monkeypatch.context() as down:
            down.setattr(obs, 'urlopen', urlopen)
            assert ask(net, OLD, tmp_path)[0] is None
        assert list(tmp_path.glob('*.refused.json')) == []


@pytest.mark.parametrize('answer', [(503, b''), (200, b'<html>a portal</html>'), (404, b''), (200, b'<ListBucketResult>')])
def test_a_listing_that_fails_decides_nothing(net, tmp_path, answer):
    net.answers, net.held = {'LIST': answer}, {key('lsofs', OLD - timedelta(hours=30))}
    assert ask(net, OLD, tmp_path)[0][2].endswith(key('lsofs', OLD - timedelta(hours=30)))
    net.answers = {'LIST': answer, 'HEAD': (503, b'')}                     # HEAD fails too: each day in its turn
    assert ask(net, OLD, tmp_path/'none')[0][2].endswith(key('lsofs', OLD - timedelta(hours=30)))


def test_a_refusal_expires_and_a_day_posted_late_is_found(net, tmp_path):
    assert ask(net, OLD, tmp_path)[0] is None
    net.held, net.now = {key('lsofs', OLD)}, NOW + timedelta(days=29)
    assert ask(net, OLD, tmp_path)[0] is None and net.asked == []
    net.now = NOW + timedelta(days=30)
    assert ask(net, OLD, tmp_path)[0][2].endswith(key('lsofs', OLD))


def test_a_note_from_a_clock_ahead_of_this_one_is_not_believed(net, tmp_path):
    net.now = NOW + timedelta(days=400)
    ask(net, OLD, tmp_path)
    net.now, net.held = NOW, {key('lsofs', OLD)}
    assert ask(net, OLD, tmp_path)[0] is not None


def test_the_file_in_the_cache_comes_before_a_refusal(net, tmp_path):
    ask(net, OLD, tmp_path)
    note = next(p for p in tmp_path.glob('*.refused.json') if json.loads(p.read_text())['url'].endswith(key('lsofs', OLD)))
    note.with_name(note.name.replace('.refused.json', '.nc')).write_bytes(b'CDF by hand')
    assert ask(net, OLD, tmp_path)[0][0] == b'CDF by hand' and net.asked == []


@pytest.mark.parametrize('broken', ['', '{', 'null', '[]', '{"asked": 5}', '{"asked": "never"}', b'\xff\xfe\x00', '9' * 5000,
                                    '{"asked": "9999-12-31T23:59:59Z", "url": "x"}', '{"asked": "2026-12-28", "url": "x"}', 'folder'])
def test_a_broken_note_never_stops_a_start(net, tmp_path, broken):
    ask(net, OLD, tmp_path)
    notes = sorted(tmp_path.glob('*.refused.json'))
    for note in notes:
        if broken == 'folder':
            note.unlink(); note.mkdir()
        else:
            note.write_bytes(broken if isinstance(broken, bytes) else broken.replace('"x"', json.dumps(json.loads(note.read_text())['url'])).encode())
    got, attempts, _ = ask(net, OLD, tmp_path)
    assert got is None and net.asked and not any('remembered' in a for a in attempts)
    net.held = {key('lsofs', OLD - timedelta(hours=6))}
    if broken != 'folder':                                                 # replaced by a good one
        assert all(json.loads(n.read_text())['asked'] == NOW.isoformat() for n in notes) and len(notes) == 9
    assert not list(tmp_path.glob('*.part'))


def test_a_cache_that_cannot_be_written_only_means_asking_again(net, tmp_path, monkeypatch):
    def full(*args):
        raise OSError(28, 'No space left on device')
    monkeypatch.setattr(obs, 'replace_file_with_retry', full)
    for _ in range(2):
        assert ask(net, OLD, tmp_path)[0] is None and len(net.asked) == 2
    assert not list(tmp_path.glob('*.part')) and not list(tmp_path.glob('*.refused.json'))


def test_every_member_of_an_ensemble_gets_the_one_answer(net, tmp_path):
    row, field = tile(net)
    def member(_):
        attempts = []
        with pytest.raises(obs.LakeAnalysisUnavailable) as told:
            obs.acquire_field(row, field, OLD, {}, tmp_path, attempts)
        return str(told.value), json.dumps(attempts)
    for run, requests in (('one', 2), ('two', 0)):
        net.asked = []
        with obs.one_analysis_for(tmp_path/run), ThreadPoolExecutor(10) as pool:
            assert len(set(pool.map(member, range(10)))) == 1
        assert len(net.asked) == requests


def test_a_member_reads_the_day_the_run_settled_on(net, tmp_path):
    net.held = {key('lsofs', OLD - timedelta(hours=12))}
    with obs.one_analysis_for(tmp_path/'run'):
        first = ask(net, OLD, tmp_path/'a')[0]
        net.held.add(key('lsofs', OLD))
        assert ask(net, OLD, tmp_path/'b')[0][0] == first[0]


def test_many_starts_at_once_leave_whole_notes(net, tmp_path):
    """Real processes, one cache: each note is always a whole one, and nobody stops."""
    code = ("import json, sys; from datetime import datetime, timezone; from pathlib import Path\n"
            "import gpuwm.ingest.lake_state as obs\n"
            "row, start, cache = json.loads(sys.argv[1]), datetime(2024, 5, 20, 18, tzinfo=timezone.utc), Path(sys.argv[2])\n"
            "for turn in range(20):\n"
            "    try: obs.acquire_field(row, row['field'][0], start, {}, cache, [])\n"
            "    except obs.LakeAnalysisUnavailable: pass\n"
            "    for note in cache.glob('*.refused.json'):\n"
            "        try: whole = note.read_text()\n"
            "        except (FileNotFoundError, PermissionError): continue      # another one took it away or writes it\n"
            "        assert json.loads(whole)['url']\n"
            "        if turn % 3 == int(sys.argv[3]): note.unlink(missing_ok=True)\n")
    row = json.dumps(tile(net)[0])
    children = [subprocess.Popen([sys.executable, '-c', code, row, str(tmp_path), str(n)], stderr=subprocess.PIPE, text=True) for n in range(3)]
    told = [child.communicate(timeout=120)[1] for child in children]
    assert [child.returncode for child in children] == [0, 0, 0], told
    assert not list(tmp_path.glob('*.part'))


def test_the_shipped_rules_can_be_followed():
    """Each rule has its words and its limits, and a listing starts at the folder of the files it speaks for."""
    ruled = [(row, field, address) for row in ROWS.values() for field in row.get('field', ()) if 'url' in field
             for address in obs.addresses(field) if 'refusal' in address]
    assert {row['id'] for row, _, _ in ruled} >= {'glsea', 'nos-great-lakes', 'acspo-l3s'}
    for row, field, address in ruled:
        rule = address['refusal']
        assert rule['says'] and rule['final_after_days'] >= 3 and 0 < rule['kept_days'] <= 60
        if 'first_held' in rule:
            field = {**field, 'dataset': 'lsofs'}
            listing = obs.format_address(rule['first_held'], field, OLD, {})
            after = parse_qs(urlsplit(listing).query)['start-after'][0]
            assert obs._key(obs.format_address(address['url'], field, OLD, {})).startswith(after)
            assert urlsplit(listing).netloc == urlsplit(address['url']).netloc
