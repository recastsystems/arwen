"""The lake analysis is asked for while the case is restored, and the physics start takes that answer.

Breakage it prevents: ``initialize_physics`` asked for it with the card waiting, 1.7 s for a name that does not resolve and
10 s for a file of 54 MB, although the forecast had known its domain and start time for 8 to 14 s (28 Dec 2026).
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace
from urllib.error import URLError

import numpy as np
import pytest

import gpuwm.ingest.lake_state as obs
from test_lake_state_refusals import NOW, OLD, RECENT, Net, key, net   # noqa: F401  (net is the fixture)

LAKE = 21
#: Four lake cells (Erie, Ontario, Michigan, Superior), one more lake cell west of all of them, and land.
LAT = np.array([[42.2, 43.6, 44.5], [47.5, 46.0, 40.0]])
LON = np.array([[-81.0, -77.9, -87.0], [-87.5, -95.0, -83.0]])
LU = np.array([[LAKE, LAKE, LAKE], [LAKE, LAKE, 5]], np.float32)
SERVED = {'GLSEA_ACSPO_GCS': (200, b'CDF water'), 'GL_Ice_Concentration_GCS': (200, b'CDF ice')}


def domain(when, *, source='auto', lat=LAT, lon=LON, lu=LU, path='', static=None):
    cfg = SimpleNamespace(lake_state_source=source, lake_state_path=path, sf_lake_physics=0)
    return cfg, when, {'LU_INDEX': lu} if static is None else static, {'ISLAKE': LAKE}, SimpleNamespace(latlon_mass=lambda: (lat, lon))


def ahead_threads():
    return [t for t in threading.enumerate() if t.name == 'gpuwm-lake-ahead']


@obs.skips_analysis_on_resume
def runner(domains, *, ahead=True, restart=None, between=None, parts=1):
    """A forecast start: the restore (``between``), then each domain's physics start, whole or in slabs of cells."""
    if ahead:
        obs.ask_ahead(lambda: domains)
    if between is not None:
        between()
    given = []
    for cfg, when, static, landuse, grid in domains:
        lat, lon = (v[static['LU_INDEX'] == LAKE] for v in grid.latlon_mass())
        for cells in np.array_split(np.arange(lat.size), parts):
            given.append(obs.load_state(cfg.lake_state_source, when, lat[cells], lon[cells], path=cfg.lake_state_path))
    return given


def told(given):
    """Values and receipts without what differs between two folders and two moments."""
    def plain(value):
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items() if k not in ('wall_seconds', 'file_path')}
        return [plain(v) for v in value] if isinstance(value, (list, tuple)) else value.tolist() if isinstance(value, np.ndarray) else value
    return json.dumps(plain(given), sort_keys=True)


def both(net, monkeypatch, tmp_path, domains, **how):
    """The start that asks for itself, then the one that asked ahead: ``(what they got, what they asked)`` of each."""
    out = []
    for ahead in (False, True):
        monkeypatch.setenv('GPUWM_LAKE_STATE_CACHE', str(tmp_path/f'cache-{ahead}'))
        net.asked = []
        out.append((told(runner(domains, ahead=ahead, **how)), sorted(net.asked)))
    assert ahead_threads() == [] and obs._AHEAD == []
    return out


@pytest.mark.parametrize('source', ['auto', 'observed', 'acspo-l3s-na'])
@pytest.mark.parametrize('serves', ['glsea', 'store', 'store, one cycle late', 'nobody', 'water only', 'down'])
@pytest.mark.parametrize('when', [OLD, RECENT])
def test_the_same_files_values_receipt_and_requests(net, monkeypatch, tmp_path, source, serves, when):
    net.answers = {'glsea': SERVED, 'water only': {'GLSEA_ACSPO_GCS': SERVED['GLSEA_ACSPO_GCS']},
                   'down': {part: (503, b'') for part in ('erddap', 'GET', 'LIST', 'HEAD')}}.get(serves, {})
    late = timedelta(hours=6 if 'late' in serves else 0)
    if 'store' in serves:
        newest = when.replace(hour=when.hour//6*6)
        net.held = {key(b, newest-late) for b in ('leofs', 'loofs', 'lmhofs', 'lsofs')}
    alone, ahead = both(net, monkeypatch, tmp_path, [domain(when, source=source)])
    assert ahead == alone
    assert 'GLSEA' in str(alone[1]) if source != 'acspo-l3s-na' else 'GLSEA' not in str(alone[1])


@pytest.mark.parametrize('source, serves', [('glsea', True), ('glsea', False), ('nos-great-lakes', True), ('nos-great-lakes', False),
                                            ('acspo-l3s', True), ('acspo-l3s', False)])
def test_a_source_asked_for_by_name_gives_or_refuses_as_before(net, monkeypatch, tmp_path, source, serves):
    if serves:
        net.answers = {**SERVED, 'noaacwLEO': (200, b'CDF sst')}
        net.held = {key(b, OLD) for b in ('leofs', 'loofs', 'lmhofs', 'lsofs')}
        alone, ahead = both(net, monkeypatch, tmp_path, [domain(OLD, source=source)])
        assert ahead == alone
        return
    out = []
    for ahead in (False, True):
        monkeypatch.setenv('GPUWM_LAKE_STATE_CACHE', str(tmp_path/f'cache-{ahead}'))
        net.asked = []
        with pytest.raises(ValueError, match='explicit lake-state source incomplete') as refused:
            runner([domain(OLD, source=source)], ahead=ahead)
        out.append((str(refused.value), sorted(net.asked)))
    assert out[0] == out[1] and ahead_threads() == []


def test_the_answers_are_there_before_the_physics_starts(net, monkeypatch, tmp_path):
    monkeypatch.setenv('GPUWM_LAKE_STATE_CACHE', str(tmp_path))
    net.held = {key(b, OLD) for b in ('leofs', 'loofs', 'lmhofs', 'lsofs')}
    seen = []
    def restore():
        ahead_threads()[0].join(20)
        seen.append(len(net.asked))
    (values, receipt), = runner([domain(OLD)], between=restore)
    assert seen == [6] and len(net.asked) == 6                 # GLSEA's two fields, one file a lake
    assert receipt['source'] == 'nos-great-lakes' and [r['attempts'][-1]['outcome'] for r in receipt['records']] == ['fetched']*4


def test_an_error_appears_where_the_start_asks_for_the_file(net, monkeypatch, tmp_path):
    for error in (OSError(28, 'No space left on device'), KeyError('url'), ValueError('odd')):
        def broken(*args):
            raise error
        with monkeypatch.context() as patched:
            patched.setattr(obs, '_newest_served', broken)
            alone, ahead = both(net, patched, tmp_path, [domain(OLD)])
        assert ahead == alone and type(error).__name__ in alone[0]


def test_a_file_that_cannot_be_read_sends_the_start_to_the_stand_in_as_before(net, monkeypatch, tmp_path):
    """The request ahead cannot know that; it asks nobody in vain, and the start asks the stand-in itself."""
    net.answers, net.held = SERVED, {key(b, OLD) for b in ('leofs', 'loofs', 'lmhofs', 'lsofs')}
    real = obs.decode_field
    def decode(path, row, field, *rest):
        if row['id'] == 'glsea':
            raise ValueError('lake analysis is 60 h old, row limit 48 h')
        return real(path, row, field, *rest)
    monkeypatch.setattr(obs, 'decode_field', decode)
    alone, ahead = both(net, monkeypatch, tmp_path, [domain(OLD)])
    assert ahead == alone and len(alone[1]) == 6 and 'stands_in_for' in alone[0]


def test_a_start_that_asks_nobody_starts_nothing(net, monkeypatch, tmp_path):
    monkeypatch.setenv('GPUWM_LAKE_STATE_CACHE', str(tmp_path))
    made = []
    monkeypatch.setattr(obs, '_Ahead', lambda starts: made.append(starts))
    def nothing(domains, **how):
        obs.skips_analysis_on_resume(lambda **_: obs.ask_ahead(lambda: domains))(**how)
    nothing([domain(OLD)], restart='checkpoint')
    nothing([domain(OLD)], initialization=SimpleNamespace(warm_start_clocks=(1,)))
    nothing([domain(OLD, source='forcing')])
    nothing([domain(OLD, source='glsea', path='/some/file.nc')])
    nothing([domain(None)])
    nothing([(None,)])                                         # what is wrong with it the start says itself
    obs.ask_ahead(lambda: [domain(OLD)])                       # outside a runner nobody would end it
    assert made == [] and net.asked == []


@pytest.mark.parametrize('other', [dict(lu=np.full(LU.shape, 5.)), dict(lat=LAT-30.), dict(static={}), dict(source='no such row'),
                                   dict(lat=LAT[:, :2], lon=LON[:, :2])])
def test_a_start_with_no_lake_or_no_certain_answer_asks_nothing_ahead(net, monkeypatch, tmp_path, other):
    monkeypatch.setenv('GPUWM_LAKE_STATE_CACHE', str(tmp_path))
    @obs.skips_analysis_on_resume
    def start():
        obs.ask_ahead(lambda: [domain(OLD, **other)])
        ahead_threads() and ahead_threads()[0].join(20)
    start()
    assert net.asked == [] and ahead_threads() == []


def test_the_run_reads_the_input_files_own_lake_mask_where_the_lake_model_does(net, monkeypatch, tmp_path):
    monkeypatch.setenv('GPUWM_LAKE_STATE_CACHE', str(tmp_path))
    cfg, *rest = domain(OLD, static={'LU_INDEX': LU, 'LAKEMASK': np.array([[0, 1, 0], [0, 0, 0]])})
    asked = {}
    for lake_model in (0, 1):
        cfg.sf_lake_physics = lake_model
        ahead = obs._Ahead([])
        asked[lake_model] = [r[1].get('dataset') for r in ahead._plan(cfg, *rest)[0][1]]
    assert asked == {0: ['lsofs', 'lmhofs', 'loofs', 'leofs'], 1: ['loofs']}


@pytest.mark.parametrize('serves', [True, False])
def test_several_domains_and_domains_in_slabs_ask_as_often_as_before(net, monkeypatch, tmp_path, serves):
    if serves:
        net.held = {key(b, RECENT.replace(hour=6)) for b in ('leofs', 'loofs', 'lmhofs', 'lsofs')}
    nest = domain(RECENT, lat=LAT[:, :2], lon=LON[:, :2], lu=LU[:, :2])
    alone, ahead = both(net, monkeypatch, tmp_path, [domain(RECENT), nest])
    assert ahead == alone
    for number, parts in enumerate((2, 5)):
        (tmp_path/f's{number}').mkdir()
        alone, ahead = both(net, monkeypatch, tmp_path/f's{number}', [domain(RECENT)], parts=parts)
        assert ahead == alone


def stalling(net, monkeypatch, head, *, sent=2*1024*1024):
    """Every GET stalls: after its headers and ``sent`` bytes, or (``head`` False) before any answer."""
    import socketserver
    let_go = threading.Event()
    class Silent(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.recv(4096)
            if head:
                self.request.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 90000000\r\n\r\nCDF' + b'\0'*sent)
            let_go.wait(60)
    server = socketserver.ThreadingTCPServer(('127.0.0.1', 0), Silent)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    net.base = f'http://127.0.0.1:{server.server_address[1]}'
    def close():
        let_go.set(); server.shutdown(); server.server_close()
    return close


@pytest.mark.parametrize('run_folder', [False, True])
@pytest.mark.parametrize('head', [True, False])
def test_a_start_that_stops_leaves_no_thread_and_no_part_of_a_file(net, monkeypatch, tmp_path, head, run_folder):
    cache = tmp_path/'cache'
    monkeypatch.setenv('GPUWM_LAKE_STATE_CACHE', str(cache))
    if run_folder:
        monkeypatch.setenv(obs.RUN_ENV, str(tmp_path/'run'))
    close = stalling(net, monkeypatch, head)
    before = set(threading.enumerate())
    def refused():
        until = time.monotonic()+10
        while head and not list(cache.glob('*.part')) and time.monotonic() < until:
            time.sleep(.01)
        time.sleep(.2)
        assert ahead_threads() and (not head or list(cache.glob('*.part')))
        raise MemoryError('the domain does not fit')
    began = time.monotonic()
    with pytest.raises(MemoryError, match='does not fit'):
        runner([domain(OLD)], between=refused)
    assert time.monotonic()-began < 8 and obs._AHEAD == []
    if head:                                                   # reading: ended before the runner returns
        assert ahead_threads() == []
    close()                                                    # waiting for a first answer: ends with it, writes nothing
    until = time.monotonic()+10
    while time.monotonic() < until and any(t.name == 'gpuwm-lake-ahead' for t in threading.enumerate()):
        time.sleep(.02)
    assert ahead_threads() == [] and [p.name for p in cache.iterdir()] == []
    assert list((tmp_path/'run').glob('*.json') if run_folder else ()) == []


def test_a_start_that_stops_does_not_wait_out_the_retries(net, monkeypatch, tmp_path):
    monkeypatch.setenv('GPUWM_LAKE_STATE_CACHE', str(tmp_path))
    monkeypatch.setattr(obs, 'FETCH_RETRY_DELAYS', (30., 30., 30.))
    net.answers = {'erddap': (503, b'')}
    def refused():
        while len(net.asked) < 2:
            time.sleep(.01)
        raise MemoryError
    began = time.monotonic()
    with pytest.raises(MemoryError):
        runner([domain(OLD)], between=refused)
    assert time.monotonic()-began < 5 and ahead_threads() == []


def test_the_process_of_a_stopped_start_ends_although_a_server_is_silent(net, monkeypatch, tmp_path):
    close = stalling(net, monkeypatch, False)
    code = textwrap.dedent('''
        import json, sys, time, numpy as np
        from datetime import datetime, timezone
        from types import SimpleNamespace
        import gpuwm.ingest.lake_state as obs
        rows = {r['id']: r for r in json.loads(sys.argv[1])}
        obs.source_rows = lambda path=None: rows
        grid = SimpleNamespace(latlon_mass=lambda: (np.array([[42.2]]), np.array([[-81.0]])))
        cfg = SimpleNamespace(lake_state_source='auto')
        @obs.skips_analysis_on_resume
        def start():
            obs.ask_ahead(lambda: [(cfg, datetime(2024, 5, 20, 18, tzinfo=timezone.utc), {'LU_INDEX': np.array([[21]])}, {'ISLAKE': 21}, grid)])
            time.sleep(1.5)
            print(time.monotonic(), flush=True)
            raise SystemExit(3)
        start()
    ''')
    env = {**__import__('os').environ, 'GPUWM_LAKE_STATE_CACHE': str(tmp_path)}
    child = subprocess.run([sys.executable, '-c', code, json.dumps(list(net.rows().values()))], env=env, capture_output=True, text=True, timeout=60)
    ended = time.monotonic()
    close()
    assert child.returncode == 3, child.stderr
    assert ended-float(child.stdout) < 6 and list(tmp_path.iterdir()) == []


def test_a_server_that_opens_no_connection_is_tried_as_often_as_before(net, monkeypatch, tmp_path):
    """Two domains: the request ahead and the start know together that GLERL is down, and the stand-in is asked at once."""
    net.held = {key(b, OLD) for b in ('leofs', 'loofs', 'lmhofs', 'lsofs')}
    monkeypatch.setattr(obs, '_connection', lambda: dict(open_within_s=.2, tries=2, pause_s=.1, down_for_s=300))
    rows = json.loads(json.dumps(net.rows()).replace(net.base+'/erddap', 'http://glerl.test'))
    monkeypatch.setattr(obs, 'source_rows', lambda path=None: rows)
    through, tried = obs.urlopen, []
    def urlopen(request, timeout=None):
        if 'glerl.test' in (request if isinstance(request, str) else request.full_url):
            tried.append(request)
            raise URLError(obs._NotOpened('timed out'))
        return through(request, timeout=timeout)
    monkeypatch.setattr(obs, 'urlopen', urlopen)
    alone, ahead = both(net, monkeypatch, tmp_path, [domain(OLD), domain(OLD)])
    assert ahead == alone and len(tried) == 2*4 and 'twice' in alone[0] and 'earlier in this start' in alone[0]


def test_the_members_of_an_ensemble_still_share_one_answer(net, monkeypatch, tmp_path):
    monkeypatch.setenv('GPUWM_LAKE_STATE_CACHE', str(tmp_path/'cache'))
    net.held = {key(b, OLD-timedelta(hours=6)) for b in ('leofs', 'loofs', 'lmhofs', 'lsofs')}
    asked = {}
    for ahead in (False, True):
        net.asked = []
        monkeypatch.setenv('GPUWM_LAKE_STATE_CACHE', str(tmp_path/f'cache-{ahead}'))
        with obs.one_analysis_for(tmp_path/f'run-{ahead}'), ThreadPoolExecutor(6) as pool:
            members = list(pool.map(lambda _: runner([domain(OLD)], ahead=ahead), range(6)))
        assert len({json.dumps([r['sha256'] if 'sha256' in r else r['file'] for r in m[0][1]['records']]) for m in members}) == 1
        asked[ahead] = sorted(net.asked)
    assert asked[True] == asked[False] and ahead_threads() == [] and obs._AHEAD == []


def test_both_runners_ask_before_they_restore():
    """The two forecast runners make the request, inside the wrapper that ends it, before the restore."""
    from pathlib import Path
    for name, restore in (('prepared_single_domain_forecast', 'restored = restore_prepared_cache('),
                          ('prepared_domain_tree_forecast', 'restored = restore_prepared_cache(')):
        text = (Path(obs.__file__).parents[1]/f'{name}.py').read_text(encoding='utf-8')
        run = text[text.index('@_skips_lake_analysis_on_resume'):]
        assert 0 < run.index('ask_ahead(lambda: [') < run.index(restore)


@pytest.mark.parametrize('fractional', [False, True])
def test_the_cells_asked_for_are_the_lake_cells_the_physics_start_binds(fractional):
    """Ice on a lake, a lake cell of ``LANDMASK`` 1 and plain water change nothing: the same cells, the same places."""
    from gpuwm.core.landuse import initialize_landuse
    draw = np.random.default_rng(3)
    lu = draw.choice([21., 17., 15., 10., 5.], (40, 60)).astype(np.float32)
    bound = initialize_landuse(
        lu, soil_type=np.where(lu == 17, 14, 6), landmask=(draw.random(lu.shape) < .5).astype(np.float32),
        snow=np.zeros(lu.shape, np.float32), xice=draw.random(lu.shape).astype(np.float32), valid_time=OLD, cen_lat=45.,
        mminlu='MODIFIED_IGBP_MODIS_NOAH', iswater=17, islake=LAKE, isice=15, fractional_seaice=fractional,
        soil_temperature=np.full((4, *lu.shape), 280., np.float32), sst=np.full(lu.shape, 280., np.float32)).lakemask == 1
    lat, lon = np.meshgrid(np.linspace(41, 49, 40), np.linspace(-92, -76, 60), indexing='ij')
    seen = []
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(obs, 'automatic_coverage', lambda la, lo: seen.append((la, lo)) or [])
        obs._Ahead([])._plan(*domain(OLD, lat=lat, lon=lon, lu=lu))
    (la, lo), = seen
    assert np.array_equal(la, lat[bound]) and np.array_equal(lo, lon[bound])
