"""Table-driven lake state: Rust CF reads/remapping, CUDA column binding.

Automatic sources are public and keyless. Licensed sources require a local
file and exact licence acceptance. Credentials are never discovered.
"""
from __future__ import annotations
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
import contextvars
import ctypes
import errno
import functools
from datetime import datetime, timedelta, timezone
import hashlib
import html
import json
import os
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from pathlib import Path
import re
import socket
import sys
import threading
import time
import tomllib
from urllib.error import HTTPError
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.request import HTTPHandler, HTTPSHandler, Request, build_opener
import numpy as np

from gpuwm.filesystem_paths import replace_file_with_retry
from gpuwm.ingest import field_formula, host_arrays
from gpuwm.offline import NotAsked

TABLE = Path(__file__).resolve().parents[1] / 'data/surface_obs/lake-state-sources.v1.toml'
FIELDS = ('water_temperature', 'bottom_temperature', 'mixed_layer_depth',
          'temperature_shape_factor', 'ice_thickness', 'ice_fraction', 'ice_temperature')


def source_rows(path=TABLE):
    doc = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get('schema') != 'gpuwm-lake-state-sources-v1':
        raise ValueError('unrecognized lake-state source schema')
    rows = {r['id']: r for r in doc['source']}
    if len(rows) != len(doc['source']):
        raise ValueError('duplicate lake-state source ids')
    return rows


def combined_rows(row, rows):
    """The rows a combining row (one with ``sources``) asks, in its order; None for an ordinary row.

    A combining row is the ordered list of sources by region, as table
    data: each listed row keeps its own extent, address and decoding, and
    each lake takes the first of them that covers it (:func:`combine_lake_values`).
    """
    if 'sources' not in row:
        return None
    unknown = [s for s in row['sources'] if s not in rows or 'sources' in rows[s]]
    if unknown or not row['sources']:
        # Breakage it prevents: a misspelt or nested id would leave the
        # lakes it names silently on the forcing.
        raise ValueError(f'lake-state row {row["id"]} lists {unknown or "no sources"}; '
                         'it must name ordinary rows of the source table')
    return [rows[s] for s in row['sources']]


def tile_rows(row):
    """The files one row is served in, each as a row of its own; the row alone when it is served whole.

    ``tiles`` lists, per file, its ``dataset`` and extent (NOAA's lake models: one file per lake basin).
    """
    whole = {k: v for k, v in row.items() if k != 'tiles'}
    return [{**whole, **{k: v for k, v in tile.items() if k != 'dataset'},
             'field': [{**f, 'dataset': tile['dataset']} for f in row['field']]}
            for tile in row.get('tiles', ())] or [row]


def lake_state_choices(path=TABLE):
    """What ``--lake-state`` accepts: auto, forcing, then every table row.

    A row added to the source table is selectable at the input doors with
    no code change; the choices are read from the table, not listed here.
    """
    return ('auto', 'forcing', *source_rows(path))


def add_lake_state_arguments(parser, *, prefix=''):
    """``--lake-state`` and ``--lake-state-path``, spelled once for every input door.

    ``gpuwm run`` and ``gpuwm go`` and both worker parsers register these,
    so the flag a user types is the flag the worker child receives.
    Registered only when absent, as the composed go parser needs.
    """
    if '--lake-state' not in parser._option_string_actions:
        parser.add_argument(
            '--lake-state', dest='lake_state', choices=lake_state_choices(), default=None,
            help=prefix + 'where the lakes start from at a cold start: auto (default) requests '
                 'the analysis of an automatic source that covers the domain\'s lakes (the '
                 'NOAA GLERL Great Lakes analysis), forcing keeps the input files\' own lake '
                 'surface and requests nothing, or a source-table row by id')
    if '--lake-state-path' not in parser._option_string_actions:
        parser.add_argument(
            '--lake-state-path', dest='lake_state_path', default=None, metavar='FILE',
            help=prefix + 'the acquired CF NetCDF file a --lake-state row reads, for a row '
                 'with no download address')


def lake_state_settings(source=None, path=None):
    """The configuration keys an input door's ``--lake-state`` choice sets, and the plan's sentence for it.

    ``({}, None)`` when nothing was chosen.  ``lake_state_path`` is ``None``
    for a choice that reads no acquired file.
    """
    if source is None:
        if path is not None:
            # Breakage it prevents: the file would be read by nothing.
            raise ValueError('--lake-state-path names the file a --lake-state row reads; '
                             'give --lake-state ROW with it')
        return {}, None
    rows = source_rows()
    choices = ('auto', 'forcing', *rows)
    if source not in choices:
        raise ValueError(f'--lake-state {source!r} is not a lake-state source; '
                         f'choices: {", ".join(choices)}')
    settings = dict(lake_state_source=source, lake_state_path=None)
    if source == 'forcing':
        if path is not None:
            raise ValueError('--lake-state forcing reads no lake file; remove --lake-state-path')
        return settings, ('lake state: forcing (--lake-state); lakes start from the input '
                          "files' own surface temperature and ice, and no lake analysis is requested")
    if source == 'auto':
        if path is not None:
            # Breakage it prevents: auto picks whichever automatic row covers
            # the domain, and would decode this file as that row's product.
            raise ValueError('--lake-state auto chooses its row by coverage and downloads it; '
                             'name the row the file belongs to with --lake-state ROW')
        return settings, ('lake state: auto (--lake-state); where an automatic source covers '
                          'the domain\'s lakes its analysis is requested at the start')
    row = rows[source]
    parts = combined_rows(row, rows)
    if parts is not None:
        if path is not None:
            # Breakage it prevents: one file would be decoded as every listed row's product.
            raise ValueError(f'--lake-state {source} reads each of its sources at its own address; '
                             'remove --lake-state-path')
        missing = [r['id'] for r in parts if any('url' not in f for f in r['field'])]
        if missing:
            raise ValueError(f'--lake-state {source} lists {", ".join(missing)}, which has no download '
                             'address; a combined start cannot read a file for one of its sources')
        return settings, (f'lake state: {source} (--lake-state); each lake from the first of '
                          f'{", ".join(r["id"] for r in parts)} that covers it, downloaded at the start')
    if path is None and any('url' not in field for field in row['field']):
        # Breakage it prevents: the run would take a card and then refuse at
        # surface initialization, where load_state finds no file to read.
        raise ValueError(f'--lake-state {source} has no download address in the source table; '
                         'give its acquired CF NetCDF file with --lake-state-path FILE')
    if path is not None:
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f'--lake-state-path {path} is not a file')
        settings['lake_state_path'] = str(path)
    where = f'from {path}' if path is not None else 'downloaded at the start'
    return settings, f'lake state: {source} (--lake-state); {row["citation"]}, {where}'


def select_lake_state(toml_text, source=None, path=None):
    """Write an input door's ``--lake-state`` choice into its resolved TOML.

    The met_em and wrfinput doors build their configuration from the
    producing namelist, which has no lake-state key, so before this every
    such run took the RunConfig default ``auto`` and asked for the Great
    Lakes analysis whenever the domain held lake cells (item 4 of the
    2026-11-12 runner defects).  Both doors call this one function on the
    imported TOML before it is built, so the choice reaches every domain's
    RunConfig, the prepared ``experiment.toml`` and the restart identity
    through the same keys a CONFIG run sets by hand.

    ``source=None`` writes nothing: the TOML stays byte-identical to the
    base, and the run keeps the ``auto`` default.  Returns
    ``(toml_text, sentence)``; the sentence says what was chosen, for the
    door to print at plan review, and is ``None`` when nothing was.
    """
    from gpuwm.verify_exact.replay import set_toml_key
    settings, note = lake_state_settings(source, path)
    for key, value in settings.items():
        if value is not None:
            toml_text = set_toml_key(toml_text, key, value)
    return toml_text, note


def utc(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def sample_field(latitude, longitude, values, target_latitude, target_longitude, *, scale=1., offset=0., zero_roundoff_tolerance=0.):
    """Marshal arrays only; interpolation and SI conversion run in Rust."""
    from gpuwm.ingest.cpu_backend import masked_fields_cpu_backend, host_step_workers
    backend = masked_fields_cpu_backend()
    try:
        entry = backend._library.gpuwm_lake_state_sample_f64
    except AttributeError as e:
        raise RuntimeError(f'{backend.path} lacks gpuwm_lake_state_sample_f64; rebuild tools/grib1_bridge') from e
    la, lo, data, tla, tlo = [np.ascontiguousarray(v, dtype=np.float64) for v in
              (latitude, longitude, values, target_latitude, target_longitude)]
    if la.ndim != 1 or lo.ndim != 1 or data.shape != (la.size, lo.size) or tla.shape != tlo.shape:
        raise ValueError('lake source axes/field or target coordinates have incompatible dimensions')
    out = np.empty(tla.shape, np.float64)
    ptr = ctypes.c_void_p
    entry.argtypes = [ptr, ctypes.c_size_t, ptr, ctypes.c_size_t, ptr, ctypes.c_double,
                      ctypes.c_double, ptr, ptr, ctypes.c_size_t, ptr, ctypes.c_size_t]
    entry.restype = ctypes.c_int32
    rc = entry(ptr(la.ctypes.data), la.size, ptr(lo.ctypes.data), lo.size, ptr(data.ctypes.data),
               scale, offset, ptr(tla.ctypes.data), ptr(tlo.ctypes.data), tla.size, ptr(out.ctypes.data), host_step_workers(backend))
    if rc:
        raise ValueError(f'lake-state sampler refused malformed coordinates (native status {rc})')
    if zero_roundoff_tolerance:
        normalize = backend._library.gpuwm_lake_state_zero_roundoff_f64
        normalize.argtypes = [ptr, ctypes.c_size_t, ctypes.c_double, ctypes.c_size_t]
        normalize.restype = ctypes.c_int32
        if normalize(ptr(out.ctypes.data), out.size, zero_roundoff_tolerance, host_step_workers(backend)):
            raise ValueError('lake source zero-roundoff tolerance must be finite and nonnegative')
    return out


def _axes_of_grid(path, latitude, longitude):
    """The two axes of a regular grid whose file stores each cell's coordinates (NOAA's lake models)."""
    from gpuwm.ingest.field_formula import greatest
    latitude, longitude = np.asarray(latitude, np.float64), np.asarray(longitude, np.float64)
    if not (greatest('abs(cell - axis)', cell=latitude, axis=latitude[:, :1]) < 1e-6
            and greatest('abs(cell - axis)', cell=longitude, axis=longitude[:1]) < 1e-6):
        # Breakage it prevents: a curved model grid read by its first row and column puts the water elsewhere.
        raise ValueError(f'{path}: its cells are not on a regular latitude-longitude grid')
    return latitude[:, 0], longitude[0]


def decode_field(path, row, field, valid_time, lat, lon):
    from gpuwm.netcdf_bridge import Dataset
    with Dataset(path) as ds:
        times = tuple(utc(v) for v in ds.variables[row['time']].times())
        admitted = [(t, i) for i, t in enumerate(times) if t <= utc(valid_time)]
        if not admitted:
            raise ValueError(f'{path}: no lake analysis at or before {valid_time}')
        selected, index = max(admitted)
        age = (utc(valid_time)-selected).total_seconds()/3600
        if age > row['max_age_hours']:
            raise ValueError(f'{path}: lake analysis is {age:g} h old, row limit {row["max_age_hours"]} h')
        variable = ds.variables[field['variable']]
        axes = (row['latitude'], row['longitude'])
        coordinates = [ds.variables[name] for name in axes]
        flat = [c.dimensions for c in coordinates]
        # A field with levels names the one it is read at, by value: {Depth = 0.0}.
        level = tuple(row.get('level', {}).items())
        expected = (row['time'], *(name for name, _ in level), *(flat[0] if len(flat[0]) == 2 else axes))
        if variable.dimensions != expected:
            raise ValueError(f'{path}: {variable.name} axes {variable.dimensions} != {expected}')
        if variable.units not in (field['units'], *field.get('unit_aliases', ())):
            raise ValueError(f'{path}: {variable.name} units {variable.units!r} != {field["units"]!r}')
        latitude, longitude = coordinates[0][:], coordinates[1][:]
        if len(flat[0]) == 2:
            latitude, longitude = _axes_of_grid(path, latitude, longitude)
        data = variable[index]
        for name, value in level:
            at = np.flatnonzero(np.asarray(ds.variables[name][:], np.float64) == value)
            if at.size != 1:
                raise ValueError(f'{path}: {name} has no single level at {value:g}')
            data = data[int(at[0])]
        if field.get('quality_variable'):
            # A product whose quality flag is its own variable (NOAA STAR's
            # raw ACSPO L3S): only the listed levels are values; the rest are
            # missing, as the quality-5-only copies serve them.
            quality = np.asarray(ds.variables[field['quality_variable']][index], np.float64)
            data = np.where(np.isin(quality, np.asarray(field['quality_values'], np.float64)),
                            np.asarray(data, np.float64), np.nan)
        digits = row.get('coordinate_decimals')
        if digits is not None:
            # A row whose file stores a regular grid's axes in float32 (ACSPO
            # L3S: 46.29000092, 46.27000046, ...) names the decimals its grid
            # centres are exact to.  The native sampler refuses an axis that is
            # not exactly regular (status 2), and a row without the key keeps
            # its axes word for word.
            latitude = np.round(np.asarray(latitude, np.float64), int(digits))
            longitude = np.round(np.asarray(longitude, np.float64), int(digits))
        result = sample_field(latitude, longitude,
            data, lat, lon, scale=field.get('scale', 1.), offset=field.get('offset', 0.),
            zero_roundoff_tolerance=field.get('zero_roundoff_tolerance', 0.))
    return result, dict(field=field['name'], variable=field['variable'], file=str(path), sha256=sha256(path),
                        valid_time=selected.isoformat(), age_hours=age, zero_roundoff_tolerance=field.get('zero_roundoff_tolerance', 0.), covered_targets=int(verification_scores(result, result)['count']))


class LakeAnalysisUnavailable(ValueError):
    """No analysis day inside the row's age limit was served; names each day asked."""


def analysis_stamps(row, valid_time):
    """Analysis times to ask for, newest first, back to the row's ``max_age_hours``.

    A daily analysis is posted the day after it is valid, so the newest day
    is missing for any start near or after the wall clock (measured: GLSEA
    for 2026-11-11T12Z answered HTTP 404 "greater than the axis maximum"
    while 2026-11-10T12Z was served).  The row's own age limit, which
    ``decode_field`` enforces, bounds how far back a day is still usable.
    The newest stamp is always asked, as before.  A row analysed more than
    once a day says how often (``analysis_every_hours``).
    """
    valid, every = utc(valid_time), timedelta(hours=row.get('analysis_every_hours', 24))
    stamp = valid.replace(hour=row.get('analysis_hour', 12), minute=0, second=0, microsecond=0)
    if stamp > valid:
        stamp -= timedelta(days=1)
    while stamp + every <= valid:
        stamp += every
    stamps = [stamp]
    while (valid-(stamps[-1]-every)).total_seconds()/3600 <= row['max_age_hours']:
        stamps.append(stamps[-1]-every)
    return stamps


class _Stopped(BaseException):
    """The start this request was made for has ended; nothing is kept of it."""


#: The request ahead whose threads run this code (:class:`_Ahead`); None for a start that asks for itself.
_ASKING_AHEAD = contextvars.ContextVar('gpuwm_lake_asking_ahead', default=None)


def _wait_unless_stopped(seconds):
    """``time.sleep``; a request ahead whose start has ended wakes at once and stops here."""
    ahead = _ASKING_AHEAD.get()
    if ahead is None:
        if seconds:
            time.sleep(seconds)
    elif ahead.stopping.wait(seconds):
        raise _Stopped


@contextlib.contextmanager
def _may_be_cut(response):
    """While the body is read: the end of the start cuts the connection, so no read waits out its 30 s."""
    ahead = _ASKING_AHEAD.get()
    if ahead is None:
        yield
        return
    with ahead.lock:
        ahead.reading.add(response)
    try:
        yield
    finally:
        with ahead.lock:
            ahead.reading.discard(response)


def _abreast(function, items):
    """``function`` of every item at once, in their order.  Its threads never hold up the end of the process."""
    results = [None]*len(items)
    def work(number, item):
        try:
            results[number] = function(item), None
        except BaseException as error:   # raised again below, in the thread that asked
            results[number] = None, error
    threads = [threading.Thread(target=contextvars.copy_context().run, args=(work, number, item), daemon=True)
               for number, item in enumerate(items)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for _, error in results:
        if error is not None:
            raise error
    return [value for value, _ in results]


@functools.cache
def _connection():
    """How long a server may take to open a connection, and how often that is tried: the table's ``[connection]``."""
    return tomllib.loads(TABLE.read_text(encoding="utf-8"))['connection']


class _NotOpened(TimeoutError):
    """The server opened no connection within the table's ``open_within_s``."""


class _OpensInTime:
    """An ``http.client`` connection whose opening (every address of the server, a proxy's tunnel, TLS) has one limit of
    its own; an answer then has the time the request was given.

    Breakage it prevents: GLERL's server took no connections on 28 Dec 2026, and each start waited 30 s for it, up to four
    times with 85 s of pauses, before the stand-in was asked: 65 to 74 s, 205 s at worst.
    """

    def connect(self):
        answer_within, limit = self.timeout, _connection()['open_within_s']
        def reach(address, timeout, source_address):
            found = socket.getaddrinfo(*address, type=socket.SOCK_STREAM)
            end = time.monotonic()+limit
            for others, (*_, place) in zip(reversed(range(len(found))), found):
                # Each address gets its share, so one that hangs (IPv6 on many networks) leaves time for the next.
                left = end-time.monotonic()
                try:
                    opened = socket.create_connection(place[:2], max(.01, min(left, max(left/(others+1), limit/4))), source_address)
                except OSError:
                    if not others or time.monotonic() >= end:
                        raise
                else:
                    opened.settimeout(max(.01, end-time.monotonic()))   # for the tunnel and TLS
                    return opened
        self._create_connection = reach
        try:
            super().connect()
        except TimeoutError as e:
            self.close()
            raise _NotOpened(str(e)) from e
        self.sock.settimeout(answer_within)


class _HTTP(_OpensInTime, HTTPConnection):
    pass


class _HTTPS(_OpensInTime, HTTPSConnection):
    pass


class _HTTPHandler(HTTPHandler):
    def do_open(self, _, request, **how):
        return super().do_open(_HTTP, request, **how)


class _HTTPSHandler(HTTPSHandler):
    def do_open(self, _, request, **how):
        return super().do_open(_HTTPS, request, **how)


@functools.cache
def _opener():
    return build_opener(_HTTPHandler, _HTTPSHandler)


def urlopen(request, timeout=30):
    """``urllib.request.urlopen`` with the table's limit on opening a connection (:class:`_OpensInTime`)."""
    return _opener().open(request, timeout=timeout)


#: ``{server: time.monotonic()}`` of those that opened no connection, for the domains one runner starts
#: (:func:`_one_start`); None outside a runner.  It ends with the runner and is never written down.
_NOT_OPENED = contextvars.ContextVar('gpuwm_lake_not_opened', default=None)
_START_LINES = contextvars.ContextVar('gpuwm_lake_start_lines', default=None)


@contextlib.contextmanager
def _one_start():
    token = _NOT_OPENED.set({})
    lines = _START_LINES.set(set())
    try:
        yield
    finally:
        _START_LINES.reset(lines)
        _NOT_OPENED.reset(token)


def _counts_as_down(server):
    since = (_NOT_OPENED.get() or {}).get(server)
    return since is not None and time.monotonic()-since < _connection()['down_for_s']


def _partial_path(path):
    # The thread too: an ensemble starts its members' lake states on threads of
    # one process, and with the process id alone two members downloading the
    # same day wrote one partial file, so the second found it renamed away
    # (FileNotFoundError) and started from an older day than its siblings.
    return path.with_suffix(f'.{os.getpid()}.{threading.get_ident()}.part')


def _fetch(url, path):
    """Download ``url`` to ``path``.  A read that stops part way (a timeout, a
    dropped connection) leaves its partial file for the next try, which asks for
    the rest with an HTTP range and appends when the server answers 206.
    Breakage it prevents: NOAA STAR's ACSPO lake file is about 420 MB; three
    reads timed out and each retry began again from byte 0, and one lake start
    took 1,110 s against 167 s while its run held a card (28 Nov 2026)."""
    partial = _partial_path(path)
    have = partial.stat().st_size if partial.exists() else 0
    keep = False
    try:
        request = url if not have or not url.startswith(('http://', 'https://')) else             Request(url, headers={'Range': f'bytes={have}-'})
        with urlopen(request, timeout=30) as response, _may_be_cut(response):
            _wait_unless_stopped(0)
            resumed = have and getattr(response, 'status', None) == 206
            with partial.open('ab' if resumed else 'wb') as out:
                try:
                    for block in iter(lambda: response.read(1024*1024), b''):
                        out.write(block)
                        _wait_unless_stopped(0)
                    if getattr(response, 'length', None):   # http.client ends a cut body like a whole one
                        raise ConnectionError(f'the connection closed {response.length} bytes before the end of the file')
                except HTTPException as e:   # a cut body in chunks; not an OSError
                    keep = True
                    raise ConnectionError(f'the connection closed before the end of the file ({type(e).__name__})') from e
                except OSError:
                    keep = True
                    raise
        _wait_unless_stopped(0)   # a connection cut at the end of its start is not a whole file
        with partial.open('rb') as f:
            if f.read(3) not in (b'CDF', b'\x89HD'):
                raise ValueError('response is not NetCDF')
        # Not Path.replace: on Windows the second of two members publishing the same day at once was refused
        # with PermissionError 13 (public ci 48102746724, cpu windows-2025); the helper renames with POSIX
        # semantics and backs off.
        replace_file_with_retry(partial, path)
    finally:
        if not keep:
            partial.unlink(missing_ok=True)


#: Seconds to wait before each further try of a request the server did not
#: answer (a timeout, a dropped connection, or HTTP 429/5xx; an address this
#: machine cannot reach at all is not asked again, :func:`_no_route`).  Each try opens a fresh
#: connection.  Breakage it prevents: CoastWatch's ERDDAP answered 502 and 503
#: for minutes at a time on 25 Nov 2026 and came back between; one try per
#: day failed a run that a minute's patience would have started.
FETCH_RETRY_DELAYS = (5.0, 20.0, 60.0)
_TRANSIENT_HTTP = frozenset((429, 500, 502, 503, 504))
_NO_ROUTE_ERRNOS = frozenset((errno.ECONNREFUSED, errno.ENETUNREACH, errno.EHOSTUNREACH))


def _no_route(error) -> bool:
    """True when this machine could not open a connection to the address at all.

    A refused connection, a name that does not resolve, or no route to the
    network or host is not a server that is slow to answer: no wait changes
    it, so the address is not asked again.  Nor is one that ``GPUWM_OFFLINE``
    keeps this process from asking.  Timeouts, dropped reads and
    HTTP 429/5xx keep :data:`FETCH_RETRY_DELAYS`.  Breakage it prevents: on
    a machine with no network (or a proxy that refuses), every cold start
    of a domain with Great Lakes cells slept 5 + 20 + 60 s before taking
    the forcing's lakes; ``gpuwm go`` on a 424 x 316 domain took 131 s
    against 46 s with the analysis at hand (29 Nov 2026).
    """
    reason = getattr(error, 'reason', error)
    if isinstance(reason, (socket.gaierror, NotAsked)):
        return True
    return isinstance(reason, OSError) and reason.errno in _NO_ROUTE_ERRNOS


def _error_text(error) -> str:
    """The first words of an HTTP error's body, on one line ('' when there are none)."""
    try:
        return ' '.join((error.read(2048) or b'').decode('utf-8', 'replace').split())[:500]
    except Exception:
        return ''


def _is_html(text) -> bool:
    """True when an HTTP error's body is a web page, not a data server's answer.

    ERDDAP says a day is missing with a plain-text ``Error {...}``; when the
    whole CoastWatch site is down it answers 404 with its HTML front page
    (26 Nov 2026, 00:02Z and 02:09Z), which is no statement about the day.
    """
    return '<html' in text.lower() or '<!doctype html' in text.lower()


def _fetch_with_retries(url, path, when, attempts, *, html_404_is_missing=False, tries=None):
    """``'fetched'``, ``'missing'`` (the server answered: no such day), ``'down'``
    or ``'unreachable'`` (no connection could be opened: :func:`_no_route`, asked once; or not within the table's limit,
    :class:`_OpensInTime`, tried as often as the table says, with its pause and not those of :data:`FETCH_RETRY_DELAYS`).

    One attempts entry per try, so the receipt shows every answer.  A
    ``file://`` address (a folder copy of a daily product) whose day is not
    there is a missing day, answered at once.  ``html_404_is_missing`` is
    for an address whose 404 for a day not yet posted is a web page (NOAA
    STAR's file server), where the CoastWatch rule would wait out the retries.
    ``tries`` caps the tries at this address (a last-resort mirror is asked
    once, so a server that is down does not hold every start for 85 s).
    """
    server, limits, pause, unopened = urlsplit(url).netloc, _connection(), None, []
    if _counts_as_down(server):
        attempts.append(dict(time=when, outcome=f'not asked: {server} opened no connection earlier in this start'))
        return 'unreachable'
    for delay in (0.0, *FETCH_RETRY_DELAYS)[:tries]:
        try:
            _wait_unless_stopped(delay if pause is None else pause)
            pause = None
            _fetch(url, path)
        except _Stopped:
            _partial_path(path).unlink(missing_ok=True)
            raise
        except HTTPError as e:
            text = _error_text(e) if e.code == 404 and not html_404_is_missing else ''
            site_page = _is_html(text)
            attempts.append(dict(time=when, outcome=f'HTTP {e.code}' + (' (an HTML page, not the data server)' if site_page else ''),
                                 **({'said': text} if text and not site_page else {})))
            if e.code in _TRANSIENT_HTTP or site_page:
                continue
            return 'missing'
        except ValueError as e:
            attempts.append(dict(time=when, outcome=str(e)))
            return 'missing'
        except OSError as e:
            if isinstance(getattr(e, 'reason', None), _NotOpened):
                unopened.append(dict(time=when, outcome=f'connection not opened within {limits["open_within_s"]:g} s'))
                if len(unopened) == 1:   # one entry for them all
                    attempts.append(unopened[0])
                else:
                    unopened[0]['outcome'] = unopened[-1]['outcome'] + (', twice' if len(unopened) == 2 else f', {len(unopened)} times')
                if len(unopened) < min(limits['tries'], tries or limits['tries']):
                    pause = limits['pause_s']
                    continue
                if _NOT_OPENED.get() is not None:
                    _NOT_OPENED.get()[server] = time.monotonic()
                _partial_path(path).unlink(missing_ok=True)
                return 'unreachable'
            attempts.append(dict(time=when, outcome=f'{type(e).__name__}: {getattr(e, "reason", e)}'))
            if isinstance(getattr(e, 'reason', None), FileNotFoundError) or isinstance(e, FileNotFoundError):
                return 'missing'
            if _no_route(e):
                _partial_path(path).unlink(missing_ok=True)
                return 'unreachable'
            continue
        attempts.append(dict(time=when, outcome='fetched'))
        return 'fetched'
    _partial_path(path).unlink(missing_ok=True)
    return 'down'


#: What a mirror given as a table may restate for the file it serves: the
#: row's axis names and decimals, and the field's variable, units and
#: packing, and a quality variable whose listed values are kept.  A mirror
#: given as a plain URL serves the primary's own form.  ``max_age_hours``
#: is the address's own age limit (a daily copy is there for the days its
#: server is not).
ADDRESS_ROW_KEYS = ('latitude', 'longitude', 'time', 'coordinate_decimals', 'max_age_hours')
ADDRESS_FIELD_KEYS = ('variable', 'units', 'unit_aliases', 'scale', 'offset',
                      'quality_variable', 'quality_values')


#: The folder (a ``file://`` or ``https://`` prefix) of a site's own daily copy of a product.  A table address that
#: starts with ``{copy_root}`` is asked only when this is set; without it the row goes straight to its public
#: addresses.  Breakage it prevents: a row naming one machine's folder would ship in the package as its first address.
COPY_ROOT_ENV = 'GPUWM_LAKE_STATE_COPY_ROOT'


def _reach(row, field):
    """``row`` with the longest age limit any of the field's addresses has."""
    return {**row, 'max_age_hours': max(a.get('max_age_hours', row['max_age_hours']) for a in addresses(field))}


def _is_copy(address):
    return '{copy_root}' in address['url']


def _copy_root():
    return os.environ.get(COPY_ROOT_ENV, '').rstrip('/')


def addresses(field):
    """The field's addresses in the order they are asked: its ``url``, then each mirror, as dicts.

    An address on ``{copy_root}`` is left out while :data:`COPY_ROOT_ENV` is unset.  While it is set, a field's
    ``tries_beside_copy`` caps the tries at its own server: with a copy at hand, no start waits out the 85 s of
    :data:`FETCH_RETRY_DELAYS`.
    """
    own = {key: field[key] for key in ('url', 'refusal') if key in field}
    out = [own] + [dict(url=m) if isinstance(m, str) else dict(m) for m in field.get('mirrors', ())]
    if not _copy_root():
        out = [a for a in out if '{copy_root}' not in a['url']]
    elif 'tries_beside_copy' in field:
        out[0]['tries'] = field['tries_beside_copy']
    return out


def format_address(template, field, stamp, bounds):
    """An address for one analysis stamp: ``{time}`` ISO, ``{ymd}``, ``{year}``, ``{month}``, ``{day}``, ``{doy}`` and
    ``{hour}``, the row's extent, ``{copy_root}`` (:data:`COPY_ROOT_ENV`)."""
    return template.format(**field, time=stamp.strftime('%Y-%m-%dT%H:%M:%SZ'), ymd=stamp.strftime('%Y%m%d'),
                           year=stamp.strftime('%Y'), doy=stamp.strftime('%j'),
                           month=stamp.strftime('%m'), day=stamp.strftime('%d'), hour=stamp.strftime('%H'), copy_root=_copy_root(), **bounds)


def address_form(row, field, url, valid_time, bounds):
    """``(row, field)`` as the file fetched from ``url`` must be decoded: a table mirror's restatements applied."""
    if url is None:
        return row, field
    stamps = analysis_stamps(_reach(row, field), valid_time)
    for address in addresses(field):
        if any(format_address(address['url'], field, s, bounds) == url for s in stamps):
            return ({**row, **{k: address[k] for k in ADDRESS_ROW_KEYS if k in address}},
                    {**field, **{k: address[k] for k in ADDRESS_FIELD_KEYS if k in address}})
    return row, field


#: A folder all processes of one run share: an ensemble's members start on threads of one process, or one process per
#: card.  With it set, the first member to ask settles which analysis a field starts from (or that none was served), and
#: every other member of the run takes that answer.
RUN_ENV = 'GPUWM_LAKE_STATE_RUN'


@contextlib.contextmanager
def one_analysis_for(folder):
    """Every start inside, in this process and in those it opens, shares ``folder`` (:data:`RUN_ENV`); a folder that is
    already set stays, so the runs of one roster share theirs."""
    if os.environ.get(RUN_ENV):
        yield
        return
    os.environ[RUN_ENV] = str(Path(folder).absolute())
    try:
        yield
    finally:
        os.environ.pop(RUN_ENV, None)


@contextlib.contextmanager
def _held(path):
    """The lock file ``path``, held by this thread alone among all threads and processes of the machine."""
    from gpuwm.fetch_connections import _try_lock
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a+b') as handle:   # closing it lets go
        while not _try_lock(handle):
            _wait_unless_stopped(.1)
        yield


def acquire_field(row, field, valid_time, bounds, cache, attempts=None):
    """The analysis file a field starts from, and its address: :func:`_newest_served`, asked once per run.

    Breakage it prevents: each member of an ensemble asked for itself, so a day posted while the members started (or a
    server that answered one and not the next) gave one ensemble two lake states, and ten members made ten downloads.
    With :data:`RUN_ENV` set the first member's answer is written down under a lock and is every member's answer,
    a refusal included.  A member that starts at another hour, for which that day is too old, asks for itself.  When
    the file is no longer there (another machine goes on with the run), the same day is fetched again first.
    """
    attempts = [] if attempts is None else attempts
    shared = os.environ.get(RUN_ENV, '')
    if not shared:
        return _newest_served(row, field, valid_time, bounds, cache, attempts)
    days = [{format_address(a['url'], field, stamp, bounds): a for a in addresses(field)}
            for stamp in analysis_stamps(_reach(row, field), valid_time)]
    note = Path(shared)/(hashlib.sha256('\n'.join((field['name'], *days[0])).encode()).hexdigest()+'.json')
    with _held(note.with_suffix('.lock')):
        try:
            answer = json.loads(note.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            answer = {}
        if answer.get('unavailable'):
            attempts.extend(answer['attempts'])
            raise LakeAnalysisUnavailable(answer['unavailable'])
        url = answer.get('url')
        address = next((day[url] for day in days if url in day), None)
        if address is not None:
            *earlier, used = answer['attempts']
            attempts.extend(earlier)
            path = cache / (hashlib.sha256(url.encode()).hexdigest()+'.nc')
            if path.exists():
                attempts.append(dict(time=used['time'], outcome='cached'))
                return path, url
            if _fetch_with_retries(url, path, used['time'], attempts, tries=address.get('tries'),
                                   html_404_is_missing=bool(address.get('html_404_is_missing'))) == 'fetched':
                return path, url
        elif url:   # this member starts at an hour for which the settled day is too old
            return _newest_served(row, field, valid_time, bounds, cache, attempts)
        asked = []
        def settle(**what):
            _wait_unless_stopped(0)
            attempts.extend(asked)
            note.write_text(json.dumps(dict(what, attempts=asked), indent=1), encoding="utf-8")
        try:
            path, url = _newest_served(row, field, valid_time, bounds, cache, asked)
        except LakeAnalysisUnavailable as e:
            settle(unavailable=str(e))
            raise
        settle(url=url)
        return path, url


#: A refusal that will not change is kept in the lake cache, one small file per address, and the next start of the same
#: case does not ask again.  What counts is table data, the ``refusal`` of a field or of a mirror: ``says`` (the words of the
#: server's own "no such day"; a 404 without them, such as a site's front page or an unknown dataset, is never kept),
#: ``final_after_days`` (how long after its analysis time a day may still be posted) and ``kept_days`` (after which the
#: server is asked all the same).  Breakage it prevents: a start of 20 May 2024 asked NOAA's store for eight times of day,
#: one after another, 5 to 19 s with the card waiting, at every start of the same case (28 Dec 2026).
def _now():
    return datetime.now(timezone.utc)


def _refusal_note(cache, url):
    return cache / (hashlib.sha256(url.encode()).hexdigest()+'.refused.json')


def _final(stamp, asked, rule):
    """True when a day refused at ``asked`` lies so far back that it will not be posted any more."""
    return asked-stamp >= timedelta(days=rule['final_after_days'])


def _remembered(cache, url, stamp, rule):
    """What an earlier start was told about ``url``, or None when it has to be asked.

    A note that cannot be read, is not of this address, has expired, or was written by a clock ahead of this one counts
    for nothing: the address is asked, and a new refusal replaces the note.
    """
    if not rule:
        return None
    try:
        note = json.loads(_refusal_note(cache, url).read_text(encoding="utf-8"))
        asked = utc(note['asked'])
        if (note['url'] == url and _final(stamp, asked, rule)
                and asked <= _now() < asked+timedelta(days=rule['kept_days'])):
            return dict(outcome=str(note['outcome']), said=str(note['said']), remembered=str(note['asked']))
    except Exception:   # whatever is in the file, it must not stop a start
        pass
    return None


def _remember(cache, url, stamp, rule, told):
    """Keep a refusal that is final; a cache that cannot be written only means asking again."""
    asked = _now().replace(microsecond=0)
    if not _final(stamp, asked, rule):
        return
    note = _refusal_note(cache, url)
    partial = _partial_path(note)
    try:
        partial.write_text(json.dumps(dict(url=url, asked=asked.isoformat(), outcome=told['outcome'], said=told['said']),
                                      indent=1), encoding="utf-8")
        replace_file_with_retry(partial, note)
    except OSError:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)


def _says(told, words):
    return any(word in told.get('said', '') for word in words)


def _answer(attempt):
    """One request's answer in words, with the time of asking when an earlier start asked."""
    asked = attempt.get('remembered')
    return attempt['outcome'] + (f' (remembered; asked {asked[:16]}Z)' if asked else '')


def _not_known_yet(rule, field, bounds, cache, template, stamps):
    """``(stamp, address)`` of the days still to ask for: up to the first one in the cache, without the remembered ones."""
    unknown = []
    for stamp in stamps:
        url = format_address(template, field, stamp, bounds)
        if (cache / (hashlib.sha256(url.encode()).hexdigest()+'.nc')).exists():
            break
        if _remembered(cache, url, stamp, rule) is None:
            unknown.append((stamp, url))
    return unknown


def _key(url):
    return unquote(urlsplit(url).path).lstrip('/')


def _refused_as_well(rule, field, bounds, cache, told, when, earlier):
    """Which of the ``earlier`` ``(stamp, address)`` the server refuses too, found without one request after another.

    ``told`` is the definite refusal of the day ``when``.  In this order: the server's own words that a day lies before
    everything it keeps (``nothing_before_says``) hold for each earlier one; ``first_held``, a listing address of an S3
    store, names the first file held from the oldest day's folder on, and an address that sorts before that file is not
    there; the rest are asked together with HEAD where ``head`` says the server answers that.  Only a definite "no" is
    returned.  What stays unknown is asked in its turn as ever, so the newest served day wins as before.
    """
    refused = {}
    if _says(told, rule.get('nothing_before_says', ())):
        refused = {url: dict(outcome=told['outcome'], said=told['said']) for _, url in earlier}
    elif 'first_held' in rule:
        listing = format_address(rule['first_held'], field, earlier[-1][0], bounds)
        after = parse_qs(urlsplit(listing).query)['start-after'][0]
        try:
            with urlopen(listing, timeout=10) as response:
                text = response.read(65536).decode('utf-8', 'replace')
        except (OSError, ValueError):
            text = ''
        held = re.search(r'<Contents>.*?<Key>([^<]*)</Key>', text, re.DOTALL)
        if '<ListBucketResult' in text and (held or '<KeyCount>0</KeyCount>' in text):
            first = html.unescape(held[1]) if held else None
            said = f'the first file held after {after} is {first}' if held else f'no file is held after {after}'
            refused = {url: dict(outcome="not in the server's listing", said=said) for _, url in earlier
                       if after < _key(url) and (first is None or _key(url) < first)}
    unknown = [url for _, url in earlier if url not in refused]
    if rule.get('head') and len(unknown) > 1:
        def code(url):
            try:
                with urlopen(Request(url, method='HEAD'), timeout=10):
                    return 200
            except HTTPError as e:
                return e.code
            except (OSError, ValueError):
                return None
        refused.update((url, dict(outcome='HTTP 404', said=f'to HEAD, after the refusal of {when}'))
                       for url, answer in zip(unknown, _abreast(code, unknown)) if answer == 404)
    for stamp, url in earlier:
        if url in refused:
            _remember(cache, url, stamp, rule, refused[url])
    return refused


def _newest_served(row, field, valid_time, bounds, cache, attempts):
    """Fetch the newest served analysis day inside the row's age limit.

    ``attempts`` (a list) receives one entry per request, so the receipt
    and the run's lake line can say which days were missing and why.  A
    day the server answers for with "no such day" (an HTTP status that is
    not a server failure, or a body that is not NetCDF) moves to the day
    before.  A request the server does not answer (a timeout, a dropped
    connection, HTTP 429/5xx) is tried again on a fresh connection after each
    of :data:`FETCH_RETRY_DELAYS`, then at the field's ``mirrors`` (URL
    templates of the same product, tried in order); an address this machine
    cannot open a connection to is asked once.  If no address answers,
    the fetch stops at once, since an earlier day would meet the same wall,
    and the refusal says so and names the way round it.  An address that did
    not answer is not asked for the days before while another one is left.
    A day refused for good is not asked again by the next start (:func:`_remembered`); after one such refusal, or the
    second refusal of any kind, the days before are settled together (:func:`_refused_as_well`), in the same order.
    """
    label = field.get('dataset', field['name'])
    templates = [address['url'] for address in addresses(field)]
    html_missing = [bool(address.get('html_404_is_missing')) for address in addresses(field)]
    tries = [address.get('tries') for address in addresses(field)]
    limits = [address.get('max_age_hours', row['max_age_hours']) for address in addresses(field)]
    copies = [_is_copy(address) for address in addresses(field)]
    rules = [address.get('refusal') for address in addresses(field)]
    down = unreachable = False
    silent, settled, refusals = set(), {}, [0]*len(templates)
    stamps = analysis_stamps(_reach(row, field), valid_time)
    for number, stamp in enumerate(stamps):
        age = (utc(valid_time)-stamp).total_seconds()/3600
        open_ = [i for i, limit in enumerate(limits) if age <= limit]
        when = stamp.strftime('%Y-%m-%dT%H:%M:%SZ')
        urls = [format_address(t, field, stamp, bounds) for t in templates]
        paths = [cache / (hashlib.sha256(u.encode()).hexdigest()+'.nc') for u in urls]
        cached = next(((paths[i], urls[i]) for i in open_ if paths[i].exists()), None)
        if cached is not None:
            attempts.append(dict(time=when, outcome='cached'))
            return cached
        outcomes = []
        for i in open_:
            if i in silent:
                continue
            rule = rules[i]
            told = settled.get(urls[i]) or _remembered(cache, urls[i], stamp, rule)
            if told is not None:
                attempts.append(dict(time=when, **told))
                outcomes.append('missing')
                continue
            before = len(attempts)
            outcome = _fetch_with_retries(urls[i], paths[i], when, attempts, html_404_is_missing=html_missing[i], tries=tries[i])
            if copies[i]:
                for attempt in attempts[before:]:
                    attempt['copy'] = True
            if outcome == 'fetched':
                return paths[i], urls[i]
            outcomes.append(outcome)
            if outcome == 'missing' and rule and _says(attempts[-1], rule['says']):
                told = attempts[-1]
                _remember(cache, urls[i], stamp, rule, told)
                refusals[i] += 1
                if refusals[i] == 2 or (refusals[i] == 1 and _final(stamp, _now(), rule)):
                    earlier = _not_known_yet(rule, field, bounds, cache, templates[i],
                                             [s for s in stamps[number+1:]
                                              if (utc(valid_time)-s).total_seconds()/3600 <= limits[i]])
                    if earlier:
                        settled.update(_refused_as_well(rule, field, bounds, cache, told, when, earlier))
            if outcome != 'missing' and len(urls) > 1:
                silent.add(i)
        if outcomes and 'missing' not in outcomes:
            down = True
            unreachable = all(o == 'unreachable' for o in outcomes)
            break
    asked = ', '.join(f'{a["time"]} {_answer(a)}' for a in attempts)
    message = (f'{label} served no analysis within {row["max_age_hours"]:g} h before '
               f'{utc(valid_time).strftime("%Y-%m-%dT%H:%MZ")} ({asked})')
    if down:
        reach = (f'no connection could be opened to any of its {len(templates)} address(es) from this machine'
                 if unreachable else f'the server did not answer after {1 + len(FETCH_RETRY_DELAYS)} tries on '
                 f'fresh connections at each of its {len(templates)} address(es)')
        message += (f'; {reach}. Pass the day\'s file with '
                    'lake_state_path, or start the lakes from the forcing (lake_state_source = "forcing")')
    raise LakeAnalysisUnavailable(message)



#: The requests ahead of starts that are still being prepared, in the order they were made.
_AHEAD: list = []
#: Where a runner keeps the requests ahead made inside it (:func:`skips_analysis_on_resume` ends them with it).
_AHEAD_OF_RUNNER = contextvars.ContextVar('gpuwm_lake_ahead_of_runner', default=None)


def _request(row, field, valid_time, bounds, cache):
    """What makes two requests of :func:`acquire_field` the same one."""
    return (str(cache), row['id'], field['name'], row['max_age_hours'], utc(valid_time),
            *(format_address(a['url'], field, utc(valid_time), bounds) for a in addresses(field)))


def _ahead_or_now(row, field, valid_time, bounds, cache, attempts):
    """:func:`acquire_field`, or the answer it already gave ahead of this start (:func:`ask_ahead`), each handed out once."""
    request = _request(row, field, valid_time, bounds, cache)
    for ahead in tuple(_AHEAD):
        answer = ahead.take(request)
        if answer is not None:
            told, given = answer
            attempts.extend(told)
            if isinstance(given, Exception):
                raise given
            return given
    return acquire_field(row, field, valid_time, bounds, cache, attempts)


class _Ahead:
    """One background thread that makes the requests :func:`load_state` is going to make, through the same functions, in
    the same order, and keeps each answer for it.

    Only what is certain is asked.  A row's stand-in is asked when the row gave no water temperature, as
    :func:`_load_standing_in` does; what this thread leaves out, the start asks for itself.
    """

    def __init__(self, starts):
        self.starts, self.stopping, self.planned = starts, threading.Event(), threading.Event()
        self.lock, self.reading, self.answers, self.not_opened = threading.Lock(), set(), {}, _NOT_OPENED.get()
        self.thread = threading.Thread(target=self._run, name='gpuwm-lake-ahead', daemon=True)

    def take(self, request):
        """``(attempts, answer)`` of the oldest such request not handed out yet, once it is there; None if none was made."""
        self.planned.wait()
        with self.lock:
            waiting = self.answers.get(request)
            answer = waiting.pop(0) if waiting else None
        return None if answer is None else answer.result()

    def stop(self):
        """End what is still under way: no thread goes on reading, and no part of a file stays."""
        self.stopping.set()
        with self.lock:
            for response in self.reading:
                with contextlib.suppress(Exception):   # a file:// address has no connection
                    connection = socket.socket(fileno=response.fileno())
                    try:
                        connection.shutdown(socket.SHUT_RDWR)
                    finally:
                        connection.detach()
        self.thread.join(timeout=1)   # one that is still opening a connection stops, with nothing written, when it is told
        with contextlib.suppress(ValueError):
            _AHEAD.remove(self)

    def _plan(self, cfg, valid_time, static, landuse, grid):
        """The requests of one start: ``[(those of a row, those of its stand-in), ...]``, in the order they are made."""
        own = static.get('LAKEMASK') if int(getattr(cfg, 'sf_lake_physics', 0)) == 1 else None
        lakes = (field_formula.compute('own == 1', own=own) if own is not None else
                 field_formula.compute('int64(category) == lake', category=static['LU_INDEX'], lake=int(landuse['ISLAKE'])))
        if not host_arrays.flagged(lakes):
            return []
        lat, lon = (np.asarray(v)[lakes] for v in np.broadcast_arrays(*grid.latlon_mass()))
        source, rows, stands_in = getattr(cfg, 'lake_state_source', 'auto'), source_rows(), True
        if source == 'auto':
            asked = [r for r, inside in automatic_coverage(lat, lon) if inside > 0]
            asked = asked if _combines(asked) else asked[:1]
        else:
            parts = combined_rows(rows[source], rows)
            stands_in = parts is not None or bool(rows[source].get('lake_fill'))
            asked = [rows[source]] if parts is None else [
                r for r in parts if int(coordinate_coverage(lat, lon, r)['covered']) > 0]
        def requests(row):
            """None for a row that is not certain."""
            made = []
            for part in _tiles_inside(row, lat, lon):
                if (not all(k in part for k in ('south', 'north', 'west', 'east')) or any('url' not in f for f in part['field'])
                        or part['research_only'] and getattr(cfg, 'lake_state_accept_licence', '') != part['licence']):
                    return None   # its extent follows the cells asked for together, or the start refuses it
                folder, bounds = _cache_folder(None), _bounds(part, lat, lon)
                for field in _dated_fields(part, valid_time):
                    made.append((part, field, valid_time, bounds, folder, Future()))
            return made
        groups = [(requests(row), requests(rows[row['stand_in']]) if stands_in and row.get('stand_in') in rows else [])
                  for row in asked]
        return [(first, others or []) for first, others in groups if first is not None]

    def _ask(self, request):
        *what, answer = request
        attempts = []
        try:
            given = acquire_field(*what, attempts)
        except Exception as error:   # it appears where the start asks for this file
            given = error
        if not self.stopping.is_set():
            answer.set_result((attempts, given))
        return what[1]['name'] == 'water_temperature' and not isinstance(given, Exception)

    def _run(self):
        _ASKING_AHEAD.set(self)
        _NOT_OPENED.set(self.not_opened)   # the start's own
        plan = []
        try:
            for start in self.starts:
                # A start that cannot be planned is asked for in its place, and says there what is wrong with it.
                with contextlib.suppress(Exception):
                    plan += self._plan(*start)
            for *what, answer in (r for group in plan for part in group for r in part):
                self.answers.setdefault(_request(*what), []).append(answer)
            self.planned.set()
            for asked, stand_ins in plan:
                if not any(_abreast(self._ask, asked)):
                    _abreast(self._ask, stand_ins)
                else:
                    for request in stand_ins:
                        request[-1].set_result(None)
        except _Stopped:
            pass
        finally:
            self.planned.set()
            for *_, answer in (r for group in plan for part in group for r in part):
                if not answer.done():
                    answer.set_result(None)


def ask_ahead(starts):
    """Make the lake requests of a start now, in the background, while its case is still being restored.

    ``starts()`` gives ``(run configuration, start time, static fields, land-use identity, grid)`` of every domain whose
    physics start is ahead, in that order; what is wrong with one is left for the start itself to say.  :func:`load_state` then takes the answers instead of asking.  Breakage it
    prevents: the analysis was asked for inside ``initialize_physics``, so the card waited for a slow server, or for a
    file of 54 MB and more, although the case had been known for 8 to 14 s (28 Dec 2026).  Nothing is asked for a run that
    restores its lakes, keeps the forcing's, or reads a file of its own.  The runner's end ends the request.
    """
    runner = _AHEAD_OF_RUNNER.get()
    if runner is None or _RESUME_SOURCE.get() is not None:
        return
    try:
        starts = [s for s in starts() if s[1] is not None and getattr(s[0], 'lake_state_source', 'auto') != 'forcing'
                  and not getattr(s[0], 'lake_state_path', '')]
    except Exception:
        return
    if not starts:
        return
    ahead = _Ahead(starts)
    _AHEAD.append(ahead)
    try:
        ahead.thread.start()
    except RuntimeError:   # no thread to be had: the start asks for itself
        _AHEAD.remove(ahead)
        return
    runner.append(ahead)


@contextlib.contextmanager
def _ending_requests_ahead():
    made = []
    token = _AHEAD_OF_RUNNER.set(made)
    try:
        yield
    finally:
        _AHEAD_OF_RUNNER.reset(token)
        for ahead in made:
            ahead.stop()


def coordinate_coverage(latitude, longitude, row):
    """Rust request envelope and in-source count; Python only marshals arrays."""
    from gpuwm.ingest.cpu_backend import masked_fields_cpu_backend, host_step_workers
    backend = masked_fields_cpu_backend()
    arrays = [np.ascontiguousarray(v, np.float64) for v in (latitude, longitude)]
    if arrays[0].shape != arrays[1].shape:
        raise ValueError('lake request coordinates must have identical shapes')
    entry = backend._library.gpuwm_lake_state_coverage_f64
    ptr = ctypes.c_void_p
    entry.argtypes = [ptr, ptr, ctypes.c_size_t] + [ctypes.c_double]*4 + [ptr, ctypes.c_size_t]
    entry.restype = ctypes.c_int32
    out = np.empty(5, np.float64)
    rc = entry(*(ptr(a.ctypes.data) for a in arrays), arrays[0].size,
        row.get('south', -90.), row.get('north', 90.), row.get('west', -180.), row.get('east', 180.),
        ptr(out.ctypes.data), host_step_workers(backend))
    if rc:
        raise ValueError(f'lake request has no finite geographic coordinates (native status {rc})')
    return dict(zip(('south', 'north', 'west', 'east', 'covered'), map(float, out)))


def _extent(row):
    """A row's declared extent in words, or None for a row with none (it covers everywhere)."""
    if not all(k in row for k in ('south', 'north', 'west', 'east')):
        return None
    lon = lambda v: f'{abs(v):.1f}{"W" if v < 0 else "E"}'
    lat = lambda v: f'{abs(v):.1f}{"S" if v < 0 else "N"}'
    return f'{lat(row["south"])} to {lat(row["north"])}, {lon(row["west"])} to {lon(row["east"])}'


def automatic_coverage(latitude, longitude, path=TABLE):
    """Each automatic row, in table order, with how many of these points its extent holds.

    THE ``auto`` decision, made in one place: the run asks the first row
    that holds any of the domain's lake cells (:func:`load_state`), and the
    plan asks the same question of the domain's own cells before the lake
    mask exists (:func:`plan_sentence`).  Lake cells are domain cells, so a
    domain no row reaches gets no request at the start and none in the
    plan.  Breakage it prevents (defect 3 of the 2026-11-12 card runs): the plan
    decided from the padded fetch area, or from nothing on the met_em door,
    and promised a GLSEA request for open Atlantic at 31N, for the Beaufort
    Sea and for Oklahoma, none of which the run made.  The count is the
    Rust coverage entry the run already uses.
    """
    return [(row, int(coordinate_coverage(latitude, longitude, row)['covered']))
            for row in source_rows(path).values() if row.get('automatic', False)]


def _combines(rows_asked):
    """True when a start must combine its rows lake by lake, rather than take one row as before.

    More than one row holds lake cells, or the one row fills a lake from its
    own covered cells.  A start of one plain row (GLSEA alone, today's
    ``auto``) is read exactly as it always was.
    """
    return len(rows_asked) > 1 or any(r.get('lake_fill') for r in rows_asked)


def asks_by_lake(source, latitude=None, longitude=None):
    """Whether a start from ``source`` needs each lake cell's lake (connected water body).

    The driver labels the lakes only then (:func:`initialize_surface`), so a
    start that takes one plain row computes nothing new.  Without cell
    coordinates ``auto`` is judged on the table alone.
    """
    if source in ('forcing',):
        return False
    rows = source_rows()
    if source != 'auto':
        row = rows.get(source)
        return row is not None and (combined_rows(row, rows) is not None or bool(row.get('lake_fill')))
    if latitude is None:
        return _combines([r for r in rows.values() if r.get('automatic', False)])
    return _combines([r for r, inside in automatic_coverage(latitude, longitude) if inside > 0])


def load_state(source, valid_time, lat, lon, *, path='', accept_licence='', cache=None, lakes=None):
    """Sample canonical fields and return provenance, ages, coverage and errors.

    ``lakes`` gives each target cell's lake (any integer label, one per
    connected water body).  A start that combines rows (:func:`_combines`)
    uses it to take each lake from one source; without it every cell is a
    lake of its own.
    """
    started = time.monotonic()
    rows = source_rows()
    if source == 'auto':
        checked = automatic_coverage(lat, lon)
        asked = [r for r, inside in checked if inside > 0]
        if not asked:
            # Which rows were asked, and how many lake cells each holds, so
            # the run record says which source it would have used, and why
            # none was.
            return {}, dict(schema='gpuwm.lake-init.v1', status='outside_source_coverage', requested=source,
                            source='forcing', target_cells=int(np.size(lat)), analysis_fetch='none',
                            checked=[dict(source=r['id'], extent=_extent(r), lake_cells_inside=inside)
                                     for r, inside in checked])
        if _combines(asked):
            return combine_sources(source, asked, valid_time, lat, lon, lakes=lakes,
                                   accept_licence=accept_licence, cache=cache, started=started)
        return _load_standing_in(asked[0], source, valid_time, lat, lon, accept_licence=accept_licence,
                                 cache=cache, started=started)
    else:
        if source not in rows:
            raise ValueError(f'unknown lake-state source {source!r}; choices: auto, forcing, {", ".join(rows)}')
        row = rows[source]
        parts = combined_rows(row, rows)
        if parts is not None:
            if path:
                raise ValueError(f'lake source {source} reads each of its sources at its own address; '
                                 'lake_state_path names one file')
            asked = [r for r in parts if int(coordinate_coverage(lat, lon, r)['covered']) > 0]
            return combine_sources(source, asked, valid_time, lat, lon, lakes=lakes,
                                   accept_licence=accept_licence, cache=cache, started=started,
                                   listed=[r['id'] for r in parts])
        if row.get('lake_fill'):
            return combine_sources(source, [row], valid_time, lat, lon, lakes=lakes, path=path,
                                   accept_licence=accept_licence, cache=cache, started=started)
    return _load_row(row, source, valid_time, lat, lon, path=path, accept_licence=accept_licence,
                     cache=cache, started=started)


def _load_standing_in(row, source, valid_time, lat, lon, **how):
    """:func:`_load_row`, and when the row has no water temperature to give, the row it names in ``stand_in``.

    Breakage it prevents: GLSEA has one server; when it was down (23 Dec 2026) every lake kept the forcing's own
    temperature, which in a GFS start was 1.0 to 1.8 C below GLSEA's of the day before.  What the first row did serve is kept.
    """
    values, receipt = _load_row(row, source, valid_time, lat, lon, strict=False, **how)
    other = source_rows().get(row.get('stand_in', ''))
    if other is None or 'water_temperature' in values or how.get('path'):
        return values, receipt
    theirs, stood_in = _load_row(other, source, valid_time, lat, lon, strict=False, **{**how, 'started': None})
    if not theirs:
        receipt['errors'] += [f'{other["id"]}, which stands in for it: {e}' for e in stood_in['errors']]
        return values, receipt
    return {**theirs, **values}, dict(stood_in, records=stood_in['records']+receipt['records'],
                                      uncovered_targets={**stood_in['uncovered_targets'], **receipt['uncovered_targets']},
                                      stands_in_for=dict(source=row['id'], errors=receipt['errors'],
                                                         fetch_attempts=receipt['fetch_attempts']))


def _tiles_inside(row, lat, lon):
    """The files a row served as several is read from for these cells; the row alone when it is served whole."""
    tiles = tile_rows(row)
    if tiles[0] is row:
        return tiles
    return [t for t in tiles if int(coordinate_coverage(lat, lon, t)['covered']) > 0] or tiles[:1]


def _cache_folder(cache):
    folder = Path(cache or os.environ.get('GPUWM_LAKE_STATE_CACHE', str(Path.home()/'.gpuwm/cache/lake-state')))
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _bounds(row, lat, lon):
    # THE REQUEST IS THE SOURCE'S WHOLE DECLARED EXTENT, not the targets'
    # envelope.  Cropped to the targets, the same lake cell was sampled from
    # a different grid window depending on which other cells were asked for
    # in the same call, and the bilinear weights moved by a last-place bit:
    # the resident 5 km CONUS run and its slab-built streamed twin
    # disagreed by up to 3e-8 in 13 Great Lakes ice-fraction cells (X12).
    # A row with no declared extent keeps the envelope crop.
    if all(key in row for key in ('south', 'north', 'west', 'east')):
        return {key: row[key] for key in ('south', 'north', 'west', 'east')}
    envelope = coordinate_coverage(lat, lon, row)
    return dict(south=max(row.get('south', -90.), envelope['south']-.04),
                north=min(row.get('north', 90.), envelope['north']+.04),
                west=max(row.get('west', -180.), envelope['west']-.04),
                east=min(row.get('east', 180.), envelope['east']+.04))


def _dated_fields(row, valid_time):
    """The row's fields that the start's date calls for."""
    date = utc(valid_time).date().isoformat()
    return [f for f in row['field'] if f.get('start', '0000') <= date <= f.get('end', '9999')]


def _load_tiles(row, source, valid_time, lat, lon, *, strict, started, **how):
    """One row served as several files: each cell takes the first file that has a value there."""
    from gpuwm.ingest.field_formula import compute
    from gpuwm.ingest.host_arrays import how_many
    inside = _tiles_inside(row, lat, lon)
    values, receipt = {}, None
    with ThreadPoolExecutor(max_workers=len(inside)) as executor:
        loaded = [executor.submit(contextvars.copy_context().run, _load_row, tile, source, valid_time, lat, lon, strict=False, **how)
                  for tile in inside]
        loaded = [future.result() for future in loaded]
    for tile, (part, told) in zip(inside, loaded):
        name = tile['field'][0]['dataset']
        told['errors'] = [f'{name} {e}' for e in told['errors']]
        told['fetch_attempts'] = {f'{name} {field}': a for field, a in told['fetch_attempts'].items()}
        for field, data in part.items():
            values[field] = (compute('where(isfinite(first), first, next)', first=values[field], next=data)
                             if field in values else data)
        if receipt is None:
            receipt = told
        else:
            receipt['records'] += told['records']
            receipt['errors'] += told['errors']
            receipt['fetch_attempts'].update(told['fetch_attempts'])
    cells = int(lat.size)
    uncovered = {f: cells-how_many(v, 'finite') for f, v in values.items()}
    receipt.update(uncovered_targets={f: n for f, n in uncovered.items() if n}, wall_seconds=time.monotonic()-started,
                   status=('partial_forcing_fallback' if receipt['errors'] or any(uncovered.values()) else 'bound')
                   if values else 'forcing_fallback')
    if receipt['errors'] and (source != 'auto' if strict is None else strict):
        raise ValueError('explicit lake-state source incomplete: '+'; '.join(receipt['errors']))
    return values, receipt


def _load_row(row, source, valid_time, lat, lon, *, path='', accept_licence='', cache=None, started=None,
              strict=None):
    """One row's fields at the target cells: what :func:`load_state` did for its one row, unchanged.

    ``strict`` (default: an explicit, non-``auto`` request) refuses an
    incomplete row; a row read as one part of a combined start reports its
    errors in its receipt instead, and its lakes go to the next source.
    """
    started = time.monotonic() if started is None else started
    if 'tiles' in row and not path:
        return _load_tiles(row, source, valid_time, lat, lon, strict=strict, started=started,
                           accept_licence=accept_licence, cache=cache)
    if row['research_only'] and accept_licence != row['licence']:
        raise ValueError(f'lake source {row["id"]} requires lake_state_accept_licence={row["licence"]!r}; its data cannot be a default')
    if not path and any('url' not in f for f in row['field']):
        raise ValueError(f'lake source {row["id"]} requires lake_state_path to an acquired CF NetCDF file')
    cache, bounds = _cache_folder(cache), _bounds(row, lat, lon)
    fields = _dated_fields(row, valid_time)
    asked = {}
    def read(field):
        attempts = asked.setdefault(field['name'], [])
        p, url = (Path(path), None) if path else _ahead_or_now(row, field, valid_time, bounds, cache, attempts)
        form_row, form_field = address_form(row, field, url, valid_time, bounds)
        data, evidence = decode_field(p, form_row, form_field, valid_time, lat, lon)
        evidence['url'] = url
        if _copy_root() and url is not None:
            evidence['read_from'] = 'copy' if url.startswith(_copy_root()) else 'server'
        evidence['attempts'] = attempts
        return field['name'], data, evidence
    values, records, errors = {}, [], []
    with ThreadPoolExecutor(max_workers=max(1, min(4, len(fields)))) as executor:
        futures = [(f, executor.submit(contextvars.copy_context().run, read, f)) for f in fields]
        for f, future in futures:
            try:
                name, data, record = future.result()
                values[name] = data
                records.append(record)
            except LakeAnalysisUnavailable as e:
                errors.append(f'{f["name"]}: {e}')
            except (OSError, ValueError, RuntimeError, KeyError) as e:
                errors.append(f'{f["name"]}: {type(e).__name__}: {e}')
    uncovered = {r['field']: int(lat.size)-r['covered_targets'] for r in records if r['covered_targets'] < lat.size}
    receipt = dict(schema='gpuwm.lake-init.v1', source=row['id'], requested=source,
        fetch_attempts={name: list(a) for name, a in asked.items()}, licence=row['licence'],
        licence_url=row['licence_url'], citation=row['citation'], records=records, errors=errors,
        status=('partial_forcing_fallback' if errors or uncovered else 'bound') if values else 'forcing_fallback', uncovered_targets=uncovered, wall_seconds=time.monotonic()-started,
        target_cells=int(lat.size), interpolation='Rust local bilinear, finite donors only, no extrapolation',
        profile_rule='CLM lakeini surface-constrained profile; supplied bottom/mixed-layer/shape fields use an integral-shape power profile',
        ice_rule='thickness times horizontal concentration distributed top-down as equivalent ice volume; concentration alone retains the lakeini thickness prior, reported as unobserved')
    if errors and (source != 'auto' if strict is None else strict):
        raise ValueError('explicit lake-state source incomplete: '+'; '.join(errors))
    return values, receipt


#: How a combined start takes its lakes, in words, for the receipt and the run's line.
LAKE_RULE = ('each lake (a 4-connected set of lake cells) takes the first listed source that covers it; '
             'a source with lake_fill = "median" covers a lake when at least lake_fill_min_coverage of its '
             'cells have a value, and then sets every cell of it, an uncovered cell to the median of the '
             'covered ones; a source without lake_fill sets the cells it covers, as a single source does; '
             'a lake no source covers keeps the forcing')


def _array_module(values):
    try:
        import cupy
        return cupy.get_array_module(values)
    except ImportError:
        return np


def lake_medians(values, inverse, count, xp=np):
    """Median of each lake's finite values (NaN for a lake with none): one sort, no loop over lakes."""
    finite = xp.isfinite(values)
    label, value = inverse[finite], values[finite]
    medians = xp.full(count, np.nan, np.float64)
    if int(label.size) == 0:
        return medians
    order = xp.lexsort(xp.stack([value, label.astype(np.float64)]))
    label, value = label[order], value[order]
    size = xp.bincount(label, minlength=count)
    start = xp.cumsum(size) - size
    has = size > 0
    low, high = (start + (size - 1) // 2)[has], (start + size // 2)[has]
    medians[has] = 0.5 * (value[low] + value[high])
    return medians


def combine_lake_values(parts, lakes, xp=None):
    """Take each lake from the first of ``parts`` that covers it (:data:`LAKE_RULE`).

    ``parts`` is ``[(row, values), ...]`` in the order asked, ``values`` a
    dict of field name to one value per target cell (NaN where the row has
    none).  ``lakes`` labels each target cell's lake.  Runs on the arrays'
    own device (CuPy in the driver).  Returns ``(values, counts)``: the
    combined fields (NaN where the forcing is kept) and, per part, the cells
    it set, the lakes it took, the cells it filled with a lake median, and
    the lakes it saw but covered too little.
    """
    xp = _array_module(lakes) if xp is None else xp
    lakes = xp.asarray(lakes)
    _, inverse = xp.unique(lakes, return_inverse=True)
    inverse = inverse.reshape(-1)
    count = int(inverse.max()) + 1 if inverse.size else 0
    size = xp.bincount(inverse, minlength=count).astype(np.float64)
    claimed = xp.zeros(count, bool)
    combined, counts = {}, []
    for row, values in parts:
        entry = dict(source=row['id'], set_cells=0, lakes=0, filled_cells=0, lakes_below_minimum=0)
        counts.append(entry)
        if not values:
            continue
        key = 'water_temperature' if 'water_temperature' in values else next(iter(values))
        covered_cell = xp.isfinite(xp.asarray(values[key], np.float64))
        covered = xp.bincount(inverse, weights=covered_cell.astype(np.float64), minlength=count)
        fill = row.get('lake_fill')
        if fill not in (None, 'median'):
            raise ValueError(f'lake-state row {row["id"]}: lake_fill = {fill!r}; the one fill is "median"')
        minimum = float(row.get('lake_fill_min_coverage', 0.0)) if fill else 0.0
        takes = (~claimed) & (covered > 0) & (covered >= minimum * size)
        entry['lakes_below_minimum'] = int(((~claimed) & (covered > 0) & ~takes).sum())
        cell_takes = takes[inverse]
        for name, data in values.items():
            data = xp.asarray(data, np.float64)
            target = combined.setdefault(name, xp.full(lakes.shape, np.nan, np.float64))
            if fill:
                data = xp.where(xp.isfinite(data), data, lake_medians(data, inverse, count, xp)[inverse])
            target[cell_takes] = data[cell_takes]
            if name == key:
                entry['set_cells'] = int((cell_takes & xp.isfinite(data)).sum())
                entry['filled_cells'] = int((cell_takes & xp.isfinite(data) & ~covered_cell).sum())
        entry['lakes'] = int(takes.sum())
        claimed |= takes
    return combined, counts


def combine_sources(requested, rows_asked, valid_time, lat, lon, *, lakes=None, path='', accept_licence='',
                    cache=None, started=None, listed=None):
    """A start from several rows, lake by lake, with one receipt that says what each source set.

    Each row is read as it would be alone, but a row that fails (a server
    down, a day not served, a licence not accepted) does not stop the run:
    its error is in the receipt and the run's line, and its lakes go to the
    next row, then to the forcing.  ``listed`` is a combining row's own list,
    for the receipt, when some of its rows hold none of the lake cells.
    """
    started = time.monotonic() if started is None else started
    lakes = np.arange(np.size(lat)) if lakes is None else lakes
    parts, components = [], []
    for row in rows_asked:
        try:
            values, receipt = _load_standing_in(row, requested, valid_time, lat, lon, path=path,
                                                accept_licence=accept_licence, cache=cache)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            values, receipt = {}, dict(source=row['id'], status='refused', records=[],
                                       errors=[f'{type(error).__name__}: {error}'])
        parts.append((row, values))
        components.append(receipt)
    values, counts = combine_lake_values(parts, lakes)
    xp = _array_module(lakes)
    cells = int(np.size(lat))
    key = 'water_temperature'
    kept = cells - (int(xp.isfinite(values[key]).sum()) if key in values else 0)
    errors = [f'{c["source"]}: {e}' for c in components for e in c.get('errors', ())]
    sources = []
    for receipt, entry in zip(components, counts):
        sources.append(dict(entry, status=receipt.get('status'), records=receipt.get('records', []),
                            errors=receipt.get('errors', []), fetch_attempts=receipt.get('fetch_attempts', {}),
                            licence=receipt.get('licence'), citation=receipt.get('citation')))
    receipt = dict(schema='gpuwm.lake-init.v1', status='combined' if values else 'forcing_fallback',
                   requested=requested, source='+'.join(r['id'] for r in rows_asked),
                   listed=listed or [r['id'] for r in rows_asked], lake_rule=LAKE_RULE,
                   lakes=int(xp.unique(xp.asarray(lakes)).size), sources=sources, forcing_cells=kept,
                   records=[r for s in sources for r in s['records']], errors=errors,
                   uncovered_targets={name: cells - int(xp.isfinite(v).sum()) for name, v in values.items()},
                   wall_seconds=time.monotonic() - started, target_cells=cells,
                   interpolation='Rust local bilinear, finite donors only, no extrapolation; per-lake median on the device')
    return values, receipt


def _hour(text):
    return utc(text).strftime('%Y-%m-%dT%H:%MZ')


def _missed(attempt, record):
    """One request that gave nothing, in words."""
    when = f'{attempt["time"][:16]}Z'
    if attempt.get('copy'):
        return f' (the copy has no {when})'
    if record.get('valid_time') and utc(attempt['time']) == utc(record['valid_time']):
        return f' (the server, asked for {when}: {_answer(attempt)})'
    return f' (the newer {when}: {_answer(attempt)})'


def describe(receipt):
    """The run's one lake-state line: what the lakes started from, and why.

    Every status gets a line, so a run never leaves the reader to infer
    from silence that its lakes came from the forcing.  A fallback starts
    with WARNING and names each day the source was asked for and what it
    answered.
    """
    status = receipt.get('status')
    requested = receipt.get('requested', receipt.get('source', 'auto'))
    tail = f'; receipt {receipt["receipt_path"]}' if receipt.get('receipt_path') else ''
    if status == 'retained_forcing':
        return f'lake state: forcing, because {receipt.get("reason", "lake_state_source = " + repr(requested))}' + tail
    if status == 'store_buffer':
        return 'lake state: gathered from the prepared store; no lake analysis requested' + tail
    if status == 'restored_from_checkpoint':
        before = receipt.get('start_up_bind') or {}
        overwritten = (f'; the start-up bind ({before.get("status")}, {before.get("source", "?")}) '
                       'was overwritten by it' if before.get('status') else
                       '; no lake analysis was fetched' if receipt.get('analysis_fetch') == 'skipped'
                       else '')
        where = f' {receipt["checkpoint"]}' if receipt.get('checkpoint') else ''
        return f'lake state: restored from {receipt.get("source")}{where}{overwritten}'
    if status == 'restore_pending':
        return f'lake state: to be restored from {receipt.get("source")}; no lake analysis is fetched'
    if status == 'no_lake_cells':
        return 'lake state: no lake cells in this domain; no lake analysis requested' + tail
    if status == 'outside_source_coverage':
        cells = receipt.get('target_cells')
        checked = '; '.join(
            f'{c["source"]} covers {c["extent"] or "its extent"} and holds {c["lake_cells_inside"]}'
            + (f' of the {cells}' if cells is not None else '')
            for c in receipt.get('checked', ()))
        return ('lake state: forcing, because no automatic lake analysis covers this domain\'s lake cells '
                f'(lake_state_source = {requested!r}' + (f'; {checked}' if checked else '')
                + '); no lake analysis requested' + tail)
    if status == 'missing_time_or_coordinates':
        return ('WARNING lake state: forcing, because this route gave the lake binding no start time '
                'or surface coordinates' + tail)
    if 'sources' in receipt:
        return _describe_combined(receipt, requested, tail)
    source = receipt.get('source', '?')
    bound = {}
    for record in receipt.get('records', ()):
        bound.setdefault((record.get('valid_time'), record.get('age_hours'), record.get('read_from')), []).append(record['field'])
    place = {'copy': ", read from this site's own daily copy", 'server': ', read from its public server'}
    used = '; '.join(
        f'{source} {", ".join(dict.fromkeys(names))} from the analysis of {_hour(when)} ({age:g} h before the start){place.get(where, "")}'
        for (when, age, where), names in bound.items() if when is not None)
    missed = ''.join(dict.fromkeys(_missed(a, record) for record in receipt.get('records', ())
                                   for a in record.get('attempts', ())[:-1]))
    errors = '; '.join(receipt.get('errors', ()))
    replaced = receipt.get('stands_in_for')
    if replaced:
        # The advice to pass a file by hand is for a start that got nothing.
        why = '; '.join(e.partition('. Pass the day')[0] for e in replaced['errors'])
        missed += f', in place of {replaced["source"]}, which gave no water temperature ({why})'
    uncovered = receipt.get('uncovered_targets') or {}
    cells = receipt.get('temperature_bound_cells', receipt.get('ice_fraction_bound_cells'))
    where = f' in {cells} of {receipt.get("target_cells")} lake cells' if cells is not None else ''
    if receipt.get('ice_run_cells'):
        where += f', {receipt["ice_run_cells"]} of them run as ice'
    if status == 'bound':
        return f'{"WARNING " if replaced else ""}lake state: {used}{missed}{where}' + tail
    if status == 'forcing_fallback':
        return f'WARNING lake state: forcing, because {source} gave nothing usable: {errors}' + tail
    # Inland lakes the analysis grid does not reach are expected and said
    # plainly; a failed field or a refused value is a WARNING.
    parts = [f'{"WARNING " if errors or replaced else ""}lake state: {used}{missed}{where}']
    if errors:
        parts.append(f'forcing for the rest, because {errors}')
    if uncovered:
        parts.append('forcing for cells outside the analysis: ' + ', '.join(f'{k} {v}' for k, v in uncovered.items()))
    return '; '.join(parts) + tail


def _describe_combined(receipt, requested, tail):
    """A combined start's line: per source, the lake cells it set, from which analysis, then the forcing's."""
    cells = receipt.get('target_cells')
    parts = []
    for part in receipt['sources']:
        days = sorted({(r.get('valid_time'), r.get('age_hours')) for r in part.get('records', ())
                       if r.get('valid_time')}, key=lambda d: d[0])
        when = ', '.join(f'{_hour(t)} ({a:g} h before the start)' for t, a in days)
        text = f'{part["source"]} set {part["set_cells"]:,} in {part["lakes"]:,} lakes'
        if part.get('filled_cells'):
            text += f' ({part["filled_cells"]:,} of them by their lake\'s median)'
        if when:
            text += f' from the analysis of {when}'
        if part.get('lakes_below_minimum'):
            text += f'; {part["lakes_below_minimum"]:,} lakes it saw too little of kept the next source'
        if part.get('errors'):
            text += ' (WARNING: ' + '; '.join(part['errors']) + ')'
        elif part.get('status') == 'forcing_fallback' or not part.get('records'):
            text += ' (it served nothing)'
        parts.append(text)
    kept = receipt.get('forcing_cells')
    if kept is not None:
        parts.append(f'forcing kept {kept:,}')
    head = 'WARNING lake state' if receipt.get('errors') else 'lake state'
    return (f'{head}: {requested}, each lake from the first source that covers it, '
            f'of {cells:,} lake cells in {receipt.get("lakes", 0):,} lakes: ' + '; '.join(parts) + tail)


def _area_bounds(area):
    """``south,west,north,east`` from a fetch area string, or None when it is not one."""
    try:
        south, west, north, east = (float(v) for v in str(area).split(','))
    except (TypeError, ValueError):
        return None
    return dict(south=south, west=west, north=north, east=east)


def _overlaps(row, box):
    if box is None or not all(k in row for k in ('south', 'north', 'west', 'east')):
        return None
    return (box['south'] <= row['north'] and box['north'] >= row['south']
            and box['west'] <= row['east'] and box['east'] >= row['west'])


def _offer_combined(row, held=None):
    """One source of a combined start, for the plan: what it is, where, its age limit and its fill rule."""
    extent = _extent(row)
    where = f'inside {extent}' if extent else 'anywhere'
    fill = (f', a lake it covers at least {float(row.get("lake_fill_min_coverage", 0)):.0%} of filled by '
            'its median' if row.get('lake_fill') else '')
    holds = f', holding {held}' if held else ''
    return (f'{row["id"]} ({row["citation"]}; {where}{holds}; the newest analysis up to '
            f'{row["max_age_hours"]:g} h old{fill})')


def plan_sentence(cfg, *, start_time=None, area=None, domain=None, lakes=None):
    """The plan's and dry run's lake-state line, from the config and the source table.

    It names what the run will ask for before anything is spent; the run's
    own line (:func:`describe`) then says what it got.  ``domain`` is the
    root domain's cell latitudes and longitudes: with it, ``auto`` is
    decided by :func:`automatic_coverage`, the run's own test, so a domain
    no automatic row reaches is told that nothing is requested.  Without
    it (a configuration with no projection) the fetch area stands in.

    A row the domain does reach is named WITH ITS CONDITION, because the
    plan is written before the lake mask exists: the run asks the row only
    if a lake cell is inside its extent (:func:`load_state`).  Breakage it
    prevents: a domain whose corner enters GLSEA's box while its lakes lie
    south of it (the Ohio valley) was told "the run asks glsea", and the
    run, counting lake cells, asked nothing.

    ``lakes`` is the latitudes and longitudes of the domain's LAKE cells,
    for a door whose input files already hold the lake mask
    (:func:`input_lake_cells`).  With them the plan makes the run's
    decision outright, on the cells and through the count
    :func:`load_state` uses: which row is asked and how many lake cells
    it holds, or that none is asked, with no condition left to read.
    """
    source = getattr(cfg, 'lake_state_source', 'auto')
    if source == 'forcing':
        return 'lake state: forcing (lake_state_source = "forcing"); no lake analysis is requested'
    rows = source_rows()
    if source != 'auto':
        row = rows.get(source)
        if row is None:
            return f'lake state: {source!r} is not a lake-state source; choices: auto, forcing, {", ".join(rows)}'
        parts = combined_rows(row, rows)
        if parts is not None:
            return (f'lake state: {row["id"]} ({row["citation"]}) -- at the start the run asks, in this order, '
                    + '; '.join(_offer_combined(r) for r in parts)
                    + f'; {LAKE_RULE}; a source that is not served is said with a WARNING and its lakes go to '
                    'the next')
        where = getattr(cfg, 'lake_state_path', '')
        if not where:
            # A row whose fields all carry a download address is fetched at
            # the start (acspo-l3s); only a row without one reads a file.
            where = (f'the newest analysis it serves within {row["max_age_hours"]:g} h, downloaded at the start'
                     if all('url' in f for f in row['field']) else 'its acquired file (lake_state_path)')
        return (f'lake state: {row["id"]} ({row["citation"]}) from {where}; a missing or incomplete '
                'field stops the run')
    when = '' if start_time is None else f' before {_hour(start_time.isoformat() if hasattr(start_time, "isoformat") else start_time)}'
    if lakes is not None:
        latitude, longitude = lakes
        count = int(np.size(latitude))
        if count == 0:
            return 'lake state: no lake cells in this domain; no lake analysis is requested'
        checked = automatic_coverage(latitude, longitude)
        holding = [(row, inside) for row, inside in checked if inside > 0]
        if _combines([row for row, _ in holding]):
            return ('lake state: auto -- at the start the run asks, in this order, '
                    + '; '.join(_offer_combined(row, f'{inside} of the domain\'s {count} lake cells')
                                for row, inside in holding)
                    + f'; {LAKE_RULE}; lake_state_source = "forcing" skips the requests')
        # load_state takes the first row that holds a lake cell, in table order.
        asked = next(((row, inside) for row, inside in checked if inside > 0), None)
        if asked is None:
            held = '; '.join(f'{row["id"]} covers only {_extent(row)} and holds none of them'
                             for row, _ in checked if _extent(row) is not None)
            return ('lake state: forcing (lake_state_source = "auto", and no automatic lake analysis covers '
                    f'this domain\'s {count} lake cells' + (f': {held}' if held else '') + '); the lakes '
                    'keep the forcing\'s own state and no lake analysis is requested')
        row, inside = asked
        extent = _extent(row)
        holds = (f'which holds all {count} of the domain\'s lake cells' if extent is None else
                 f'whose extent {extent} holds {inside} of the domain\'s {count} lake cells')
        return (f'lake state: auto -- at the start the run asks {row["id"]} ({row["citation"]}; the newest '
                f'analysis posted up to {row["max_age_hours"]:g} h{when}), {holds}; lake cells the analysis '
                'does not cover keep the forcing\'s lake state, as all of them do, with a WARNING, when it '
                'is not served; lake_state_source = "forcing" skips the request')
    if domain is not None:
        latitude, longitude = domain
        checked = automatic_coverage(latitude, longitude)
        candidates = [(row, f', where {inside} of the domain\'s {int(np.size(latitude))} cells are')
                      for row, inside in checked if inside > 0]
        if not candidates:
            reach = '; '.join(f'{row["id"]} covers only {_extent(row)}' for row, _ in checked
                              if _extent(row) is not None)
            return ('lake state: forcing (lake_state_source = "auto", and no automatic lake analysis reaches '
                    'this domain' + (f': {reach}' if reach else '') + '); the lakes keep the forcing\'s own '
                    'state and no lake analysis is requested')
    else:
        box = _area_bounds(area)
        candidates = [(row, '') for row in rows.values()
                      if row.get('automatic', False) and _overlaps(row, box) is not False]
        if not candidates:
            return ('lake state: forcing (lake_state_source = "auto", and no automatic lake analysis covers '
                    'the fetch area); no lake analysis is requested')
    def offer(row, held):
        extent = _extent(row)
        condition = ('if the domain has a lake cell' if extent is None else
                     f'if any of the domain\'s lake cells is inside {extent}{held}')
        return (f'{row["id"]} ({row["citation"]}; the newest analysis posted up to '
                f'{row["max_age_hours"]:g} h{when}) {condition}')
    if _combines([row for row, _ in candidates]):
        return ('lake state: auto -- at the start the run asks, in this order, each that holds a lake cell: '
                + '; '.join(_offer_combined(row) for row, _ in candidates)
                + f'; {LAKE_RULE}; lake_state_source = "forcing" skips the requests')
    offers = [offer(row, held) for row, held in candidates]
    # load_state takes the first row that holds a lake cell, in table order.
    asks = offers[0] if len(offers) == 1 else ('the first of these that applies: '
                                              + '; '.join(offers))
    return ('lake state: auto -- at the start the run asks ' + asks
            + '; otherwise no lake analysis is requested; lake cells the analysis does not cover keep '
            'the forcing\'s lake state, as all of them do, with a WARNING, when it is not served; '
            'lake_state_source = "forcing" skips the request')


def experiment_plan_sentence(experiment, *, area=None, restart=None):
    """:func:`plan_sentence` for an experiment's root domain (the lake keys are [shared]).

    A resume (``restart``, a checkpoint) takes its lakes from the
    checkpoint and fetches no analysis (:func:`skips_analysis_on_resume`),
    so its plan says that instead of naming a request the run will not make.
    """
    if restart is not None:
        return (f'lake state: a resume takes its lakes from the checkpoint {restart}; '
                'no lake analysis is fetched')
    run = experiment.domains[0].run
    if getattr(run, 'lake_state_source', 'auto') != 'auto':
        return plan_sentence(run, start_time=experiment.start_time, area=area)
    domain = root_cells(experiment)
    try:
        return plan_sentence(run, start_time=experiment.start_time, area=area, domain=domain)
    except (OSError, AttributeError, RuntimeError) as error:
        if domain is None:
            raise
        # The CPU library that counts the cells is missing or predates the
        # coverage entry; the run's own count would stop the same way, so
        # the plan says which area it fell back to and why.
        return (plan_sentence(run, start_time=experiment.start_time, area=area)
                + f' (decided from the fetch area: the domain\'s cells could not be counted: {error})')


def input_lake_cells(path, *, latitude, longitude, lake_mask_record=None):
    """The latitudes and longitudes of the cells an input file starts the run's lake mask on.

    :func:`initialize_surface` binds lakes where the driver's ``lakemask``
    is 1, and on both input doors that mask is read from the file a
    domain starts from, so the same test is made here, on the same file,
    at plan review:

    * ``LU_INDEX == ISLAKE``, the land-use rule every door's
      ``initialize_landuse`` applies
      (``gpuwm.core.landuse._derive_categories``).  A land-use table with
      no lake category writes ``ISLAKE = -1``, which no cell equals.
    * ``lake_mask_record`` names a record the run takes in place of that
      rule when the file carries it: the wrfinput door hands the lake
      model the file's own ``LAKEMASK`` when ``sf_lake_physics = 1``
      (``gpuwm.ingest.lake_physics.wrfinput_lake_physics_inputs``).
      real.exe has by then folded the lake category into water in
      ``LU_INDEX``, so the two rules name different cells in a wrfinput
      file, and the plan has to apply the one the run will.

    ``latitude`` and ``longitude`` name the file's mass-point coordinate
    variables (``XLAT_M``/``XLONG_M`` in met_em, ``XLAT``/``XLONG`` in
    wrfinput).
    """
    from gpuwm.netcdf_bridge import open_dataset

    def plane(dataset, name):
        values = np.asarray(dataset.variables[name][...], dtype=np.float64)
        return values[0] if values.ndim == 3 else values

    with open_dataset(path) as dataset:
        lat, lon = plane(dataset, latitude), plane(dataset, longitude)
        if lake_mask_record is not None and lake_mask_record in dataset.variables:
            lake = plane(dataset, lake_mask_record) == 1
        else:
            lake = np.rint(plane(dataset, 'LU_INDEX')) == int(dataset.global_attributes['ISLAKE'])
    return lat[lake], lon[lake]


def input_record_cells(path, record):
    """How many cells of an input file's ``record`` are 1, or 0 when the file has no such record."""
    from gpuwm.netcdf_bridge import open_dataset
    with open_dataset(path) as dataset:
        if record not in dataset.variables:
            return 0
        return int((np.asarray(dataset.variables[record][...]) == 1).sum())


def _unread_lakes_reason(count):
    """Why a domain whose input file holds lake cells binds no lake analysis: one wording, plan and run."""
    return ("the lake binding reads a domain's lake cells from its land use (LU_INDEX) while the lake "
            f"model is off, and LU_INDEX names none of the {count} lake cells the input files' LAKEMASK holds")


#: Why a WRF input start with the lake model off asks no lake analysis.
AS_WRITTEN = ("a WRF input's own lake temperature, ice and land use are run as written while the lake "
              "model is off (sf_lake_physics = 0)")


def input_plan_sentences(experiment, files, *, latitude, longitude, lake_mask_record=None,
                         restart=None, resume_source='the checkpoint'):
    """The plan-review lake lines of a met_em or wrfinput run: what each domain's lakes will start from.

    ``files`` maps a grid id to the file that domain starts from.  These
    doors hold the lake mask before anything is spent, so with
    ``lake_state_source = "auto"`` each domain's line is the run's own
    decision on its own lake cells (:func:`input_lake_cells`,
    :func:`plan_sentence` with ``lakes``), one line per domain because
    each domain binds its own lakes.  Breakage it prevents: a met_em
    domain whose corner is inside GLSEA's box and whose lakes are outside
    it was told only the condition under which GLSEA is asked, and a
    wrfinput run was told nothing at all, although both doors could read
    the answer from the files in hand.

    ``lake_mask_record`` is read only for a domain that runs the lake
    model (``sf_lake_physics = 1``), as the run reads it.  With the lake
    model off the run starts its mask from the land use, and real.exe
    writes wrfinput's ``LU_INDEX`` with the lake category folded into
    water: such a domain binds nothing although its ``LAKEMASK`` holds
    lake cells.  The plan then says exactly that, in the words the run's
    own line uses (:func:`knowing_input_lake_cells`), instead of "no lake
    cells in this domain", which is false of it.

    A resume, or a choice other than ``auto``, is one line: neither
    depends on the lake cells.  A file whose lake cells cannot be read
    keeps the conditional line and says why; the run stops on that file
    by name when it prepares it.
    """
    if restart is not None:
        where = resume_source if restart is True else f'{resume_source} {restart}'
        return [f'lake state: a resume takes its lakes from {where}; no lake analysis is fetched']
    domains = tuple(experiment.domains)
    root = domains[0].run
    source = getattr(root, 'lake_state_source', 'auto')
    def as_written(run):
        # The door that names a LAKEMASK record is the WRF input door.
        return lake_mask_record is not None and int(getattr(run, 'sf_lake_physics', 0) or 0) != 1
    if source != 'auto':
        if source != 'forcing' and all(as_written(domain.run) for domain in domains):
            return [f'lake state: forcing (lake_state_source = "{source}"; {AS_WRITTEN}); no lake '
                    'analysis is requested']
        return [plan_sentence(root, start_time=experiment.start_time)]
    lines = []
    for domain in domains:
        start = getattr(domain, 'start_time', None) or experiment.start_time
        record = (lake_mask_record
                  if int(getattr(domain.run, 'sf_lake_physics', 0) or 0) == 1 else None)
        try:
            lakes = input_lake_cells(files[domain.grid_id], latitude=latitude, longitude=longitude,
                                     lake_mask_record=record)
            unread = (input_record_cells(files[domain.grid_id], lake_mask_record)
                      if record is None and lake_mask_record is not None and np.size(lakes[0]) == 0
                      else 0)
            line = (f'lake state: forcing (lake_state_source = "auto"; {_unread_lakes_reason(unread)}); '
                    "the lakes keep the input files' own state and no lake analysis is requested"
                    if unread else
                    f'lake state: forcing (lake_state_source = "auto"; {AS_WRITTEN}); no lake analysis '
                    'is requested' if as_written(domain.run) and np.size(lakes[0]) else
                    plan_sentence(domain.run, start_time=start, lakes=lakes))
        except (OSError, KeyError, ValueError, RuntimeError) as error:
            # The file is absent, lacks LU_INDEX, ISLAKE or its coordinates,
            # or the NetCDF decoder refused it (its errors are RuntimeError).
            line = ((experiment_plan_sentence(experiment) if domain is domains[0]
                     else plan_sentence(domain.run, start_time=start))
                    + ' (the lake cells could not be read from '
                    f'{Path(str(files.get(domain.grid_id, "its input file"))).name}: '
                    f'{type(error).__name__}: {(str(error).splitlines() or [""])[0][:160]})')
        lines.append(line if len(domains) == 1 else
                     line.replace('lake state: ', f'lake state: d{domain.grid_id:02d}: ', 1))
    return lines


def root_cells(experiment):
    """The root domain's mass-point latitudes and longitudes, from the experiment alone.

    The grid every preparation builds for the root (``_root_grid``, as the
    download budget and the wizard's coverage checks place it), so the
    plan sees the cells the run binds lakes on, not the padded fetch area.
    None for an experiment with no projection (a wrapped legacy config).
    """
    projection = getattr(experiment, 'projection', None)
    if projection is None:
        return None
    run = experiment.domains[0].run
    from gpuwm.source_coverage import _root_grid
    table = {key: getattr(projection, key) for key in
             ('map_proj', 'ref_lat', 'ref_lon', 'truelat1', 'truelat2', 'stand_lon')}
    return _root_grid(table, int(run.nx), int(run.ny), float(run.dx)).latlon_mass()


#: Set while a resumed run builds its physics drivers, to what the lakes
#: will be restored from; :func:`mark_restored` clears it once they are.
_RESUME_SOURCE = contextvars.ContextVar('gpuwm_lake_resume_source', default=None)


@contextlib.contextmanager
def lakes_restored_from(source):
    """Drivers built inside fetch no lake analysis: ``source`` is restored over them.  ``None`` changes nothing."""
    if source is None:
        yield
        return
    token = _RESUME_SOURCE.set(source)
    try:
        yield
    finally:
        _RESUME_SOURCE.reset(token)


def skips_analysis_on_resume(runner):
    """Wrap a forecast runner so a resume fetches no lake analysis.

    Both prepared runners build their physics drivers (where
    :func:`initialize_surface` binds the lake analysis) and only then
    restore a checkpoint, or a WRF warm start, over them, lake fields
    included.  On a resume the bind was a download whose every value was
    overwritten: a wasted fetch at best, and at worst a wait or a WARNING
    about an analysis day the run never used (item 5 follow-up).  The
    runner's own keywords say whether it resumes (``restart``, or an
    ``initialization`` carrying ``warm_start_clocks``), so the drivers it
    builds before the restore skip the bind; :func:`mark_restored` then
    records the restore and clears the skip, so a nest spawned later in the
    run binds as an unbroken run's would.

    What a runner asked for ahead of its physics start (:func:`ask_ahead`)
    ends with the runner, however it ends.
    """
    @functools.wraps(runner)
    def wrapped(*args, **kwargs):
        source = None
        if kwargs.get('restart') is not None:
            source = 'the checkpoint'
        elif getattr(kwargs.get('initialization'), 'warm_start_clocks', None):
            source = 'the WRF restart files (wrfrst)'
        if source is None:
            with _one_start(), _ending_requests_ahead():
                return runner(*args, **kwargs)
        with lakes_restored_from(source):
            return runner(*args, **kwargs)
    return wrapped


#: Set while an input door builds a domain's physics driver, to how many
#: lake cells that domain's input file holds in its own lake mask.
_INPUT_LAKE_CELLS = contextvars.ContextVar('gpuwm_lake_input_cells', default=None)


def knowing_input_lake_cells(lake_mask, build):
    """Wrap a driver build so the lake bind knows how many lake cells the input file holds.

    The wrfinput door builds its driver from the land use and only then
    restores the file's own fields over it, ``LAKEMASK`` included
    (``initialize_wrfinput_physics``).  With the lake model off the bind
    therefore sees the land use's lake cells, and real.exe writes
    ``LU_INDEX`` with the lake category folded into water, so the bind
    sees none.  Breakage it prevents (the 2026-11-12 OKC wrfinput card
    run): the run line and report.json said "no lake cells in this
    domain" of a domain whose frames carry 197.  With the count in hand
    :func:`initialize_surface` says why nothing is bound.  What is bound,
    and every field, is unchanged.
    """
    count = 0 if lake_mask is None else int((np.asarray(lake_mask) == 1).sum())

    @functools.wraps(build)
    def wrapped(*args, **kwargs):
        token = _INPUT_LAKE_CELLS.set(count)
        try:
            return build(*args, **kwargs)
        finally:
            _INPUT_LAKE_CELLS.reset(token)
    return wrapped


def _start_line(receipt):
    """Keep automatic download details in the receipt, including every failed attempt."""
    if receipt.get('requested') == 'auto':
        status = receipt.get('status')
        if status == 'forcing_fallback':
            return 'note: No lake update was available. Lakes use the input temperatures.'
        if status == 'outside_source_coverage':
            return 'note: Lakes here use the input temperatures.'
        if status in ('partial_forcing_fallback', 'combined', 'bound'):
            return 'note: Lakes use available updates and keep input values elsewhere.'
    return describe(receipt)


def publish_receipt(receipt):
    """Write the receipt beside the lake cache, record its path, print the one line."""
    receipt_dir = Path(os.environ.get('GPUWM_LAKE_RECEIPT_DIR', os.environ.get('GPUWM_LAKE_STATE_CACHE', str(Path.home()/'.gpuwm/cache/lake-state'))))
    receipt_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()[:16]
    receipt_path = receipt_dir/f'lake-init-{key}.json'
    receipt['receipt_path'] = str(receipt_path)
    receipt_path.write_text(json.dumps(receipt, indent=2)+'\n', encoding="utf-8")
    line = _start_line(receipt)
    shown = _START_LINES.get()
    if shown is None or line not in shown:
        print(line, file=sys.stderr, flush=True)
        if shown is not None:
            shown.add(line)
    return receipt


def mark_restored(drivers, *, checkpoint, source='the checkpoint'):
    """Record that a resumed run's lakes came from what it restored.

    Both runners build the driver, so :func:`initialize_surface` binds the
    lake analysis afresh, and only then restore a checkpoint (or a WRF warm
    start) over it, lake fields included (``io/restart.py`` serializes
    them).  Breakage it prevents (item 5 review): report.json
    ``lake_initialization`` and ``lake_initialization_by_domain`` named that
    overwritten bind -- possibly a newer analysis day than the first segment
    started from, or one where the first segment kept the forcing -- as what
    the lakes started from.  The start-up bind is kept under
    ``start_up_bind`` so nothing it said is lost.  A driver built under
    :func:`skips_analysis_on_resume` made no bind, and its receipt says no
    analysis was fetched.  The skip ends here: the lakes are restored.
    """
    _RESUME_SOURCE.set(None)
    marked = []
    for driver in drivers:
        previous = getattr(driver, 'lake_initialization_receipt', None)
        if previous is None:
            continue
        receipt = dict(schema='gpuwm.lake-init.v1', status='restored_from_checkpoint',
                       source=source, checkpoint=None if checkpoint is None else str(checkpoint),
                       requested=previous.get('requested', previous.get('source')))
        if previous.get('status') == 'restore_pending':
            receipt['analysis_fetch'] = 'skipped'
        else:
            receipt['start_up_bind'] = {k: previous[k] for k in ('status', 'source', 'receipt_path')
                                        if k in previous}
        driver.lake_initialization_receipt = receipt
        marked.append(receipt)
    if marked:
        print(describe(marked[0]), file=sys.stderr, flush=True)
    return marked


def initialize_surface(fields, cfg, *, valid_time, latitude, longitude, cold_start=True,
                       input_skin=None, native_surface=False, carried=False):
    """Bind observations before either the LSM or lake cold start.

    Returns ``(lake model fields or None, receipt, lake ice or None)``.  The
    lake ice (:class:`gpuwm.ingest.lake_ice_surface.LakeIce`) names the cells
    whose category and soil column follow the analysis's ice, and
    ``initialize_physics`` applies it before anything reads them.
    ``native_surface``: the caller runs its file's own XLAND, and restores the
    file's lake fields over the driver's.
    """
    source = getattr(cfg, 'lake_state_source', 'auto')
    if not cold_start:
        # A tile buffer about to be gathered from a prepared store
        # (initialize_physics lsm_cold_start=False): its lake columns come
        # from the store, so nothing is bound and, one per tile, nothing is
        # printed; the receipt says why.
        return None, dict(schema='gpuwm.lake-init.v1', status='store_buffer', source='prepared store',
                          requested=source, reason='lake columns are gathered from the prepared store'), None
    resume = _RESUME_SOURCE.get()
    if resume is not None:
        # A resume restores the lake fields over whatever is bound here, so
        # nothing is fetched; mark_restored prints the run's lake line.
        return None, dict(schema='gpuwm.lake-init.v1', status='restore_pending', source=resume,
                          requested=source, reason=f'a resumed run restores its lakes from {resume}'), None
    if source == 'forcing':
        receipt = dict(schema='gpuwm.lake-init.v1', status='retained_forcing', source='forcing',
                       requested=source, reason='lake_state_source = "forcing"')
        print(describe(receipt), file=sys.stderr, flush=True)
        return None, receipt, None
    if valid_time is None or latitude is None or longitude is None:
        if source != 'auto':
            raise ValueError('explicit lake-state binding requires initialization time and surface coordinates')
        receipt = dict(schema='gpuwm.lake-init.v1', status='missing_time_or_coordinates', source='forcing', requested=source)
        print(describe(receipt), file=sys.stderr, flush=True)
        return None, receipt, None
    import cupy as cp
    shape = fields['tsk'].shape
    mask = fields['lakemask'] == 1
    if not bool(cp.any(mask).item()):
        held = _INPUT_LAKE_CELLS.get()
        if held:
            # The input file holds lake cells this mask does not (see
            # knowing_input_lake_cells): nothing is bound, and the reason
            # is not that the domain has no lakes.
            receipt = dict(schema='gpuwm.lake-init.v1', status='retained_forcing', source='forcing',
                           requested=source, analysis_fetch='none', input_lake_cells=int(held),
                           reason=_unread_lakes_reason(held) + ', so no lake analysis is requested')
        else:
            receipt = dict(schema='gpuwm.lake-init.v1', status='no_lake_cells', requested=source)
        print(describe(receipt), file=sys.stderr, flush=True)
        return None, receipt, None
    if native_surface and int(getattr(cfg, 'sf_lake_physics', 0)) != 1:
        # With no lake model to start, all that would be bound is TSK, SST and
        # XICE, and the WRF input door restores the file's own over them.
        # Breakage it prevents: a fetch nobody used, and a run record naming it.
        receipt = dict(schema='gpuwm.lake-init.v1', status='retained_forcing', source='forcing',
                       requested=source, analysis_fetch='none', reason=AS_WRITTEN)
        print(describe(receipt), file=sys.stderr, flush=True)
        return None, receipt, None
    la, lo = cp.broadcast_arrays(cp.asarray(latitude), cp.asarray(longitude))
    if la.shape != shape:
        raise ValueError('lake initialization coordinates must match the surface grid')
    cell_lat, cell_lon = cp.asnumpy(la[mask]), cp.asnumpy(lo[mask])
    lakes = None
    if asks_by_lake(source, cell_lat, cell_lon):
        # Each lake cell's lake: the 4-connected components of the lake
        # mask, labelled on the device.  Only a start that combines its
        # sources lake by lake asks for it; a one-row start is unchanged.
        from cupyx.scipy import ndimage
        labelled, _ = ndimage.label(mask)
        lakes = labelled[mask]
    values, receipt = load_state(source, valid_time, cell_lat, cell_lon,
        path=getattr(cfg, 'lake_state_path', ''), accept_licence=getattr(cfg, 'lake_state_accept_licence', ''),
        lakes=lakes)
    mapped = {}
    ranges = {'water_temperature': (270., 330.), 'bottom_temperature': (270., 330.),
              'mixed_layer_depth': (0., 2000.), 'temperature_shape_factor': (0.001, .999),
              'ice_thickness': (0., 20.), 'ice_fraction': (0., 1.), 'ice_temperature': (170., 273.16)}
    for name, data in values.items():
        target = cp.full(shape, cp.nan, cp.float32)
        donor = cp.asarray(data, cp.float32)
        lower, upper = ranges[name]
        bad = cp.isfinite(donor) & ((donor < lower) | (donor > upper))
        count = int(bad.sum().item())
        if count:
            message = f'{name}: {count} source values outside [{lower}, {upper}]'
            if source != 'auto':
                raise ValueError(message)
            receipt.setdefault('errors', []).append(message)
            receipt['status'] = 'partial_forcing_fallback'
        target[mask] = cp.where(bad, cp.nan, donor)
        mapped[name] = target
    depth = mapped.get('ice_thickness')
    if mapped.get('ice_fraction') is None and depth is not None:
        mapped['ice_fraction'] = cp.where(cp.isfinite(depth), (depth > 0).astype(cp.float32), cp.nan)
        receipt['fraction_rule'] = 'source lake column with positive ice depth is ice-covered'
    from gpuwm.ingest import lake_ice_surface
    ice = lake_ice_surface.bind(fields, cfg, xp=cp, mask=mask, mapped=mapped, receipt=receipt,
                                input_skin=input_skin, carried=carried)
    return mapped or None, publish_receipt(receipt), ice


def decode_buoy_temperature(text: bytes, valid_time, *, tolerance_seconds=3600):
    """Rust decodes WTMP, sentinel values and nearest report time, never ATMP."""
    from gpuwm.ingest.cpu_backend import masked_fields_cpu_backend
    entry = masked_fields_cpu_backend()._library.gpuwm_lake_ndbc_temperature_f64
    entry.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64,
                      ctypes.c_int64, ctypes.c_void_p]
    entry.restype = ctypes.c_int32
    raw = ctypes.create_string_buffer(text)
    result = np.empty(2, np.float64)
    rc = entry(ctypes.cast(raw, ctypes.c_void_p), len(text), int(utc(valid_time).timestamp()),
               tolerance_seconds, ctypes.c_void_p(result.ctypes.data))
    if rc:
        raise ValueError(f'NDBC WTMP unavailable or malformed in requested window (native status {rc})')
    return dict(valid_time=datetime.fromtimestamp(result[0], timezone.utc).isoformat(),
                water_temperature_k=float(result[1]))


def nearest_lake_value(latitude, longitude, values, mask, target_latitude, target_longitude, *, max_distance_km):
    """Match a buoy only to a nearby wet model cell, in Rust."""
    from gpuwm.ingest.cpu_backend import masked_fields_cpu_backend
    arrays = [np.ascontiguousarray(v, np.float64) for v in (latitude, longitude, values, mask)]
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError('lake verification coordinates, mask and values must have identical shapes')
    entry = masked_fields_cpu_backend()._library.gpuwm_lake_state_nearest_f64
    ptr = ctypes.c_void_p
    entry.argtypes = [ptr]*4 + [ctypes.c_size_t] + [ctypes.c_double]*3 + [ptr]
    entry.restype = ctypes.c_int32
    out = np.empty(3, np.float64)
    rc = entry(*(ptr(a.ctypes.data) for a in arrays), arrays[0].size, target_latitude,
               target_longitude, max_distance_km, ptr(out.ctypes.data))
    if rc:
        raise ValueError(f'no finite lake value within {max_distance_km:g} km (native status {rc})')
    return dict(flat_index=int(out[0]), distance_km=float(out[1]), value=float(out[2]))


def diagnostic_values(values, mask, *, scale=1., offset=0.):
    """Rust wet-cell masking and affine display conversion, without a second decoder."""
    from gpuwm.ingest.cpu_backend import masked_fields_cpu_backend, host_step_workers
    backend = masked_fields_cpu_backend()
    values, mask = [np.ascontiguousarray(v, np.float64) for v in (values, mask)]
    if values.shape != mask.shape:
        raise ValueError('lake diagnostic values and mask must have identical shapes')
    output = np.empty_like(values)
    entry = backend._library.gpuwm_lake_state_diagnostic_f64
    ptr = ctypes.c_void_p
    entry.argtypes = [ptr, ptr, ctypes.c_size_t, ctypes.c_double, ctypes.c_double, ptr, ctypes.c_size_t]
    entry.restype = ctypes.c_int32
    rc = entry(ptr(values.ctypes.data), ptr(mask.ctypes.data), values.size, scale, offset,
               ptr(output.ctypes.data), host_step_workers(backend))
    if rc:
        raise ValueError(f'lake diagnostic conversion failed (native status {rc})')
    return output


def verification_scores(prediction, reference):
    """Rust parallel paired finite-value reductions; missing pairs are excluded."""
    from gpuwm.ingest.cpu_backend import masked_fields_cpu_backend, host_step_workers
    backend = masked_fields_cpu_backend()
    arrays = [np.ascontiguousarray(v, np.float64) for v in (prediction, reference)]
    if arrays[0].shape != arrays[1].shape:
        raise ValueError('lake verification arrays must have identical shapes')
    output = np.empty(5, np.float64)
    entry = backend._library.gpuwm_lake_state_scores_f64
    ptr = ctypes.c_void_p
    entry.argtypes = [ptr, ptr, ctypes.c_size_t, ptr, ctypes.c_size_t]
    entry.restype = ctypes.c_int32
    rc = entry(*(ptr(a.ctypes.data) for a in arrays), arrays[0].size, ptr(output.ctypes.data), host_step_workers(backend))
    if rc:
        raise ValueError(f'lake verification failed (native status {rc})')
    scores = dict(zip(('count', 'bias', 'mae', 'rmse', 'max_absolute_error'), map(float, output)))
    if scores['count'] == 0:
        scores.update({name: None for name in ('bias', 'mae', 'rmse', 'max_absolute_error')})
    return scores


def write_diagnostic_cf(path, *, temperature, ice_fraction, lake_mask, latitude, longitude, valid_time, source):
    """Rust-written CF product for the production renderer, wet cells only.

    Fahrenheit uses the renderer's production temperature ladder. This file
    is a diagnostic product, never an initialization input or a restart.
    """
    from gpuwm.io.classic_product import ClassicProduct
    shape = np.shape(temperature)
    if len(shape) != 2 or any(np.shape(v) != shape for v in (ice_fraction, lake_mask, latitude, longitude)):
        raise ValueError('lake diagnostic fields must share a two-dimensional surface grid')
    temperature_f = diagnostic_values(temperature, lake_mask, scale=1.8, offset=-459.67)
    fraction = diagnostic_values(ice_fraction, lake_mask)
    with ClassicProduct(path) as ds:
        for name, size in (('time', 1), ('y', shape[0]), ('x', shape[1])):
            ds.createDimension(name, size)
        ds.setncatts({'Conventions': 'CF-1.8', 'source': source})
        time_var = ds.createVariable('time', 'f8', ('time',))
        time_var.units = 'seconds since 1970-01-01 00:00:00'
        time_var.standard_name = 'time'
        time_var[:] = np.asarray([utc(valid_time).timestamp()], np.float64)
        for name, values, units, standard in (
                ('latitude', latitude, 'degrees_north', 'latitude'),
                ('longitude', longitude, 'degrees_east', 'longitude'),
                ('lake_temperature_f', temperature_f, 'degF', ''),
                ('lake_ice_fraction', fraction, '1', 'lake_ice_area_fraction')):
            var = ds.createVariable(name, 'f8', ('y', 'x'))
            var.units = units
            if standard:
                var.standard_name = standard
            var[:] = values
    return Path(path)
