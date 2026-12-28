"""A lake file whose connection closes before its end is asked for again, not taken for a whole one.

Breakage it prevents: ``http.client`` ends a cut body like a finished one, so 5,003 of 1,000,000 bytes were put into the
lake cache as the day's file, and every later start of that case read them (28 Dec 2026).  A body sent in chunks raised
``IncompleteRead`` instead, which is no ``OSError``, and stopped the start.
"""
import http.server
import threading

import pytest

import gpuwm.ingest.lake_state as obs

WHOLE = b'CDF' + bytes(range(256))*4000


@pytest.fixture
def server(monkeypatch):
    """Sends ``cut`` bytes of the file on the first request, in one body or in chunks; the rest of it when asked."""
    class Handler(http.server.BaseHTTPRequestHandler):
        cut, chunked, ranges, asked = 5003, False, True, []
        protocol_version = 'HTTP/1.1'
        def do_GET(self):
            start = int((self.headers.get('Range') or 'bytes=0-')[6:-1]) if self.ranges else 0
            Handler.asked.append(start)
            body = WHOLE[start:]
            self.send_response(206 if start else 200)
            self.send_header(*(('Transfer-Encoding', 'chunked') if self.chunked else ('Content-Length', str(len(body)))))
            self.end_headers()
            sent = body[:self.cut] if len(Handler.asked) == 1 else body
            self.wfile.write(b'%x\r\n%s\r\n' % (len(body), sent) if self.chunked else sent)
            if self.chunked and len(Handler.asked) > 1:
                self.wfile.write(b'0\r\n\r\n')
            self.close_connection = True
        def log_message(self, *args):
            pass
    Handler.asked = []
    running = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    Handler.url = f'http://127.0.0.1:{running.server_port}/day.nc'
    monkeypatch.setattr(obs, 'FETCH_RETRY_DELAYS', (0., 0., 0.))
    yield Handler
    running.shutdown(); running.server_close()


@pytest.mark.parametrize('chunked, ranges', [(False, True), (False, False), (True, False)])
def test_the_rest_is_asked_for_and_the_file_is_whole(server, tmp_path, chunked, ranges):
    server.chunked, server.ranges = chunked, ranges
    attempts = []
    assert obs._fetch_with_retries(server.url, tmp_path/'day.nc', 't', attempts) == 'fetched'
    assert (tmp_path/'day.nc').read_bytes() == WHOLE and [a['outcome'] for a in attempts][1:] == ['fetched']
    assert 'before the end of the file' in attempts[0]['outcome'] and len(server.asked) == 2 and bool(server.asked[1]) == ranges
    assert [p.name for p in tmp_path.iterdir()] == ['day.nc']


def test_nothing_is_kept_when_it_never_comes_whole(server, tmp_path):
    attempts = []
    assert obs._fetch_with_retries(server.url, tmp_path/'day.nc', 't', attempts, tries=1) == 'down'
    assert list(tmp_path.iterdir()) == []
