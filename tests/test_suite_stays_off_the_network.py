"""The suite asks this computer only (tests/conftest.py, ``_network_shut``).

THE BREAKAGE (30 Dec 2026): a test that started a chain downloaded a day's snow from NSIDC beside it, over as many connections
as another test in the same process had left the rule for.
"""

from http.server import BaseHTTPRequestHandler, HTTPServer
import socket
import threading
import time
from types import SimpleNamespace
import urllib.request

import pytest

from gpuwm import start_files

NSIDC = "noaadata.apps.nsidc.org"
_kept = {}


@pytest.fixture
def asked(_network_shut):
    """What this test asked for, forgotten at its end: here it is what is looked for."""
    yield _network_shut.asked
    _network_shut.asked.clear()


@pytest.fixture(autouse=True)
def _no_web_proxy(monkeypatch):
    """A proxy on this computer would answer in place of the address that is asked for."""
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    # A previous call to urlopen may have retained the runner's proxy.
    monkeypatch.setattr(urllib.request, "_opener", None)


@pytest.mark.parametrize("ask, address", [
    (lambda: urllib.request.urlopen(f"https://{NSIDC}/x", timeout=30), f"{NSIDC}:443"),
    (lambda: socket.create_connection(("192.0.2.1", 80), timeout=30), "192.0.2.1:80"),
    (lambda: socket.socket().connect(("192.0.2.1", 80)), "192.0.2.1:80"),
    (lambda: socket.socket().connect_ex(("192.0.2.1", 80)), "192.0.2.1:80"),
], ids=["a name", "a number", "a socket", "a socket that returns its error"])
def test_a_test_that_asks_another_computer_fails_at_once_with_its_name_and_the_address(asked, ask, address):
    began = time.monotonic()
    with pytest.raises(pytest.fail.Exception) as failed:
        try:
            ask()
        except Exception:                           # what a fetch does with a failed download
            pytest.fail("taken for a failed download")
    assert "test_a_test_that_asks_another_computer" in str(failed.value) and address in str(failed.value)
    assert time.monotonic() - began < 5.0 and len(asked) == 1


def test_a_thread_that_asks_is_seen_too(asked):
    def beside():
        with pytest.raises(pytest.fail.Exception):
            urllib.request.urlopen(f"https://{NSIDC}/x", timeout=30)

    thread = threading.Thread(target=beside, name="fetch-beside")
    thread.start()
    thread.join()
    assert len(asked) == 1 and "fetch-beside" in asked[0]


def test_a_server_of_the_test_answers():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.handle_request, daemon=True).start()
        assert urllib.request.urlopen(f"http://localhost:{server.server_port}/x", timeout=5).read() == b"ok"


def test_a_file_of_a_start_meets_a_computer_without_network(_network_shut):
    file = SimpleNamespace(opener=None, urls=(f"https://{NSIDC}/x",))
    with pytest.raises(OSError, match="network kept off in the test suite") as refused:
        start_files._ask(file, file.urls[0])
    assert not _network_shut.asked and start_files._unanswered(refused.value)


def test_a_test_that_takes_nsidc_out_of_the_one_connection_rule():
    _kept["rule"] = start_files.ONE_CONNECTION_HOSTS
    start_files.ONE_CONNECTION_HOSTS = frozenset({"127.0.0.1:1"})   # as a test without monkeypatch would


def test_leaves_it_there_for_the_next_one():
    assert NSIDC in start_files.ONE_CONNECTION_HOSTS and start_files.ONE_CONNECTION_HOSTS is _kept.get(
        "rule", start_files.ONE_CONNECTION_HOSTS)
