"""A download ends with the program that started it, and the next one says for whom it waits.

29 Dec 2026: a run ended hard while it downloaded its tables left its ``rw_fetch`` behind, which held the partial file; the
next start waited eight minutes behind it without a word.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from gpuwm import rustwx_fetch

CHUNK = 32 * 1024 * 1024
BODY = bytes(range(256)) * (2 * CHUNK // 256)   # whole chunks: a short third one lands in time on a busy machine

START = """
import json, sys
from pathlib import Path
from gpuwm import rustwx_fetch
print(json.dumps(rustwx_fetch._run_process(json.loads(sys.argv[1]), what="asset")), flush=True)
"""


@pytest.fixture(scope="module")
def binary():
    found = rustwx_fetch.find_fetch_bin()
    if found is None:
        pytest.skip("no rw_fetch on this computer")
    if b"GPUWM_PARENT_DEATH_PID" not in Path(found).read_bytes():
        pytest.skip("this rw_fetch was built before it ended with its starter")
    return found


@pytest.fixture
def server():
    """Gives the first chunk at once and the others a byte at a time, until ``fast`` is set."""
    fast = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(BODY)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self):
            asked = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            first, last = (int(asked[1]), min(int(asked[2]), len(BODY) - 1)) if asked else (0, len(BODY) - 1)
            self.send_response(206 if asked else 200)
            self.send_header("Content-Length", str(last - first + 1))
            if asked:
                self.send_header("Content-Range", f"bytes {first}-{last}/{len(BODY)}")
            self.end_headers()
            at = first
            try:
                while at <= last:
                    if first < CHUNK or fast.is_set():
                        self.wfile.write(BODY[at:last + 1])
                        return
                    self.wfile.write(BODY[at:at + 1])
                    at += 1
                    fast.wait(0.05)
            except OSError:
                pass    # the other side has ended

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}/table.bin", fast
    finally:
        fast.set()
        httpd.shutdown()
        httpd.server_close()


def _command(binary, url, path):
    return [str(binary), "asset", "--url", url, "--output", str(path), "--bytes", str(len(BODY)),
            "--sha256", hashlib.sha256(BODY).hexdigest()]


def _start(binary, url, path, **more):
    return subprocess.Popen([sys.executable, "-c", START, json.dumps(_command(binary, url, path))], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, **more)


def _until(true, seconds, what):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        found = true()
        if found:
            return found
        time.sleep(0.05)
    raise AssertionError(f"{what}: not within {seconds} s")


def _first_chunk_is_here(path):
    state = path.with_name(path.name + ".rwpart.json")
    try:
        return json.loads(state.read_text(encoding="utf-8"))["done"] == [0]
    except (OSError, ValueError):
        return False


def _holder(path):
    return json.loads(path.with_name(path.name + ".rwpart.who").read_text(encoding="utf-8"))["process"]


def _runs(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _finish(binary, url, path, fast):
    fast.set()
    record = rustwx_fetch._run_process(_command(binary, url, path), what="asset")
    assert path.read_bytes() == BODY
    assert sorted(entry.name for entry in path.parent.iterdir()) == [path.name]
    return record


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
@pytest.mark.parametrize("how", [signal.SIGKILL, signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_a_download_ends_with_its_starter_and_what_is_here_is_used(binary, server, tmp_path, how):
    url, fast = server
    path = tmp_path / "table.bin"
    # A shell that starts jobs in the background leaves them deaf to Ctrl-C, and pytest may run in one.
    starter = _start(binary, url, path, start_new_session=True,
                     preexec_fn=lambda: [signal.signal(name, signal.SIG_DFL) for name in (
                         signal.SIGINT, signal.SIGHUP)] and signal.signal(signal.SIGINT, signal.default_int_handler))
    try:
        _until(lambda: _first_chunk_is_here(path), 60, "the first chunk")
        download = _holder(path)
        assert _runs(download)
        starter.send_signal(how)
        starter.wait(30)
        _until(lambda: not _runs(download), 3, "the end of the download")
    finally:
        starter.kill()
        starter.communicate()
    record = _finish(binary, url, path, fast)
    assert (record["resumed_bytes"], record["fetched_bytes"]) == (CHUNK, len(BODY) - CHUNK)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_second_start_says_for_whom_it_waits_and_takes_over(binary, server, tmp_path):
    url, fast = server
    path = tmp_path / "table.bin"
    first = _start(binary, url, path)
    second = None
    try:
        _until(lambda: _first_chunk_is_here(path), 60, "the first chunk")
        download = _holder(path)
        second = _start(binary, url, path)
        said, heard = [], threading.Event()

        def listen():
            for line in second.stderr:
                if "waiting for it" in line:
                    said.append((time.monotonic(), line))
                    heard.set()
        threading.Thread(target=listen, daemon=True).start()
        assert heard.wait(30), "the second start said nothing"
        assert re.search(rf"note: another rw_fetch \(process {download}, since \d+ min \d+ s\) is downloading "
                         rf"{re.escape(str(path))}: 33\.6 of 67\.1 MB are here; waiting for it", said[0][1])
        first.kill()
        _until(lambda: _holder(path) != download, 5, "the second start takes over")
        fast.set()
        out = second.stdout.read()
        assert second.wait(60) == 0
        assert json.loads(out)["resumed_bytes"] == CHUNK and path.read_bytes() == BODY and len(said) == 1
    finally:
        for process in (first, second):
            if process is not None:
                process.kill()
                process.wait()


def test_a_download_started_by_hand_is_bound_to_nobody(binary, server, tmp_path):
    """Under ``nohup`` it outlives its shell: no entry, no watch."""
    url, fast = server
    fast.set()
    env = {name: value for name, value in os.environ.items() if name != "GPUWM_PARENT_DEATH_PID"}
    done = subprocess.run(_command(binary, url, tmp_path / "table.bin"), env=env, capture_output=True, timeout=60)
    assert done.returncode == 0
