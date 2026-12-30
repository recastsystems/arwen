"""Range requests over connections that stay open.

THE BREAKAGE (28 Dec 2026): the soil of one domain was 480 range reads, and
``urllib`` opens a new TLS connection for every one of them.  From a rented
machine 230 ms away, opening it took 0.47 of the 0.72 s in which a header of
4 kB came.

:func:`open_range` answers like :func:`urllib.request.urlopen`: a response
with ``status``, ``headers`` and ``read``, and :class:`urllib.error.HTTPError`
or :class:`urllib.error.URLError` on a fault.  A connection goes back to be
used again only after its answer was read to the end.  A host reached through
a proxy, an address that redirects and anything that is not http(s) are read
by ``urllib`` as before.

On a line that loses packets an old connection can be the slow one.  Measured
from a rented machine to ISRIC's file server on 28 Dec 2026 (every fourth
packet arrived out of order), 3 MB in parts of 100 kB over six connections,
seven times in turn: a new connection for every part gave 340, 399, 380, 178,
276, 147 and 43 kB/s, kept ones 168, 186, 202, 195, 211, 217 and 37.  Which is
quicker changes within minutes, so it is watched: of every 96 large parts from
a host 12 go over used connections, 12 over fresh ones, and the rest over the
kind that brought more bytes a second, its opening included.
"""

from __future__ import annotations

import http.client
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

#: Connections to one host that wait for the next request.
IDLE_PER_HOST = 6
#: The seconds a connection may take to open.
CONNECT_TIMEOUT_S = 20.0
#: The seconds an answer may stand still.
TIMEOUT_S = 60.0
#: What a server that closed a waiting connection looks like from here.
_CLOSED_WHILE_WAITING = (http.client.BadStatusLine, ConnectionError)

#: A part this large says how fast its connection is; a smaller one is mostly
#: the way there and back, which a kept connection always saves.
LARGE_BYTES = 32_768
#: Large parts in one round, and how many of them watch each kind.
ROUND, WATCHED = 96, 12

_LOCK = threading.Lock()
_IDLE: dict[tuple, list] = {}
#: For each host the large parts asked for in this round, and the bytes and
#: seconds of those that came over used and over fresh connections.
_ROUNDS: dict[tuple, dict] = {}
#: Hosts that answered with a redirect: ``urllib`` follows it.
_REDIRECTS: set[str] = set()


def _wants_fresh(key) -> bool:
    """Whether the next large part goes over a connection that has carried
    none yet.  Ask under the lock."""
    now = _ROUNDS.get(key)
    if now is None or now["asked"] >= ROUND:
        now = _ROUNDS[key] = {"asked": 0, "used": [0, 0.0], "fresh": [0, 0.0]}
    now["asked"] += 1
    if now["asked"] <= 2 * WATCHED:
        return now["asked"] > WATCHED
    used, fresh = now["used"], now["fresh"]
    return fresh[0] * used[1] > used[0] * fresh[1]


class _Answer:
    """One response; closing it gives its connection back or drops it."""

    def __init__(self, key, connection, response, began: float):
        self._key, self._connection, self._response = key, connection, response
        self._began, self._got = began, 0
        self.status, self.headers = response.status, response.headers

    def read(self, *size) -> bytes:
        block = self._response.read(*size)
        self._got += len(block)
        return block

    def close(self) -> None:
        connection, self._connection = self._connection, None
        if connection is None:
            return
        # A response read to its end has closed itself; one left early still
        # has bytes on the wire, and the next answer would start inside them.
        reusable = self._response.isclosed() and not self._response.will_close
        self._response.close()
        if reusable:
            with _LOCK:
                if self._got >= LARGE_BYTES:
                    if self._key in _ROUNDS:
                        came = _ROUNDS[self._key]["used" if connection.carried_large else "fresh"]
                        came[0] += self._got
                        came[1] += time.monotonic() - self._began
                    connection.carried_large = True
                waiting = _IDLE.setdefault(self._key, [])
                if len(waiting) < IDLE_PER_HOST:
                    waiting.append(connection)
                    return
        connection.close()

    def __enter__(self) -> "_Answer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _through_urllib(parts) -> bool:
    if parts.scheme not in ("http", "https") or parts.netloc in _REDIRECTS \
            or "@" in parts.netloc:
        return True
    proxies = urllib.request.getproxies()
    return bool((proxies.get(parts.scheme) or proxies.get("all"))
                and not urllib.request.proxy_bypass(parts.netloc))


def _ask(connection, method: str, parts, headers):
    target = urllib.parse.urlunsplit(("", "", parts.path or "/", parts.query, ""))
    connection.request(method, target, headers=headers)
    return connection.getresponse()


def open_range(url: str, offset: int, length: int | None, *, method: str = "GET",
               connect_timeout: float = CONNECT_TIMEOUT_S, timeout: float = TIMEOUT_S,
               on_open=None):
    """Ask ``url`` for ``length`` bytes from ``offset`` (``HEAD``: for its
    headers alone; ``length`` None: for all of it).

    ``on_open`` is called with the socket as soon as a connection stands, and
    with None before ``urllib`` is asked, which does not say when it has one.
    """
    # The words urllib sends, so a host sees the same program as before.
    headers = {"User-Agent": urllib.request.URLopener.version
               if hasattr(urllib.request, "URLopener")
               else f"Python-urllib/{urllib.request.__version__}",
               "Accept-Encoding": "identity"}
    if method == "GET" and length is not None:
        headers["Range"] = f"bytes={offset}-{offset + length - 1}"
    parts = urllib.parse.urlsplit(url)
    if _through_urllib(parts):
        if on_open is not None:
            on_open(None)
        return urllib.request.urlopen(
            urllib.request.Request(url, headers=headers, method=method),
            timeout=timeout)
    # A forked child must not write into its parent's connections.
    key = (os.getpid(), parts.scheme, parts.netloc)
    response, began, connection, replaced = None, time.monotonic(), None, None
    with _LOCK:
        fresh = (method == "GET" and length is not None and length >= LARGE_BYTES
                 and _wants_fresh(key))
        waiting = _IDLE.get(key)
        if waiting:
            connection = next((one for one in reversed(waiting)
                               if not (fresh and one.carried_large)), None)
            if connection is None:
                # Closed, not left open beside its successor: a host sees no
                # more connections than there are requests at once.
                replaced = waiting.pop()
            else:
                waiting.remove(connection)
    if replaced is not None:
        replaced.close()
    if connection is not None:
        try:
            connection.sock.settimeout(timeout)
            if on_open is not None:
                on_open(connection.sock)
            response = _ask(connection, method, parts, headers)
        except (*_CLOSED_WHILE_WAITING, OSError):
            # The server ended it while it waited: that is no fault of this
            # request, which is asked once more on a new connection.
            connection.close()
            response = None
    if response is None:
        connection = (http.client.HTTPSConnection if parts.scheme == "https"
                      else http.client.HTTPConnection)(parts.netloc, timeout=connect_timeout)
        connection.carried_large = False
        try:
            connection.connect()
            connection.sock.settimeout(timeout)
            if on_open is not None:
                on_open(connection.sock)
            response = _ask(connection, method, parts, headers)
        except http.client.HTTPException:
            connection.close()
            raise
        except OSError as error:
            connection.close()
            if isinstance(error, (ConnectionError, TimeoutError)):
                raise
            # As urllib says it: a name that does not resolve, a certificate.
            raise urllib.error.URLError(error) from error
    answer = _Answer(key, connection, response, began)
    if response.status in (301, 302, 303, 307, 308):
        answer.close()
        _REDIRECTS.add(parts.netloc)
        return open_range(url, offset, length, method=method, timeout=timeout, on_open=on_open)
    if response.status >= 400:
        reason, told = response.reason, response.headers
        connection.close()
        raise urllib.error.HTTPError(url, response.status, reason, told, None)
    return answer


def cut(line: socket.socket) -> None:
    """End the answer that comes over ``line``, from another thread."""
    try:
        line.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass        # it has ended by itself


def close_waiting() -> None:
    """Close every connection that waits for a next request, and forget how
    quick each host was."""
    with _LOCK:
        waiting = [one for group in _IDLE.values() for one in group]
        _IDLE.clear()
        _ROUNDS.clear()
    for connection in waiting:
        connection.close()


__all__ = ["CONNECT_TIMEOUT_S", "IDLE_PER_HOST", "LARGE_BYTES", "TIMEOUT_S", "close_waiting", "cut",
           "open_range"]
