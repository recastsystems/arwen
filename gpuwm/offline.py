"""``GPUWM_OFFLINE=1``: this process and what it starts ask no other computer for anything.

THE BREAKAGE THIS CLOSES (29 Dec 2026): the variable was read by the physics tables, the start's own files and the
kernel images only.  The forcing, the geography, the 30 m terrain and every other file went on asking, and a computer
without a connection waited out the retries of each of them.

``gpuwm/__init__.py`` calls :func:`install` where the variable is set: every connection Python opens with
``http.client`` (urllib, requests to a mirror, the range readers) or with a socket of its own then ends at once with
:class:`NotAsked`.  A server on this same computer is still asked.

Every other program that can open a connection (the Rust programs that fetch, pip, uv) is started with :func:`run` or
:func:`popen`, which ask first, or behind :func:`hold`.  ``tests/test_every_door_asks.py`` holds a list of all starts
and all connections of the package and fails on a new one.

THE BREAKAGE THIS CLOSES (30 Dec 2026): the Rust programs of the radar, the observations, the storm tracks, the gauges,
the hydrology and ERA5 from Google's store were started without the question, and went to the network with the variable set.
"""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from urllib.parse import urlsplit

ENV = "GPUWM_OFFLINE"
REMEDY = f"with a connection, unset {ENV}; `gpuwm fetch --prefetch CONFIG` brings a forecast's files beforehand"


_SCHEMES = ("http", "https", "s3", "gs", "ftp")
#: Addresses of the user's own computers that share this run (gpuwm.core.multihost); nothing is fetched from them.
_OWN: set[str] = set()


class NotAsked(ConnectionError):
    """No connection was opened, because ``GPUWM_OFFLINE`` is set.  Asking again changes nothing."""

    transient = False


def on() -> bool:
    return os.environ.get(ENV, "").strip().lower() in ("1", "on", "true", "yes")


def this_computer(host: str | None) -> bool:
    host = (host or "").strip("[]").lower()
    return host in ("localhost", "::1") or host.startswith("127.")


def forbids(url: str) -> bool:
    """Whether ``url`` lies on another computer while nothing may be fetched."""
    part = urlsplit(str(url))
    return on() and part.scheme.lower() in _SCHEMES and not this_computer(part.hostname)


def words(what: str, bring: str | None = None) -> str:
    """The refusal of ``what``; ``bring`` is the command that fetches it, or the sentence that says how it gets here."""
    remedy = REMEDY if bring is None else f"with a connection, unset {ENV} and {bring}"
    return f"{what} is not on this computer and {ENV} is set, so it is not fetched; {remedy}"


def refuse(what: str, bring: str | None = None) -> None:
    """Stop before a program that would fetch ``what`` is started."""
    if on():
        raise NotAsked(words(what, bring))


#: What the programs that can open a connection do with the files that are here, by the first word after the program.
#: Any other word asks another computer, a new one too.  A program that is not here asks with every word.
_WORKS_HERE = {
    "rw_fetch": "hash unpack unpack-audit decode cyclone-score",
    "rw_nexrad": "decode verify sites grid-ref grid-composite",
    "rw_goes": "cwp cloud-top aod bt colocate superobs quicklook forward geo-bt verify",
    "rw_mrms": "decode decode-batch grid verify",
    "rw_stage4": "decode grid verify",
    "rw_asos": "decode verify table",
    "rw_amv": "table verify",
    "rw_igra2": "table verify",
    "rw_ndbc": "table verify",
    "rw_gnssro": "table verify",
    "rw_wis2": "table dump",
    "rw_prepbufr": "decode table verify",
    "rw_madis": "table",
    "rw_airnow": "table",
    "rw_opera": "decode grid verify",
    "rw_odim": "pack volumes stations nyquist",
    "rw_hail": "verify",
    "rw_radar_feeds": "providers sites",
    "rw_zarr": "dump-record reach-archive",
    "rw_nextgen_verify": "import score compare replay observations stations match match-check",
    "tc-verify": "score export",
}


def asks(program: str, arguments, *, at: str | None = None) -> bool:
    """Whether ``program`` asks another computer when it is started with ``arguments``.

    ``at`` is an address the arguments name only inside a file.  Where an address is named it decides: a server or a
    store on this computer is asked.
    """
    arguments = [str(word) for word in arguments]
    if not arguments or arguments[0].startswith("-") or {"--help", "-h"} & set(arguments):
        return False
    if arguments[0] in _WORKS_HERE.get(program, "").split():
        return False
    if "--offline" in arguments or (arguments[0], True) in (       # they take files that are here (rw_goes, rw_mrms, rw_hail)
            ("glm", "--files" in arguments), ("frames", "--files" in arguments), ("spc", "--file" in arguments)):
        return False
    named = [str(at)] if at is not None else [
        found for word in arguments for found in re.findall(r"(?:https?|s3|gs|ftp)://\S+", word)]
    if named and not (program == "rw_fetch" and arguments[0] in ("fetch", "probe", "latest")):     # these go on to archives
        return any(urlsplit(url).scheme.lower() in _SCHEMES and not this_computer(urlsplit(url).hostname) for url in named)
    return True


def hold(command, *, what: str | None = None, bring: str | None = None, program: str | None = None, at: str | None = None,
         error: type[BaseException] | None = None) -> None:
    """Stop before ``command`` is started if it would ask another computer; without the variable nothing is looked at.

    ``what`` names the missing file, ``bring`` what fetches it: by default the command itself.  ``error`` is the class the
    caller of the door already answers to; the :class:`NotAsked` is then its cause.
    """
    if not on():
        return
    program = program or re.sub(r"\.exe$", "", Path(str(command[0])).name, flags=re.IGNORECASE)
    if asks(program, command[1:], at=at):
        if what is None:
            what = f"what `{shlex.join([program, *map(str, command[1:])])}` brings"
            bring = bring or "repeat the command"
        refusal = NotAsked(words(what, bring))
        if error is None:
            raise refusal
        raise error(str(refusal)) from refusal


def closed(environment=None) -> dict[str, str]:
    """``environment`` (this process's own by default) in which a program finds no way to another computer.

    For a program that looks into its own store and fetches what is missing: what the caller did not foresee ends at a
    port of this computer that nobody listens on.
    """
    kept = dict(os.environ if environment is None else environment)
    for name in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy"):
        kept[name] = kept[name.upper()] = "http://127.0.0.1:9"
    kept["no_proxy"] = kept["NO_PROXY"] = "localhost,127.0.0.1,::1"
    return kept


def surroundings(environment=None) -> dict:
    """The ``env`` option of ``subprocess`` for a program that was asked about already: none without the variable."""
    if on():
        return {"env": closed(environment)}
    return {} if environment is None else {"env": environment}


def _held(command, options) -> dict:
    hold(command, **{name: options.pop(name) for name in ("what", "bring", "program", "at", "error") if name in options})
    return {**options, **surroundings(options.get("env"))}


def run(command, **options):
    """``subprocess.run`` for a program that can open a connection: ``what`` (and the rest of :func:`hold`) beside its options."""
    import subprocess

    return subprocess.run(command, **_held(command, options))


def popen(command, **options):
    """``subprocess.Popen``, as :func:`run`."""
    import subprocess

    return subprocess.Popen(command, **_held(command, options))


def refused(error: BaseException | None) -> bool:
    """Whether ``error`` is a connection that was not opened (:class:`NotAsked`), or was made from one: urllib wraps it.

    A loop that asks again after a pause stops here.  THE BREAKAGE THIS CLOSES (29 Dec 2026): with ``GPUWM_OFFLINE`` set
    the geography waited 14 s, a data store 15 s, a river file and an ensemble member up to a minute, for an answer that
    nobody had been asked for.
    """
    for _ in range(8):
        if error is None or isinstance(error, NotAsked):
            break
        reason = getattr(error, "reason", None)
        error = reason if isinstance(reason, BaseException) else error.__cause__
    return isinstance(error, NotAsked)


def _proxy(host: str, port: int) -> bool:
    """A proxy on this computer leads to the others."""
    from urllib.request import getproxies

    return any(urlsplit(url if "://" in url else "//" + url).netloc.rpartition("@")[2] == f"{host}:{port}"
               for url in getproxies().values())


def own_computer(address: str) -> None:
    """``address`` is one of the user's own computers that run this forecast together."""
    _OWN.add(str(address).lower())


def install() -> None:
    _install_http()
    _install_sockets()


def _install_http() -> None:
    import http.client

    if getattr(http.client.HTTPConnection.connect, "_gpuwm_offline", False):
        return
    connect = http.client.HTTPConnection.connect

    def kept(self):
        asked = getattr(self, "_tunnel_host", None) or self.host
        if on() and (not this_computer(asked) or _proxy(self.host, self.port)):
            raise NotAsked(f"{ENV} is set, so {asked} is not asked")
        return connect(self)
    kept._gpuwm_offline = True
    http.client.HTTPConnection.connect = kept


def _install_sockets() -> None:
    """What does not go through ``http.client``: requests, boto3, the clients of the data stores, a socket of its own.

    The name of a server is not looked up either: without a connection that alone waits for seconds.
    """
    import socket

    def elsewhere(host) -> bool:
        host = (host.decode("ascii", "replace") if isinstance(host, bytes) else str(host or "")).lower()
        return bool(host) and not this_computer(host) and host not in _OWN and host not in ("0.0.0.0", "::")

    def number(host) -> bool:
        return bool(re.fullmatch(r"[0-9.]+|[0-9a-f:.%]*:[0-9a-z:.%]*", str(host).lower()))

    def kept(call):
        def connect(self, address):
            if (isinstance(address, tuple) and self.type == socket.SOCK_STREAM and on() and elsewhere(address[0])):
                raise NotAsked(f"{ENV} is set, so {address[0]} is not asked")
            return call(self, address)
        connect._gpuwm_offline = True
        return connect
    for name in ("connect", "connect_ex"):
        if not getattr(getattr(socket.socket, name), "_gpuwm_offline", False):
            setattr(socket.socket, name, kept(getattr(socket.socket, name)))

    if not getattr(socket.getaddrinfo, "_gpuwm_offline", False):
        look_up = socket.getaddrinfo

        def getaddrinfo(host, *arguments, **options):
            if on() and elsewhere(host) and not number(host) and str(host).lower() != socket.gethostname().lower():
                raise NotAsked(f"{ENV} is set, so {host} is not asked")
            return look_up(host, *arguments, **options)
        getaddrinfo._gpuwm_offline = True
        socket.getaddrinfo = getaddrinfo
