# SPDX-License-Identifier: Apache-2.0
"""Pinned first-run kernel images staged on demand, beside the bridges, from the release's assets.

THE BREAKAGE.  A fresh install compiles every kernel its first runs ask for
that no shipped pack holds.  The four compilers a fresh resolve picks (NVRTC
13.4.92 for ``gpu-cu13``, 13.2.86 for ``gpu-cu13,torch``, 12.9.86 for
``gpu-cu12``, 12.8.93 for ``gpu-cu12,torch-cu12``: PyTorch pins its own) need
about 140 MB of images for the front doors' first runs, and the two kernels
companions sit at PyPI's 100 MB file limit, so the wheels carry a trimmed
``firstrun`` pack per compiler and the PyTorch check's first backward still
compiled for 44 to 51 s against 0.5 s native (3.0.8).

The whole ``firstrun`` pack for each compiler ships as a release asset,
``gpuwm-kernel-images-v<version>-<digest>.json.xz``, pinned (size and SHA-256)
in ``kernel-packs/kernel-image-pins.json`` of the gpuwm-kernels companion,
and is fetched on first use into the CuPy kernel cache folder
(``<CUPY_CACHE_DIR or ~/.cupy/kernel_cache>/gpuwm-kernel-images``), from the
same base as the bridges bundle (``gpuwm.bridge_assets``): the release's
download URL, or ``GPUWM_BRIDGE_ASSET_URL_BASE`` (another URL, or a local
folder or ``file://`` URL holding the file, read in place).  It then stands in
for the shipped ``firstrun`` pack of that compiler, under the same identity,
source, option, header-tree and image checks (``gpuwm.kernel_aot.Pack``).

The download runs beside the start, which goes on with the shipped images.
Only a kernel they do not hold waits for the file, while bytes arrive and until
20 s after the download began (:func:`settle`); then it compiles. The processes
of one run share one download, and one cut short is resumed by the next run.

The kernels of a named physics suite (``physics_suite = "hrrr_next"``) are a file of their own for each compiler, with
the images of every card class (``suites`` in the pins).  A pin names the kernel texts the file is for, and the first
request for one of them fetches it (:func:`suite_sources`, ``gpuwm.kernel_aot.Pack.suite_file``): the pre-warm, the
forecast and a downscaled child of the suite ask for them, and no other run does.

Missing, offline, unpublished or not matching its pin: one line says so and
the run uses the shipped images and compiles the rest at first use, as before.
``GPUWM_AOT=off`` and an explicit ``GPUWM_AOT_PACK`` fetch nothing.
"""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import sys
import threading
import time

PINS_SCHEMA = "gpuwm-kernel-image-pins-v1"
PINS_FILENAME = "kernel-image-pins.json"
CACHE_SUBDIR = "gpuwm-kernel-images"
IMAGE_URL_BASE_ENV = "GPUWM_KERNEL_IMAGES_URL_BASE"
FETCH_ENV = "GPUWM_KERNEL_IMAGES_FETCH"
OFFLINE_ENV = "GPUWM_OFFLINE"
RETRY_SECONDS_ENV = "GPUWM_KERNEL_IMAGES_RETRY_SECONDS"
DEFAULT_UNAVAILABLE_TTL_SECONDS = 3600
#: How long after a download began a kernel that is not shipped still waits for it, and how long for its first byte.
_WAIT_SECONDS = 20
_FIRST_BYTE_SECONDS = 5
#: How long its bytes are watched before their speed says whether the file comes within that time.
_SPEED_SECONDS = 1

_LOCK = threading.Lock()
_NOTICE_LOCK = threading.Lock()
_ENDING = threading.Event()
_RESOLVED: dict = {}
_SAID: set = set()


def _notice(text):
    """One line on standard error.

    The download ends on a thread of its own, maybe while the run ends. An interpreter that closes standard error
    under a thread's print aborts, so the lines stop where the exit begins."""
    with _NOTICE_LOCK:
        if _ENDING.is_set():
            return
        try:
            print(f"gpuwm: {text}", file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass  # a closed terminal does not stop a run


@atexit.register
def _ending():
    with _NOTICE_LOCK:
        _ENDING.set()


def _say(key, text):
    with _NOTICE_LOCK:
        if key in _SAID:
            return
        _SAID.add(key)
    _notice(text)


#: The lines of a download, by a part of each.
_DOWNLOAD_LINES = ("fetching the ready-made GPU kernels", "fetched kernel images for", "could not be fetched")
COMPILE_PREFIX = "Compiling GPU code for "


def announce_compile(levels):
    count = ", ".join(map(str, levels))
    text = f"{COMPILE_PREFIX}{count} levels. A few programs take seconds, a whole set 1-3 minutes."
    _say(("compile", text), text)


def compile_line(line):
    return line.startswith("gpuwm: " + COMPILE_PREFIX)


def relay_compile(line):
    """The background warm-up and the forecast can both report the same work."""
    if compile_line(line):
        text = line.removeprefix("gpuwm: ").rstrip()
        _say(("compile", text), text)


def relay_download(process, log) -> None:
    """Say here what a child process whose output goes to the file ``log`` downloads, line by line as it writes them.

    ``gpuwm go`` keeps the output of its kernel pre-warm in a log of its own. The 91 MB file it loads belongs on the
    run's output, as every download."""
    def follow():
        try:
            with open(log, encoding="utf-8", errors="replace") as text:
                rest = ""
                while True:
                    ended = process.poll() is not None
                    *lines, rest = (rest + text.read()).split("\n")
                    for line in lines:
                        relay_compile(line)
                        if line.startswith("gpuwm: ") and any(part in line for part in _DOWNLOAD_LINES):
                            _notice(line.removeprefix("gpuwm: "))
                    if ended:
                        return
                    time.sleep(0.25)
        except OSError:
            pass  # the log says it all the same

    threading.Thread(target=follow, name="gpuwm-kernel-images-relay", daemon=True).start()


def pins_path() -> Path:
    from gpuwm.kernel_aot import _default_pack_path
    return _default_pack_path().parent / "kernel-packs" / PINS_FILENAME


def load_pins(path: Path | None = None) -> dict:
    """``{"release": tag or None, "bundles": {identity digest: pin}, "cards": {(identity digest, sm): pin}, "suites":
    {(identity digest, suite): pin}}``; empty when the companion carries none."""
    path = pins_path() if path is None else Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        return {"release": None, "bundles": {}, "cards": {}, "suites": {}}
    if not isinstance(document, dict) or document.get("schema") != PINS_SCHEMA:
        raise ValueError(f"{path}: not a {PINS_SCHEMA} document")
    bundles, cards, suites = {}, {}, {}
    for row in (*document.get("bundles", ()), *document.get("older_cards", ()), *document.get("suites", ())):
        if not (isinstance(row.get("filename"), str) and "/" not in row["filename"]
                and isinstance(row.get("bytes"), int) and row["bytes"] > 0
                and isinstance(row.get("sha256"), str) and len(row["sha256"]) == 64
                and isinstance(row.get("identity_sha256"), str)):
            raise ValueError(f"{path}: malformed bundle pin {row!r}")
        if "suite" in row:
            if not (isinstance(row["suite"], str) and isinstance(row.get("sources"), list)):
                raise ValueError(f"{path}: malformed suite pin {row.get('filename')!r}")
            suites[row["identity_sha256"], row["suite"]] = row
        elif "architecture" in row:
            cards[row["identity_sha256"], row["architecture"]] = row
        else:
            bundles[row["identity_sha256"]] = row
    return {"release": document.get("release"), "bundles": bundles, "cards": cards, "suites": suites}


def bundle_pin(identity, pins=None, card=None, suite=None):
    """The pin of ``identity``'s whole first-run pack: by its compiler binding (gpuwm.kernel_pack.binding), the
    NVRTC build, so CuPy 14.2 and 14.3 installs of one NVRTC fetch the one pack that holds both releases' rows.
    ``card`` (``sm_86``) asks for the file of one older card family (gpuwm.kernel_aot.OLDER_ARCHITECTURES), ``suite``
    for the file of a named suite."""
    from gpuwm.kernel_pack import binding_digest
    pins = load_pins() if pins is None else pins
    key = binding_digest(identity)
    if suite is not None:
        return pins.get("suites", {}).get((key, suite))
    return pins["bundles"].get(key) if card is None else pins["cards"].get((key, card))


#: How much of a text's SHA-256 a suite's pin names it by.
SOURCE_DIGITS = 16


def suite_sources(identity) -> dict:
    """``{start of a kernel text's SHA-256: suite}`` of the texts that a suite's own file holds for this compiler.

    Empty where no such file is read: ``GPUWM_AOT=off``, or an explicit ``GPUWM_AOT_PACK``."""
    from gpuwm.kernel_pack import binding_digest
    if os.environ.get("GPUWM_AOT", "").lower() in ("off", "0", "false", "no") or os.environ.get("GPUWM_AOT_PACK"):
        return {}
    try:
        suites, key = load_pins().get("suites", {}), binding_digest(identity)
    except ValueError:
        return {}                                # bundle_path says that the pins are unreadable
    return {source: suite for (compiler, suite), pin in suites.items() if compiler == key for source in pin["sources"]}


def suite_path(identity, suite):
    """The verified file of a suite's kernels on this machine, fetching it once beside the caller; else None."""
    return bundle_path(identity, suite=suite)


def cache_directory() -> Path:
    from gpuwm.kernel_compile_notice import cupy_kernel_cache_dir
    return cupy_kernel_cache_dir() / CACHE_SUBDIR


def _fetch_disabled() -> bool:
    if os.environ.get(FETCH_ENV, "").strip().lower() in ("0", "off", "false", "no"):
        return True
    if os.environ.get(OFFLINE_ENV, "").strip().lower() in ("1", "on", "true", "yes"):
        return True
    return False


def _unavailable_ttl() -> float:
    raw = os.environ.get(RETRY_SECONDS_ENV, "").strip()
    if not raw:
        return float(DEFAULT_UNAVAILABLE_TTL_SECONDS)
    try:
        return max(0.0, float(raw))
    except ValueError:
        return float(DEFAULT_UNAVAILABLE_TTL_SECONDS)


def _unavailable_marker(release, key: str) -> Path:
    tag = (release or "unreleased").replace("/", "_")
    return cache_directory() / f".unavailable-{tag}-{key[:16]}.json"


def _is_negatively_cached(release, key: str, url: str) -> dict | None:
    ttl = _unavailable_ttl()
    if ttl <= 0.0:
        return None
    marker = _unavailable_marker(release, key)
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("url") != url:
        return None
    if time.time() - float(data.get("recorded_at", 0.0)) > ttl:
        marker.unlink(missing_ok=True)
        return None
    return data


def _record_unavailable(release, key: str, url: str, reason: str) -> None:
    if _unavailable_ttl() <= 0.0:
        return
    marker = _unavailable_marker(release, key)
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({
            "release": release, "identity_sha256": key, "url": url,
            "reason": reason, "recorded_at": time.time(),
        }) + "\n", encoding="utf-8")
    except OSError:
        pass


def _source(pin, release):
    """``(local path or None, URL or None)`` the bundle is read from, checking
    ``GPUWM_KERNEL_IMAGES_URL_BASE`` before ``GPUWM_BRIDGE_ASSET_URL_BASE``."""
    from gpuwm import bridge_assets, bridges
    value = (os.environ.get(IMAGE_URL_BASE_ENV, "").strip()
             or os.environ.get(bridge_assets.ASSET_URL_BASE_ENV, "").strip())
    if value:
        if value.lower().startswith("file://"):
            from urllib.parse import urlparse
            from urllib.request import url2pathname
            folder = Path(url2pathname(urlparse(value).path))
            return folder / pin["filename"], None
        if "://" not in value:
            return Path(value).expanduser() / pin["filename"], None
        return None, value.rstrip("/") + "/" + pin["filename"]
    if not release:
        return None, None
    return None, f"{bridges.REPOSITORY_URL}/releases/download/{release}/{pin['filename']}"


#: What a run compiles by itself, and for how long, when it has not got the file that holds a unit family for its card
#: (``unit_families`` of a pin: the wheels' own unit packs hold the family's images for the other cards).
UNIT_COMPILES = {"firstrun": "a first start compiles its kernels for this card, 14 to 45 minutes of processor time "
                             "shared by its cores, once",
                 "gfdleta": "a run with ra_physics = 99 compiles the GFDL eta radiation for this card, about a minute, once"}


def _unit_compiles(pin) -> str:
    """``"; "`` and those sentences for the cards in this machine; empty when the wheels hold everything of the kind."""
    families = pin.get("unit_families") or {}
    if not families:
        return ""
    from gpuwm.cards import installed_architectures
    here = set(installed_architectures())
    return "".join("; " + UNIT_COMPILES.get(family, family + " kernels compile for this card")
                   for family, architectures in sorted(families.items()) if here & set(architectures))


def _verified(path, pin) -> bool:
    from gpuwm import bridge_assets
    try:
        bridge_assets.verify_pinned_file(path, expected_bytes=pin["bytes"],
                                         expected_sha256=pin["sha256"], label=str(path))
    except (OSError, bridge_assets.BridgeAssetError):
        return False
    return True


def on_this_machine(identity, card=None):
    """The verified whole first-run pack for ``identity`` already here (cache or local folder), else None.
    ``card`` as in :func:`bundle_pin`.

    Fetches nothing, prints nothing and leaves :func:`bundle_path`'s memo alone, so a caller can ask before the run
    loads its kernels (the first-run compile notice) without changing what the run then does.
    """
    try:
        pin = bundle_pin(identity, card=card)
    except ValueError:
        return None
    if pin is None:
        return None
    cached = cache_directory() / pin["filename"]
    if cached.is_file() and _verified(cached, pin):
        return cached
    local, _url = _source(pin, None)
    if local is not None and local.is_file() and _verified(local, pin):
        return local
    return None


def outlook(identity, architectures=None):
    """For each card family here, whether a first run finds its kernels ready: one ``{"card", "state", "bytes"}`` each,
    ``state`` being ``here`` (the file is on this machine), ``fetch`` (the first run downloads ``bytes`` once) or
    ``none`` (nothing is made for this card and compiler, so the first run compiles).  Fetches nothing."""
    from gpuwm.cards import installed_architectures
    from gpuwm.kernel_aot import OLDER_ARCHITECTURES
    rows = []
    for sm in installed_architectures() if architectures is None else architectures:
        card = sm if sm in OLDER_ARCHITECTURES else None
        pin = bundle_pin(identity, card=card)
        rows.append({"card": sm, "bytes": pin["bytes"] if pin else 0,
                     "state": "none" if pin is None else "here" if on_this_machine(identity, card) else "fetch"})
    return rows


def card_bundle_path(identity, card):
    """The verified file of an older card's first-run kernels on this machine, fetching it once; else None."""
    return bundle_path(identity, card=card)


class _Coming:
    """One download of this process: when it began, where its bytes go, and whom to tell when the file is here."""

    def __init__(self, partial, expected):
        self.partial, self.expected, self.told = partial, expected, []
        self.seen = None                         # when a missing kernel first saw bytes of it, and how many
        self.began = time.monotonic()
        self.over = threading.Event()            # the file is here and handed over, or it does not come

    def left(self) -> float:
        """Seconds a missing kernel still waits for it: none once its speed says that it does not come in time."""
        spent = time.monotonic() - self.began
        if spent < _FIRST_BYTE_SECONDS:
            return _FIRST_BYTE_SECONDS - spent
        try:
            size = self.partial.stat().st_size
        except OSError:
            size = 0
        if size == 0:
            return 0.0
        now, left = time.monotonic(), _WAIT_SECONDS - spent
        if self.seen is None:
            self.seen = now, size
        since, before = self.seen
        if now - since >= _SPEED_SECONDS and (self.expected - size) * (now - since) > left * (size - before):
            return 0.0
        return max(0.0, left)


_COMING: list = []
#: Files that came, for a caller of :func:`when_here` that read the packs before and asks after.
_CAME: list = []
_COMING_LOCK = threading.Lock()


def when_here(take) -> bool:
    """Call ``take(path)`` for each file this process is still fetching, once it is here; whether there is one.

    ``take`` runs on the download's thread, so the start does not wait for it."""
    with _COMING_LOCK:
        came = list(_CAME)
        for coming in _COMING:
            coming.told.append(take)
        waits = bool(_COMING)
    for path in came:
        take(path)
    return waits or bool(came)


def settle() -> bool:
    """For a kernel no shipped image serves: wait while a file that may hold it is arriving; whether one was awaited."""
    with _COMING_LOCK:
        coming = list(_COMING)
    for one in coming:
        while not one.over.is_set() and (left := one.left()) > 0.0:
            one.over.wait(min(left, 0.25))
    return bool(coming)


def _my_turn(path, ready):
    """Wait until this process is the one that downloads, or ``ready()``: the locked file, or None without one.

    A run is several processes on one cache folder, and each finds the file missing. A file system without locks
    lets each fetch for itself, as before."""
    from gpuwm.kernel_cache_lock import _BUSY, _lock
    handle = open(path, "a+b", buffering=0)
    try:
        while not ready():
            try:
                _lock(handle)
                return handle
            except OSError as error:
                if error.errno not in _BUSY:
                    break
            time.sleep(0.25)
    except BaseException:
        handle.close()
        raise
    handle.close()
    return None


def _fetch_for_run(*, url, cached, pin, key, release, where, remedy, starting, missing=None):
    """Download to the verified cache on a thread. ``starting`` names the download; the one process that makes it says it.
    ``missing`` makes the whole sentence about a file that does not come, where it has words of its own."""
    from contextvars import copy_context
    from gpuwm import bridge_assets, progress
    from gpuwm.kernel_cache_lock import give

    # One name for all processes, so that a download cut short is resumed.
    coming = _Coming(cached.with_name(f".{cached.name}.part"), pin["bytes"])
    with _COMING_LOCK:
        _COMING.append(coming)

    def words(text):
        _notice(text.removeprefix("gpuwm fetch-bridges: "))

    def download():
        lock = _my_turn(cached.with_name(f".kernel-images-{key[:16]}.lock"), cached.is_file)
        try:
            if cached.is_file() and _verified(cached, pin):
                return
            told = _is_negatively_cached(release, key, url)
            if told is not None:                 # another process of this run has just been refused
                raise bridge_assets.AnotherBuildError(str(told.get("reason")))
            if lock is None:                     # no locks here: a name of its own
                coming.partial = cached.with_name(f".{cached.name}.{os.getpid()}.part")
            partial = coming.partial
            resumed = partial.exists()
            _say(("fetching", key), starting)
            # Its events go to Studio; on the terminal the two lines, begun and fetched, are enough beside a start.
            with progress.TransferMonitor("gpuwm: ready-made GPU kernels", enabled=False) as monitor:
                monitor.start(pin["filename"], expected_bytes=pin["bytes"], path=partial)
                bridge_assets.download_bundle(url, partial, expected_bytes=pin["bytes"], progress=words)
            if not _verified(partial, pin):
                partial.unlink(missing_ok=True)
                raise (bridge_assets.BridgeAssetError if resumed else bridge_assets.AnotherBuildError)(
                    f"{url} does not match its pin")
            os.replace(partial, cached)
        except (OSError, bridge_assets.BridgeAssetError) as error:
            refused = "HTTP 404" in str(error) or isinstance(error, bridge_assets.AnotherBuildError)
            if refused or lock is None:
                try:
                    coming.partial.unlink(missing_ok=True)
                except OSError:
                    pass
            if refused:
                _record_unavailable(release, key, url, str(error))
            raise
        finally:
            give(lock)

    def fetch():
        here = False
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            download()
            _unavailable_marker(release, key).unlink(missing_ok=True)
            here = True
            _say(("fetched", key), f"fetched kernel images for {where} into {cached.parent}; later runs read them there")
        except (OSError, bridge_assets.BridgeAssetError) as error:
            _say(("fetch", key), missing(error) if missing else
                 f"kernel images for {where} could not be fetched ({error})" + remedy)
        finally:
            with _COMING_LOCK:
                told = coming.told if here else []
                coming.told = []
                if here:
                    _CAME.append(cached)
                    _RESOLVED[key] = cached      # packs read from now on hold it
            try:
                for take in told:
                    take(cached)
            finally:
                with _COMING_LOCK:
                    _COMING.remove(coming)
                coming.over.set()

    threading.Thread(target=copy_context().run, args=(fetch,),
                     name="kernel-images", daemon=True).start()


def _suite_words(pin, compiler):
    """``(where, starting, missing)`` for a suite's file: its name in the two lines of a download, and the one sentence
    when it does not come, as a function of the reason."""
    label = pin.get("label") or pin["suite"]
    return (f"{label}, {compiler} ({pin['bytes'] / 1e6:.1f} MB, {pin['filename']})",
            f"fetching the ready-made GPU kernels of {label} for {compiler}, {pin['bytes'] / 1e6:.0f} MB, once, beside this start",
            lambda reason: f"the ready-made GPU kernels of {label} ({pin['filename']}) could not be fetched ({reason}), so this "
                           "run compiles them once and goes on")


def bundle_path(identity, *, fetch=True, pins=None, card=None, suite=None):
    """The verified whole first-run pack for ``identity`` on this machine, else None; missing, it is fetched once.
    ``card`` and ``suite`` as in :func:`bundle_pin`. The fetch runs beside the caller: :func:`when_here` hands the file over."""
    from gpuwm.kernel_pack import binding_digest
    compiler_key = binding_digest(identity)
    key = compiler_key if card is None else f"{card}-{compiler_key}"
    if suite is not None:
        key = f"{suite}-{compiler_key}"
    with _LOCK:
        if key in _RESOLVED:
            return _RESOLVED[key]
        try:
            pins = load_pins() if pins is None else pins
        except ValueError as error:
            _say(("pins",), f"the kernel image pins are unreadable ({error}); shipped kernel images only")
            _RESOLVED[key] = None
            return None
        compiler = identity.get('nvrtc_package') or 'NVRTC ' + str(identity.get('nvrtc'))
        pin = bundle_pin(identity, pins, card, suite)
        if pin is None and suite is not None:
            _RESOLVED[key] = None                # nothing is made for this compiler; the suite's kernels compile as any other
            return None
        if pin is None:
            _say(("unpinned", key), f"no whole first-run kernel pack is pinned for {compiler}; the shipped kernel "
                 "images serve and the rest compile at first use" if card is None else
                 f"no ready-made kernels for this card ({card}) with {compiler}; its kernels compile at first use and "
                 "are kept for later runs")
            _RESOLVED[key] = None
            return None
        where = f"{compiler} ({pin['bytes'] / 1e6:.1f} MB, {pin['filename']})"
        starting = (f"fetching the ready-made GPU kernels for {compiler}, {pin['bytes'] / 1e6:.0f} MB, "
                    "once, beside this start")
        missing = None
        if suite is not None:
            where, starting, missing = _suite_words(pin, compiler)
        cached = cache_directory() / pin["filename"]
        if cached.is_file() and _verified(cached, pin):
            _say(("using", key), f"kernel images for {where}: using the {'file' if suite else 'whole first-run pack'} in "
                                 f"{cached.parent}")
            _RESOLVED[key] = cached
            return cached
        local, url = _source(pin, pins["release"])
        remedy = (f"; kernels the shipped images do not hold compile at first use{_unit_compiles(pin)}. An offline site, or one ahead of "
                  f"this release's published assets, sets GPUWM_BRIDGE_ASSET_URL_BASE to a folder holding {pin['filename']}")
        if local is not None:
            if local.is_file() and _verified(local, pin):
                _say(("using", key), f"kernel images for {where}: using the {'file' if suite else 'whole first-run pack'} in "
                                     f"{local.parent}")
                _RESOLVED[key] = local
                return local
            _say(("local", key), missing(f"{local} is not there or does not match its pin") if missing else
                 f"kernel images for {where} are not at {local} or do not match their pin" + remedy)
            _RESOLVED[key] = None
            return None
        if not fetch or url is None:
            if fetch:
                _say(("norelease", key), missing("the pins name no release") if missing else
                     f"kernel images for {where} were not fetched: the pins name no release" + remedy)
            _RESOLVED[key] = None
            return None
        if _fetch_disabled():
            _say(("offline", key), missing(f"downloads are off, {FETCH_ENV} or {OFFLINE_ENV}") if missing else
                 f"kernel images for {where}: remote fetch disabled ({FETCH_ENV}/{OFFLINE_ENV})" + remedy)
            _RESOLVED[key] = None
            return None
        prior_404 = _is_negatively_cached(pins["release"], key, url)
        if prior_404 is not None:
            _say(("unpub", key), missing(prior_404.get("reason", "HTTP 404")) if missing else
                 f"kernel images for {where}: release asset {pins['release']} not published at {url} "
                 f"(cached HTTP 404); using shipped images and JIT fallback" + remedy
                 if "HTTP 404" in str(prior_404.get("reason", "HTTP 404")) else
                 f"kernel images for {where}: {prior_404['reason']} (remembered; asked again within the hour)" + remedy)
            _RESOLVED[key] = None
            return None
        _RESOLVED[key] = None                    # before the thread, which puts the file here
        _fetch_for_run(url=url, cached=cached, pin=pin, key=key, release=pins["release"], where=where, remedy=remedy,
                       starting=starting, missing=missing)
        return _RESOLVED[key]


__all__ = ["CACHE_SUBDIR", "DEFAULT_UNAVAILABLE_TTL_SECONDS", "FETCH_ENV", "IMAGE_URL_BASE_ENV",
           "OFFLINE_ENV", "PINS_FILENAME", "PINS_SCHEMA", "RETRY_SECONDS_ENV",
           "bundle_path", "bundle_pin", "cache_directory", "load_pins", "on_this_machine", "pins_path", "settle",
           "suite_path", "suite_sources", "when_here"]
