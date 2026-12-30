"""The windows of a main domain's last starts, for the next one.

Copy rates and free memory differ by a few percent from start to start, and either can tip the choice between two
layouts that take the same time. Every window size has kernels of its own, so the other choice may cost a start tens of
seconds of compiling. The next start of the same domain on the same card therefore keeps its windows as long as they fit
and are planned at most :data:`KEEP` times the best of the new reading; the start line says so. Another version of
gpuwm, another card, domain or suite and a clearly different limit plan anew, and a limit the user names never reads it.

Windows chosen on a poor reading must not stay for good: a start whose copies ran below :data:`GOOD` of the best this
card has shown keeps nothing. Three such starts in a row are a slower link, not a busy one, and count as the new best.

A small file in the cache folder, ``$XDG_CACHE_HOME/gpuwm/tile-layouts.json``; absent, unreadable or not writable, the plan
is the new reading's own. ``GPUWM_KEEP_TILE_LAYOUT=0`` leaves it alone. Every layout gives the same forecast.
"""
import json
import os
from pathlib import Path
import tempfile

#: A kept layout may be planned this much slower than the best one: readings of the copy rates of one RTX 5070 Ti differ by
#: 3 to 10 percent, and the plan by less.
KEEP = 1.05
#: The free memory a start finds may differ this much from the one its windows were chosen for.
LIMIT = .02
#: Copy rates below this share of the card's best are a busy or resting link's.
GOOD, POOR_STARTS = .7, 3
#: Raised when the planner itself changes within a version.
PLANNER = 1
DOMAINS, LAYOUTS = 64, 4


def path() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "gpuwm" / "tile-layouts.json"


def key(cfg, options, machine, halo):
    """``None`` where nothing is kept: a declared machine, a limit the user names, the switch off."""
    named = getattr(options, "vram_budget_bytes", None) is not None and not getattr(options, "door_resident_bytes", 0)
    if (getattr(machine, "probe_device", None) is None or named
            or os.environ.get("GPUWM_KEEP_TILE_LAYOUT", "1") == "0"):
        return None
    from gpuwm import __version__

    return " ".join(map(str, (__version__, PLANNER, machine.name, machine.vram_total_bytes or 0, halo, *_suite(cfg))))


def _suite(cfg):
    return [int(getattr(cfg, name, 0) or 0) for name in (
        "nx", "ny", "nz", "mp_physics", "bl_pbl_physics", "sf_sfclay_physics", "sf_surface_physics", "cu_physics",
        "ra_lw_physics", "ra_sw_physics", "ra_physics", "sf_lake_physics")]


def _home_key(cfg, decision):
    """These windows of this domain on this card, under a limit the user names too; None with the switch off."""
    if os.environ.get("GPUWM_KEEP_TILE_LAYOUT", "1") == "0" or not getattr(decision, "budget_bytes", None):
        return None
    import cupy as cp
    from gpuwm import __version__
    try:
        card = cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())
    except cp.cuda.runtime.CUDARuntimeError:
        return None
    name = card["name"]
    return "home " + " ".join(map(str, (
        __version__, PLANNER, name.decode() if isinstance(name, bytes) else name, int(card["totalGlobalMem"]), decision.halo,
        decision.tile_nx, decision.tile_ny, decision.nbuffers, *_suite(cfg))))


def home_room(cfg, decision):
    """The bytes an earlier start of these windows with about this limit could keep of its fields on the card, or None.

    It planned more, ran out of room and gave fields back (:mod:`gpuwm.core.card_room`). A start that carries it on, or
    begins again, would only do the same.
    """
    name = _home_key(cfg, decision)
    entry = _read().get(name) if name else None
    if not (isinstance(entry, list) and len(entry) == 2 and all(type(v) is int and v >= 0 for v in entry) and entry[1]):
        return None
    return entry[0] if abs(decision.budget_bytes / entry[1] - 1) <= LIMIT else None


def keep_home_room(cfg, decision, room) -> None:
    name = _home_key(cfg, decision)
    if name:
        held = _read()
        held.pop(name, None)
        _write({**held, name: [max(0, int(room)), int(decision.budget_bytes)]})


def _read():
    try:
        held = json.loads(path().read_text())
    except (OSError, ValueError):
        return {}
    return held if isinstance(held, dict) else {}


def _write(held):
    try:
        path().parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=".tile-layouts.", dir=path().parent)
        with os.fdopen(handle, "w") as stream:
            json.dump(held, stream)
        os.replace(temporary, path())
    except OSError:
        pass


def poor_rates(machine, padded, rates):
    """``(now, best)`` in GB/s of the rate furthest below this card's best where that is under :data:`GOOD`, else ``None``."""
    now = [round(float(v), 1) for v in rates]
    held = _read()
    name = f"rates {machine.name} {machine.vram_total_bytes or 0} {machine.probe_device} {int(padded)}"
    entry = held.pop(name, None)
    best, poor = entry if (isinstance(entry, list) and len(entry) == 2 and isinstance(entry[0], list)
                           and len(entry[0]) == len(now) and all(type(v) in (int, float) and v > 0 for v in entry[0])
                           and type(entry[1]) is int) else (now, 0)
    share, n = min((v / b, i) for i, (v, b) in enumerate(zip(now, best)))
    low = (now[n], best[n]) if share < GOOD else None
    poor = poor + 1 if low else 0
    if poor >= POOR_STARTS:
        best, poor, low = now, 0, None
    elif not low:
        best = [max(pair) for pair in zip(now, best)]
    _write({name: [best, poor], **held})
    return low


def _layouts(held, name):
    layouts = held.get(name)
    if not isinstance(layouts, list):
        return []
    return [x for x in layouts if isinstance(x, list) and len(x) == 4 and all(type(v) is int and v > 0 for v in x)]


def last(name, limit):
    """``[(buffers, tile_nx, tile_ny), ...]`` of starts with about ``limit`` bytes, the newest first."""
    return [tuple(x[:3]) for x in _layouts(_read(), name) if abs(limit / x[3] - 1) <= LIMIT]


def keep(name, limit, layout):
    """Put ``layout`` first among those of ``name``."""
    held = _read()
    layouts = _layouts(held, name)
    layout = [*(int(v) for v in layout), int(limit)]
    if any(x[:3] == layout[:3] and abs(limit / x[3] - 1) <= LIMIT for x in layouts[:1]):
        return
    held.pop(name, None)
    held[name] = [layout, *(x for x in layouts if abs(limit / x[3] - 1) > LIMIT)][:LAYOUTS]
    rates = {name: value for name, value in held.items() if name.startswith(("rates ", "home "))}
    domains = [(name, value) for name, value in held.items() if name not in rates]
    _write({**rates, **dict(domains[-DOMAINS:])})
