"""Where a domain in tiles keeps the edge data of its windows, and what each way costs.

Edge data are the value and the rate of change of every forced field along the domain's four edges. They stay the same
until the next edge time is read, but the windows share a few buffers, so a window needs its own part at every visit:

``domain``   one copy for the whole domain lies on the card and each window copies its part out of it;
``windows``  every window's part lies on the card by itself;
``sent``     nothing lies on the card and each part is sent from the computer's memory at every visit.

What the first two hold is room the windows or a home of busy fields could have, so the plan compares whole steps
(:func:`pick`). The planner, the price and the run all read the sizes here.
"""
from __future__ import annotations

from dataclasses import dataclass

DOMAIN, WINDOWS, SENT = "domain", "windows", "sent"
#: The ways a plan may take. Every window's part by itself was estimated at most 0.3 % faster than the better of these two
#: in 132 layouts and was the plan's choice in 12 of them.
WAYS = (DOMAIN, SENT)
#: What a price that knows no window counts, and what a run without a plan of its own takes.
DEFAULT = DOMAIN
#: Steps this close to the fastest count as equally fast: the way that holds least on the card is taken.
NEAR = 0.01
#: One packed part's issue and wait on its way up, in ms.
SEND_ISSUE_MS = 0.38


@dataclass(frozen=True)
class EdgeStore:
    """One way for one layout: the bytes it holds on the card and the time it adds to a step."""

    way: str
    card_bytes: int
    step_ms: float


def whole_blocks(size) -> int:
    return -(-int(size) // 512) * 512


def _side_bytes(cfg, nx, ny):
    """Bytes of one west or east side and of one south or north side of an ``nx x ny`` grid."""
    from gpuwm.config import piece_of
    from gpuwm.core.child_memory import child_side_words
    west, south = child_side_words(piece_of(cfg, nx=int(nx), ny=int(ny)))
    return 4 * west, 4 * south


def domain_bytes(cfg) -> int:
    """One copy for the whole domain."""
    west, south = _side_bytes(cfg, cfg.nx, cfg.ny)
    return 2 * (west + south)


def window_bytes(cfg, nx, ny, sides) -> int:
    """The parts of all windows of ``nx x ny``; ``sides``: how many west and east, and south and north, sides they have."""
    west, south = _side_bytes(cfg, nx, ny)
    return sides[0] * west + sides[1] * south


def sides_of(ax, ay) -> tuple[int, int]:
    """The domain's edges as the windows of an ``ax x ay`` layout hold them."""
    return 2 * ay, 2 * ax


def card_bytes(way, cfg, nx, ny, sides) -> int:
    if way == SENT:
        return 0
    return whole_blocks(domain_bytes(cfg) if way == DOMAIN else window_bytes(cfg, nx, ny, sides))


def choices(cfg, shape, nbuffers, rates) -> list[EdgeStore]:
    """The ways open to one layout, fastest first. A window that keeps its buffer keeps its edge data in it."""
    _, _, ax, ay, wx, wy, _, _ = shape
    if not cfg.specified or ax * ay <= nbuffers:
        return [EdgeStore(SENT, 0, 0.0)]
    sides = sides_of(ax, ay)
    moved = window_bytes(cfg, wx, wy, sides) / 1e6
    parts = ax * ay - max(0, ax - 2) * max(0, ay - 2)
    # The parts go up as one unbroken block each, so the better of the two row rates is theirs.
    sent = moved / max(rates.h2d, rates.h2d_pitch) + SEND_ISSUE_MS * parts
    kept = moved / rates.device_copy
    return sorted((EdgeStore(way, card_bytes(way, cfg, wx, wy, sides), sent if way == SENT else kept)
                   for way in WAYS), key=lambda store: (store.step_ms, store.card_bytes))


def pick(options):
    """The best of ``(step ms, bytes held on the card, ...)``: the one that holds least among those as good as fastest."""
    options = list(options)
    fastest = min(row[0] for row in options)
    return min((row for row in options if row[0] <= fastest * (1 + NEAR)), key=lambda row: (row[1], row[0]))
