# SPDX-License-Identifier: Apache-2.0
"""Which nest starts next, and on which cards. Nothing here touches a card, a process or a file.

Every idle card takes the longest nest still waiting: the last nest to end decides when all are done, so the long ones
start first. The members of an ensemble are placed the same way, one per card with no barrier between waves
(:mod:`gpuwm.ensemble.placement`); a nest differs from a member in three things that are decided here: nests are not
equally long, one may need several cards, and one may need more computer memory than is free beside the others.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

GIB = 1024.0 ** 3


@dataclass(frozen=True)
class Card:
    key: str                        #: its UUID, what CUDA_VISIBLE_DEVICES is given
    label: str                      #: what a person calls it: 0, 1, ...
    half: int = 0                   #: the processor half (NUMA node) it hangs on
    cpus: tuple[int, ...] = ()      #: the threads a nest on it runs on; empty: not bound


@dataclass(frozen=True)
class Job:
    name: str
    cost: float                     #: cells times steps, all its finer nests with it
    cards: int = 1
    card_bytes: int | None = None   #: what it needs of each of its cards
    host_bytes: int | None = None   #: what it needs of the computer's memory while it reads the parent, its largest part
    order: int = 0
    scratch_bytes: int | None = None    #: temporary files while it reads the parent, gone once it steps
    host_later_bytes: int | None = None     #: the most it holds after that; ``None``: as much as before


@dataclass(frozen=True)
class Running:
    job: Job
    cards: tuple[str, ...]
    host_used: int = 0              #: what it already took of the computer's memory
    preparing: bool = False         #: it still reads the parent

    @property
    def host_to_come(self) -> int:
        later = None if self.preparing else self.job.host_later_bytes
        return max(0, (self.job.host_bytes or 0 if later is None else later) - self.host_used)


@dataclass(frozen=True)
class Memory:
    """What is free at this moment. A figure that could not be read is ``None`` and holds nothing back."""

    cards: Mapping[str, int | None]
    host: int | None = None
    #: Cards on which a program that is not one of these nests computes: only there is a nest held back for memory.
    #: On a card of its own ``gpuwm downscale`` measures and decides itself, as when it is typed by hand.
    shared: frozenset = frozenset()
    temporary: int | None = None      #: free where temporary files go


def in_order(jobs: Sequence[Job]) -> list[Job]:
    """Nests that need several cards first, then the longest first; equals as they were given."""
    return sorted(jobs, key=lambda job: (-job.cards, -job.cost, job.order))


def _pick_cards(idle: Sequence[Card], busy: Sequence[Card], count: int) -> list[Card]:
    """``count`` idle cards: all on one half when one has enough, else from the half with the fewest nests running."""
    halves = {card.half for card in idle}
    load = {half: sum(1 for card in busy if card.half == half) for half in halves}
    enough = [half for half in halves if sum(1 for card in idle if card.half == half) >= count]
    if count > 1 and enough:
        half = min(enough, key=lambda h: (load[h], h))
        return [card for card in idle if card.half == half][:count]
    chosen: list[Card] = []
    left = list(idle)
    while left and len(chosen) < count:
        card = min(left, key=lambda c: (load[c.half], c.half, left.index(c)))
        left.remove(card)
        load[card.half] += 1
        chosen.append(card)
    return chosen


def next_start(waiting: Sequence[Job], cards: Sequence[Card], running: Sequence[Running], memory: Memory, *,
               not_ready: Mapping[str, str] | None = None, locked: Mapping[str, str] | None = None,
               host_reserve: int = 0):
    """``(job, its cards)`` to start now or ``(None, ())``, and for every nest that waits, what it waits for.

    ``not_ready`` names nests whose parent files are not there yet, ``locked`` cards another run holds.
    """
    not_ready, locked = dict(not_ready or {}), dict(locked or {})
    taken = {key for run in running for key in run.cards}
    busy = [card for card in cards if card.key in taken]
    idle = [card for card in cards if card.key not in taken and card.key not in locked]
    waits: dict[str, str] = {}
    start: tuple[Job | None, tuple[Card, ...]] = (None, ())
    # A nest that waits, for cards or for memory, holds no other back: whatever fits starts. The widest and longest is
    # asked first each time, so it goes as soon as its cards are idle together, at the latest when the small ones are done.
    for job in in_order(waiting):
        if start[0] is not None:
            waits[job.name] = "next in line"
            continue
        if job.name in not_ready:
            waits[job.name] = not_ready[job.name]
            continue
        if len(idle) < job.cards:
            others = f" ({len(locked)} held by other runs)" if locked else ""
            waits[job.name] = ("for a free card" if job.cards == 1 else f"for {job.cards} free cards") + others
            continue
        roomy = [card for card in idle if _fits(job, card, memory)]
        if len(roomy) < job.cards:
            best = max((memory.cards.get(card.key) or 0 for card in idle), default=0)
            waits[job.name] = (f"for card memory: it needs {job.card_bytes / GIB:.1f} GiB, and at most "
                               f"{best / GIB:.1f} GiB is free beside the other programs on the idle cards")
            continue
        if running and memory.host is not None and job.host_bytes is not None:
            room = memory.host - host_reserve - sum(run.host_to_come for run in running)
            if job.host_bytes > room:
                waits[job.name] = (f"for computer memory: it needs {job.host_bytes / GIB:.1f} GiB, and "
                                   f"{max(0, room) / GIB:.1f} GiB is free beside the running nests")
                continue
        if running and memory.temporary is not None and job.scratch_bytes:
            room = memory.temporary - sum(run.job.scratch_bytes or 0 for run in running if run.preparing)
            if job.scratch_bytes > room:
                waits[job.name] = (f"for room for temporary files: reading the parent takes "
                                   f"{job.scratch_bytes / GIB:.1f} GiB, and {max(0, room) / GIB:.1f} GiB is free beside "
                                   "the nests that read it now")
                continue
        # A card some other program computes on slows both, so it is taken only when too few others are idle.
        alone = [card for card in roomy if card.key not in memory.shared]
        start = (job, tuple(_pick_cards(alone if len(alone) >= job.cards else roomy, busy, job.cards)))
    return start, waits


def _fits(job: Job, card: Card, memory: Memory) -> bool:
    free = memory.cards.get(card.key)
    return card.key not in memory.shared or free is None or job.card_bytes is None or job.card_bytes <= free


def too_wide(needs: Mapping[str, int], cards: int) -> str | None:
    """Why these nests can never all run on ``cards`` cards, in one line; ``None`` when each has enough.

    THE BREAKAGE THIS PREVENTS: a nest split over two cards, asked for with one, waited for the second for ever.
    """
    wide = sorted(((count, name) for name, count in needs.items() if count > cards), reverse=True)
    if not wide:
        return None
    shown = ", ".join(f"{name} needs {count} cards" for count, name in wide[:4]) + (
        f" and {len(wide) - 4} more nests need too many" if len(wide) > 4 else "")
    have = "1 card" if cards == 1 else f"{cards} cards"
    less = "do not split the nest" if cards == 1 else f"split the nest over at most {cards}"
    return (f"{shown}, and this command has {have}: give it {wide[0][0]} with --cards, or {less} "
            f"(--devices {cards}, or devices = {cards} in the list)")


def processor_shares(cards: Sequence[tuple[str, str, int]], cores_by_half: Mapping[int, Sequence[Sequence[int]]]):
    """The :class:`Card` rows of ``(key, label, half)``, each with its own whole cores of its half.

    ``cores_by_half`` lists the physical cores of each half, each as its threads. The cores of a half are shared out
    evenly among its cards, so two nests never run on one core and no nest runs on the far half.
    """
    rows = []
    for key, label, half in cards:
        cores = list(cores_by_half.get(half, ()))
        mates = [k for k, _label, h in cards if h == half]
        share = len(cores) // max(1, len(mates))
        at = mates.index(key) * share
        own = cores[at:at + share] if share else cores
        rows.append(Card(key, label, half, tuple(sorted(cpu for core in own for cpu in core))))
    return rows


def time_line(jobs: Sequence[Job], cards: int) -> float:
    """Work per card until the last nest ends, if all cards are equally fast: what the dry run compares."""
    free = [0.0] * max(1, cards)
    for job in in_order(jobs):
        free.sort()
        width = min(job.cards, len(free))
        end = free[width - 1] + job.cost / job.cards
        free[:width] = [end] * width
    return max(free)
