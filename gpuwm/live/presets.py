"""Ready-made settings for a live run beside a game, by the memory of the card.

A preset is a pair of grids: a coarse OUTER domain and a fine INNER one that
follows the player.  :func:`pick_preset` takes the one that fits the card and
says why in one sentence.  Rates and memory are measured numbers or ``None``;
``gpuwm/live/measured.json``, where it exists, replaces the ones below.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path

#: Memory (MiB, as the driver counts it) a model may hold on a card of so many GiB, with a game beside it.
_HOLD = ((4, 1500), (6, 2300), (8, 3800), (10, 5000), (12, 6500), (16, 9000), (24, 15000), (32, 21000), (48, 33000))
#: Free memory a start leaves alone.
SPARE_MIB = 700


@dataclass(frozen=True)
class Preset:
    """Two grids with one height axis.  ``outer`` and ``inner`` are cells per side."""

    name: str
    outer: int
    inner: int
    levels: int
    spacing_m: float            # of the outer domain; the inner one has a third of it
    step_s: float               # the longest outer step
    card_gib: int               # the smallest card it is meant for
    peak_mib: int | None        # highest reading of the driver, whole process
    rate_here: float | None     # times real time on the measuring card, the card for itself
    measured_on: str = "RTX 5070 Ti"
    top_m: float = 15000.0
    radiation_min: float = 6.0
    rate_long_step: float | None = None     # the same with six sound steps, where the wind allows it; a run tries that first

    @property
    def inner_spacing_m(self) -> float:
        return self.spacing_m / 3.0

    @property
    def cells(self) -> int:
        """Cells computed per outer step (the inner domain makes three)."""
        return self.levels * (self.outer ** 2 + 3 * self.inner ** 2)

    def steps(self) -> tuple[float, ...]:
        """The outer steps a run may take, longest first: one for six sound steps, the longest for four, then shorter ones."""
        long = 2.0 * int(self.spacing_m / 200.0)
        return (*((long,) if long > self.step_s else ()), self.step_s, *(float(s) for s in range(int(self.step_s) - 1, 1, -1)))


_PRESETS = (
    Preset("card6", 112, 114, 40, 900.0, 6.0, 6, 2159, 255.0),
    Preset("card8", 144, 144, 40, 900.0, 6.0, 8, 2831, 188.8),
    Preset("card12", 160, 150, 40, 600.0, 4.0, 12, 2693, 115.5),
    Preset("card16", 256, 255, 48, 600.0, 4.0, 16, 5973, 36.4),
    Preset("card24", 352, 360, 48, 600.0, 4.0, 24, 10159, 19.0),
)


def _measured() -> dict:
    try:
        return json.loads((Path(__file__).with_name("measured.json")).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def presets() -> dict[str, Preset]:
    """Name to :class:`Preset`, smallest first."""
    known = _measured()
    out = {}
    for preset in _PRESETS:
        row = {k: v for k, v in (known.get(preset.name) or {}).items() if k in Preset.__dataclass_fields__ and k != "name"}
        out[preset.name] = replace(preset, **row)
    return out


def may_hold_mib(card_mib: float) -> int:
    """What a model may hold on a card of ``card_mib``, a game beside it: straight lines between the table's rows."""
    gib = float(card_mib) / 1024.0
    # A card sold as 8 GB reports a little less.
    rows = [(g - 0.25, m) for g, m in _HOLD]
    if gib <= rows[0][0]:
        return int(rows[0][1] * max(gib, 0.0) / rows[0][0])
    for (g0, m0), (g1, m1) in zip(rows, rows[1:]):
        if gib <= g1:
            return int(m0 + (m1 - m0) * (gib - g0) / (g1 - g0))
    return int(rows[-1][1])


def _driver_free(cp, otherwise: int) -> int:
    """Free bytes of the card as the driver counts them (NVML, the numbers of nvidia-smi).

    THE BREAKAGE THIS PREVENTS: in Windows CUDA does not count what the game and the desktop hold. It said 8.9 GB free
    on a card with 3.1 GB left, so the chosen preset was too big for the room there was.
    """
    import ctypes
    try:
        nvml = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
        card, memory = ctypes.c_void_p(), (ctypes.c_ulonglong * 3)()        # total, free, used
        bus = str(cp.cuda.Device().pci_bus_id).encode()
        if not (nvml.nvmlInit_v2() or nvml.nvmlDeviceGetHandleByPciBusId_v2(bus, ctypes.byref(card))
                or nvml.nvmlDeviceGetMemoryInfo(card, memory)):
            return int(memory[1])
    except (OSError, AttributeError):       # no NVML here
        pass
    return otherwise


def card_memory() -> tuple[int, int]:
    """(whole, free) memory of the card in MiB.  ``GPUWM_LIVE_CARD_MIB`` names a smaller card to be taken for."""
    import cupy as cp
    free, total = cp.cuda.runtime.memGetInfo()
    free, total = min(free, _driver_free(cp, free)) >> 20, total >> 20
    pretend = int(os.environ.get("GPUWM_LIVE_CARD_MIB") or 0)
    if 0 < pretend < total:
        free, total = max(0, min(free, pretend)), pretend
    return int(total), int(free)


#: Said before a start on a crowded card, and taken back once the model runs.
MAY_FAIL = " and it holds about {}, so the start may be refused"


def _gb(mib) -> str:
    value = mib / 1024.0
    return f"{value:.0f} GB" if value >= 9.95 or abs(value - round(value)) < 0.06 else f"{value:.1f} GB"


#: A card reports less than its name says; one of 16 GB was seen to report 3.3 % less.
_REPORTS = 0.92


def _card_gb(mib) -> str:
    """The card's memory as its box names it."""
    sold = [g for g in (4, 6, 8, 10, 11, 12, 16, 20, 24, 32, 48) if _REPORTS * g <= mib / 1024.0 <= g]
    return f"{sold[0]} GB" if sold else _gb(mib)


def pick_preset(memory_mib: float | None = None, rate: float = 24.0, card_share: float = 0.6, prefer: str = "grid",
                *, card_mib: float | None = None, free_mib: float | None = None) -> tuple[Preset, str]:
    """``(preset, one plain sentence that says why)``.

    ``memory_mib`` is what the model may hold (left out: by the size of the card).  ``prefer="grid"`` takes the finest
    grid that fits and runs it at the speed the card gives; ``"clock"`` takes the finest whose measured speed (at the
    longest step; the session times the model on this very card and goes smaller where that falls short), scaled by
    ``GPUWM_LIVE_CARD_FACTOR`` (this card's speed over the measuring card's, 1 when not given) reaches ``rate``.
    ``card_mib`` and ``free_mib`` stand in for the card when it is not to be asked.
    """
    if prefer not in ("grid", "clock"):
        raise ValueError(f"prefer must be 'grid' or 'clock', got {prefer!r}")
    if card_mib is None or free_mib is None:
        total, free = card_memory()
        card_mib = total if card_mib is None else card_mib
        free_mib = free if free_mib is None else free_mib
    room = may_hold_mib(card_mib) if memory_mib is None else float(memory_mib)
    held = min(room, float(free_mib) - SPARE_MIB)
    known = list(presets().values())
    fits = [p for p in known if (p.peak_mib or 0) <= held]
    named = [p for p in known if (p.peak_mib or 0) <= room]
    if not fits:
        small = known[0]
        return small, (f"Preset {small.name}, the smallest: only {_gb(free_mib)} of {_card_gb(card_mib)} are free"
                       f"{MAY_FAIL.format(_gb(small.peak_mib))}.")
    # The card's own class first: a preset made for a larger card is not taken because it happens to fit.
    own = [p for p in fits if _REPORTS * p.card_gib * 1024 <= card_mib] or fits[:1]
    best = own[-1]
    why = f"Preset {best.name}: your card has {_card_gb(card_mib)}"
    wished = [p for p in named if _REPORTS * p.card_gib * 1024 <= card_mib]
    if memory_mib is not None:
        why += f" and the model may hold {_gb(memory_mib)}"
    elif wished and wished[-1].name != best.name:
        why += f" but only {_gb(free_mib)} are free"
    if prefer == "clock":
        speed = float(os.environ.get("GPUWM_LIVE_CARD_FACTOR") or 1.0)
        holds = lambda p: max(p.rate_here or 0.0, p.rate_long_step or 0.0) * speed * card_share
        while best.rate_here and holds(best) < rate and best is not own[0]:
            slow, best = best, own[own.index(best) - 1]
            why = (f"Preset {best.name}: {slow.name} would fit your card but holds only about "
                   f"{holds(slow):.0f} times real time")
    return best, why + "."
