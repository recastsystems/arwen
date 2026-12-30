"""The declared card's budget, carried from a door to the processes it starts.

Kept out of :mod:`gpuwm.core.resident_admission` on purpose: that module is
staged in the RW-WPS preparation wheel (``gpuwm.afwa_config`` needs it), and
this scope reads the domain wizard's card table, which the preparation wheel
does not carry.  With it there the wheel's import closure failed to stage
(``tools/build_rw_wps_release.py``: unresolved ``gpuwm.domain_wizard``).
"""
from __future__ import annotations

import contextlib
import os
import sys

from gpuwm.core.resident_admission import TILE_BUDGET_ENV

__all__ = ["TILE_BUDGET_ENV", "tile_budget_scope"]


def _leases() -> list[int]:
    from gpuwm.core.card_queue import granted_cards
    from gpuwm.core.device_probe import pool_lease_budget_bytes
    return [lease for lease in map(pool_lease_budget_bytes, range(len(granted_cards()))) if lease is not None]


@contextlib.contextmanager
def tile_budget_scope(args):
    """Carry an explicit capacity to supervised workers and prepared stages.

    A memory lease of the host card queue is such a capacity: the smallest one of the granted cards.
    """
    card = getattr(args, "card", None)
    gib = getattr(args, "vram_gib", None)
    leases = _leases()
    # `gpuwm ensemble` is `go` by another name and takes the same options.
    declared = args.command in ("run", "go", "ensemble") and not (card is None and gib is None)
    if not declared and not leases:
        yield
        return
    limits = list(leases)
    if declared:
        from gpuwm.domain_wizard import resolve_sizing_budget
        limits.append(resolve_sizing_budget(card, gib).free_bytes)
    limit = min(limits)
    previous = os.environ.get(TILE_BUDGET_ENV)
    if leases and previous is None:         # once: the processes this one starts find the number
        print(f"gpuwm: the card queue leased this command {min(leases) / 2**20:,.0f} MiB of graphics memory. The run is "
              "planned for that, whole or in tiles, and not for all that is free on the card", file=sys.stderr, flush=True)
    if previous is not None:
        limit = min(limit, int(previous))
    os.environ[TILE_BUDGET_ENV] = str(limit)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(TILE_BUDGET_ENV, None)
        else:
            os.environ[TILE_BUDGET_ENV] = previous
