"""The card sizes the page offers, and any size the command line takes.

``gpuwm domain --card`` reads any size spelled ``NNgb``.  The page used to keep two short lists of its own that ended
at 32 GB: a 48, 80 or 96 GB card was sized as a 32 GB one, and a larger choice was refused.
"""

from __future__ import annotations

import re

#: The sizes shown as buttons, smallest first.  This computer's own size is shown beside them when it is another.
OFFERED = ("8gb", "12gb", "16gb", "24gb", "32gb", "48gb", "80gb", "96gb")


def card_of(total_gib: float | None) -> str | None:
    """A card's own size as the engine spells one: 9.8 GiB is ``10gb``, 95.6 GiB is ``96gb``; None when unmeasured.

    A card reports a little under the size on its box (31.84 GiB for 32 GB), so the last 0.6 GiB counts as whole.
    """

    if not total_gib or total_gib <= 0:
        return None
    return f"{max(1, int(total_gib + 0.6))}gb"


def read_card(text: str) -> str | None:
    """A card size as ``NNgb``, from any spelling ``--card`` takes (``48gb``, ``RTX 5090``, ``a100``); None when the
    text names no size."""

    text = str(text or "").strip().lower()
    if not text:
        return None
    if re.fullmatch(r"[1-9]\d{0,3}gb", text):
        return text
    from gpuwm.domain_wizard import card_capacity_gib

    capacity = card_capacity_gib(text)
    return None if not capacity or capacity <= 0 else f"{capacity:g}gb"
