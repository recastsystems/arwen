"""The table of sizes in docs/public/TILES.md is what ``tools/tile_sizes.py`` computes (a planner's figure, said so there)."""
from __future__ import annotations

from pathlib import Path
import re

import pytest

from tools import tile_sizes

REPO = Path(__file__).resolve().parents[1]
ROW = re.compile(r"^\| (\d+) GB \| (Windows, WSL2|Linux) \| " + r" \| ".join([r"(\d+) x (\d+)"] * len(tile_sizes.CARDS)) + r" \|$", re.M)


def _table():
    text = (REPO / "docs/public/TILES.md").read_text(encoding="utf-8")
    assert "| System memory | System | " + " | ".join(f"{card} GB card" for card in tile_sizes.CARDS) + " |" in text
    rows = {}
    for row in ROW.findall(text):
        cells = [int(word) for word in row[2:]]
        rows[int(row[0]), "linux" if row[1] == "Linux" else "wsl2"] = dict(zip(tile_sizes.CARDS, zip(cells[::2], cells[1::2])))
    return rows


def test_the_page_carries_every_row():
    assert set(_table()) == {(memory, system) for memory in tile_sizes.MEMORIES for system in tile_sizes.SYSTEMS}


@pytest.mark.parametrize("memory,system,card", [(32, "wsl2", 12), (64, "linux", 16)])
def test_a_row_is_what_the_planner_gives(memory, system, card):
    """Within 3 per cent on a side, as the resident table beside it (tests/test_readme_card_table.py)."""
    said, now = _table()[memory, system][card], tile_sizes.largest(card, memory, system)
    assert all(abs(a - b) <= 0.03 * b for a, b in zip(said, now)), f"python tools/tile_sizes.py writes {now[0]} x {now[1]}"
