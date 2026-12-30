"""How many cards a run given a card count goes on, and the times its one line names (gpuwm.core.devices.choose_cards)."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm.core import devices as dv
from gpuwm.core.devices import DEVICES_OFF, DeviceOptions, DevicesRefused, choose_cards, step_estimates
from tests.test_root_tile_price import _experiment
from tests.test_split_block_price import SEVERE

#: ``(grid, spacing, cards, milliseconds a step)``: 29 Dec 2026, gpuwm 3.1.4, RTX 5080 cards, NSSL, MYNN, RUC and
#: RTE+RRTMGP at 50 levels.  1720 x 1360 on eight cards took 449 ms at the limit of their memory and is left out.
READINGS = (
    ((376, 376, 1000.0), 1, 138.0), ((376, 376, 1000.0), 2, 83.0), ((920, 1000, 1000.0), 4, 271.0),
    ((920, 1000, 1000.0), 6, 243.0), ((920, 1000, 1000.0), 8, 228.0), ((1796, 1056, 3000.0), 8, 323.0),
)


def _run(tmp_path, grid, **table):
    return replace(_experiment(tmp_path, SEVERE, {}, grid), devices=DeviceOptions(**table) if table else DEVICES_OFF)


@pytest.fixture(autouse=True)
def gate(monkeypatch):
    monkeypatch.delenv("GPUWM_NO_MEMORY_GATE", raising=False)


@pytest.mark.parametrize("grid, cards, held", READINGS, ids=[f"{r[0][0]}x{r[0][1]} on {r[1]}" for r in READINGS])
def test_the_step_times_are_the_measured_ones(tmp_path, grid, cards, held):
    # Breakage: 66 ms was named for 83, and eight cards were called twice as fast as four where they are 16 % faster.
    assert step_estimates(_run(tmp_path, grid, count=max(cards, 2)))[cards] == pytest.approx(held, rel=0.15)


@pytest.mark.parametrize("grid, count", [((376, 376, 1000.0), 4), ((920, 1000, 1000.0), 8), ((120, 120, 3000.0), 2)])
def test_a_count_alone_is_that_count(tmp_path, grid, count):
    # Breakage: 3 cards were taken where 4 were asked for (376 x 376), on an estimate that had them faster.
    exp, lines = _run(tmp_path, grid, count=count), []
    assert choose_cards(exp, fits=lambda run: True, log=lines.append) is exp
    times = step_estimates(exp)
    assert len(lines) == 1 and "goes over" in lines[0] and f"about {times[count]:.0f} ms a step" in lines[0]
    best = min(times, key=times.get)
    assert ("would be faster" in lines[0]) == (best < count)


def test_fewer_cards_only_where_the_split_does_not_fit_and_the_line_says_so(tmp_path):
    exp, lines = _run(tmp_path, (920, 1000, 1000.0), count=8), []
    chosen = choose_cards(exp, fits=lambda run: run.devices.count in (4, 5), log=lines.append)
    times = step_estimates(exp)
    assert chosen.devices.count == min((4, 5), key=times.get) and len(lines) == 1
    assert f"goes on {chosen.devices.count} cards and not on all 8 cards" in lines[0] and "do not fit" in lines[0]


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_tiles_over_the_cards_only_where_no_split_fits(tmp_path, mode):
    exp, lines = _run(tmp_path, (920, 1000, 1000.0), count=2), []
    exp = replace(exp, tiles=replace(exp.tiles, mode=mode))
    assert choose_cards(exp, fits=lambda run: True, log=lines.append) is exp and "tiles" not in lines[-1]
    assert choose_cards(exp, fits=lambda run: False, log=lines.append) is exp
    assert "do not fit on both cards" in lines[-1] and ("into tiles" in lines[-1]) == (mode == "auto") and len(lines) == 2


def test_tiles_that_were_asked_for_are_named_as_such(tmp_path):
    # Breakage: the line would name the split while the runner streams tiles (_split_or_stream_over_cards).
    exp, lines = _run(tmp_path, (920, 1000, 1000.0), count=4), []
    exp = replace(exp, tiles=replace(exp.tiles, mode="on"))
    assert choose_cards(exp, fits=lambda run: True, log=lines.append) is exp
    assert len(lines) == 1 and "goes in tiles over all 4 cards" in lines[0]


def test_the_user_s_word_goes_before_the_price(tmp_path, monkeypatch):
    # --no-memory-gate: the count stays, whatever the price says.
    exp, lines = _run(tmp_path, (376, 376, 1000.0), count=4), []
    monkeypatch.setenv("GPUWM_NO_MEMORY_GATE", "1")
    assert choose_cards(exp, fits=lambda run: False, log=lines.append) is exp and "goes over all 4 cards" in lines[0]


def test_a_run_that_reads_its_grid_whole_goes_on_one_card_and_says_why(tmp_path, monkeypatch):
    def whole(exp, options=None, *, chosen=False):
        if getattr(exp, "devices", DEVICES_OFF).enabled:
            raise DevicesRefused("nudging needs that grid whole on one card")
    monkeypatch.setattr(dv, "refuse_split_readers", whole)
    lines, small = [], _run(tmp_path, (120, 120, 3000.0), count=2)
    assert not choose_cards(small, fits=lambda run: True, log=lines.append).devices.enabled
    assert len(lines) == 1 and "goes on one card" in lines[0] and "nudging" in lines[0]
    large = _run(tmp_path, (920, 1000, 1000.0), count=2)
    assert choose_cards(large, fits=lambda run: True, log=lines.append) is large and len(lines) == 1


def test_a_split_is_judged_by_what_a_card_must_hold(tmp_path, monkeypatch):
    # Breakage: optional frame copies and the wide walk, fitted to fill the card, read as "does not fit".
    from gpuwm.core import devices_memory as dm
    rows = [{"card": card, "minimum_bytes": 90, "total_bytes": 130} for card in range(2)]
    monkeypatch.setattr(dm, "estimate_devices", lambda exp, **_: {"cards": rows})
    exp = _run(tmp_path, (376, 376, 1000.0), count=2)
    assert dv.fits_cards(exp, free={0: 90, 1: 90}) and not dv.fits_cards(exp, free={0: 90, 1: 89})
