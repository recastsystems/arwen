"""A forecast too big for the card runs in tiles by itself, whichever command starts it.

Breakage this prevents: ``gpuwm go`` and ``gpuwm run`` took tiles by
themselves, ``gpuwm downscale`` refused the same domain and told the user to
add ``--tiles auto``; and ``--tiles off``, which asks for the refusal, was no
choice of ``gpuwm run`` or ``gpuwm downscale`` and was ignored by the
prepared route.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm import downscale_pricing
from gpuwm.core import streaming
from test_downscale_pricing import _fake_machine, _refused_child_cfg

GIB = 1024 ** 3


def _price(free_gib, options=streaming.OFF, **changes):
    return downscale_pricing.price_child(
        _refused_child_cfg(), options, machine=_fake_machine(free_gib),
        basis=downscale_pricing.MEASURED_BASIS, **changes)


@pytest.fixture
def need_gib(monkeypatch):
    from gpuwm.core.resident_admission import MEMORY_GATE_OVERRIDE_ENV

    monkeypatch.delenv(MEMORY_GATE_OVERRIDE_ENV, raising=False)
    return _price(64.0).peak_envelope_bytes / GIB


def test_a_child_the_card_holds_stays_whole(need_gib):
    before = _price(need_gib + 0.01)
    now = _price(need_gib + 0.01, choose_road=True)
    assert now.road_note is None
    assert now.options is before.options and not now.options.enabled
    assert now.decision == before.decision and not now.decision.stream


def test_a_child_too_big_for_the_card_runs_in_tiles_and_says_so(need_gib):
    free = need_gib - 0.6
    child = _price(free, choose_road=True)
    assert child.decision.stream and child.options.mode == "auto"
    assert f"needs {need_gib:.2f} GiB" in child.road_note
    assert f"{free:.2f} GiB free" in child.road_note
    assert "--tiles off" in child.road_note
    # The same tiles --tiles auto asks for.
    asked = _price(free, streaming.StreamingOptions(mode="auto"))
    assert asked.road_note is None
    assert (asked.decision.tile_nx, asked.decision.tile_ny) == (
        child.decision.tile_nx, child.decision.tile_ny)


def test_a_child_that_misses_a_few_mib_names_them(need_gib):
    """THE BREAKAGE (28 Dec 2026): a restart that fits its 16 GB card went in windows because another program held some
    of the card, and its line gave two figures in GiB that looked the same."""
    def child(free_gib, total_gib):
        machine = replace(_fake_machine(free_gib), vram_total_bytes=int(total_gib * GIB))
        return downscale_pricing.price_child(_refused_child_cfg(), streaming.OFF, machine=machine,
                                             basis=downscale_pricing.MEASURED_BASIS, choose_road=True)

    near = child(need_gib - 11.5 / 1024, need_gib + 0.5)
    assert near.decision.stream and near.room_note.startswith("12 MiB of free card memory are missing")
    assert "other programs give that much back" in near.room_note and "in one piece" in near.room_note
    assert near.room_note in near.road_note and near.plan_entry()["whole_note"] == near.room_note
    # A card too small for the child, or one whose whole memory nobody read: the figure alone, nothing is promised.
    for small in (child(need_gib - 0.6, need_gib + 0.1), _price(need_gib - 0.6, choose_road=True)):
        assert "MiB of free card memory are missing" in small.room_note and "other programs" not in small.room_note
    whole = _price(need_gib + 0.01, choose_road=True)
    assert whole.room_note is None and "whole_note" not in whole.plan_entry()


@pytest.mark.parametrize("why", ("tiles off", "split over cards", "no memory gate"))
def test_a_child_that_was_told_how_to_run_is_left_alone(need_gib, monkeypatch, why):
    from gpuwm.core.resident_admission import MEMORY_GATE_OVERRIDE_ENV

    options = streaming.StreamingOptions(mode="off") if why == "tiles off" else streaming.OFF
    if why == "no memory gate":
        monkeypatch.setenv(MEMORY_GATE_OVERRIDE_ENV, "1")
    child = _price(need_gib - 0.6, options, choose_road=why != "split over cards")
    assert child.road_note is None and not child.options.enabled
    assert not child.decision.stream


def _experiment(tiles=streaming.OFF):
    from test_resident_admission import _cyclone

    return replace(_cyclone("off"), tiles=tiles)


def test_the_run_flag_outranks_the_configuration_and_keeps_its_budgets():
    silent = _experiment()
    assert streaming.with_tiles_mode(silent, None) is silent
    off = streaming.with_tiles_mode(silent, "off")
    assert off.tiles.declared and not off.tiles.enabled
    pinned = _experiment(streaming.StreamingOptions(
        mode="on", tile_nx=64, tile_ny=64, vram_budget_bytes=8 * GIB))
    auto = streaming.with_tiles_mode(pinned, "auto").tiles
    assert auto.mode == "auto" and auto.tile_nx is None
    assert auto.vram_budget_bytes == 8 * GIB
    assert streaming.with_tiles_mode(pinned, "on") is pinned


def test_the_run_flag_refuses_domains_with_their_own_table():
    exp = _experiment()
    first = replace(exp.domains[0], tiles=streaming.StreamingOptions(mode="off"))
    own = replace(exp, domains=(first, *exp.domains[1:]))
    with pytest.raises(ValueError, match="tiles table of its own"):
        streaming.with_tiles_mode(own, "auto")


def test_off_keeps_the_refusal_on_the_run_door(monkeypatch):
    from gpuwm.core.resident_admission import MEMORY_GATE_OVERRIDE_ENV

    monkeypatch.delenv(MEMORY_GATE_OVERRIDE_ENV, raising=False)
    small = SimpleNamespace(vram_bytes=1024 ** 2, device_profile=None)
    silent = _experiment()
    ask = streaming.streams_when_the_card_cannot_hold_it
    said = []
    assert ask(silent, machine=small, log=said.append).tiles.mode == "auto"
    assert "GiB whole" in said[0] and "GiB free" in said[0] and len(said) == 1
    assert said[0].endswith("MiB of free card memory are missing")
    off = streaming.with_tiles_mode(silent, "off")
    assert ask(off, machine=small, log=said.append) is off and len(said) == 1


def test_off_keeps_the_refusal_on_the_prepared_route():
    from gpuwm.core.resident_admission import ResidentMemoryRefused
    from gpuwm.prepared_domain_tree_forecast import _external_door_streams

    refusal = ResidentMemoryRefused("too big", need_bytes=9 * GIB, free_bytes=4 * GIB,
                                    terms={"model state": GIB}, what="this forecast")
    told = []
    quiet = dict(say=lambda line, **_: told.append(line), store_direct=True)
    silent = _experiment()
    tiled = _external_door_streams(silent, SimpleNamespace(), refusal, **quiet)
    assert tiled is not None and tiled.tiles.mode == "auto"
    assert "4.00 GiB free; 5,120 MiB of free card memory are missing)" in told[0]
    off = streaming.with_tiles_mode(silent, "off")
    assert _external_door_streams(off, SimpleNamespace(), refusal, **quiet) is None


def test_the_flag_reaches_the_supervised_worker(tmp_path):
    from gpuwm.supervisor import _parser, _worker_command

    command = _worker_command(tmp_path / "a.toml", tmp_path / "b.toml", tmp_path,
                              restart=None, health_debug=False, tiles="off")
    assert command[command.index("--tiles") + 1] == "off"
    assert _parser().parse_args(command[3:]).tiles == "off"
    assert "--tiles" not in _worker_command(
        tmp_path / "a.toml", tmp_path / "b.toml", tmp_path, restart=None, health_debug=False)


def test_the_commands_offer_all_three_modes():
    from gpuwm.cli import build_parser

    for words in (["run", "a.toml"], ["go", "a.toml"]):
        for mode in ("off", "auto", "on"):
            assert build_parser().parse_args([*words, "--tiles", mode]).tiles == mode


def _decision(*, store="host", ntiles=9, stream=True, need=None, **kw):
    detail = {} if need is None else {"resident_admission": {
        "envelope_bytes": int(need * GIB), "budget_bytes": int(14.71 * GIB)}}
    return streaming.StreamingDecision(stream, "why", tile_nx=250, tile_ny=220, nbuffers=1, halo=16, store=store,
                                       ntiles=ntiles, detail=detail, **kw)


def test_one_plain_line_says_that_a_run_goes_in_tiles():
    """THE BREAKAGE (28 Dec 2026): a 750 x 660 child stepped in 9 tiles and the terminal held that only inside a
    line of JSON, in the planner's words."""
    words = streaming.tiles_in_plain_words
    child = words({2: _decision(store="device", need=34.57)})
    assert child.startswith("d02 runs in 9 tiles of 250 x 220 cells, one after another, because it needs 34.57 GiB in one piece and the "
                            "card has 14.71 GiB for it.")
    assert "Same forecast, slower steps." in child and "stay on the card" in child
    assert "computer's memory" not in child and "\n" not in child
    assert "kept in the computer's memory" in words({2: _decision(need=34.57)})
    # Tiles that were asked for: no figure is made up for them.
    assert words({1: _decision()}).startswith(
        "d01 runs in 9 tiles of 250 x 220 cells, one after another. Same forecast")
    tree = words({1: _decision(need=40, ntiles=4), 2: _decision(stream=False), 3: _decision(store="device")})
    assert tree.startswith("d01 runs in 4 tiles of 250 x 220 cells, d03 runs in 9 tiles of 250 x 220 cells, one after "
                           "another, because the run needs")
    assert "The fields of d03 stay on the card" in tree
    assert words({1: _decision(stream=False)}) is None and words({}) is None and words(None) is None


def test_the_advice_does_not_promise_host_memory_before_the_plan_is_made(need_gib):
    from gpuwm.core.resident_admission import RESIDENT_REMEDY

    assert "--tiles auto" in RESIDENT_REMEDY and "through host memory" not in RESIDENT_REMEDY
    said = []
    streaming.streams_when_the_card_cannot_hold_it(
        _experiment(), machine=SimpleNamespace(vram_bytes=1024 ** 2, device_profile=None), log=said.append)
    assert "it runs in tiles, with its fields in host memory where the card cannot hold them" in said[0]
    assert "slower steps" in said[0] and "through host memory" not in said[0]
