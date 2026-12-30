# SPDX-License-Identifier: Apache-2.0
"""``gpuwm nests``: choosing storms, pricing order, card placement, stop and carry-on. No card is used."""
from __future__ import annotations

import contextlib
import json
import sys
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from gpuwm.nests import plan as planning
from gpuwm.nests import request, run as running, schedule, status, storms
from gpuwm.nests.schedule import Card, Job, Memory, Running

T0 = datetime(2023, 3, 31, 22)
GIB = 1024 ** 3


# ---------------------------------------------------------------- storms
def peak(minute, j, i, strength):
    return storms.Peak(T0 + timedelta(minutes=minute), 35.0 + j / 111.0, -90.0 + i / 91.0, strength, float(j), float(i))


def test_a_storm_is_followed_and_ranked_by_its_strongest_moment():
    frames = [[peak(0, 100, 100, 200), peak(0, 200, 200, 300)],
              [peak(15, 105, 120, 900), peak(15, 205, 220, 250)],
              [peak(30, 110, 140, 400), peak(30, 210, 240, 100)]]
    found = storms.join(frames, dx_m=1000.0)
    assert [storm.strength for storm in found] == [900, 300]
    assert [(p.j, p.i) for p in found[0].peaks] == [(100, 100), (105, 120), (110, 140)]


def test_a_far_maximum_is_another_storm():
    found = storms.join([[peak(0, 100, 100, 200)], [peak(15, 100, 140, 300)]], dx_m=1000.0)
    assert len(found) == 2          # 40 km in 15 min is 44 m/s


def test_a_storm_ends_when_a_file_shows_no_maximum_of_it():
    found = storms.join([[peak(0, 100, 100, 200)], [], [peak(30, 101, 101, 300)]], dx_m=1000.0)
    assert len(found) == 2


def test_the_strongest_storm_takes_its_own_chain_before_a_weak_neighbour():
    frames = [[peak(0, 100, 100, 500)], [peak(15, 100, 112, 80), peak(15, 100, 120, 600)]]
    found = storms.join(frames, dx_m=1000.0)
    assert [p.strength for p in found[0].peaks] == [500, 600]


def test_storms_that_move_farther_than_to_their_neighbour_keep_their_own_chains():
    # Four storms on a line moving 21 columns in 15 min with 20 km between them: the next storm stands nearer to a
    # storm's last place than the storm itself does.
    frames = [[peak(15 * n, 100 + 9 * n + 18 * k, 100 + 21 * n - 9 * k, 100 * (k + 1) + n) for k in range(4)]
              for n in range(4)]
    found = storms.join(frames, dx_m=1000.0)
    assert len(found) == 4
    for storm in found:
        steps = {(b.j - a.j, b.i - a.i) for a, b in zip(storm.peaks, storm.peaks[1:])}
        assert len(storm.peaks) == 4 and steps == {(9, 21)}


def test_neighbourhoods_that_move_apart_have_motions_of_their_own():
    west = lambda n: [peak(15 * n, 100 + 30 * k, 100 + 20 * n, 200 + k) for k in range(3)]
    east = lambda n: [peak(15 * n, 100 + 30 * k + 20 * n, 900, 300 + k) for k in range(3)]
    found = storms.join([west(n) + east(n) for n in range(3)], dx_m=1000.0)
    assert len(found) == 6 and all(len(storm.peaks) == 3 for storm in found)


def test_with_files_a_minute_apart_a_maximum_may_jump_within_its_storm():
    found = storms.join([[peak(0, 100, 100, 200)], [peak(1, 104, 105, 300)], [peak(2, 102, 101, 250)]], dx_m=1000.0)
    assert len(found) == 1


def test_a_weak_storm_does_not_take_the_next_maximum_of_a_strong_one_beside_it():
    others = lambda n: [peak(15 * n, 200 + 30 * k + 8 * n, 200 + 8 * n, 300 + k) for k in range(3)]
    found = storms.join([others(0) + [peak(0, 100, 100, 800), peak(0, 109, 126, 150)],
                         others(1) + [peak(15, 116, 121, 350), peak(15, 95, 107, 140)]], dx_m=1000.0)
    assert [p.strength for p in found[0].peaks] == [800, 350]


def test_of_two_maxima_about_as_near_the_one_alike_in_strength_carries_the_storm_on():
    found = storms.join([[peak(0, 100, 100, 800)], [peak(15, 113, 100, 130), peak(15, 100, 115, 400)]], dx_m=1000.0)
    assert [p.strength for p in found[0].peaks] == [800, 400]


BOX = dict(span_i=90, span_j=90, nx=376, ny=376, keep=10)


def one(*peaks):
    return storms.Storm(list(peaks))


def test_nests_do_not_overlap_and_every_storm_left_out_says_why():
    ranked = [one(peak(0, 100, 100, 900)), one(peak(0, 110, 110, 800)), one(peak(0, 100, 170, 700)),
              one(peak(0, 250, 250, 600)), one(peak(0, 5, 200, 500)), one(peak(0, 300, 100, 400))]
    chosen, left = storms.choose(ranked, 4, **BOX)
    assert [rank for rank, _storm, _boxes in chosen] == [1, 3, 4, 6]
    boxes = [boxes[None] for _rank, _storm, boxes in chosen]
    assert not any(a.overlaps(b) for k, a in enumerate(boxes) for b in boxes[k + 1:])
    assert all(box.holds(storm.strongest.j, storm.strongest.i) for (_r, storm, _b), box in zip(chosen, boxes))
    why = {rank: text for rank, _storm, text in left}
    assert why[2] == "it is inside the nest of storm 1"
    assert "too near the parent's edge" in why[5]


def test_a_nest_is_moved_beside_a_stronger_one_only_while_it_holds_its_storm():
    # 70 cells apart, 90 wide: 20 cells aside keeps the storm 25 cells from the side
    chosen, _left = storms.choose([one(peak(0, 100, 100, 9)), one(peak(0, 100, 170, 8))], 2, **BOX)
    assert len(chosen) == 2 and chosen[1][2][None].i_start == chosen[0][2][None].i_start + 90
    # 50 cells apart it would sit 5 cells from the side
    chosen, left = storms.choose([one(peak(0, 100, 100, 9)), one(peak(0, 100, 150, 8))], 2, **BOX)
    assert len(chosen) == 1 and "overlap the nest of storm 1" in left[0][2]


def test_a_nest_that_stands_still_holds_the_strongest_moment_of_a_storm_that_leaves_it():
    chosen, _left = storms.choose([one(peak(0, 100, 100, 900), peak(60, 100, 250, 200))], 1, **BOX)
    box = chosen[0][2][None]
    assert box.holds(100, 100, edge=12) and box.i_start > 56       # shifted towards where the storm goes


def test_the_finer_nest_of_a_storm_fits_into_the_nest_around_it():
    storm = one(peak(0, 100, 100, 900), peak(60, 100, 130, 700))
    inner = storms.Inner(T0 + timedelta(minutes=45), T0 + timedelta(minutes=75), 33.0, 4.0)
    assert inner.at(storm).i == 130
    box = storms.choose([storm], 1, inner=inner, **BOX)[0][0][2][None]
    assert box.holds(100, 130, edge=20.5)


def test_the_finer_nest_goes_over_the_ground_its_storm_crosses_in_its_own_window():
    storm = one(peak(0, 100, 100, 700), peak(15, 100, 120, 900), peak(30, 110, 140, 800))
    inner = storms.Inner(T0 + timedelta(minutes=15), T0 + timedelta(minutes=30), 33.0, 4.0)
    assert (inner.at(storm).j, inner.at(storm).i) == (105, 130)
    far = one(peak(15, 100, 120, 900), peak(30, 100, 160, 800))        # too far to hold both: the stronger one
    assert inner.at(far).i == pytest.approx(120 + 0.35 * 33.0)
    chosen, _left = storms.choose([far], 1, inner=inner, **BOX)
    table = {"start": T0, "hours": 1.0, "child_size": 270, "finer": [{"ratio": 3, "child_size": 297, "start_after": 900, "hours": 0.25}]}
    nest = request.from_storms(chosen, table, moving=False, field_name="UP_HELI_MAX", inner=inner)[0]
    assert nest.why["outside_finer"] == ["2023-03-31T22:30:00Z"]


def test_a_storm_that_is_gone_before_the_finer_nest_starts_gets_none():
    inner = storms.Inner(T0 + timedelta(minutes=15), T0 + timedelta(minutes=30), 33.0, 4.0)
    chosen, left = storms.choose([one(peak(0, 100, 100, 900)), one(peak(15, 200, 200, 300))], 1, inner=inner, **BOX)
    assert [row[0] for row in chosen] == [2] and "hours of the finer nest" in left[0][2]
    ends = one(peak(0, 100, 100, 900), peak(15, 100, 120, 700))
    lives = one(peak(15, 200, 200, 300), peak(30, 205, 220, 300))
    assert [row[0] for row in storms.choose([ends, lives], 1, inner=inner, **BOX)[0]] == [2]
    assert [row[0] for row in storms.choose([ends], 1, inner=inner, **BOX)[0]] == [1]   # no later file says it ended


def test_nests_that_move_may_cross_the_same_ground_at_different_times():
    first = one(peak(0, 100, 100, 9), peak(60, 100, 250, 9))
    second = one(peak(0, 220, 100, 8), peak(60, 100, 100, 8))
    assert len(storms.choose([first, second], 2, moving=True, **BOX)[0]) == 2
    assert len(storms.choose([first, second], 2, moving=False, **BOX)[0]) == 1


def test_more_storms_than_asked_for_are_named():
    ranked = [one(peak(0, 60, 60, 9)), one(peak(0, 200, 200, 8))]
    chosen, left = storms.choose(ranked, 1, **BOX)
    assert len(chosen) == 1 and "stronger storms took them" in left[0][2]


# ---------------------------------------------------------------- the request
LINE = {"start": "2023-03-31T22:00", "hours": 1.0, "ratio": 3, "child_size": "360"}


def test_a_list_file_with_a_chain_a_track_and_defaults(tmp_path):
    (tmp_path / "t.csv").write_text("valid_time,lat_deg,lon_deg\n2023-03-31_22:00:00,35,-91\n2023-03-31_23:00:00,35.5,-90\n")
    (tmp_path / "nests.toml").write_text(
        'schema = "gpuwm.nests/v1"\n[defaults]\nhours = 0.5\noptions = ["--render-products", "none"]\n'
        '[[nest]]\nname = "wynne"\npoint = [35.2, -90.8]\n'
        '[[nest.finer]]\nratio = 3\nchild_size = 300\nstart_after = 900\n'
        '[[nest]]\ntrack = "t.csv"\nstart = 2023-03-31T22:15:00\n[[nest]]\ncorner = [40, 50]\ndevices = 2\n')
    nests = request.check_names(request.from_file(tmp_path / "nests.toml", LINE))
    assert [nest.name for nest in nests] == ["wynne", "nest-02", "nest-03"]
    outer, inner = nests[0].links
    assert (outer.hours, outer.size, outer.options) == (0.5, (360, 360), ("--render-products", "none"))
    assert (inner.start, inner.hours, inner.size) == (T0 + timedelta(minutes=15), 0.25, (300, 300))
    assert nests[1].links[0].start == T0 + timedelta(minutes=15) and len(nests[1].track) == 2
    assert nests[2].corner == (40, 50) and nests[2].links[0].devices == 2


@pytest.mark.parametrize("words, said", [
    (["--out", "x"], "--out"), (["--follow=storm"], "--follow"), (["--restart", "latest"], "--restart")])
def test_an_option_the_command_writes_itself_is_refused_by_name(words, said):
    with pytest.raises(request.NestsRefusal, match=said):
        request.pass_on(words)


@pytest.mark.parametrize("change, said", [
    ({"child_size": "361"}, "360 x 360 is"), ({"ratio": 1}, "nothing finer"), ({"start": None}, "needs start"),
    ({"finer": [{"ratio": 3, "child_size": 300, "start_after": 3600}]}, "no time to run"),
    ({"finer": [{"ratio": 3, "child_size": 300, "hours": 2}]}, "outside")])
def test_what_cannot_be_run_is_refused_before_anything_starts(change, said):
    with pytest.raises(request.NestsRefusal, match=said):
        request.from_points(["35,-90"], {**LINE, **change})


def test_a_finer_nest_needs_a_middle_and_a_nest_that_stands_still(tmp_path):
    path = tmp_path / "n.toml"
    finer = "[[nest.finer]]\nratio = 3\nchild_size = 300\n"
    path.write_text("[[nest]]\ncorner = [40, 50]\n" + finer)
    with pytest.raises(request.NestsRefusal, match="needs point"):
        request.from_file(path, LINE)
    path.write_text("[[nest]]\ncorner = [40, 50]\npoint = [35, -90]\n" + finer)
    assert len(request.from_file(path, LINE)[0].links) == 2


def test_two_nests_of_one_name_are_refused():
    with pytest.raises(request.NestsRefusal, match="two nests"):
        request.check_names(request.from_points(["a=35,-90", "a=36,-91"], LINE))


def test_finer_on_the_command_line():
    assert request.finer_of("3,300,after=900,hours=0.5") == {
        "ratio": "3", "child_size": ["300"], "start_after": 900.0, "hours": 0.5}


# ---------------------------------------------------------------- the calls
def parent_of(tmp_path, minutes=(0, 15, 30, 45, 60)):
    frames = []
    for minute in minutes:
        when = T0 + timedelta(minutes=minute)
        frames.append((when, tmp_path / f"wrfout_d01_{when:%Y-%m-%d_%H_%M_%S}"))
    return planning.Parent(tmp_path, 1, tuple(frames), tmp_path / "gpuwmrst_d01.npz")


def test_the_words_of_a_nest_are_those_typed_by_hand(tmp_path):
    nest = request.from_points(["a=35.2,-90.8"], {**LINE, "hours": 0.5, "options": ["--parent-terrain"]})[0]
    words = planning.link_command(nest, 0, parent=parent_of(tmp_path), out=tmp_path / "a" / "333m")
    assert words[:4] == ["downscale", *(str(tmp_path / f"wrfout_d01_2023-03-31_22_{m}_00") for m in ("00", "15", "30"))]
    assert words[4:] == ["--parent-restart", str(tmp_path / "gpuwmrst_d01.npz"), "--point=35.20000,-90.80000",
                         "--ratio", "3", "--child-size", "360,360", "--hours", "0.5", "--accept-parent-cadence",
                         "--out", str(tmp_path / "a" / "333m"), "--parent-terrain"]
    from gpuwm.cli import build_parser
    args = build_parser(downscale_only=True).parse_args(words)
    assert args.ratio == 3 and args.point == "35.20000,-90.80000"


def test_a_nest_moves_again_before_its_storm_has_crossed_a_quarter_of_it(tmp_path):
    def track(km_per_15_min):
        return tuple((T0 + timedelta(minutes=15 * k), 35.0 + k * km_per_15_min / 111.2, -90.0) for k in range(5))
    nest = replace(request.from_points(["35,-90"], LINE)[0], track=track(18.0))         # 120 km wide, 20 m/s
    parent = parent_of(tmp_path)
    assert planning.follow_every(nest, parent, 1000.0) == 900.0
    assert planning.follow_every(replace(nest, track=track(14.0)), parent, 1000.0) == 1800.0
    assert planning.follow_every(replace(nest, track=track(2.0)), parent, 1000.0) == 3600.0
    words = planning.link_command(replace(nest, follow_every=900.0), 0, parent=parent, out=tmp_path / "o",
                                  track=tmp_path / "track.csv")
    assert words[words.index("--follow-every") + 1] == "900"


def test_the_outer_nest_saves_the_edges_of_the_finer_one(tmp_path):
    nest = request.from_points(["35.2,-90.8"], {**LINE, "finer": [
        {"ratio": 3, "child_size": 300, "start_after": 900, "hours": 0.5}]})[0]
    words = planning.link_command(nest, 0, parent=parent_of(tmp_path), out=tmp_path / "o")
    assert "--strip-point=35.20000,-90.80000,300,300,3" in words
    assert words[words.index("--strip-start-seconds") + 1] == "900"
    assert planning.link_folders(nest, 1000.0) == ["333m", "111m"]


def test_missing_parent_hours_are_named(tmp_path):
    parent = parent_of(tmp_path, (0, 15))
    assert "written until 2023-03-31T22:15" in parent.lacks(T0, T0 + timedelta(hours=1))
    assert "no history file at 2023-03-31T22:05:00" in parent.lacks(T0 + timedelta(minutes=5), T0 + timedelta(minutes=15))
    assert parent.lacks(T0, T0 + timedelta(minutes=15)) is None


def test_a_parent_that_still_runs_is_waited_for_and_one_that_ended_is_not(tmp_path):
    end = T0 + timedelta(hours=1)
    assert parent_of(tmp_path, (0, 15)).never(T0, end) is None
    ended = replace(parent_of(tmp_path, (0, 15)), ended=True)
    assert ended.never(T0, end).endswith("the parent has ended")
    assert "no history file at" in parent_of(tmp_path).never(T0 + timedelta(minutes=5), end)
    assert ended.never(T0, T0 + timedelta(minutes=15)) is None


@pytest.mark.parametrize("state, ended", [("VALIDATING_PREPARATION", False), ("RUNNING", False), ("PASS", True), ("FAIL", True)])
def test_a_parent_says_itself_when_it_has_ended(tmp_path, state, ended):
    (tmp_path / "wrfout").mkdir()
    (tmp_path / "progress.json").write_text(json.dumps({"status": state}))
    assert planning.read_parent(tmp_path).ended is ended


def test_a_nest_is_priced_before_the_files_of_its_time_exist(tmp_path, monkeypatch):
    seen = []

    def dry_run(words, **_kw):
        seen.append(words)
        hours = float(words[words.index("--hours") + 1])
        return {"child_grid": {"nx": 360, "ny": 360, "nz": 50, "dt": 1.0, "run_seconds": hours * 3600},
                "would_run": {"how": "whole"}, "memory": {"peak_envelope_bytes": 9 * GIB}, "child_config": "c",
                "physics_binding": {"mp_physics": 18}, "disk": {"history_bytes": 100, "checkpoint_bytes": 7}}

    monkeypatch.setattr(planning, "dry_run", dry_run)
    late = request.from_points(["35,-90"], {**LINE, "start": "2023-04-01T01:00", "hours": 2.0})[0]
    grid = {"dx_m": 1000.0}
    row = planning.price(late, parent_of(tmp_path, (0, 15)), grid, tmp_path / "late", cards=8, vram_gib=16.0)
    assert seen[0][1].endswith("22_00_00") and seen[0][seen[0].index("--hours") + 1] == "0.25"
    assert row["grid"]["run_seconds"] == 7200 and row["disk_bytes"] == 807
    assert (row["cards"], row["devices"]) == (1, 1)
    chain = request.from_points(["35,-90"], {**LINE, "finer": [{"ratio": 3, "child_size": 300, "devices": 2}]})[0]
    row_of_chain = planning.price(chain, parent_of(tmp_path), grid, tmp_path / "chain", cards=8, vram_gib=16.0)
    assert (row_of_chain["cards"], row_of_chain["devices"]) == (2, 1)
    now = request.from_points(["35,-90"], LINE)[0]
    assert row["cost"] == 2 * planning.price(now, parent_of(tmp_path), grid, tmp_path / "now", cards=8, vram_gib=16.0)["cost"]


def test_a_refusal_is_told_with_its_way_out():
    log = '{\n "plan": 1\n}\ngpuwm downscale: it needs 30 GiB\n  remedy: use tiles\nTiming for main: 3 s\n{"event": "x"}\n'
    assert planning.last_words(log) == "gpuwm downscale: it needs 30 GiB remedy: use tiles"


# ---------------------------------------------------------------- the order and the cards
CORES = {0: [(k, k + 64) for k in range(32)], 1: [(k, k + 64) for k in range(32, 64)]}
EIGHT = schedule.processor_shares([(f"GPU-{k}", str(k), k // 4) for k in range(8)], CORES)
FREE = Memory({card.key: 15 * GIB for card in EIGHT}, 200 * GIB)


def drain(jobs, cards=EIGHT, memory=FREE, **kw):
    """Start all that can start now."""
    live, waiting = [], list(jobs)
    while True:
        (job, held), waits = schedule.next_start(waiting, cards, live, memory, **kw)
        if job is None:
            return live, waits
        waiting.remove(job)
        live.append(Running(job, tuple(card.key for card in held)))


def test_each_card_has_whole_cores_of_its_own_half_and_shares_none():
    seen = [cpu for card in EIGHT for cpu in card.cpus]
    assert len(seen) == len(set(seen)) == 128
    assert all(cpu % 64 < 32 for card in EIGHT[:4] for cpu in card.cpus)
    assert EIGHT[0].cpus == (*range(8), *range(64, 72))


def test_one_card_is_not_bound():
    assert schedule.processor_shares([("GPU-0", "0", 0)], {})[0].cpus == ()


def test_one_nest_per_card_the_longest_first_over_both_halves():
    live, waits = drain([Job(f"n{k}", float(k), order=k) for k in range(10)])
    assert [run.job.name for run in live] == [f"n{k}" for k in range(9, 1, -1)]
    assert len({key for run in live for key in run.cards}) == 8
    halves = [next(card.half for card in EIGHT if card.key == run.cards[0]) for run in live]
    assert halves == [0, 1] * 4
    assert set(waits) == {"n0", "n1"} and all("free card" in why for why in waits.values())


def test_a_nest_for_several_cards_starts_first_and_stays_on_one_half():
    live, _ = drain([Job("small", 9.0), Job("wide", 1.0, cards=4)])
    assert live[0].job.name == "wide" and {int(key[-1]) // 4 for key in live[0].cards} == {0}
    assert int(live[1].cards[0][-1]) >= 4


@pytest.mark.parametrize("cost", [1.0, 40.0, 1000.0])
def test_a_wide_nest_that_waits_for_cards_holds_no_smaller_one_back(cost):
    busy, two = [Running(Job("long", 100.0), ("GPU-0",))], EIGHT[:2]
    wide = Job("wide", 10.0, cards=2)
    (job, held), waits = schedule.next_start([wide, Job("small", cost)], two, busy, FREE)
    assert job.name == "small" and held[0].key == "GPU-1" and "2 free cards" in waits["wide"]
    (job, _), _ = schedule.next_start([wide, Job("small", cost)], two, [], FREE)
    assert job is wide                                  # it is asked first whenever its cards are idle together


def test_a_nest_that_waits_for_computer_memory_holds_no_smaller_one_back():
    busy = [Running(Job("runs", 1.0, host_bytes=20 * GIB), ("GPU-0",), host_used=20 * GIB)]
    waiting = [Job("large", 9.0, host_bytes=90 * GIB), Job("small", 1.0, host_bytes=10 * GIB)]
    (job, _), waits = schedule.next_start(waiting, EIGHT, busy, Memory({}, 40 * GIB))
    assert job.name == "small" and "computer memory" in waits["large"]


def test_nests_wider_than_the_cards_are_named_with_what_to_change():
    assert schedule.too_wide({"a": 1, "b": 2}, 2) is None
    said = schedule.too_wide({"a": 1, "wynne": 3, "c": 2}, 1)
    assert "\n" not in said and "wynne needs 3 cards, c needs 2 cards, and this command has 1 card" in said
    assert "give it 3 with --cards" in said and "--devices 1" in said
    assert "and 6 more nests need too many" in schedule.too_wide({f"n{k}": 4 for k in range(10)}, 2)


def test_a_nest_waits_for_computer_memory_and_counts_what_the_others_still_take():
    big = [Job(f"n{k}", 1.0, host_bytes=60 * GIB, order=k) for k in range(4)]
    live, waits = drain(big, memory=Memory({}, 200 * GIB), host_reserve=20 * GIB)
    assert len(live) == 3 and "computer memory" in waits["n3"]
    # the running ones have taken theirs, so what is free is free
    live = [Running(run.job, run.cards, host_used=60 * GIB) for run in live]
    (job, _), _ = schedule.next_start([big[3]], EIGHT, live, Memory({}, 90 * GIB), host_reserve=20 * GIB)
    assert job is big[3]


def test_a_nest_that_has_read_the_parent_keeps_less_memory_for_itself():
    jobs = [Job(f"n{k}", 1.0, host_bytes=15 * GIB, host_later_bytes=7 * GIB, order=k) for k in range(5)]
    reading = [Running(job, (f"GPU-{k}",), host_used=5 * GIB, preparing=True) for k, job in enumerate(jobs[:4])]
    free = Memory({}, 60 * GIB)
    (job, _), waits = schedule.next_start(jobs[4:], EIGHT, reading, free, host_reserve=10 * GIB)
    assert job is None and "computer memory" in waits["n4"]
    stepping = [replace(run, preparing=False) for run in reading]
    (job, _), _ = schedule.next_start(jobs[4:], EIGHT, stepping, free, host_reserve=10 * GIB)
    assert job is jobs[4]


def test_nests_that_read_the_parent_at_once_share_the_room_for_temporary_files():
    jobs = [Job(f"n{k}", 1.0, scratch_bytes=20 * GIB, order=k) for k in range(4)]
    live, waits = drain(jobs, memory=Memory({}, None, temporary=50 * GIB))
    assert len(live) == 4       # none of them is said to be preparing
    reading = [Running(jobs[0], ("GPU-0",), preparing=True), Running(jobs[1], ("GPU-1",), preparing=True)]
    (job, _), waits = schedule.next_start(jobs[2:], EIGHT, reading, Memory({}, None, temporary=50 * GIB))
    assert job is None and "temporary files" in waits["n2"]
    reading[0] = replace(reading[0], preparing=False)
    (job, _), _ = schedule.next_start(jobs[2:], EIGHT, reading, Memory({}, None, temporary=50 * GIB))
    assert job is jobs[2]


def test_the_first_nest_is_never_held_back_so_gpuwm_downscale_decides_as_it_does_alone():
    (job, _), _ = schedule.next_start([Job("n", 1.0, host_bytes=300 * GIB, card_bytes=99 * GIB)], EIGHT[:1], [], FREE)
    assert job is not None


def test_a_card_another_program_computes_on_is_used_only_if_the_nest_fits_beside_it():
    memory = Memory({"GPU-0": 5 * GIB, "GPU-1": 15 * GIB}, None, frozenset({"GPU-0"}))
    live, waits = drain([Job(n, 1.0, card_bytes=9 * GIB, order=k) for k, n in enumerate("ab")], EIGHT[:2], memory)
    assert [run.cards for run in live] == [("GPU-1",)] and "card memory" in waits["b"]


def test_an_empty_card_is_taken_before_one_that_another_program_uses():
    memory = Memory({"GPU-0": 14 * GIB, "GPU-1": 15 * GIB}, None, frozenset({"GPU-0"}))
    live, _waits = drain([Job(n, 1.0, card_bytes=GIB, order=k) for k, n in enumerate("ab")], EIGHT[:2], memory)
    assert [run.cards for run in live] == [("GPU-1",), ("GPU-0",)]


def test_locked_cards_and_missing_parent_files_are_said():
    (job, held), waits = schedule.next_start(
        [Job("a", 2.0), Job("b", 1.0)], EIGHT[:2], [], FREE, not_ready={"a": "for the parent"}, locked={"GPU-0": "held"})
    assert (job.name, held[0].key) == ("b", "GPU-1") and waits["a"] == "for the parent"


def test_the_time_all_nests_take():
    assert schedule.time_line([Job(str(k), 1.0) for k in range(8)], 8) == 1.0
    assert schedule.time_line([Job(str(k), 1.0) for k in range(9)], 8) == 2.0
    assert schedule.time_line([Job("w", 8.0, cards=4), Job("a", 2.0)], 4) == 4.0


# ---------------------------------------------------------------- running, failing, stopping, carrying on
class FakeProcess:
    """A nest that writes what a real one leaves and ends after ``polls`` looks."""

    number = 90000

    def __init__(self, words, polls, code, log):
        FakeProcess.number += 1
        self.pid, self.words, self.left, self.code, self.told = FakeProcess.number, words, polls, code, []
        self.out = Path(words[words.index("--out") + 1])
        if "--restart" not in words:
            self.out.mkdir(parents=True)
        (self.out / "child.toml").write_text("")
        self.log = log

    def poll(self):
        if self.told:
            (self.out / "report.json").write_text(json.dumps({"result": "STOPPED"}))
            return 143
        self.left -= 1
        if self.left > 0:
            return None
        if self.code == 0:
            (self.out / "report.json").write_text(json.dumps({"result": "PASS"}))
        else:
            self.log.write(b"gpuwm downscale: the wind left the table\n{\"event\": \"failed\"}\n")
            self.log.flush()
        return self.code

    def send_signal(self, number):
        self.told.append(number)


class Bench:
    """A machine of two cards and a clock that only moves when it is slept on."""

    def __init__(self, tmp_path, names, *, polls=3, codes=(), held=()):
        self.out, self.names = tmp_path / "out", names
        self.codes, self.polls, self.held = dict(codes), polls, set(held)
        self.started, self.at, self.log, self.most = [], 0.0, [], 0
        self.nests = request.from_points([f"{name}=35,-90" for name in names], LINE)
        self.rows = [{"name": name, "links": ["333m"], "cards": 1, "devices": 1, "cost": 10.0 - k, "work": [1.0]} for k, name in enumerate(names)]

    def launch(self, command, *, stdout, env, **_kw):
        words = command[3:]
        name = Path(words[words.index("--out") + 1]).parent.name
        process = FakeProcess(words, self.polls, self.codes.get(name, 0), Path(stdout.name).open("ab"))
        self.started.append((name, env["CUDA_VISIBLE_DEVICES"], words))
        return process

    @contextlib.contextmanager
    def lock(self, key, _run):
        if key in self.held:
            raise running._CardHeld(key, "held by another run")
        yield

    def make(self, tmp_path):
        cards = [Card("GPU-a", "0"), Card("GPU-b", "1")]
        return running.Nests(self.out, self.nests, self.rows, cards, lambda: parent_of(tmp_path), say=self.log.append,
                             launch=self.launch, read_memory=lambda _c, _p: Memory({}, None), host_reserve=0,
                             lock=self.lock, clock=lambda: self.at, sleep=self.sleep)

    def sleep(self, seconds):
        self.at += seconds
        if callable(getattr(self, "on_sleep", None)):
            self.on_sleep()


@pytest.fixture(autouse=True)
def _no_real_process(monkeypatch):
    monkeypatch.setattr(running.proc_identity, "signal_process", lambda *_a, **_k: False)
    monkeypatch.setattr(running.machine, "process_tree", lambda pid: [pid])
    monkeypatch.setattr(running.machine, "host_used", lambda _pids: 0)


def test_all_nests_run_two_at_a_time_and_a_failure_stops_no_other(tmp_path):
    bench = Bench(tmp_path, ["a", "b", "c", "d"], codes={"b": 1, "d": -9})
    (bench.out).mkdir()
    assert bench.make(tmp_path).run() == 1
    assert [name for name, _card, _words in bench.started] == ["a", "b", "c", "d"]
    assert {card for _name, card, _words in bench.started} == {"GPU-a", "GPU-b"}
    document = status.read(bench.out)
    states = {nest["name"]: nest for nest in document["nests"]}
    assert [states[name]["state"] for name in "abcd"] == ["done", "failed", "done", "failed"]
    assert states["d"]["reason"].startswith("ended by signal 9")
    assert states["b"]["reason"] == "gpuwm downscale: the wind left the table"
    assert not document["running"] and "2 failed" in status.table(document)


def test_the_same_command_again_runs_only_what_is_not_finished(tmp_path):
    bench = Bench(tmp_path, ["a", "b", "c"], codes={"b": 1})
    bench.out.mkdir()
    bench.make(tmp_path).run()
    (bench.out / "b" / "333m" / "gpuwmrst_d02_x.npz").write_text("")
    bench.codes, bench.started = {}, []
    assert bench.make(tmp_path).run() == 0
    assert [name for name, _card, _words in bench.started] == ["b"]
    assert bench.started[0][2][-2:] == ["--restart", "latest"]


def test_a_nest_that_cannot_be_launched_fails_alone(tmp_path):
    """An error of one start left the command, and every running nest was stopped with it."""
    bench = Bench(tmp_path, ["a", "b", "c"], polls=20)
    bench.out.mkdir()
    runner, real = bench.make(tmp_path), bench.launch

    def launch(command, **kw):
        if "/b/" in " ".join(command).replace("\\", "/"):
            raise OSError(12, "Cannot allocate memory")
        return real(command, **kw)

    runner.launch = launch
    assert runner.run() == 1
    rows = {nest["name"]: nest for nest in status.read(bench.out)["nests"]}
    assert [rows[name]["state"] for name in "abc"] == ["done", "failed", "done"]
    assert "could not be started" in rows["b"]["reason"] and "Cannot allocate memory" in rows["b"]["reason"]


def test_a_nest_that_needs_more_cards_than_there_are_is_refused_and_does_not_wait_for_ever(tmp_path):
    bench = Bench(tmp_path, ["wide", "small"])
    bench.rows[0].update(cards=3, devices=3)
    bench.out.mkdir()
    runner = bench.make(tmp_path)
    assert "wide needs 3 cards, and this command has 2 cards" in runner.too_wide()

    def not_for_ever():
        assert bench.at < 3600, "still waiting"

    bench.on_sleep = not_for_ever
    assert runner.run() == 1
    rows = {nest["name"]: nest for nest in status.read(bench.out)["nests"]}
    assert rows["wide"]["state"] == "refused" and "wide needs 3 cards" in rows["wide"]["reason"]
    assert rows["small"]["state"] == "done"
    # One that is finished asks for nothing any more, whatever cards a later call has.
    folder = bench.out / "wide" / "333m"
    folder.mkdir(parents=True)
    (folder / "report.json").write_text(json.dumps({"result": "PASS"}))
    assert bench.make(tmp_path).too_wide() is None


def test_what_a_failed_nest_left_is_kept_when_it_runs_again(tmp_path):
    bench = Bench(tmp_path, ["a", "b", "c"], codes={"c": 1})
    bench.out.mkdir()
    bench.make(tmp_path).run()
    folder = bench.out / "c" / "333m"
    (folder / "events.jsonl").write_text("why it failed")
    # A call that is stopped before it comes to the nest does not forget how it had ended.
    bench.rows[0]["links"], bench.rows[1]["links"] = ["444m"], ["444m"]
    bench.polls, runner = 1000, bench.make(tmp_path)
    bench.on_sleep = lambda: runner.stop("SIGINT") if bench.at > 60 else None
    runner.run()
    assert {nest["name"]: nest["state"] for nest in status.read(bench.out)["nests"]}["c"] == "stopped"
    bench.polls, bench.codes, bench.on_sleep, bench.log = 3, {}, None, []
    assert bench.make(tmp_path).run() == 0
    kept = bench.out / "c" / "333m.failed-1"
    assert (kept / "events.jsonl").read_text() == "why it failed" and any(str(kept) in line for line in bench.log)
    assert json.loads((folder / "report.json").read_text()) == {"result": "PASS"}
    assert not list(bench.out.glob("[ab]/444m.*-1"))     # those were asked to stop: nothing to learn from


def test_two_failed_tries_are_both_kept(tmp_path):
    for number in (1, 2):
        folder = tmp_path / "a" / "333m"
        folder.mkdir(parents=True)
        (folder / "report.json").write_text(str(number))
        running.put_aside(folder, "failed")
        assert not folder.exists()
    assert [(tmp_path / "a" / f"333m.failed-{k}" / "report.json").read_text() for k in (1, 2)] == ["1", "2"]


def test_a_nest_stopped_before_its_first_checkpoint_starts_again_in_a_clean_folder(tmp_path):
    folder = tmp_path / "out" / "a" / "333m"
    folder.mkdir(parents=True)
    (folder / "child.toml").write_text("")
    assert running.link_state(folder, following=False) == "again"
    running.take_away(folder, tmp_path / "out")
    assert not folder.exists()
    foreign = tmp_path / "out" / "b"
    foreign.mkdir()
    (foreign / "thesis.txt").write_text("mine")
    with pytest.raises(ValueError, match="no nest of this command wrote"):
        running.take_away(foreign, tmp_path / "out")
    with pytest.raises(ValueError, match="not inside"):
        running.take_away(tmp_path, tmp_path / "out")


def test_a_stop_reaches_every_running_nest_and_starts_no_other(tmp_path):
    bench = Bench(tmp_path, ["a", "b", "c"], polls=1000)
    bench.out.mkdir()
    runner = bench.make(tmp_path)
    bench.on_sleep = lambda: runner.stop("SIGINT") if bench.at > 2 else None
    assert runner.run() == 130
    assert [name for name, _card, _words in bench.started] == ["a", "b"]
    states = [nest["state"] for nest in status.read(bench.out)["nests"]]
    assert states == ["stopped"] * 3


def test_nests_a_killed_command_left_behind_are_waited_for(tmp_path, monkeypatch):
    bench = Bench(tmp_path, ["a"])
    bench.out.mkdir()
    status.write(bench.out, {"a": {"state": "running", "process": {"pid": 1}}}, cards=[], order=["a"], running=True)
    monkeypatch.setattr(running.proc_identity, "alive", lambda _process: bench.at < 10)
    assert bench.make(tmp_path).run() == 0
    assert bench.at >= 10 and "earlier call" in bench.log[0]
    status.write(bench.out, {"a": {"state": "running", "process": {"pid": 1}}}, cards=[], order=["a"], running=True)
    monkeypatch.setattr(running.proc_identity, "alive", lambda _process: True)
    with pytest.raises(ValueError, match="still running: a"):
        bench.make(tmp_path).run()


def test_a_status_file_that_cannot_be_written_does_not_end_the_nests(tmp_path, monkeypatch):
    bench = Bench(tmp_path, ["a", "b"])
    bench.out.mkdir()
    said = []
    runner = bench.make(tmp_path)
    runner.say = said.append
    monkeypatch.setattr(status, "write", lambda *_a, **_k: (_ for _ in ()).throw(OSError(28, "No space left on device")))
    assert runner.run() == 0 and len(bench.started) == 2
    assert sum("No space left" in line for line in said) == 2       # once, and at the end


def test_the_cards_of_a_running_parent_are_left_alone_until_it_is_done(tmp_path):
    bench = Bench(tmp_path, ["a", "b"])
    bench.out.mkdir()
    runner = bench.make(tmp_path)
    runner.wait_for_parent = True
    runner.read_memory = lambda _cards, _pids: Memory({}, None, frozenset({"GPU-a"} if bench.at < 60 else ()))
    runner.parent_reader = lambda: replace(parent_of(tmp_path), ended=bench.at >= 60)
    assert runner.run() == 0
    assert [card for _name, card, _words in bench.started] == ["GPU-b", "GPU-b"]


def test_a_nest_waits_for_a_running_parent_and_fails_when_the_parent_ended_too_early(tmp_path):
    bench = Bench(tmp_path, ["a", "b"])
    bench.nests[1] = request.from_points(["b=35,-90"], {**LINE, "start": "2023-03-31T23:00"})[0]
    bench.out.mkdir()
    parents = [parent_of(tmp_path, (0,)), parent_of(tmp_path), replace(parent_of(tmp_path), ended=True)]
    runner = bench.make(tmp_path)
    runner.wait_for_parent = True
    runner.parent_reader = lambda: parents[min(2, int(bench.at // 20))]
    assert runner.run() == 1
    rows = {nest["name"]: nest for nest in status.read(bench.out)["nests"]}
    assert rows["a"]["state"] == "done" and [name for name, _c, _w in bench.started] == ["a"]
    assert rows["b"]["state"] == "failed" and rows["b"]["reason"].endswith("the parent has ended")


def test_a_card_another_run_holds_is_left_alone(tmp_path):
    bench = Bench(tmp_path, ["a", "b"], held=["GPU-a"])
    bench.out.mkdir()
    assert bench.make(tmp_path).run() == 0
    assert {card for _name, card, _words in bench.started} == {"GPU-b"}


def test_a_refused_nest_is_reported_and_the_others_run(tmp_path):
    bench = Bench(tmp_path, ["a", "b"])
    bench.rows[0] = {"name": "a", "links": ["333m"], "cards": 1, "refused": "it is outside the parent"}
    bench.out.mkdir()
    assert bench.make(tmp_path).run() == 1
    assert status.read(bench.out)["nests"][0]["reason"] == "it is outside the parent"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="thread binding is Linux's")
def test_a_nest_inherits_its_cards_threads_and_the_command_keeps_its_own():
    import os
    import subprocess
    before = os.sched_getaffinity(0)
    want = {min(before)}
    with running._on_processors([Card("k", "0", 0, tuple(want))]):
        text = subprocess.run([sys.executable, "-c", "import os; print(sorted(os.sched_getaffinity(0)))"],
                              capture_output=True, text=True, check=True).stdout
    assert json.loads(text) == sorted(want) and os.sched_getaffinity(0) == before


def test_progress_is_read_from_a_nests_own_events(tmp_path):
    link = request.from_points(["35,-90"], LINE)[0].links[0]
    rows = [{"event": "stage_started", "stage": "forecast"}] + [
        {"event": "model_progress", "model_seconds": 60.0 * k, "outer_step": 36 * k, "wall_seconds": 3.6 * k} for k in range(1, 11)]
    (tmp_path / "events.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    shown = status.progress(tmp_path, link)
    assert shown["model_time"] == "2023-03-31T22:10:00Z" and shown["step_seconds"] == 0.1
    assert shown["part"] == pytest.approx(1 / 6)


@pytest.mark.parametrize("seconds", [300.0, 900.0])
def test_the_parts_of_a_moving_nest_show_the_time_since_its_start(tmp_path, seconds):
    link = request.from_points(["35,-90"], LINE)[0].links[0]
    part = tmp_path / "segments" / "s01"        # from 22:10; it counts from 0, or on from the part before it
    part.mkdir(parents=True)
    (part / "wrfout_d02_2023-03-31_22_10_00").touch()
    (part / "events.jsonl").write_text(json.dumps(
        {"event": "model_progress", "model_seconds": seconds, "outer_step": 36, "wall_seconds": 3.6}) + "\n")
    assert status.progress(tmp_path, link)["model_time"] == "2023-03-31T22:15:00Z"


def test_a_status_whose_command_is_gone_says_so(tmp_path):
    status.write(tmp_path, {"a": {"state": "running", "part": 0.5}}, cards=EIGHT, order=["a"], running=True)
    document = status.read(tmp_path)
    assert status.is_running(document)
    document["process"]["start"] = "0"
    assert "is gone" in status.table(document) and "stopped" in status.table(document)


def test_the_parents_checkpoint_outlives_the_parents_own_cleaning(tmp_path):
    source = tmp_path / "gpuwmrst_d01.npz"
    source.write_bytes(b"state")
    held = planning.keep_checkpoint(source, tmp_path / "out" / "parent")
    source.unlink()
    assert held.read_bytes() == b"state" and planning.keep_checkpoint(source, tmp_path / "out" / "parent") == held


def test_another_request_in_the_same_folder_is_refused_by_name():
    from gpuwm.nests.cli import _difference
    assert _difference({"storms": 8}, {"storms": 8}) is None
    assert _difference({"storms": 8}, {"storms": 6}) == "storms was 8 and is 6"
    assert _difference({"defaults": {"hours": 1.0, "devices": 4}}, {"defaults": {"hours": 1.0}}) == "devices was 4 and is null"


class Command:
    """``gpuwm nests run`` as typed, on a machine of as many cards as the test says; prices and processes are stand-ins."""

    def __init__(self, tmp_path, monkeypatch):
        import argparse

        from gpuwm.nests import cli
        self.cli, self.count, self.priced, self.ran = cli, 8, [], []
        self.parent, self.out = tmp_path / "parent", tmp_path / "out"
        self.parent.mkdir()
        (self.parent / "gpuwmrst_d01.npz").write_bytes(b"state")
        self.parser = argparse.ArgumentParser()
        cli.register_cli(self.parser.add_subparsers())
        frames = parent_of(self.parent).frames
        monkeypatch.setattr(planning, "read_parent", lambda folder, domain=None: planning.Parent(Path(folder), 1, frames))
        monkeypatch.setattr(planning, "parent_grid", lambda _parent: {"dx_m": 1000.0, "file_bytes": 1})
        monkeypatch.setattr(planning, "host_bytes", lambda _row, _grid: (1, 1))
        monkeypatch.setattr(planning, "price", self.price)
        monkeypatch.setattr(running.machine, "cards", lambda _spec: [Card(f"GPU-{k}", str(k)) for k in range(self.count)])
        monkeypatch.setattr(running.machine, "total_card_bytes", lambda _cards: 16 * GIB)
        monkeypatch.setattr(running.machine, "host_reserve", lambda: 0)
        monkeypatch.setattr(running.Nests, "run", lambda nests: self.run(nests))

    def price(self, nest, _parent, _grid, _folder, *, cards, vram_gib):
        self.priced.append((nest.name, cards))
        devices = nest.links[0].devices or min(cards, 2)        # too large for one card, as a real price may find
        return {"name": nest.name, "links": ["333m"], "devices": devices, "cards": devices, "cost": 1.0, "work": [1.0],
                "why": {}, "grid": {"nx": 360, "ny": 360, "nz": 50, "run_seconds": 3600.0}}

    def run(self, nests):
        self.ran.append({name: job.cards for name, job in nests.jobs.items()})
        status.write(nests.out, nests.state, cards=[], order=list(nests.rows), running=False)
        return 0

    def __call__(self, *words):
        return self.cli.main(self.parser.parse_args(
            ["nests", "run", str(self.parent), "--out", str(self.out), "--start", "2023-03-31T22:00", "--hours", "1",
             "--child-size", "360", "--parent-restart", str(self.parent / "gpuwmrst_d01.npz"), "--point", "a=35,-90",
             *words]))


def test_a_plan_that_can_never_run_is_refused_at_once_and_leaves_no_folder(tmp_path, monkeypatch, capsys):
    command = Command(tmp_path, monkeypatch)
    command.count = 2
    assert command("--devices", "3") == 2
    said = capsys.readouterr()
    assert said.err.count("\n") == 1 and "a needs 3 cards, and this command has 2 cards" in said.err
    assert not command.priced and not command.ran and not command.out.exists()


def test_the_plan_of_a_dry_run_is_priced_again_for_the_cards_of_the_run(tmp_path, monkeypatch, capsys):
    command = Command(tmp_path, monkeypatch)
    assert command("--dry-run") == 0
    assert command.priced == [("a", 8)] and not command.ran
    command.count = 1
    assert command() == 0
    assert command.priced == [("a", 8), ("a", 1)] and command.ran == [{"a": 1}]
    assert "priced again" in capsys.readouterr().out
    assert json.loads((command.out / "nests.json").read_text())["rows"][0]["cards"] == 1


def test_a_nest_that_has_started_keeps_its_plan_and_says_when_its_cards_are_missing(tmp_path, monkeypatch, capsys):
    command = Command(tmp_path, monkeypatch)
    assert command() == 0
    (command.out / "a" / "333m").mkdir(parents=True)
    assert command() == 0 and command.priced == [("a", 8)]
    command.count = 1
    assert command() == 2
    assert "a needs 2 cards, and this command has 1 card" in capsys.readouterr().err


def test_a_plan_that_never_ran_gives_way_to_another_request(tmp_path, monkeypatch, capsys):
    command = Command(tmp_path, monkeypatch)
    assert command("--dry-run", "--devices", "4") == 0
    assert command("--devices", "1") == 0 and command.ran == [{"a": 1}]
    assert "this is a new plan" in capsys.readouterr().out
    assert command("--devices", "2") == 2               # now nests have run there
    assert "holds the nests of another request" in capsys.readouterr().err


def test_a_second_call_on_the_same_folder_changes_nothing_there(tmp_path, monkeypatch, capsys):
    command = Command(tmp_path, monkeypatch)
    assert command("--dry-run") == 0
    held, before = command.cli._hold(command.out), (command.out / "nests.json").read_bytes()
    try:
        assert command() == 2 and "another gpuwm nests is running" in capsys.readouterr().err
    finally:
        held.close()
    assert (command.out / "nests.json").read_bytes() == before and command.priced == [("a", 8)] and not command.ran


def test_a_plan_is_read_back_as_it_was_written():
    from gpuwm.nests.cli import _nests_from_json, _nests_to_json
    nests = request.from_points(["a=35,-90"], {**LINE, "finer": [{"ratio": 3, "child_size": 300}]})
    assert _nests_from_json(json.loads(json.dumps(_nests_to_json(nests)))) == nests


def test_a_maximum_since_the_last_file_is_carried_to_the_file_time():
    """A storm of 25 m/s and files 15 min apart: each maximum was reached 7.5 min before its file, 11.25 cells back."""
    from datetime import datetime, timedelta

    from gpuwm.nests import storms

    begin = datetime(2023, 3, 31, 22)
    true_i = [100.0 + 22.5 * k for k in range(4)]
    seen = [storms.Peak(begin + timedelta(minutes=15 * k), 35.0, -91.0 + 0.01 * (i - 11.25), 300.0, 50.0, i - 11.25)
            for k, i in enumerate(true_i)]
    storm = storms.at_file_time(storms.Storm(list(seen)))
    assert [round(p.i, 6) for p in storm.peaks] == true_i
    assert [round(p.lon, 6) for p in storm.peaks] == [round(-91.0 + 0.01 * i, 6) for i in true_i]
    assert [(p.when, p.strength, p.j) for p in storm.peaks] == [(p.when, p.strength, p.j) for p in seen]
    once = storms.Storm(seen[:1])
    assert storms.at_file_time(once).peaks == seen[:1]
    assert "UP_HELI_MAX" in storms.SINCE_LAST_FILE and "REFL_10CM" not in storms.SINCE_LAST_FILE
