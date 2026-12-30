"""Storm trackers and birth watches look when they are told to, not when a file is written.

The echo a look reads is computed by the step that ends at it
(gpuwm.core.signal_looks).  Before, only the history alarm asked for it, and
every cadence the parent's history interval did not divide was refused, or,
for a birth watch, read the echo of the last file.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm import storm_nests
from gpuwm.core.clock import build_schedule, resolve_clock
from gpuwm.core.nwp_diagnostics import FILE_BESIDE_THE_INTERVAL
from gpuwm.core.signal_looks import (FOR_A_LOOK, SignalLooks, file_due, looks_beside_frames,
                                     watched_domains)


def _recipe(extra="", *, history=3600.0, **root):
    from test_storm_nests import _recipe as recipe
    raw = recipe("[storm_nests]\nslots = 1\n" + extra)
    raw["domain"][0].update(history_interval_s=history, **root)
    return raw


def _load(raw):
    from gpuwm.domain_wizard import _render_table, experiment_from_text
    doc, _ = storm_nests.expand(raw)
    return experiment_from_text(storm_nests._emit(doc, _render_table), source="signal-looks.toml")


def _awake(exp):
    """The tree with its slot live from the start, on real clocks."""
    domains = tuple(replace(dc, spawn=None, rearm=None, retire=None) for dc in exp.domains)
    live = replace(exp, domains=domains)
    ticks = resolve_clock(live, lbc_interval_s=3600.0)
    clocks, nodes = ticks.clocks(), {}
    for dc in domains:
        parent = nodes.get(int(dc.parent_id))
        node = SimpleNamespace(cfg=dc, clock=clocks[dc.grid_id], parent=parent, children=[])
        if parent is not None:
            parent.children.append(node)
        nodes[int(dc.grid_id)] = node
    return SimpleNamespace(root=nodes[1], nodes_by_grid_id=nodes, schedule=build_schedule(live, ticks))


def _follower(model, cadence):
    from gpuwm.core.relocation_runner import RelocationRunner, _cadence_periods
    follow = model.nodes_by_grid_id[2].cfg.follow
    return SimpleNamespace(
        config=SimpleNamespace(grid_id=2, follow=follow.tracker, cadence_seconds=cadence),
        cadence_periods=_cadence_periods(cadence, model.schedule), _on_cadence=RelocationRunner._on_cadence)


def _asked(model, looks, grid_id, seconds):
    """The seconds at whose end the domain's echo is asked for by a look."""
    clock, root = model.nodes_by_grid_id[grid_id].clock, model.root.clock
    den, out = root.tick_den, []
    for now in range(0, int(seconds) * den, clock.step_ticks):
        end = now + clock.step_ticks
        clock.ticks = now
        if clock is not root:                       # the root is stepped first
            root.ticks = -(-end // root.step_ticks) * root.step_ticks
        if looks.rings_within_step(grid_id, clock):
            out.append(end / den)
    clock.ticks = root.ticks = 0
    return out


@pytest.mark.parametrize("root", [{}, {"history_begin_s": 1800.0}, {"history_begin_s": 1800.0, "history_end_s": 7200.0}])
def test_a_follower_and_its_watches_load_beside_any_history(root):
    exp = _load(_recipe("follow_cadence_s = 300.0\ncadence_s = 300.0\n", **root))
    assert exp.domains[1].follow.cadence_seconds == 300.0
    assert watched_domains(exp.domains) == {1}
    # A nest that feeds back puts its own echo over the watched one.
    assert looks_beside_frames(exp, 1) and looks_beside_frames(exp, 2) == bool(exp.feedback)
    assert not looks_beside_frames(replace(exp, feedback=0), 2)


def test_the_step_that_ends_at_a_look_asks_for_the_echo():
    model = _awake(_load(_recipe("follow_cadence_s = 300.0\n")))
    looks = SignalLooks(model, relocation_runner=_follower(model, 300.0))
    assert _asked(model, looks, 1, 1800) == [300.0 * n for n in range(1, 7)]
    assert _asked(model, looks, 2, 1800) == []                    # nobody reads the nest's own


def test_with_feedback_the_nest_inside_has_a_fresh_echo_too():
    model = _awake(_load(_recipe("follow_cadence_s = 300.0\n")))
    looks = SignalLooks(model, relocation_runner=_follower(model, 300.0), experiment=SimpleNamespace(feedback=1))
    assert _asked(model, looks, 2, 900) == [300.0, 600.0, 900.0]  # once each, at the last of its steps


def test_looks_on_the_frames_ask_for_nothing():
    """The runs that were allowed before keep their steps as they were."""
    model = _awake(_load(_recipe("follow_cadence_s = 900.0\n", history=300.0)))
    runner = _follower(model, 900.0)
    assert not SignalLooks(model, relocation_runner=runner)
    assert SignalLooks(model, relocation_runner=runner, files=False)      # no writer, so no frame serves it
    later = _awake(_load(_recipe("follow_cadence_s = 900.0\n", history=300.0, history_begin_s=1800.0)))
    assert SignalLooks(later, relocation_runner=_follower(later, 900.0))


def test_a_birth_watch_asks_on_its_own_times():
    model = _awake(_load(_recipe()))
    model._spawn_leg_seconds = 600.0
    model._spawn_runner = SimpleNamespace(echo_watched_parents=lambda: {1})
    assert _asked(model, SignalLooks(model), 1, 1800) == [600.0, 1200.0, 1800.0]


def test_a_watch_between_two_root_steps_asks_on_the_next_one():
    model = _awake(_load(_recipe()))
    root = model.root.clock
    step = root.spec.step_ticks / root.tick_den
    model._spawn_runner = SimpleNamespace(echo_watched_parents=lambda: {1})
    model._spawn_leg_seconds = 2.5 * step
    asked = _asked(model, SignalLooks(model), 1, 10 * step + 1)
    assert [round(at / step, 6) for at in asked[:4]] == [3, 5, 8, 10]
    model._spawn_leg_seconds = round(3 * step, 6)                 # one declared in decimals is the step it was rounded from
    asked = _asked(model, SignalLooks(model), 1, 9 * step + 1)
    assert [round(at / step, 6) for at in asked[:3]] == [3, 6, 9]


def test_a_look_is_no_history_step():
    assert file_due(FOR_A_LOOK) is False and file_due(True) is True
    assert file_due(FILE_BESIDE_THE_INTERVAL) == FILE_BESIDE_THE_INTERVAL and FOR_A_LOOK


@pytest.mark.parametrize("history, held", [(3600.0, True), (300.0, False)])
def test_strict_numerics_keeps_the_level_of_the_last_file(monkeypatch, history, held):
    """REFD_MAX goes on reading the last file's echo, so a look beside the files may not take its place."""
    from gpuwm.core import nwp_diagnostics, uh_diag
    from gpuwm.core.signal_looks import FILE_ECHO_SLOT
    from gpuwm.io.restart import classify_scratch_slot

    exp = _load(_recipe("follow_cadence_s = 300.0\ncadence_s = 300.0\n", history=history))
    exp = replace(exp, domains=(replace(exp.domains[0], start_time=exp.start_time), *exp.domains[1:]))
    assert FILE_ECHO_SLOT not in uh_diag.declared_tracker_slots(exp).get(1, ())        # fast: its own at each step
    monkeypatch.setattr(nwp_diagnostics, "reads_held_reflectivity", lambda run: True)
    slots, planes = uh_diag.declared_tracker_slots(exp)[1], []
    assert (FILE_ECHO_SLOT in slots) is held and "uh_follow_window.d02" in slots
    node = SimpleNamespace(cfg=exp.domains[0], state=SimpleNamespace(scratch=lambda shape, slot: planes.append(slot)))
    uh_diag.reserve_follower_windows(exp, node)
    assert tuple(planes) == slots and classify_scratch_slot(FILE_ECHO_SLOT) == "carry"
