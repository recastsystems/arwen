"""A nest inside a nest that is born during the run.

A storm opens a 333 m nest, and a 111 m and a 37 m nest open inside it.  The
loader refused every such tree: "a nest under a spawn-triggered nest would
need cascading activation".  The births now come in order, parent first; a
nest inside that says nothing about its own birth starts with its parent, and
again with each new episode of it; and its ground is cropped where the parent
stands when it is born, which nobody knew when the ground was prepared.
"""

from __future__ import annotations

import textwrap
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core.spawn_runner import SpawnRunner
from gpuwm.experiment import (active_experiment, dormant_domain_ids,
                              load_experiment, pre_spawn_experiment)
from test_nest_spawn import BASE, FIELD_SPAWN, TIME_SPAWN, _write
from test_spawn_runner import _Model, _Node

ONE_BIRTH = ('spawn = { trigger = "time", at_s = 120.0 }\n'
             'retire = { trigger = "time", at_s = 600.0 }')
TWO_BIRTHS = ONE_BIRTH + '\nrearm = { max_firings = 2, cooldown_s = 300.0 }'


def _inner(grid_id=3, parent_id=2, tables=""):
    return textwrap.dedent(f"""
        [[domain]]
        grid_id = {grid_id}
        parent_id = {parent_id}
        i_parent_start = 20
        j_parent_start = 18
        parent_grid_ratio = 3
        parent_time_step_ratio = 3
        e_we = 61
        e_sn = 61
        history_interval_s = 900.0
        """) + tables + "\n"


def _load(tmp_path, d02, *inner):
    base = textwrap.dedent(BASE).replace("= 3600.0\n\n", "= 900.0\n\n").replace(
        "e_we = 61", "e_we = 181").replace(
        "e_sn = 61", "e_sn = 151").replace("i_parent_start = 40",
                                           "i_parent_start = 20").replace(
        "j_parent_start = 30", "j_parent_start = 15").format(d02=d02)
    return load_experiment(_write(tmp_path, text=base + "".join(inner)))


# ---------------------------------------------------------------------------
# What a configuration means
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tables", [
    'spawn = { trigger = "time", at_s = 60.0 }', ""])
def test_a_birth_written_before_the_parents_waits_for_it(tmp_path, tables):
    """WRF opens a nest at the first step at which its start time is over and
    its parent is there (frame/module_nesting.F nests_to_open)."""
    outer = 'spawn = { trigger = "time", at_s = 120.0 }'
    exp = _load(tmp_path, outer, _inner(tables=tables))
    assert _walk(exp, 1200.0) == [(120.0, [2], []), (180.0, [3], [])]


def test_a_nest_inside_a_born_nest_is_born_with_it(tmp_path):
    exp = _load(tmp_path, FIELD_SPAWN, _inner(), _inner(4, 3))
    assert dormant_domain_ids(exp) == (2, 3, 4)
    for gid in (3, 4):
        assert exp.domain(gid).spawn.trigger == "time"
        assert exp.domain(gid).spawn.at_s == 0.0
        assert exp.domain(gid).rearm is None
    assert [dc.grid_id for dc in pre_spawn_experiment(exp).domains] == [1]


def test_it_comes_back_with_each_episode_of_its_parent(tmp_path):
    exp = _load(tmp_path, TWO_BIRTHS, _inner(), _inner(4, 3))
    assert [exp.domain(gid).rearm.max_firings for gid in (3, 4)] == [2, 2]


def test_its_own_tables_stand(tmp_path):
    own = ('spawn = { trigger = "uh", threshold = 80.0, earliest_s = 0.0, '
           'latest_s = 3000.0 }\nrearm = { max_firings = 3 }')
    exp = _load(tmp_path, TWO_BIRTHS, _inner(tables=own))
    assert exp.domain(3).spawn.trigger == "uh"
    assert exp.domain(3).rearm.max_firings == 3


def test_a_start_time_is_the_earliest_moment(tmp_path):
    exp = _load(tmp_path, TIME_SPAWN,
                _inner(tables="start_time = 1974-04-03T12:10:00"))
    assert exp.domain(3).spawn.at_s == 600.0
    assert exp.domain(3).start_time == datetime(1974, 4, 3, 12)


def test_an_end_time_names_the_table_to_use(tmp_path):
    with pytest.raises(ValueError, match="ends with its parent"):
        _load(tmp_path, TIME_SPAWN,
              _inner(tables="end_time = 1974-04-03T12:30:00"))


def test_no_view_holds_a_nest_without_its_parent(tmp_path):
    exp = _load(tmp_path, FIELD_SPAWN, _inner())
    ids = lambda view: [dc.grid_id for dc in view.domains]
    assert ids(active_experiment(exp, {2: (20, 15)})) == [1, 2]
    assert ids(active_experiment(exp, {2: (20, 15), 3: (20, 18)})) == [1, 2, 3]
    assert ids(active_experiment(exp, {3: (20, 18)})) == [1]
    assert ids(active_experiment(exp, {3: (20, 18)}, retired=(2,))) == [1]


# ---------------------------------------------------------------------------
# The order of the births
# ---------------------------------------------------------------------------

def _walk(exp, until, *, leg=600.0, restart_at=None, receipts_path=None):
    """``[(time, born ids, ended ids)]`` as the walk over legs takes them."""
    from gpuwm.runtime import spawn_leg_boundary

    def materialize(child_dc, parent_node, **_kwargs):
        assert int(parent_node.cfg.grid_id) == int(child_dc.parent_id)
        return {"child_result": SimpleNamespace(
            state=object(), grid=None, coord=None, domain=child_dc)}

    def fresh():
        return SpawnRunner.from_experiment(
            exp, on_child_built=lambda *_a: None,
            child_materializer=materialize, receipts_path=receipts_path)

    runner, model = fresh(), _Model([_Node(exp.root, object())])
    seen, t = [], 0.0
    while t < until:
        t = spawn_leg_boundary(runner, t, leg=leg, total=until)
        if t >= until:
            break
        timed_only = t % leg != 0.0
        record = runner.on_leg_boundary(
            model, t=t, **({"timed_only": True} if timed_only else {}))
        if record is None:
            continue
        for gid in record.get("retired_grid_ids", ()):
            model._nodes.pop(gid, None)
        born = sorted(record.get("child_results", {}))
        for gid in born:
            dc = record["experiment"].domain(gid)
            model._nodes[gid] = _Node(
                dc, object(), parent=model.node(dc.parent_id))
        seen.append((t, born, list(record.get("retired_grid_ids", ()))))
        if restart_at is not None and t >= restart_at:
            block, restart_at = runner.state_json(model), None
            runner = fresh()
            runner.restore_state(block)
    return seen


@pytest.fixture(autouse=True)
def _no_rotation_windows(monkeypatch):
    """The stand-in states carry no window to empty."""
    monkeypatch.setattr("gpuwm.core.spawn_runner.reset_tracker_window",
                        lambda *_a, **_k: None)


def test_births_come_parent_first_one_root_step_apart(tmp_path):
    exp = _load(tmp_path, TIME_SPAWN, _inner(), _inner(4, 3))
    assert _walk(exp, 1200.0) == [
        (120.0, [2], []), (180.0, [3], []), (240.0, [4], [])]


def test_a_later_time_of_its_own_is_kept(tmp_path):
    exp = _load(tmp_path, TIME_SPAWN, _inner(
        tables='spawn = { trigger = "time", at_s = 900.0 }'))
    assert _walk(exp, 1800.0) == [(120.0, [2], []), (900.0, [3], [])]


@pytest.mark.parametrize("restart_at", [None, 120.0, 180.0, 720.0, 1020.0])
def test_the_subtree_ends_and_comes_back_with_its_parent(tmp_path, restart_at):
    exp = _load(tmp_path, TWO_BIRTHS, _inner(), _inner(4, 3))
    assert _walk(exp, 3000.0, restart_at=restart_at) == [
        (120.0, [2], []), (180.0, [3], []), (240.0, [4], []),
        (720.0, [], [2, 3, 4]),
        (1020.0, [2], []), (1080.0, [3], []), (1140.0, [4], []),
        (1620.0, [], [2, 3, 4])]


@pytest.mark.parametrize("tables", [
    "", 'retire = { trigger = "time", at_s = 3000.0 }'])
def test_the_record_says_that_a_nest_inside_ended_with_its_parent(
        tmp_path, monkeypatch, tables):
    """It takes no decision of its own when the nest around it ends.  Its
    line said "run-ended" at the end of the run, and the message named the
    decision of its own table, which was to go on.  With a retire and no
    rearm of its own it opens once."""
    from gpuwm.core import spawn_runner
    from gpuwm.nest_lives import nest_lives

    said = []
    quiet = lambda **_row: None
    log = SimpleNamespace(
        nest_spawned=quiet, nest_rearmed=quiet, nest_retired=lambda **row:
        said.append((row["domain"], row["reason"])))
    monkeypatch.setattr(spawn_runner, "model_step_log", lambda _model: log)
    exp = _load(tmp_path, TWO_BIRTHS, _inner(tables=tables))
    _walk(exp, 1500.0, receipts_path=tmp_path / "spawn_receipts.jsonl")
    assert said == [(2, "retire"), (3, "the parent episode retired")]
    assert [(life["grid_id"], life["episode"], life["spawn_s"], life["stop_s"],
             life["stop_reason"]) for life in nest_lives(tmp_path, 1500.0)] == [
        (2, 1, 120.0, 720.0, "time"), (3, 1, 180.0, 720.0, "parent-ended"),
        (2, 2, 1020.0, 1500.0, "run-ended"),
        *(() if tables else ((3, 2, 1080.0, 1500.0, "run-ended"),))]


def test_a_tree_that_can_open_nothing_more_asks_nothing_more(tmp_path):
    exp = _load(tmp_path, ONE_BIRTH, _inner(
        tables='spawn = { trigger = "uh", threshold = 80.0, earliest_s = 0.0,'
               ' latest_s = 3500.0 }'))
    runner = SpawnRunner.from_experiment(
        exp, on_child_built=lambda *_a: None,
        child_materializer=lambda dc, parent, **_k: {
            "child_result": SimpleNamespace(state=None, grid=None)})
    # The watch inside waits for its parent, which is known to the second.
    assert runner.needs_boundaries
    assert runner.next_decision_time(0.0) == 120.0
    root = _Node(exp.root, object())
    model = _Model([root])
    runner.on_leg_boundary(model, t=120.0)
    model._nodes[2] = _Node(runner.active.domain(2), object(), parent=root)
    assert runner.next_decision_time(120.0) is None      # d03 looks at a field
    monkey = runner.controller.watches[3]
    monkey.evaluate = lambda *_a, **_k: None
    runner.on_leg_boundary(model, t=720.0)
    assert runner.retired == {2} and runner.controller.pending == (3,)
    # d02 has had its one episode, so d03 has no parent to be born in.
    assert not runner.needs_boundaries


# ---------------------------------------------------------------------------
# The ground of a nest whose parent is placed, or moves, during the run
# ---------------------------------------------------------------------------

class _Ground:
    """A corridor that says which cells were asked for."""

    cache_sha256 = "0" * 64
    highres_applied = False

    def __init__(self, exp, gid):
        from gpuwm.static.corridor import planned_corridor

        self.geometry = planned_corridor(exp, exp.domain(gid)).geometry
        self.asked = []

    def crop(self, i, j):
        ratio = int(self.geometry["parent_grid_ratio"])
        return self.crop_at((i - 1) * ratio, (j - 1) * ratio)

    def crop_at(self, x0, y0):
        self.asked.append((x0, y0))
        return {"LU_INDEX": np.zeros((2, 2)),
                "LANDUSEF": np.zeros((21, 2, 2))}


def _provider(exp, model, tmp_path):
    from gpuwm.runtime import build_prepared_tree_spawn_runner

    grounds = {gid: _Ground(exp, gid) for gid in dormant_domain_ids(exp)}
    runner = build_prepared_tree_spawn_runner(
        exp, statics_corridor=grounds, model=model, outdir=tmp_path)
    return grounds, runner.statics_provider


def test_the_ground_is_cropped_where_the_parent_stands(tmp_path):
    exp = _load(tmp_path, FIELD_SPAWN, _inner(), _inner(4, 3))
    root = _Node(exp.root, None)
    # d02 was opened at (31, 22) by its trigger and has moved to (33, 21).
    d02 = _Node(replace(exp.domain(2), i_parent_start=33, j_parent_start=21),
                None, parent=root)
    d03 = _Node(exp.domain(3), None, parent=d02)
    grounds, provide = _provider(exp, _Model([root, d02, d03]), tmp_path)
    for gid in (3, 4):
        assert grounds[gid].geometry["frame_grid_id"] == 1
        # The whole root, at this nest's own spacing.
        ratio = 3 ** (gid - 1)
        assert (grounds[gid].geometry["corridor_nx"],
                grounds[gid].geometry["corridor_ny"]) == (100 * ratio,
                                                          80 * ratio)
    provide(exp.domain(3), d02)
    provide(exp.domain(4), d03)
    x3, y3 = 32 * 9 + 19 * 3, 20 * 9 + 17 * 3
    assert grounds[3].asked == [(x3, y3)]
    assert grounds[4].asked == [(x3 * 3 + 19 * 3, y3 * 3 + 17 * 3)]


def test_a_nest_born_inside_a_nest_that_moves_stands_on_its_own_ground(
        tmp_path):
    """The parent is there from the start and follows a storm: the corridor
    lies on the root, and the birth cropped it with the parent's cell
    numbers, which are other ground."""
    follow = ('follow = { field = "reflectivity", threshold = 35.0, search_margin_cells'
              ' = 6, min_shift_cells = 1, max_shift_cells = 2, '
              'cooldown_seconds = 0.0, cadence_seconds = 900.0 }')
    exp = _load(tmp_path, follow, _inner(tables=TIME_SPAWN))
    root = _Node(exp.root, None)
    d02 = _Node(replace(exp.domain(2), i_parent_start=33), None, parent=root)
    grounds, provide = _provider(exp, _Model([root, d02]), tmp_path)
    provide(exp.domain(3), d02)
    assert grounds[3].asked == [(32 * 9 + 19 * 3, 14 * 9 + 17 * 3)]


def test_ground_under_a_parent_with_a_known_place_stays_on_the_parent(
        tmp_path):
    from gpuwm.static.corridor import corridor_frame_kwargs, planned_corridor

    exp = _load(tmp_path, TIME_SPAWN, _inner())
    assert corridor_frame_kwargs(exp, exp.domain(3)) == {}
    plan = planned_corridor(exp, exp.domain(3))
    assert plan.window == (57, 51, 60, 60)
    grounds, provide = _provider(exp, _Model([_Node(exp.root, None)]), tmp_path)
    provide(exp.domain(3), None)
    assert grounds[3].asked == [(57, 51)]


# ---------------------------------------------------------------------------
# The echoes a nest inside looks at before its parent has written any
# ---------------------------------------------------------------------------

class _State:
    def __init__(self):
        self._scratch = {}

    def scratch(self, shape, slot):
        return self._scratch.setdefault(slot, np.zeros(shape, np.float32))

    def existing_scratch(self, slot):
        return self._scratch.get(slot)


ECHO = ('{ trigger = "reflectivity", threshold = 35.0, earliest_s = 0.0, '
        'latest_s = 3000.0 }')


@pytest.mark.parametrize("tables, shown", [
    ("spawn = " + ECHO, True),
    ('retire = { trigger = "reflectivity", threshold = 20.0 }', True),
    ('follow = { field = "uh", threshold = 60.0, fallback_threshold = 35.0, '
     'search_margin_cells = 6, min_shift_cells = 1, max_shift_cells = 2, '
     'cooldown_seconds = 0.0, cadence_seconds = 900.0 }', True),
    ("", False),
])
def test_a_newborn_shows_its_echoes_to_what_looks_at_them(
        tmp_path, monkeypatch, tables, shown):
    from gpuwm.runtime import _show_echoes_to_watchers

    echoes = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    monkeypatch.setattr("gpuwm.core.refl.analysis_refl_10cm",
                        lambda state, cfg: echoes)
    exp = _load(tmp_path, TIME_SPAWN, _inner(tables=tables))
    node = _Node(exp.domain(2), _State())
    assert _show_echoes_to_watchers(exp, node) is shown
    plane = node.state.existing_scratch("refl_10cm")
    assert (plane is not None) is shown
    if shown:
        np.testing.assert_array_equal(plane, echoes)


def test_a_move_keeps_the_echoes_a_nest_to_be_born_waits_for(tmp_path):
    """A moved parent is rebuilt.  Its echo plane was carried only for a
    nest already inside it that follows, so a watch for a new one found no
    plane until the parent's next history time and stopped the forecast."""
    from gpuwm.core.nest_relocation import tracker_planes_of
    from gpuwm.core.relocation_runner import RelocationRunner

    exp = _load(tmp_path, TIME_SPAWN, _inner(tables="spawn = " + ECHO))
    node = SimpleNamespace(cfg=exp.domain(2), state=_State(), children=[])
    node.state.scratch((2, 3, 4), "refl_10cm")[...] = 7.0
    me = SimpleNamespace(config=SimpleNamespace(follow=None, grid_id=2))
    watchers = RelocationRunner._echo_watchers(
        me, SimpleNamespace(_declared_experiment=exp))
    assert watchers == {("inside", 2)}
    planes = tracker_planes_of(node, echo_watchers=watchers)
    assert float(planes["refl_10cm"].max()) == 7.0
    assert tracker_planes_of(node) == {}
