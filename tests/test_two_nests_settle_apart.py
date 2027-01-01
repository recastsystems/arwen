"""Two nests of one process, one with a default suite and one without: each keeps what it was settled on.

BREAKAGE PREVENTED: settle_child wrote the answer into the environment (ARWEN_PLUS) and into its module.  A nest without a
default suite, settled second, turned the fused steps of the first one off, and one with a default suite turned them on for a
nest that has no checked form of them.
"""
import copy
import os
import pickle
import threading
from dataclasses import replace

import pytest

from gpuwm.config import nest_size_of, piece_of
from gpuwm.core import arwen_plus as ap, les_fast, les_gate, settled
from test_les_gate_reason import _storm, automatic  # noqa: F401
from test_downscale_arwen_plus import child

#: Nests with a default suite: a large-eddy one, one below a boundary-layer scheme, and an aerosol-aware one.
FAST = {"large-eddy": lambda: _storm(nx=260, ny=260), "dry large-eddy": lambda: _storm(nx=260, ny=260, use_theta_m=0),
        "dry theta": lambda: child(use_theta_m=0), "Thompson": lambda: child(mp_physics=8), "NSSL": lambda: child(mp_physics=18), "Kessler": lambda: child(mp_physics=1)}
#: And without one.
ORDINARY = {"dry and nudged": lambda: child(use_theta_m=0, obs_nudge_opt=1), "too large": lambda: _storm(nx=2881, ny=640),
            "nudged": lambda: child(mp_physics=1, obs_nudge_opt=1)}


def answers(cfg):
    """Everything that a step asks: with the configuration, and without it inside the nest."""
    said = {part: (ap.on(part, cfg), ap.moist_part(part, cfg), ap.holds(part, cfg)) for part in ap.PARTS}
    said["child"] = (ap.les_child(cfg), ap.moist_coordinates(cfg), ap.settled_aerosol_child(cfg), les_fast.selected("ROUTES", cfg),
                     sorted(ap.scratch_slots(cfg)))
    with ap.in_nest(cfg):
        said["without"] = ({part: (ap.on(part), ap._word(part)) for part in ap.PARTS}, ap._word(ap.ENV), ap.requested(), ap.asked(),
                           ap.plan_words(), ap.default_record())
    return said


def alone(make):
    with ap.offline_child_scope():
        cfg = make()
        ap.settle_child(cfg)
        return answers(cfg)


def pair(one, two):
    return [(make(), alone(make)) for make in (FAST[one], ORDINARY[two])]


@pytest.mark.parametrize("ordinary", ORDINARY)
@pytest.mark.parametrize("fast", FAST)
@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["fast first", "ordinary first"])
def test_in_turn(automatic, monkeypatch, fast, ordinary, order):  # noqa: F811
    nests = pair(fast, ordinary)
    assert nests[0][1]["without"][2] and not nests[1][1]["without"][2]
    before = dict(os.environ)
    with ap.offline_child_scope():
        for n in order:
            ap.settle_child(nests[n][0])
        assert ap.ENV not in os.environ
        for n in (*order, *order):
            cfg, expected = nests[n]
            piece = piece_of(cfg, nx=min(cfg.nx, 100), ny=min(cfg.ny, 90))
            for one in (cfg, replace(cfg), copy.deepcopy(cfg), pickle.loads(pickle.dumps(cfg))):
                assert answers(one) == expected
            with ap.in_nest(cfg):
                there = {part: ap.on(part) for part in ap.PARTS}
            with ap.in_nest(piece):
                assert {part: ap.on(part) for part in ap.PARTS} == there and nest_size_of(piece) == (cfg.nx, cfg.ny)
    assert dict(os.environ) == before


@pytest.mark.parametrize("ordinary", ORDINARY)
@pytest.mark.parametrize("fast", FAST)
def test_in_two_threads(automatic, monkeypatch, fast, ordinary):  # noqa: F811
    """Both are settled side by side and asked in turns."""
    nests = pair(fast, ordinary)
    together, wrong, asked = threading.Barrier(2, timeout=60), [], []

    def run(cfg, expected):
        try:
            for _ in range(4):
                together.wait()
                ap.settle_child(cfg)
                for _ in range(3):
                    together.wait()
                    asked.append(cfg.nx)
                    if answers(replace(cfg)) != expected:
                        wrong.append((cfg.nx, cfg.mp_physics))
        except BaseException as error:
            wrong.append(repr(error))
            together.abort()

    with ap.offline_child_scope():
        threads = [threading.Thread(target=run, args=nest) for nest in nests]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert not wrong and len(asked) == 24


def test_a_question_that_names_no_nest_is_refused_once_they_differ(automatic):  # noqa: F811
    with ap.offline_child_scope():
        one, two = _storm(nx=260, ny=260), child(use_theta_m=0, obs_nudge_opt=1)
        ap.settle_child(one)
        assert ap.on("ARWEN_PLUS_SCALARS")              # one nest: the question is about it
        ap.settle_child(two)
        for ask in (ap.requested, lambda: ap.on("ARWEN_PLUS_SCALARS"), lambda: ap.les_child(_storm(nx=300, ny=300)),
                    ap.default_record):
            with pytest.raises(ap.NestNotSettled, match="does not say which nest"):
                ask()
        third = replace(one, nx=300, ny=300, whole_nest=None)
        with pytest.raises(ap.NestNotSettled):
            ap.les_child(third)                         # another nest is settled for itself
        ap.settle_child(third)
        assert ap.les_child(third)
    assert not ap.requested()


def test_a_step_asks_for_its_own_nest(automatic):  # noqa: F811
    """dycore.step enters the nest of its configuration, on whatever thread it runs, and keeps a table for each nest."""
    said = []

    @ap.of_its_nest
    @settled.for_a_step
    def step(state, cfg):
        said.append((state, ap.requested(), ap.on("ARWEN_PLUS_SCALARS"), settled._HERE.step is not None))

    with ap.offline_child_scope():
        one, two = _storm(nx=260, ny=260), child(use_theta_m=0, obs_nudge_opt=1)
        ap.settle_child(one)
        ap.settle_child(two)
        for _ in range(4):
            step("one", one)
            step("two", two)
        thread = threading.Thread(target=step, args=("one", one))
        thread.start()
        thread.join()
    assert [row[:3] for row in said] == [("one", True, True), ("two", False, False)] * 4 + [("one", True, True)]
    assert [row[3] for row in said[4:8]] == [True] * 4


def test_the_switch_set_off_is_off_for_every_nest(automatic, monkeypatch):  # noqa: F811
    with ap.offline_child_scope():
        cfg = _storm(nx=260, ny=260)
        ap.settle_child(cfg)
        monkeypatch.setenv(ap.ENV, "off")
        assert not ap.requested() and not any(ap.on(part, cfg) for part in ap.PARTS)
        ap.settle_child(cfg)
        monkeypatch.delenv(ap.ENV)
        assert not any(ap.on(part, cfg) for part in ap.PARTS)       # settled with the switch off


def test_what_was_settled_ends_with_its_scope(automatic):  # noqa: F811
    cfg = _storm(nx=260, ny=260)
    with ap.offline_child_scope():
        ap.settle_child(cfg)
        assert ap.requested() and ap.on("ARWEN_PLUS_SCALARS", cfg)
        with ap.offline_child_scope():                  # the run opens a scope inside that of its command
            assert ap.on("ARWEN_PLUS_SCALARS", cfg) and ap.requested()
            ap.settle_child(child(use_theta_m=0, obs_nudge_opt=1))
            assert not ap.requested() and ap.set_off()
        assert ap.requested() and not ap.set_off()
    assert not ap.requested() and not ap.on("ARWEN_PLUS_SCALARS", cfg) and not ap.settled_aerosol_child(cfg)


def test_the_line_of_a_nest_is_its_own(automatic):  # noqa: F811
    with ap.offline_child_scope():
        one, two = _storm(nx=260, ny=260), _storm(nx=2881, ny=640)
        said = les_gate.stopped_by(two)
        ap.settle_child(two)
        ap.settle_child(one)
        assert les_gate.stopped_by(one) == [] and les_gate.stopped_by(two) == said != []
        with ap.in_nest(two):
            assert ap.default_record()["on"] is False
        with ap.in_nest(one):
            assert ap.default_record()["on"] is True and "260" not in str(ap.default_record().get("why"))
