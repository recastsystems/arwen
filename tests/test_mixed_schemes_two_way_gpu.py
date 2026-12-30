"""A two-way nest with another microphysics scheme: whole, in tiles, on two cards, stopped and carried on.

The parent runs Morrison; the nest runs Thompson, WSM6 or NSSL.  At every
feedback the parent takes the nest's species as its own scheme's.  Where the
nest is held must not change a word of either domain.
"""
from __future__ import annotations

import numpy as np
import pytest

from test_both_streamed_nesting import trajectory
from test_ranked_nesting_gpu import _trajectory

pytestmark = pytest.mark.gpu


def _checkpoint(root_path):
    """Every array of every domain's file of one checkpoint.

    Without the reflectivity held for the next history frame, which this
    synthetic fixture, unlike a forecast, does not set up for a tiled domain.
    """
    stamp = root_path.name.split("_", 2)[2]
    files = sorted(root_path.parent.glob(f"gpuwmrst_d*_{stamp}"))
    assert len(files) == 2, files
    arrays = {}
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            arrays.update({(path.name[:12], name): data[name].tobytes()
                           for name in data.files if not name.startswith(("__", "scratch/refl_10cm"))})
    return arrays


def _same(actual, reference):
    for gid in (1, 2):
        fields, words = actual["domains"][gid]["fields"], reference["domains"][gid]["fields"]
        assert not sorted(key for key in fields.keys() | words.keys() if fields.get(key) != words.get(key)), gid


@pytest.mark.parametrize("child_mp", [8, 6, 18])
def test_a_nest_of_another_scheme_feeds_back_the_same_words_in_tiles(monkeypatch, tmp_path, child_mp):
    whole = trajectory(monkeypatch, mode="resident", feedback=1, child_mp=child_mp,
                       checkpoint_dir=tmp_path / "whole")
    one_way = trajectory(monkeypatch, mode="resident", feedback=0, child_mp=child_mp)
    for name in ("state/qv", "state/qc", "state/qr", "state/nr", "state/ni"):
        assert whole["domains"][1]["fields"][name] != one_way["domains"][1]["fields"][name], name
    for mode in ("child", "both"):
        tiles = trajectory(monkeypatch, mode=mode, feedback=1, child_mp=child_mp,
                           checkpoint_dir=tmp_path / mode)
        _same(tiles, whole)
        assert tiles["cadence"] == whole["cadence"] and tiles["feedback"] == whole["feedback"] == 7
        for ours, theirs in zip(tiles["checkpoints"], whole["checkpoints"], strict=True):
            ours, theirs = _checkpoint(ours), _checkpoint(theirs)
            assert not sorted(key for key in ours.keys() | theirs.keys() if ours.get(key) != theirs.get(key))
    # Stopped after three of six steps and carried on, across the two ways.
    for mode, written in (("child", tiles), ("both", tiles), ("resident", tiles), ("both", whole)):
        resumed = trajectory(monkeypatch, mode=mode, feedback=1, child_mp=child_mp,
                             restart_from=written["checkpoints"][0])
        assert resumed["steps"] == 12
        _same(resumed, whole)


@pytest.mark.parametrize("child_mp", [8, 18])
def test_a_nest_of_another_scheme_feeds_back_the_same_words_on_two_cards(monkeypatch, child_mp):
    with monkeypatch.context() as arm:
        whole = _trajectory(arm, mode="resident", child_mp=child_mp)
    for mode in ("both", "nest"):
        with monkeypatch.context() as arm:
            cards = _trajectory(arm, mode=mode, child_mp=child_mp)
        _same(cards, whole)
        assert cards == whole
