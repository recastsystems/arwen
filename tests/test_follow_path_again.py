"""``gpuwm downscale --follow target --follow-target path --follow-path FILE --follow-path-again``.

Whoever watches a run corrects the path while it goes on: the file is read again as each segment begins, what has begun
stays, and --carry-on takes the finished segments where they ran.  The model is the stand-in of test_downscale_carry_on.
"""
from __future__ import annotations

import argparse
import json

import pytest

from gpuwm import moving_downscale as moving
from test_downscale_carry_on import Chain, _words

AGAIN = "--follow-path-again"


@pytest.fixture
def chain(monkeypatch, tmp_path):
    monkeypatch.setenv("GPUWM_FETCH_LOCK_ROOT", str(tmp_path / "locks"))
    chain = Chain(tmp_path, monkeypatch)
    (chain.parent / "fixed.npz").write_text("parent")
    return chain.frames()


def _corrected_in(chain, monkeypatch, index, shift=6.0, write=None):
    """The path is written anew while segment ``index`` runs."""
    piece = chain.piece

    def run(args):
        if not args.dry_run and args.out.name == f"s{index:02d}":
            (write or (lambda: chain.track(shift)))()
        return piece(args)

    monkeypatch.setattr("gpuwm.downscale.downscale_main", run)


def _places(out):
    return [row["child_lattice_start"] for row in json.loads((out / "moving-child.json").read_text())["segments"]]


def _said(text):
    return [json.loads(line) for line in text.splitlines() if line.startswith('{"event": "path_read"')]


def test_without_the_option_the_record_has_no_word_of_it(chain, tmp_path, capsys):
    chain.call(tmp_path / "a")
    assert "path_again" not in (tmp_path / "a" / "moving-child.json").read_text()
    assert _said(capsys.readouterr().out) == []


def test_a_path_nobody_changes_gives_the_same_run(chain, tmp_path, capsys):
    chain.call(tmp_path / "a")
    chain.call(tmp_path / "b", AGAIN)
    assert _words(tmp_path / "a") == _words(tmp_path / "b")
    said = _said(capsys.readouterr().out)
    assert [(row["segment"], row["changed"]) for row in said] == [(1, False), (2, False), (3, False), (4, False)]
    assert [row["child_ij"] for row in said] == _places(tmp_path / "a")


def test_what_has_not_begun_goes_along_the_corrected_path(chain, tmp_path, monkeypatch, capsys):
    chain.call(tmp_path / "a")
    chain.track(6.0)
    chain.call(tmp_path / "all")
    chain.track()
    _corrected_in(chain, monkeypatch, 1)
    capsys.readouterr()
    chain.call(tmp_path / "b", AGAIN)
    first, shifted = _places(tmp_path / "a"), _places(tmp_path / "all")
    assert first[2:] != shifted[2:]
    assert _places(tmp_path / "b") == first[:2] + shifted[2:]
    assert [row["changed"] for row in _said(capsys.readouterr().out)] == [False, False, True, False]
    # The path it took is the one a further step inside this child follows
    track = (tmp_path / "b" / "target-track.csv").read_text()
    assert track == (tmp_path / "all" / "target-track.csv").read_text()


@pytest.mark.parametrize("segment,frame", [(2, 0), (2, 2), (3, 1)])
def test_a_corrected_chain_goes_on_where_it_went(chain, tmp_path, monkeypatch, segment, frame):
    _corrected_in(chain, monkeypatch, 1)
    chain.call(tmp_path / "through", AGAIN)
    chain.track()
    out = chain.stopped(tmp_path / "a", segment, frame, words=(AGAIN,))
    assert chain.call(out, AGAIN, "--carry-on") == 0
    assert chain.ran == list(range(segment, 4))
    assert _places(out) == _places(tmp_path / "through")
    assert {name: value for name, value in _words(out).items() if name.startswith("wrfout")} == {
        name: value for name, value in _words(tmp_path / "through").items() if name.startswith("wrfout")}


def test_without_the_option_a_corrected_chain_is_refused_as_before(chain, tmp_path, monkeypatch):
    _corrected_in(chain, monkeypatch, 0)
    out = chain.stopped(tmp_path / "a", 2, 1, words=(AGAIN,))
    chain.track()
    chain.refused(out, "is not the one planned now", "--carry-on")


@pytest.mark.parametrize("write", [
    lambda path: path.unlink(), lambda path: path.write_text("valid_time,lat,lon\n"), lambda path: path.write_text("nonsense")])
def test_a_file_that_cannot_be_read_leaves_the_path(chain, tmp_path, monkeypatch, capsys, write):
    chain.call(tmp_path / "a")
    _corrected_in(chain, monkeypatch, 1, write=lambda: write(chain.path))
    assert chain.call(tmp_path / "b", AGAIN) == 0
    assert _places(tmp_path / "b") == _places(tmp_path / "a")
    assert "could not be read again before segment 3" in capsys.readouterr().err


def test_only_a_path_is_read_again():
    with pytest.raises(ValueError, match="--follow-path-again is read by --follow-target path, not by low"):
        moving.refuse_unused_options(argparse.Namespace(follow="target", follow_target="low", follow_path_again=True))
    with pytest.raises(ValueError, match="--follow-path-again belongs to --follow target"):
        moving.refuse_unused_options(argparse.Namespace(follow="storm", follow_path_again=True))
