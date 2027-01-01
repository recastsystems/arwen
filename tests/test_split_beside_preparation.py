"""A split over several cards that only the running preparation keeps off its cards starts when that one has ended.

THE BREAKAGE: 910 x 728 x 49 over two cards of 16 GB was admitted before the download and refused 48 s later: the
preparation still had 3.9 GiB of the first card reserved for its next batch, and the advice asked for a third card.
"""
from types import SimpleNamespace

import pytest

from gpuwm import prepared_single_domain_forecast as forecast
from gpuwm.ingest import boundary_stream

GIB = 1 << 30
HEAD = {"head_sha256": "0" * 64, "basis": {}, "decision": {
    "producer_reserve_bytes": 4 * GIB, "host": {"producer_host_bytes": 10 * GIB}}}


@pytest.fixture
def run(tmp_path, monkeypatch):
    waited = []

    class Intervals:
        def __init__(self, root, *, head):
            assert root == tmp_path and head is HEAD

        def wait_sealed(self):
            waited.append(True)

    monkeypatch.setattr(boundary_stream, "StreamedIntervals", Intervals)
    asked = []

    def admit(need):
        def one(head, say):
            free = 15 * GIB - forecast._stream_producer_reserve(head)
            asked.append(free)
            say(f"card 0: {'ADMITTED' if need <= free else 'REFUSED'}")
            if need > free:
                raise forecast.DevicesCardsTooSmall("too small")
            return {"free": free}
        return one

    return SimpleNamespace(inputs=SimpleNamespace(stream_head=HEAD, prepared_root=tmp_path), admit=admit,
                           asked=asked, waited=waited)


def test_room_beside_the_preparation_starts_at_once(run, capsys):
    assert forecast._admit_split(run.admit(10 * GIB), run.inputs) == {"free": 11 * GIB}
    assert not run.waited and capsys.readouterr().out == "card 0: ADMITTED\n"


def test_a_split_that_fits_the_empty_cards_waits_for_the_preparation(run, capsys):
    assert forecast._admit_split(run.admit(14 * GIB), run.inputs) == {"free": 15 * GIB}
    assert run.waited == [True] and run.asked == [11 * GIB, 15 * GIB, 15 * GIB]
    said = capsys.readouterr().out
    assert "REFUSED" not in said and "once the preparation has ended" in said and said.endswith("card 0: ADMITTED\n")


@pytest.mark.parametrize("need, wait", [(16 * GIB, True), (14 * GIB, False)])
def test_what_the_empty_cards_do_not_hold_or_another_road_takes_is_refused_at_once(run, capsys, need, wait):
    with pytest.raises(forecast.DevicesCardsTooSmall):
        forecast._admit_split(run.admit(need), run.inputs, wait=wait)
    assert not run.waited and capsys.readouterr().out == "card 0: REFUSED\n"


def test_an_ended_preparation_reserves_nothing(run, monkeypatch):
    monkeypatch.setattr(boundary_stream, "prepared_tree_complete", lambda root: True)
    head = forecast._admission_head(run.inputs)
    assert forecast._stream_producer_reserve(head) == forecast._stream_host_producer_reserve(head) == 0
    assert forecast._stream_producer_reserve(HEAD) == 4 * GIB and head["head_sha256"] == HEAD["head_sha256"]
