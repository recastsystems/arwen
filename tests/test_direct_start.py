"""Static construction and source reads have independent inputs."""
from contextvars import ContextVar
from threading import Barrier, Event

import pytest

from gpuwm.ingest import preparation_workers as policy
from gpuwm.ingest.direct_start import geography_and_decode


def test_native_decoder_runs_during_geography_with_same_context(monkeypatch):
    monkeypatch.setattr(policy, "host_available_bytes", lambda: 8 * 1024**3)
    scope = ContextVar("scope", default="unset")
    scope.set("case")
    both = Barrier(2)

    def geography():
        both.wait(timeout=5)
        return "land"

    def decode(alongside):
        assert alongside and scope.get() == "case"
        both.wait(timeout=5)
        return "analysis"

    land, data, seconds = geography_and_decode(geography, decode, workers=2, cells=32)
    assert (land, data) == ("land", "analysis")
    assert seconds >= 0.


@pytest.mark.parametrize("workers,room,independent", [
    (1, 8 * 1024**3, True), (4, None, True), (2, 1000, True),
    (2, 16 * 1024**3, False)])
def test_unknown_headroom_and_ordered_inputs_keep_serial_order(monkeypatch, workers, room, independent):
    monkeypatch.setattr(policy, "host_available_bytes", lambda: room)
    order = []
    geography_and_decode(lambda: order.append("static"), lambda parallel: order.append(parallel),
                         workers=workers, cells=6000, independent=independent)
    assert order == ["static", False]


def test_static_refusal_joins_decode_before_scratch_removal(monkeypatch):
    monkeypatch.setattr(policy, "host_available_bytes", lambda: 8 * 1024**3)
    release, done = Event(), Event()

    def decode(_):
        assert release.wait(timeout=5)
        done.set()
        raise ValueError("later decode")

    def refuse():
        release.set()
        raise ValueError("geography")

    with pytest.raises(ValueError, match="geography"):
        geography_and_decode(refuse, decode, workers=2, cells=32)
    assert done.is_set()
