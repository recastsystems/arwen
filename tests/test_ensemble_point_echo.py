"""An ensemble member's point store holds the member's echo, so its point forecast can say "thunderstorm".

THE BREAKAGE THIS PREVENTS (science check, 23 Dec 2026): the frame of a member that lives on the card is cut from its
state, which carries no echo (the output callback has it apart), and neither ensemble route handed it on. A ten-member
run over Oklahoma had 22,829 stormy member hours and named none: "rain" where eight of ten members had a thunderstorm.
"""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm import live_columns

NZ, NY, NX = 3, 4, 5
START = datetime(2026, 12, 23)
ECHO = np.where(np.arange(NY * NX).reshape(NY, NX) % 7 == 0, 52.5, -35.0).astype(np.float32)


def _state_frame():
    return {name: np.ones((NZ, NY, NX), np.float32) for name in live_columns.SOUNDING_FIELDS}


def test_a_resident_members_column_frame_takes_the_echo_it_is_handed(monkeypatch):
    from gpuwm.io import wrfout
    monkeypatch.setattr(wrfout, "state_frame", lambda *a, **k: _state_frame())
    state = SimpleNamespace(existing_scratch=lambda name: None)
    assert "REFC" not in live_columns.sounding_frame(state=state)
    frame = live_columns.sounding_frame(state=state, extra={"REFC": ECHO[None]})
    np.testing.assert_array_equal(frame["REFC"], ECHO)
    # Another grid's plane is never taken for this one's.
    assert "REFC" not in live_columns.sounding_frame(state=state, extra={"REFC": ECHO[:-1]})


def test_a_frame_with_the_echo_volume_keeps_the_volume_alone():
    fields = {**_state_frame(), "REFL_10CM": np.broadcast_to(ECHO, (NZ, NY, NX))}
    frame = live_columns.sounding_frame(streamed_fields=fields, extra={"REFC": ECHO})
    assert "REFC" not in frame and frame["REFL_10CM"].shape == (NZ, NY, NX)


def test_the_branched_ensemble_hands_its_echo_to_the_member_store(tmp_path):
    from gpuwm.ensemble.mass_launcher import ThinCapture
    capture, taken = ThinCapture(tmp_path, {"member_id": 0}, None), []
    capture.columns = SimpleNamespace(submit=lambda **row: taken.append(row))
    capture._column_frame(state=None, metadata={}, valid_time=START, grid_id=1, member_id=3, refl=ECHO)
    assert taken[0]["member"] == "member-0003" and taken[0]["extra"] == {"REFC": ECHO}


class _HostArrays:
    """numpy under the names the collector asks its array module for, so its hand-over is checked without a card."""

    cuda = SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 0))
    asnumpy = staticmethod(np.asarray)

    def __getattr__(self, name):
        return getattr(np, name)


def _handed_over(root, *, streamed, xp, monkeypatch=None):
    """The planes the collector hands to the member's store: an hour with the echo volume, then one with only
    REFD_MAX (the lowest level's largest value since the last frame)."""
    from gpuwm.ensemble import batch_product_output as output
    from gpuwm.ensemble.batch_products import FieldProducts
    latitude = np.broadcast_to(np.linspace(35, 35.1, NY, dtype=np.float32)[:, None], (NY, NX)).copy()
    longitude = np.broadcast_to(np.linspace(-99, -98.9, NX, dtype=np.float32), (NY, NX)).copy()
    if monkeypatch is not None:     # no map is drawn here, so the native reducer is not asked for
        from gpuwm import rustwx
        monkeypatch.setattr(rustwx, "require_ensemble_diagnostic_reducer", lambda renderer=None: renderer)
    collector = output.HeadlineDiagnosticCollector(root, members=2, renderer=root / "renderer", start_time=START,
        requests=(FieldProducts("refl", "dBZ", (35,)),), available_bytes=1 << 27, render_products=("prob",),
        array_module=xp)
    if monkeypatch is not None:     # the two kernels this frame reaches, and the pack writer behind them
        def composite(groups, local, args):
            args[1][...] = args[0].max(axis=0)
        monkeypatch.setattr(collector, "_device_kernels", lambda device: (lambda *a: None, None, composite))
        monkeypatch.setattr(output.NativeDiagnosticSpool, "submit", lambda self, *a, **k: False)
    taken = []

    def submit(**row):
        taken.append({name: np.array(xp.asnumpy(plane)) for name, plane in (row["extra"] or {}).items()})

    collector.member_columns = SimpleNamespace(submit=submit)
    volume = np.full((NZ, NY, NX), -35.0, np.float32)
    volume[1] = ECHO
    window = np.full((NY, NX), 38.0, np.float32)
    for hour, (planes, echo) in enumerate((({}, volume), ({"REFD_MAX": window}, None))):
        if streamed:
            held = {**planes, **({} if echo is None else {"REFL_10CM": echo})}
            source = dict(state=None, streamed=SimpleNamespace(history_fields=lambda held=held: held), refl_field=None)
        else:
            held = {name: xp.asarray(value) for name, value in planes.items()}
            source = dict(state=SimpleNamespace(physics=SimpleNamespace(output_fields=lambda held=held: held)),
                          streamed=None, refl_field=None if echo is None else xp.asarray(echo))
        collector(metadata={"XLAT": latitude, "XLONG": longitude}, valid_time=START.replace(hour=hour), grid_id=1,
                  episode=0, member_id=0, **source)
    return taken


def _check(taken):
    np.testing.assert_array_equal(taken[0]["REFC"], ECHO)
    # The lowest level's hourly maximum is not a composite at the hour: it is never stored as one.
    assert "REFC" not in taken[1]


@pytest.mark.parametrize("streamed", (False, True))
def test_the_collector_hands_the_maps_own_echo_to_the_member_store(tmp_path, monkeypatch, streamed):
    _check(_handed_over(tmp_path, streamed=streamed, xp=_HostArrays(), monkeypatch=monkeypatch))


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("streamed", (False, True))
def test_the_same_on_a_card(tmp_path, streamed):
    import cupy as cp
    _check(_handed_over(tmp_path, streamed=streamed, xp=cp))

def test_member_writer_waits_for_only_the_selected_fields(tmp_path, monkeypatch):
    from gpuwm.io import wrfout, checkpoint_staging

    state = SimpleNamespace(mup=SimpleNamespace(__cuda_array_interface__={}), existing_scratch=lambda name: None)
    monkeypatch.setattr(wrfout, "_WRF_EXACT", False)
    source = {**_state_frame(), "UNUSED_VOLUME": np.zeros((NZ, NY, NX), np.float32)}
    monkeypatch.setattr(wrfout, "state_frame", lambda *a, **k: dict(source))
    expected = live_columns.sounding_frame(state=state, extra={"REFC": ECHO})
    monkeypatch.setattr(wrfout, "state_frame", lambda *a, **k: pytest.fail("whole frame downloaded"))
    monkeypatch.setattr(wrfout, "_device_state_frame", lambda *a, **k: dict(source))
    events = []

    class Stage:
        def stage(self, fields, owned_host):
            assert set(fields) == set(expected)
            events.append("queued")
            return {k: owned_host(fields[k]) for k in sorted(fields)}

        def wait(self):
            events.append("landed")

        def release(self):
            events.append("released")

    def record(self, member, domain, valid_time, frame):
        events.append("write")
        assert list(frame) == list(expected)
        for key, value in frame.items():
            assert value.tobytes() == expected[key].tobytes()

    monkeypatch.setattr(checkpoint_staging, "StagedSnapshot", Stage)
    monkeypatch.setattr(live_columns.MemberColumns, "_write", record)
    store = live_columns.MemberColumns(tmp_path, writer=lambda *a, **kw: [], say=lambda _: None)
    assert store.submit(member="member-0000", domain="d01", valid_time=START, state=state, extra={"REFC": ECHO})
    report = store.stop()
    assert not report["failed"]
    assert events == ["queued", "landed", "write", "released"]
