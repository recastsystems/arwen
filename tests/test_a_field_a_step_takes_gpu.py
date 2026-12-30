"""Which fields the lists of a suite leave behind, against what its step takes (tilestream.transfer_probe), on the card."""
import pytest

from test_a_field_a_step_takes import TAKES_THE_HEATING

pytestmark = pytest.mark.gpu
RATES = {"driver/rthratenlw", "driver/rthratensw"}


@pytest.fixture(autouse=True)
def forecast(monkeypatch):
    """The numerics of a forecast: the lists are for the fast mode, and this suite of tests sets the strict one."""
    from gpuwm import numerics

    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")


def _idle(name, **change):
    from tilestream import recorded_transfers, step_record, suite_gate

    cfg = suite_gate.suite_config(name)
    if change:
        from dataclasses import replace
        cfg = replace(cfg, **change)
    lists = recorded_transfers.Lists(step_record.record(cfg, say=lambda *_, **__: None))
    return {kind: set(fields) for kind, fields in lists.idle.items()}


@pytest.mark.parametrize("scheme", sorted(TAKES_THE_HEATING))
def test_a_scheme_that_takes_the_heating_gets_it_in_every_step(scheme):
    idle = _idle(f"pbl{scheme}", **({"shinhong_scu_mixing": True} if scheme == 11 else {}))
    # The UW scheme takes the longwave alone.
    assert not (RATES - ({"driver/rthratensw"} if scheme == 9 else set())) & set().union(*idle.values())


def test_a_suite_that_takes_no_heating_leaves_it_behind():
    assert RATES <= _idle("mynn-gsd41")["ordinary"]


def test_every_field_that_garbage_shows_as_read_is_seen_by_the_wire():
    import cupy as cp
    from gpuwm.core import streaming
    from tilestream import harness, step_record, suite_gate, transfer_probe

    cfg = suite_gate.suite_config("pbl16")
    small = step_record.as_settled(cfg, step_record.recording_config(cfg))
    with step_record.ordinary_steps(small):
        state = step_record.mixed_state(small)
        harness.run_steps(state, small, 3)
        probe = transfer_probe.Probe(state, small, streaming.streamed_store_inventory())
        deep = [k for k, a in probe.start.items() if a.ndim > 2 and cp.issubdtype(a.dtype, cp.floating)]
        read = {k for k in deep if probe.verdict((k,)) in ("read", "own")}
        taken = probe.taken(read)
        assert len(read) > 20 and set(taken) == read
        # And none of them is said to be replaced first.
        assert [k for k in read if transfer_probe.written_whole(k, taken[k])] == []
        assert set(probe.taken(RATES)) == RATES
        assert all(transfer_probe.written_whole(k, first) for k, first in probe.taken(transfer_probe.WRITTEN_WHOLE).items())
        assert not probe._differs(probe._run(()), probe.end) - probe.unstable


def test_eeps_in_windows_gives_the_words_of_the_whole_domain(monkeypatch, tmp_path):
    from tilestream import step_record, suite_gate

    monkeypatch.setenv(step_record.FOLDER_ENV, str(tmp_path))
    monkeypatch.setenv("GPUWM_TILES_KEPT", "allow")
    cfg = suite_gate.suite_config("pbl16")
    with suite_gate.through_the_door(cfg):
        step_record.save(step_record.record(cfg))
    row = suite_gate.run_forced("pbl16", nsteps=8)
    assert row["inventory"] == "RecordedInventory" and row["equal"], row["differing"]
