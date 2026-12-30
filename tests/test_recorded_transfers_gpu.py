"""The proof on the card that a step did not write what its record says it does not write."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu


@pytest.fixture
def forecast(monkeypatch):
    """The numerics and the settings of a forecast, whatever the shell and the other tests have set."""
    import os

    from gpuwm import numerics

    for name in [name for name in os.environ if name.startswith(("ARWEN_PLUS", "GPUWM_FAST_DEFAULTS", "GPUWM_WRF_EXACT"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(numerics, "_mode", "fast")


def test_a_rate_that_stays_behind_while_zero_may_not_be_written():
    """Convection that starts late: the scheme puts new arrays in place of the zeros, and the store would miss them."""
    from types import SimpleNamespace

    from tilestream import recorded_transfers as rt

    shape, stream = (49, 60, 70), cp.cuda.get_current_stream()
    rates = SimpleNamespace(rtheta=cp.zeros(shape, cp.float32), rqv=cp.zeros(shape, cp.float32))
    tile = SimpleNamespace(physics=SimpleNamespace(cumulus_tendencies=rates))
    name = "driver/cumulus_tendencies/rtheta"
    row = {"carriers": {name: 40.0, "state/thp": 40.0}, "kinds": {"ordinary": {
        "unread": [], "untouched": [], "own": [], "unchanged": [name]}}}
    take = rt.RecordedInventory(lambda obj, names=None: {}, row)
    take.kind, take.zeros = "ordinary", frozenset(take.lists.rates)
    assert take.zeros == {name}
    take.after_step(tile, 0, stream)
    take.settle(wait=True)
    rates.rtheta = cp.zeros(shape, cp.float32)
    rates.rtheta[3, 4, 5] = 1e-6
    take.after_step(tile, 0, stream)
    with pytest.raises(rt.RecordError, match=name):
        take.settle(wait=True)


@pytest.mark.parametrize("lists", ["plain", "lists"])
@pytest.mark.parametrize("suite", ["midnight2", "midnight3"])
def test_a_run_across_midnight_in_tiles_gives_the_whole_domains_words(suite, lists, monkeypatch, tmp_path):
    """The daily means of tmn_update = 1 move on in the ninth of sixteen steps: Noah and RUC."""
    from tilestream import step_record, suite_gate

    monkeypatch.setenv(step_record.FOLDER_ENV, str(tmp_path))
    if lists == "plain":
        monkeypatch.setenv(step_record.OFF_ENV, "0")
    else:
        monkeypatch.delenv(step_record.OFF_ENV, raising=False)
        cfg = suite_gate.suite_config(suite)
        with suite_gate.through_the_door(cfg):
            row = step_record.record(cfg)
        assert "fields/tlag" in row["kinds"]["ordinary"]["untouched"]
        assert "fields/tlag" not in row["kinds"]["day"]["untouched"]
        step_record.save(row)
    out = suite_gate.run_forced(suite)
    assert out["equal"], out["differing"]
    assert (out["inventory"] == "RecordedInventory") == (lists == "lists")


@pytest.mark.parametrize("ratio", [3, 30])
def test_a_child_of_gpuwm_downscale_records_its_list(ratio, monkeypatch, tmp_path):
    """THE BREAKAGE THIS PREVENTS: such a child takes the vertical wind at its edges from its parent, the recording had none
    to give ("relax_w = true needs a w boundary table"), and at 100 m its edge zone was wider than the small domain: no
    child had a list, and each step moved every field."""
    from tilestream import packed_records, step_record

    for name, value in dict(GPUWM_FAST_DEFAULTS="1", GPUWM_NUMERICS="fast", GPUWM_OFFLINE="1").items():
        monkeypatch.setenv(name, value)
    before = step_record.held()
    try:
        parent = packed_records._wizard(tmp_path, "--root-dx", "3", "--source", "hrrr", "--cycle", "2026-06-01T12")[0]
        cfg = list(packed_records._children(parent))[[r for r, _ in packed_records.CHILDREN].index(ratio)]
        step_record.hold((None, ()))
        with packed_records._as("child", cfg):
            row = step_record.record(cfg, say=lambda *a, **k: None)
            assert row["forms"] == [step_record.form(cfg)] and row["forms"][0].startswith("child, ")
            assert set(row["kinds"]) == step_record.wanted_kinds(step_record.recording_config(cfg))
            assert row["kinds"]["ordinary"]["unread"] and row["kinds"]["ordinary"]["unchanged"]
    finally:
        step_record.hold(before)


@pytest.mark.parametrize("domain", ["main", "nest"])
def test_a_forecast_with_smoke_records_its_list(domain, monkeypatch, tmp_path):
    """THE BREAKAGE THIS PREVENTS: the edges of the small domain that is recorded carried no smoke ("this domain's lateral
    forcing carries no table for them"), so no forecast with smoke had a list, and each step moved every field."""
    import dataclasses

    from tilestream import packed_records, step_record

    for name, value in dict(GPUWM_FAST_DEFAULTS="1", GPUWM_NUMERICS="fast", GPUWM_OFFLINE="1").items():
        monkeypatch.setenv(name, value)
    before = step_record.held()
    try:
        cfg = packed_records._wizard(tmp_path, "--root-dx", "3", "--source", "hrrr", "--cycle", "2026-06-01T12")[0]
        cfg = dataclasses.replace(cfg, chem_sets="smoke", chem_sources="rave-3km,hrrr-native-smoke", chem_adv_opt=2, chem_mix6_off=True)
        if domain == "nest":
            cfg = dataclasses.replace(cfg, grid_id=2, specified=False, nested=True)
        row = step_record.record(cfg, say=lambda *a, **k: None)
        assert "state/chem_smoke" in row["carriers"] and set(row["kinds"]) == step_record.wanted_kinds(step_record.recording_config(cfg))
        # The wind carries the smoke in every step: it comes up, and it goes back.
        assert "state/chem_smoke" not in row["kinds"]["ordinary"]["unread"] + row["kinds"]["ordinary"]["unchanged"]
    finally:
        step_record.hold(before)


def test_a_recording_launches_the_steps_of_a_forecast(forecast, monkeypatch, tmp_path):
    """THE BREAKAGE THIS PREVENTS (30 Dec 2026): the small domain of a recording had no map factors and no clock at its
    edges.  It took the ordinary slow tendencies, small steps and edges, and every forecast that used the list the fused ones."""
    import dataclasses

    from gpuwm.ingest import lateral_outflow
    from tilestream import harness, step_record, suite_gate

    monkeypatch.setenv(step_record.FOLDER_ENV, str(tmp_path))
    cfg = suite_gate.suite_config("mp8")
    with suite_gate.through_the_door(cfg) as door:
        assert "ARWEN_PLUS_RK3_SLOW" in door["parts"]
        assert step_record.record(cfg)["ordinary"] == []
        small = step_record.recording_config(cfg)
        state = step_record.mixed_state(small)
        assert state.has_msf and state.rotational and lateral_outflow.active(state, small)
    with suite_gate.through_the_door(cfg), monkeypatch.context() as patch:      # the recording as it was
        patch.setattr(harness, "install_geography", lambda state, geo: None)
        assert "ARWEN_PLUS_RK3_SLOW: no map factors" in step_record.record(cfg)["ordinary"]
    flat = dataclasses.replace(cfg, map_proj=0)     # an idealized case has none either
    with suite_gate.through_the_door(flat):
        assert step_record.record(flat)["ordinary"] == []


def test_a_forecast_with_smoke_uses_its_list_and_gives_the_whole_domains_words(forecast, monkeypatch, tmp_path):
    """24 steps of 3 s with a new hour of the fires at the twelfth and rising plumes at the second and the twentieth."""
    from tilestream import step_record, suite_gate

    monkeypatch.setenv(step_record.FOLDER_ENV, str(tmp_path))
    monkeypatch.delenv(step_record.OFF_ENV, raising=False)
    cfg = suite_gate.suite_config("smoke")
    with suite_gate.through_the_door(cfg):
        row = step_record.record(cfg)
    assert {"plumes", "optics"} <= set(row["kinds"])
    step_record.save(row)
    out = suite_gate.run_forced("smoke", nsteps=24)
    assert out["equal"], out["differing"]
    assert out["inventory"] == "RecordedInventory"


def test_a_recording_goes_on_after_a_trial_that_the_rain_check_stops():
    """mp_physics = 11 as the wizard writes a forecast (nwp_diagnostics = 1): fields/tke_pbl laid waste stops the step."""
    import dataclasses

    from gpuwm.core import streaming
    from tilestream import harness, step_record as sr, suite_gate, transfer_probe

    cfg = sr.recording_config(dataclasses.replace(suite_gate.suite_config("mp11"), nwp_diagnostics=1))
    state = sr.mixed_state(cfg)
    harness.run_steps(state, cfg, 2)
    probe = transfer_probe.Probe(state, cfg, streaming.streamed_store_inventory())
    assert probe.verdict(("fields/tke_pbl",)) == "read"
    assert "RAINNC" in probe.refusals["fields/tke_pbl"]
    # The step without waste gives its own words again: the stop left nothing behind.
    assert probe._differs(probe._run(()), probe.end) <= probe.unstable
    assert probe.verdict(("fields/tke_pbl",)) == "read" and "RAINNC" in probe.refusals["fields/tke_pbl"]
