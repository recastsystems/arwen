"""Short copy lists made from recorded steps: which fields wait, which travel, and what refuses."""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from tilestream import recorded_transfers as rt
from tilestream import step_record as sr


def _cfg(**more):
    return RunConfig(**{**dict(nx=96, ny=80, nz=10, dx=3000.0, dy=3000.0, ztop=16000.0, dt=20.0,
                               run_seconds=0.0, moist=True, mp_physics=8, ra_physics=4, specified=True,
                               radt_minutes=2.0, haildt=0.0), **more})


ROW = {
    "carriers": {"state/thp": 40.0, "state/qg": 40.0, "state/p": 40.0, "diag/cldfra": 40.0,
                 "driver/rthratenlw": 40.0, "fields/exch_h": 40.0, "fields/xland": 4.0,
                 "driver/cumulus_tendencies/rtheta": 40.0},
    "kinds": {
        "ordinary": {"unread": ["state/p", "fields/exch_h"], "untouched": ["diag/cldfra", "state/qg"], "own": [],
                     "unchanged": ["diag/cldfra", "driver/rthratenlw", "state/qg", "fields/xland",
                                   "driver/cumulus_tendencies/rtheta"]},
        "radiation": {"unread": ["state/p", "fields/exch_h", "diag/cldfra", "driver/rthratenlw"], "untouched": [],
                      "own": [], "unchanged": ["state/qg", "fields/xland", "driver/cumulus_tendencies/rtheta"]},
    },
}


def _run(calls=None, **driver):
    physics = SimpleNamespace(**{**dict(eclipse=None, carriers_need_producer_refresh=False, radt_minutes=2.0,
                                        cudt_minutes=0.0, radiation_due_override=None, cumulus_due_override=None,
                                        surface_pbl_due_override=None, force_radiation_next_step=False,
                                        call_counts=dict(calls or {"radiation": 1, "cumulus": 0})), **driver})
    store = {"driver/cumulus_tendencies/rtheta": np.zeros((2, 3), np.float32)}
    return SimpleNamespace(tiles=[SimpleNamespace(physics=physics, domain_start_offset=0.0)], pre_step_hook=None,
                           store=store)


def _swept(take, run, step, publish=True, **more):
    clock = {"elapsed_seconds": 20.0 * (step - 1), "domain_start_offset": 0.0,
             "call_counts": {"radiation": 1, "cumulus": 0}}
    with take.sweep(run, _cfg(), None, clock, publish_ephemeral=publish, **more):
        return take.kind, take.inputs, take.outputs


def _ready():
    take = rt.RecordedInventory(lambda obj, names=None: {}, ROW)
    run = _run()
    for step in (1, 2):
        assert _swept(take, run, step) == (None, frozenset(), frozenset())
    return take, run


def test_the_first_steps_and_an_unrecorded_kind_move_every_field():
    take, run = _ready()
    assert _swept(take, run, 3)[0] == "ordinary"
    assert _swept(take, run, 4, refl_due=True) == (None, frozenset(), frozenset())


def test_what_goes_up_and_what_comes_down():
    take, run = _ready()
    _, up, down = _swept(take, run, 3)
    assert up == {"state/p", "fields/exch_h", "diag/cldfra", "driver/cumulus_tendencies/rtheta"}
    # Published: only what the step does not write stays, and never a forecast variable, a field that no recorded step
    # was seen to write, or one that only kept its values (rthratenlw).
    assert down == {"diag/cldfra", "driver/cumulus_tendencies/rtheta"}
    _, _, waiting = _swept(take, run, 4, publish=False)
    assert waiting - down == {"state/p", "fields/exch_h"}


def test_fields_that_wait_must_be_replaced_by_the_next_step():
    take, run = _ready()
    _swept(take, run, 3, publish=False)
    assert take.behind == {"state/p", "fields/exch_h"}
    _swept(take, run, 4)
    assert not take.behind
    _swept(take, run, 5, publish=False)
    with pytest.raises(rt.RecordError, match="left fields on the card"):
        _swept(take, run, 6, refl_due=True)


def test_a_domain_that_trades_with_a_nest_brings_its_state_home():
    take, run = _ready()
    take.traded = True
    _swept(take, run, 3, publish=False)
    assert take.behind == {"fields/exch_h"}


def _stream(behind=()):
    """The seam between a state and its streamed run, without a card."""
    return SimpleNamespace(_streamed_domain=SimpleNamespace(
        inventory_fn=SimpleNamespace(behind=frozenset(behind))))


def test_the_store_that_nests_read_refuses_a_waiting_field():
    from gpuwm.core import streaming

    state = _stream({"fields/exch_h"})
    setattr(state, streaming._STORE_ATTR, {"state/thp": 1, "fields/exch_h": 2})
    store = streaming.domain_store(state)
    assert store.get("state/thp") == 1
    with pytest.raises(rt.RecordError, match="fields/exch_h"):
        store.get("fields/exch_h")


def test_the_home_on_the_card_is_chosen_from_the_record(monkeypatch):
    from tilestream import card_home

    monkeypatch.setattr(sr, "find", lambda cfg: (ROW, ""))
    up, down = card_home.moves(_cfg())
    assert up == {"state/p", "fields/exch_h", "diag/cldfra", "driver/cumulus_tendencies/rtheta"}
    # What every step replaces and what this one does not write.
    assert down == {"state/p", "fields/exch_h", "diag/cldfra", "driver/cumulus_tendencies/rtheta"}
    monkeypatch.setattr(sr, "find", lambda cfg: (None, "none"))
    assert card_home.moves(_cfg()) == (frozenset(), frozenset())


def test_an_override_leaves_only_what_every_step_replaces():
    take, run = _ready()
    run.tiles[0].physics.radiation_due_override = True
    kind, up, down = _swept(take, run, 3, publish=False)
    assert kind == "radiation" and "driver/rthratenlw" in up
    assert "driver/rthratenlw" not in down and {"state/p", "fields/exch_h"} <= down


def test_a_rate_that_is_not_zero_travels():
    take, run = _ready()
    run.store["driver/cumulus_tendencies/rtheta"][1, 1] = 1e-9
    _, up, _ = _swept(take, run, 3)
    assert "driver/cumulus_tendencies/rtheta" not in up


def test_a_reader_of_a_waiting_field_is_named():
    store = rt.StaleStore({"state/p": 1, "state/thp": 2}, frozenset({"state/p"}))
    assert store["state/thp"] == 2 and store.get("state/none", 5) == 5
    for read in (lambda: store["state/p"], lambda: store.get("state/p")):
        with pytest.raises(rt.RecordError, match="state/p is read between two steps"):
            read()


def test_a_scheme_that_ran_out_of_turn_is_named():
    take, run = _ready()
    clock = {"elapsed_seconds": 40.0, "domain_start_offset": 0.0, "call_counts": {"radiation": 0, "cumulus": 0}}
    with pytest.raises(rt.RecordError, match="radiation ran"):
        with take.sweep(run, _cfg(), None, clock):
            take.select_transfers("scatter", run.tiles[0], {}, {}, None)


def test_a_field_that_shares_memory_with_a_travelling_one_is_not_filled():
    take, _ = _ready()
    ptr = lambda p, n: SimpleNamespace(data=SimpleNamespace(ptr=p), nbytes=n, dtype=np.dtype(np.float32))
    take.zeros, take.inputs = frozenset(), frozenset({"a", "b", "c"})
    rows = take._left_behind({"a": ptr(0, 40), "b": ptr(100, 40), "c": ptr(200, 40), "x": ptr(120, 100)})
    assert [r[0] for r in rows] == ["a"]


def test_a_record_serves_only_its_suite_its_switches_and_its_program(tmp_path, monkeypatch):
    monkeypatch.setenv(sr.FOLDER_ENV, str(tmp_path))
    monkeypatch.setattr(sr, "program", lambda: "one")
    cfg = _cfg()
    key = sr.suite_key(cfg)
    sr.save({"schema": sr.SCHEMA, "suite": key, "key": sr._digest(key), "program": "one",
             "forms": [sr.form(cfg)], "kinds": dict.fromkeys(sr.wanted_kinds(cfg), {})})
    # Size, time step and cadence do not change which code runs; a switch does.
    assert sr.find(dataclasses.replace(cfg, nx=700, dt=5.0, radt_minutes=10.0))[0]
    assert sr.find(dataclasses.replace(cfg, mp_physics=6))[0] is None
    assert sr.find(dataclasses.replace(cfg, sf_sfclay_physics=1))[0] is None
    # A variable the engine reads belongs to the suite; any other does not.
    monkeypatch.setenv("GPUWM_COLUMNS", "off")
    assert sr.find(cfg)[0]
    monkeypatch.setenv("GPUWM_MULTIRATE_PHYSICS", "1")
    assert sr.find(cfg)[0] is None
    monkeypatch.delenv("GPUWM_MULTIRATE_PHYSICS")
    monkeypatch.setattr(sr, "program", lambda: "two")
    row, why = sr.find(cfg)
    assert row is None and "another version" in why


def test_a_missing_record_is_made_only_when_the_run_is_long_enough_to_gain():
    gb = 1e9
    assert sr.pays(1440, 6 * gb)          # 6 hours at 3 km, 700x630
    assert not sr.pays(60, 6 * gb)
    assert not sr.pays(1440, 0.5 * gb)
    assert sr.pays(330, 9 * gb)           # one hour of a tree whose nest and parent hold 9 GB


def _tiled(nbuffers=2):
    from gpuwm.core.streaming import StreamingDecision
    return StreamingDecision(stream=True, reason="", store="host", write_mode="ring", nbuffers=nbuffers, ntiles=4,
                          detail={"host_claim_bytes": int(3e9)})


def test_the_savings_of_a_nest_and_its_parent_are_added_up(monkeypatch):
    """THE BREAKAGE: a nest and its parent moved every field, 401 ms a step against 35, because neither alone was long
    enough for a recording."""
    monkeypatch.setattr(sr, "known", lambda cfg: (None, None))
    monkeypatch.setattr("gpuwm.core.streaming.host_duplex_enabled", lambda cfg, decision: True)
    root = SimpleNamespace(grid_id=1, run=_cfg(dt=15.0, run_seconds=3600.0))
    nest = SimpleNamespace(grid_id=2, run=_cfg(dt=5.0, run_seconds=3600.0, grid_id=2, specified=False, nested=True))
    decisions = {1: _tiled(), 2: _tiled()}
    assert not sr.missing([root], decisions, seconds=80.0) and not sr.missing([nest], decisions, seconds=80.0)
    assert sr.missing([root, nest], decisions, seconds=80.0) == [root.run]      # 240 and 720 steps, one record
    other = SimpleNamespace(grid_id=2, run=dataclasses.replace(nest.run, mp_physics=6))
    assert not sr.missing([root, other], decisions, seconds=80.0)
    # Two suites, two recordings: first the one that saves most.
    assert sr.missing([root, other], decisions, seconds=20.0) == [other.run, root.run]
    assert not sr.missing([root, nest], {}, seconds=1.0)


def test_a_run_that_makes_no_record_says_why(monkeypatch):
    monkeypatch.setattr("gpuwm.core.streaming.host_duplex_enabled", lambda cfg, decision: True)
    short = _cfg(dt=15.0, run_seconds=900.0)
    assert "60 steps is too short to record one" in sr.why_not(short, _tiled(), 3e9)
    assert sr.why_not(dataclasses.replace(short, run_seconds=86400.0), _tiled(), 3e9) is None
    monkeypatch.setenv(sr.OFF_ENV, "0")
    assert sr.OFF_ENV in sr.why_not(short, _tiled(), 3e9)


def test_the_kinds_of_a_step_follow_the_engines_own_clocks():
    cfg = _cfg(cu_physics=1, bldt=1.0)
    due = lambda n, **k: sr.kind(sr.due_schemes(cfg, 20.0 * (n - 1), 0.0, 2.0, 5.0 / 3.0, **k))
    assert due(1) == "cumulus+pbl+radiation"
    assert due(2) == "ordinary" and due(3) == "pbl" and due(5) == "cumulus" and due(7) == "radiation"
    assert due(2, refl=True) == "refl"
    assert due(2, overrides={"radiation_due_override": True}) == "radiation"


def test_the_step_that_closes_a_day_is_a_kind_of_its_own():
    from datetime import datetime
    began = datetime(2023, 7, 14, 23, 50)
    due = lambda cfg, n, **k: sr.kind(sr.due_schemes(cfg, 20.0 * (n - 1), 0.0, 2.0, 0.0, began=began, **k))
    on, off = _cfg(tmn_update=1), _cfg()
    assert [n for n in range(2, 4400) if "day" in due(on, n)] == [31, 31 + 4320]
    assert not any("day" in due(off, n) for n in range(2, 60))
    assert "day" in sr.wanted_kinds(on) and "day" not in sr.wanted_kinds(off)


def test_a_step_that_lets_the_plumes_of_the_fires_rise_anew_is_a_kind_of_its_own():
    """Once in plumerisefire_frq minutes: such a step writes the heights that all others only read."""
    from gpuwm.chem_table import load
    cfg = _cfg(mp_physics=28, chem_sets="smoke", chem_sources="rave-3km,hrrr-native-smoke", chem_adv_opt=2, plumerisefire_frq=10)
    due = lambda n: sr.due_schemes(cfg, 20.0 * (n - 1), 0.0, 2.0, 0.0, chem=load(cfg))
    assert [n for n in range(1, 95) if "plumes" in due(n)] == [2, 30, 60, 90]
    assert not any("plumes" in sr.due_schemes(cfg, 20.0 * (n - 1), 0.0, 2.0, 0.0) for n in range(1, 95))
    assert "plumes" in sr.wanted_kinds(cfg) and "plumes" not in sr.wanted_kinds(_cfg())
    # Radiation and the optics of the smoke often share their steps, but not always: the recording has one of each alone.
    small = sr.recording_config(_cfg(mp_physics=28, chem_sets="smoke", chem_sources="rave-3km,hrrr-native-smoke", chem_adv_opt=2,
                                     ra_call_offset=-1, ra_lw_physics=4, ra_sw_physics=4))
    steps = [sr.due_schemes(small, small.dt * (n - 1), 0.0, small.radt_minutes, 0.0, chem=load(small)) for n in range(3, 61)]
    assert {"radiation"} in steps and {"optics"} in steps
    # The recording sees one within its first steps, and steps without one.
    smoke = dict(mp_physics=28, chem_sets="smoke", chem_sources="rave-3km,hrrr-native-smoke", chem_adv_opt=2, hailcast_opt=1,
                 haildt=60.0, nwp_diagnostics=1)
    for dt in (0.5, 2.0, 3.0, 4.0, 20.0, 72.0):
        small = sr.recording_config(_cfg(**smoke, dt=dt))
        assert "hail" in sr.wanted_kinds(small)
        found = [n for n in range(3, int(4 * 60 * small.plumerisefire_frq / dt) + 1)
                 if sr.due_schemes(small, dt * (n - 1), 0.0, small.radt_minutes, 0.0, chem=load(small)) == {"plumes"}]
        assert found, dt


def test_the_fires_of_a_recording_come_from_no_file():
    from datetime import datetime, timezone

    from gpuwm.chem_table import load
    from gpuwm.core.chem_fire import trailing_window
    cfg = _cfg(mp_physics=28, chem_sets="smoke", chem_sources="rave-3km,hrrr-native-smoke", chem_adv_opt=2)
    fires = sr.Fires(load(cfg), cfg, datetime(2011, 4, 27, 20, tzinfo=timezone.utc))
    hours = trailing_window(fires.reference_time, fires.available_hours("rave-3km", "PM25"), 3600.0)
    # A run asks them for what it asks the hours of a source for.
    from gpuwm.chem_emission_frames import EmissionFrames
    assert {name for name in vars(EmissionFrames) if not name.startswith("_")} - {"hour"} <= set(dir(fires))
    assert len(hours) == 24
    one, other = (fires.at("rave-3km", "PM25", hour) for hour in hours[:2])
    assert one.shape == (cfg.ny, cfg.nx) and 0.2 < (one > 0).mean() < 0.5 and (one != other).any()


def test_the_host_and_the_kernel_agree_on_which_step_closes_a_day():
    """``tmn_day`` of tmn_update.cu in the same binary32 operations, over steps of all lengths and all days."""
    from datetime import datetime, timedelta

    from gpuwm.core.tmn_update import _julian, day_ends
    f = np.float32
    rng = np.random.default_rng(1)
    for _ in range(4000):
        dt = float(rng.choice([1.0, 3.0, 6.0, 15.75, 20.0, 60.0, 120.0]))
        midnight = datetime(2024, 1, 1) + timedelta(days=int(rng.integers(1, 366)))
        elapsed = float(np.round(rng.uniform(-2.0, 2.0) * dt, 2))
        julian = _julian(midnight + timedelta(seconds=elapsed))
        day = f(int(np.trunc(float(julian) + 0.5)))
        kernel = abs(f(f(f(julian - day) * f(24)) * f(3600))) <= f(f(dt) / f(2))
        assert day_ends(midnight, elapsed, dt) == bool(kernel), (dt, midnight, elapsed)


def test_a_field_that_no_recorded_step_touched_travels():
    """The daily means were left behind because no recorded step read them, until the step at midnight did."""
    size = 600.0
    row = {**ROW, "carriers": {**ROW["carriers"], "fields/tlag": size}, "kinds": {
        name: {**v, "untouched": [*v["untouched"], "fields/tlag"], "unchanged": [*v["unchanged"], "fields/tlag"]}
        for name, v in ROW["kinds"].items()}}
    lists = rt.Lists(row)
    for name in ("ordinary", "radiation"):
        assert all("fields/tlag" not in part for part in lists.of(name)), name
    # With the step that touches them on record they stay behind in the others.
    row["kinds"]["day"] = {**row["kinds"]["ordinary"], "untouched": ["diag/cldfra"],
                           "unchanged": [k for k in row["kinds"]["ordinary"]["unchanged"] if k != "fields/tlag"]}
    lists = rt.Lists(row)
    assert "fields/tlag" in lists.of("ordinary")[1] and "fields/tlag" in lists.of("radiation")[1]
    for name in ("day", "day+radiation"):
        assert all("fields/tlag" not in part for part in lists.of(name)), name


def test_what_a_step_writes_outside_the_record_travels_whatever_the_record_says():
    """The sea temperature update writes the soil under new ice; the list had no say in it and might leave it behind."""
    row = {**ROW, "carriers": {**ROW["carriers"], "fields/tslb": 16.0}, "kinds": {
        "ordinary": {**ROW["kinds"]["ordinary"], "untouched": [*ROW["kinds"]["ordinary"]["untouched"], "fields/tslb"],
                     "unchanged": [*ROW["kinds"]["ordinary"]["unchanged"], "fields/tslb"]},
        "radiation": {**ROW["kinds"]["radiation"], "unread": [*ROW["kinds"]["radiation"]["unread"], "fields/tslb"]}}}
    without, given = rt.Lists(row), rt.Lists(row, frozenset({"fields/tslb"}))
    assert "fields/tslb" in without.of("ordinary")[1] and "fields/tslb" in without.of("radiation")[0]
    for name in ("ordinary", "radiation"):
        assert all("fields/tslb" not in part for part in given.of(name)), name
        assert [part - {"fields/tslb"} for part in without.of(name)] == list(given.of(name)), name


def test_a_rate_that_a_scheme_gives_travels_also_when_the_recording_saw_it_zero():
    """The recording had no cumulus cloud with snow; the run's first one would have written the rate without a word."""
    names = ("cumulus_tendencies/rqs", "cumulus_tendencies/ru", "cumulus_tendencies/extra_scalars/ni", "pbl_tendencies/rqi")
    keys = {f"driver/{name}": 196.0 for name in names}
    driver = SimpleNamespace(cumulus_tendencies=SimpleNamespace(handed=frozenset({"rtheta", "rqs"})),
                             pbl_tendencies=SimpleNamespace(handed=frozenset({"rqi"})))
    handed = sr.handed_rates(driver, {**ROW["carriers"], **keys})
    assert handed & set(keys) == {"driver/cumulus_tendencies/rqs", "driver/cumulus_tendencies/extra_scalars/ni"}
    row = {**ROW, "carriers": {**ROW["carriers"], **keys}, "handed": sorted(handed), "kinds": {
        name: {**v, "unchanged": [*v["unchanged"], *keys]} for name, v in ROW["kinds"].items()}}
    lists = rt.Lists(row)
    assert set(keys) & lists.rates == set(keys) - handed
    # A scheme that says nothing of what it gives may give any of them.
    quiet = SimpleNamespace(cumulus_tendencies=SimpleNamespace(), pbl_tendencies=None)
    assert sr.handed_rates(quiet, keys, cumulus=True) == {k for k in keys if "/cumulus_" in k}
    assert not sr.handed_rates(quiet, {"driver/cumulus_tendencies/rqs": 196.0})
    for name in ("ordinary", "radiation"):
        assert not any(handed & part for part in lists.of(name)), name


def test_a_lightning_call_with_a_cadence_is_a_kind_of_its_own():
    held, every = _cfg(lightning_option=1, lightning_dt=100.0), _cfg(lightning_option=1)
    assert "lightning" in sr.wanted_kinds(held) and "lightning" not in sr.wanted_kinds(every)
    due = lambda n, flashes: "lightning" in sr.due_schemes(held, 20.0 * (n - 1), 0.0, 0.0, 0.0, flashes=flashes)
    from gpuwm.core.lightning import next_activation
    clock, at = 0.0, []
    for n in range(1, 21):
        if due(n, clock):
            at.append(n)
            clock = next_activation(clock, 20.0 * (n - 1), 20.0, 100.0)
    assert at == [1, 5, 10, 15, 20]        # WRF counts the end of a step to it
    # A run whose clock of the flashes is not known takes no list for the step.
    tile = SimpleNamespace(physics=SimpleNamespace(radt_minutes=0.0, cudt_minutes=0.0))
    assert sr.kind_now(held, tile, {"elapsed_seconds": 40.0}) is None
    assert sr.kind_now(every, tile, {"elapsed_seconds": 40.0}) is not None


def test_a_point_that_follows_the_air_reads_a_field_the_step_leaves_alone():
    lists = rt.Lists(ROW)
    assert "diag/cldfra" in lists.of("ordinary")[1]
    lists.also_read({"cldfra", "p"})
    replaced, idle = lists.of("ordinary")
    assert "diag/cldfra" not in idle and "state/p" in replaced    # the step makes p before the points read it
    lists.also_read(())
    assert "diag/cldfra" in lists.of("ordinary")[1]


def test_where_turbines_and_points_are_is_no_part_of_the_suite():
    key = lambda **k: sr._digest(sr.suite_key(_cfg(**k)))
    farm = dict(wind_farm_scheme="fitch")
    assert key(**farm, wind_farm_table="/a/one.json") == key(**farm, wind_farm_table="/b/two.json") != key()
    assert key(**farm, wind_farm_table="/a/one.json") != key(**farm, wind_farm_table="/a/windturbines-ij.txt", windfarm_ij=1)
    assert key(traj_opt=1, dm_has_traj=True, num_traj=40, trajectory_input="/a/points") == key()
    assert key(lightning_option=1) == key(lightning_option=1, lightning_dt=10.0) != key(lightning_option=1, lightning_dt=100.0)


def test_a_quiet_step_ends_before_no_file_checkpoint_or_end():
    from gpuwm.core.clock import DomainClock, DomainTicks

    spec = DomainTicks(grid_id=1, parent_id=0, parent_time_step_ratio=1, step_ticks=1, dt_fp32=np.float32(1),
                       history_ticks=4, restart_ticks=6, radt_ticks=None, stepra=None, cudt_ticks=None, stepcu=None,
                       bldt_ticks=None, stepbl=None)
    clock = DomainClock(spec, 1, 11)
    quiet = []
    for _ in range(11):
        quiet.append(clock.step_ends_quietly())
        clock.ticks += 1
    assert [n + 1 for n, q in enumerate(quiet) if not q] == [4, 6, 8, 11]


def test_a_field_of_one_value_per_column_goes_up():
    sets = {"unread": ["t2"], "untouched": ["lake_latitude", "tke"], "own": [], "unchanged": ["lake_latitude", "tke"]}
    other = {"unread": [], "untouched": [], "own": [], "unchanged": []}
    lists = rt.Lists({"carriers": {"t2": 4.0, "lake_latitude": 4.0, "tke": 196.0},
                      "kinds": {"ordinary": sets, "radiation": other}})
    assert lists.of("ordinary") == (set(), {"tke"})


def test_the_proof_uses_the_numbers_that_a_run_puts_there():
    from tilestream import transfer_probe
    assert [byte * 0x01010101 for byte in rt._FILLS] == [transfer_probe.HUGE[2], transfer_probe.HUGE[3]]


def test_a_step_of_two_schemes_leaves_only_what_both_allow():
    row = {"carriers": {k: 40.0 for k in "abcde"}, "kinds": {
        "ordinary": {"unread": ["a"], "untouched": ["b", "c", "e"], "own": [], "unchanged": ["b", "c", "e"]},
        "radiation": {"unread": ["a", "b"], "untouched": ["c", "e"], "own": [], "unchanged": ["c", "e"]},
        "cumulus": {"unread": ["a", "c"], "untouched": ["e"], "own": [], "unchanged": ["b", "e"]}}}
    lists = rt.Lists(row)
    # b is replaced by radiation but read by cumulus; no recorded step touches e, so it travels.
    assert lists.of("cumulus+radiation") == ({"a", "c"}, frozenset())
    assert lists.of("radiation")[0] == {"a", "b"}
    assert lists.knows("cumulus+radiation") and not lists.knows("cumulus+hail")


def test_a_flat_field_always_comes_back():
    # The recorded ordinary step brought no rain and no new extreme; the next one may.
    row = {"carriers": {"fields/rainbl": 4.0, "scratch/w_dn_max": 4.0, "driver/cumulus_tendencies/rqv": 196.0},
           "kinds": {name: {"unread": [], "untouched": still[2:], "own": ["scratch/w_dn_max"], "unchanged": still}
                     for name, still in (("ordinary", ["fields/rainbl", "scratch/w_dn_max",
                                                       "driver/cumulus_tendencies/rqv"]), ("cumulus", []))}}
    lists = rt.Lists(row)
    assert lists.of("ordinary")[1] == {"driver/cumulus_tendencies/rqv"}


def test_where_files_lie_is_no_switch_and_a_missing_record_says_what_differs(monkeypatch, tmp_path):
    monkeypatch.setenv(sr.FOLDER_ENV, str(tmp_path))
    for name in [n for n in __import__("os").environ if n.startswith("GPUWM_") and n != sr.FOLDER_ENV]:
        monkeypatch.delenv(name)
    held = sr.suite_key(_cfg())
    sr.save({"schema": sr.SCHEMA, "suite": held, "key": sr._digest(held), "program": sr.program(),
             "forms": [sr.form(_cfg())], "kinds": dict.fromkeys(sr.wanted_kinds(_cfg()), {})})
    for name, value in (("GPUWM_RESTART_COMPRESS", "0"), ("GPUWM_P3_BRIDGE", "/x"), ("GPUWM_RCON_TABLE_ROOT", "/x")):
        monkeypatch.setenv(name, value)
    assert sr.find(_cfg())[0]
    monkeypatch.setenv("GPUWM_NOAH_RAIN_LIMIT", "1")
    row, why = sr.find(_cfg(cu_physics=1))
    assert row is None
    assert "switches.cu_physics is 1 here" in why and "GPUWM_NOAH_RAIN_LIMIT is 1 here and None there" in why


def test_a_domain_is_recorded_before_its_windows_are_planned(monkeypatch, capsys):
    from gpuwm.core import streaming

    made = []
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.delenv(sr.OFF_ENV, raising=False)
    monkeypatch.setattr(sr, "find", lambda cfg: (None, "none"))
    monkeypatch.setattr(sr, "make", lambda cfg, limit=None: made.append(cfg) or (ROW, None))
    decision = streaming.StreamingDecision(stream=True, reason="", store="host", write_mode="ring", nbuffers=2,
                                           ntiles=4, detail={"host_claim_bytes": 8 << 30})
    cfg = _cfg(mp_physics=10, run_seconds=86400.0)

    def ask(cfg, decision=decision):
        return streaming.record_before_the_plan([SimpleNamespace(run=cfg, grid_id=1)], {1: decision})

    assert ask(cfg) and made == [cfg]
    for count in (1, 3):  # the planner takes a third buffer where the card has the room
        assert ask(cfg, dataclasses.replace(decision, nbuffers=count)) and made.pop() == cfg
    # A nest too, before the domains lie on the card.
    nest = _cfg(mp_physics=10, nested=True, run_seconds=86400.0)
    assert ask(nest) and made.pop() == nest
    # A short run, a domain that stays whole, a switch that says no, and a record that is there.
    assert not ask(_cfg(mp_physics=10, run_seconds=600.0))
    assert not ask(cfg, dataclasses.replace(decision, stream=False))
    monkeypatch.setattr(sr, "find", lambda cfg: (ROW, None))
    assert not ask(cfg)
    monkeypatch.setattr(sr, "find", lambda cfg: (None, "none"))
    monkeypatch.setenv(sr.OFF_ENV, "0")
    assert not ask(cfg) and made == [cfg]
    # A recording that fails is told, and the plan stands.
    monkeypatch.delenv(sr.OFF_ENV)
    monkeypatch.setattr(sr, "make", lambda cfg, limit=None: (None, "the recording failed"))
    assert not ask(cfg) and "the recording failed" in capsys.readouterr().err


@pytest.mark.parametrize("door", ["runtime", "prepared_domain_tree_forecast", "prepared_single_domain_forecast"])
def test_every_door_records_before_a_domain_lies_on_the_card(door):
    # THE BREAKAGE: `gpuwm go` with one domain recorded beside its own run, where a small card has no room for it.
    import importlib
    import inspect

    text = inspect.getsource(importlib.import_module(f"gpuwm.{door}"))
    asked = text.index(".record_before_the_plan(")
    assert asked < text.index("steppers_for_tree(", asked)


def test_a_field_of_one_value_per_column_travels_even_where_a_step_replaced_it():
    row = {"carriers": {**ROW["carriers"], "scratch/sv_max_gust10": 4.0},
           "kinds": {k: {**v, "unread": [*v["unread"], "scratch/sv_max_gust10"]} for k, v in ROW["kinds"].items()}}
    lists = rt.Lists(row)
    for name in ("ordinary", "radiation"):
        assert not any("scratch/sv_max_gust10" in part for part in lists.of(name))
    assert "scratch/sv_max_gust10" not in lists.always_replaced
    assert not any("scratch/sv_max_gust10" in part for part in lists.moves())


@pytest.mark.parametrize("scheme, held", [(1, True), (10, True), (11, True), (99, True), (3, False), (16, False)])
def test_what_kain_fritsch_holds_travels_in_every_step(scheme, held):
    names = ("driver/cumulus_tendencies/rtheta", "scratch/cu_rthcuten", "fields/cldfra_cup", "cumulus/cup_levels")
    row = {"suite": {"switches": {"cu_physics": scheme}},
           "carriers": {**{n: 40.0 for n in names}, "scratch/cu_nca": 4.0, "fields/exch_h": 40.0},
           "kinds": {"ordinary": {"unread": ["fields/exch_h"], "untouched": ["scratch/cu_rthcuten"], "own": [],
                                  "unchanged": [*names, "scratch/cu_nca"]},
                     "cumulus": {"unread": ["fields/exch_h", "scratch/cu_rthcuten"], "untouched": [], "own": [],
                                 "unchanged": ["scratch/cu_nca"]}}}
    lists = rt.Lists(row)
    _, idle = lists.of("ordinary")
    assert not idle if held else idle == {"scratch/cu_rthcuten"}
    row["kinds"]["cumulus"]["unchanged"] = []  # the timer moved: whatever its number, this scheme holds
    assert not rt.Lists(row).of("ordinary")[1]


def test_a_record_is_for_its_hail_and_given_edges():
    keys = [sr._digest(sr.suite_key(_cfg(**more))) for more in (
        dict(haildt=60.0), dict(haildt=0.0), dict(haildt=60.0, dx=9000.0, dy=9000.0), dict(haildt=60.0, hailcast_opt=0))]
    assert len(set(keys)) == 4
    assert "given edges" in sr.find(_cfg(specified=False))[1]
    assert "given edges" in sr.find(_cfg(specified=False, open_x=True))[1]


def test_a_record_without_a_kind_of_step_of_the_run_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv(sr.FOLDER_ENV, str(tmp_path))
    cfg = _cfg()
    key = sr.suite_key(cfg)
    row = {"schema": sr.SCHEMA, "suite": key, "key": sr._digest(key), "program": sr.program(),
           "forms": [sr.form(cfg)], "kinds": dict.fromkeys(sr.wanted_kinds(cfg), {})}
    sr.save(row)
    assert sr.find(cfg)[0]
    del row["kinds"]["radiation"]
    sr.save(row)
    assert "lacks a kind of step of this run: radiation" in sr.find(cfg)[1]


def test_a_two_way_nest_and_its_parent_send_everything_back():
    from gpuwm.core.streaming import trades_both_ways

    def tree(feedback):
        root = SimpleNamespace(parent=None, coupler=None, children=[])
        nest = SimpleNamespace(parent=root, coupler=SimpleNamespace(feedback=feedback), children=[])
        root.children.append(nest)
        return root, nest

    assert [trades_both_ways(n) for n in tree(1)] == [True, True]
    assert [trades_both_ways(n) for n in tree(0)] == [False, False]
    assert not trades_both_ways(SimpleNamespace(parent=None, coupler=None, children=[]))


def test_a_record_is_found_before_and_after_the_first_use_of_the_card(monkeypatch):
    # THE BREAKAGE: a run recorded its suite for a minute or two and then moved every field all the same, at every
    # start again, because the recording had written GPUWM_BACKEND=cuda into its own environment.
    keys = {}
    for name in (None, "cuda", "auto", "amd", "hip"):
        monkeypatch.delenv("GPUWM_BACKEND", raising=False)
        if name:
            monkeypatch.setenv("GPUWM_BACKEND", name)
        keys[name] = sr._digest(sr.suite_key(_cfg()))
    assert keys[None] == keys["cuda"] == keys["auto"]
    assert keys["amd"] == keys["hip"] != keys["cuda"]


def test_a_recording_keeps_within_what_the_run_may_take(monkeypatch):
    """THE BREAKAGE: a run that was given 4 GiB of a shared card recorded in 5."""
    held = SimpleNamespace(total=0, limit=None)
    held.total_bytes, held.set_limit = lambda: held.total, lambda size: setattr(held, "limit", size)
    room = object.__new__(sr.Room)
    room.pool, room.free, room.bytes, room.most = held, 15 << 30, 3 << 30, 2 << 30
    held.total, card = 1 << 30, [13 << 30]
    room.read = lambda: card[0]
    room.stepped()
    assert held.limit == 2 << 30            # the kernels' stack is 1 GiB of the 3
    card[0] = 5 << 30                       # another process took 8 GiB: the price of the stack bounds what is read
    with pytest.raises(sr.TooFew):
        room.stepped()
    room.most = 3 << 29
    room.stepped()
    assert held.limit == 3 << 29
    assert sr.card_limit({}) is None
    assert sr.card_limit({1: SimpleNamespace(budget_bytes=5), 2: SimpleNamespace(budget_bytes=7)}) == 7


def test_a_field_that_only_kept_its_values_in_the_recording_comes_down():
    """THE BREAKAGE THIS PREVENTS: a kernel that wrote the same numbers in the recorded case writes others elsewhere, and
    the store would keep the old ones."""
    from tilestream.recorded_transfers import Lists

    deep = {"fields/written_as_it_was": 196.0, "fields/not_written": 196.0, "state/thp": 196.0}
    empty = dict(unread=[], own=[])
    row = {"suite": {"switches": {}}, "carriers": deep, "handed": [], "kinds": {
        "ordinary": {**empty, "untouched": ["fields/not_written"], "unchanged": ["fields/not_written", "fields/written_as_it_was"]},
        "radiation": {**empty, "untouched": [], "unchanged": []}}}
    lists = Lists(row)
    assert lists.of("ordinary") == (set(), {"fields/not_written"})
    assert lists.moves()[1] == {"fields/not_written"}


@pytest.mark.parametrize("due", [False, True])
def test_a_trial_that_stops_leaves_no_reflectivity_for_the_next_one(monkeypatch, due):
    """The step hands the reflectivity over and stops before anything takes it, as a check of the rain does."""
    pytest.importorskip("cupy")
    from gpuwm.core import dycore, refl
    from tilestream import transfer_probe

    state, stops = SimpleNamespace(physics=SimpleNamespace(refl_10cm=None)), [True, False]

    def step(state, cfg, **more):
        assert more == ({"refl_10cm_due": True} if due else {})
        refl.stash_refl_10cm(state, "field")
        if stops.pop(0):
            raise FloatingPointError("microphysics RAINNC contains a non-finite value")

    monkeypatch.setattr(dycore, "step", step)
    probe = object.__new__(transfer_probe.Probe)
    probe.state, probe.cfg, probe.inventory = state, None, lambda state: {}
    probe.step_kwargs, probe.restore = {"refl_10cm_due": True} if due else {}, dict
    with pytest.raises(FloatingPointError):
        probe._run(())
    assert not refl.refl_10cm_is_stashed(state)
    assert probe._run(()) == {} and stops == []


def test_worker_masks_are_shared_but_guards_and_prefetch_state_are_private(monkeypatch):
    take, run = _ready()
    a, b = take.worker_inventory(), take.worker_inventory()
    assert a.watch is not b.watch and a._spans is not b._spans
    a.early = True
    assert not b.early and not take.early
    calls = []
    for i, view in enumerate((a, b)):
        monkeypatch.setattr(view.watch, "settle", lambda wait, i=i: calls.append((i, wait)))
    clock = {"elapsed_seconds": 40.0, "domain_start_offset": 0.0,
             "call_counts": {"radiation": 1, "cumulus": 0}}
    with take.sweep(run, _cfg(), None, clock):
        assert a.inputs == b.inputs == take.inputs and "state/p" in a.inputs
        assert a.kind == b.kind == "ordinary"
        assert a.outputs == b.outputs == take.outputs
    assert a.kind is None and not b.inputs
    take.settle(wait=True)
    assert calls == [(0, False), (1, False), (0, True), (1, True)]


def test_pinned_windows_record_before_allocating_the_store(monkeypatch):
    monkeypatch.setattr(sr, "known", lambda cfg: (None, None))
    monkeypatch.setattr("gpuwm.core.streaming.host_duplex_enabled", lambda *args: True)
    monkeypatch.setattr("gpuwm.core.streaming.pinned_host_claim_bytes", lambda *args: 17 * 2**30)
    cfg = _cfg(dt=15., run_seconds=3600.)
    d = dataclasses.replace(_tiled(), detail={}, tile_nx=48, tile_ny=40, halo=17)
    assert sr.missing([SimpleNamespace(grid_id=1, run=cfg)], {1: d}) == [cfg]


def test_a_list_must_serve_each_cards_own_kernels(monkeypatch):
    import sys
    from contextlib import nullcontext
    from gpuwm.core import preflight

    cfg = _cfg()
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(Device=lambda i: nullcontext())))
    monkeypatch.setattr(preflight, "local_memory_profile_from_device",
                        lambda cp, device_id: SimpleNamespace(backend="cuda",
                                                              compile_platform=(str(device_id), "test")))
    monkeypatch.setattr(sr, "role", lambda cfg: "domain")
    row = {"forms": ["domain, cuda 0/test"]}
    assert sr.serves_cards(row, cfg, (0, 0))
    assert not sr.serves_cards(row, cfg, (0, 1))
    row["forms"].append("domain, cuda 1/test")
    assert sr.serves_cards(row, cfg, (0, 1))
