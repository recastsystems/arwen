"""[storm_nests]: the authoring door for storm-following nests.

CPU only.  The table expands into dormant [[domain]] slots the existing
lifecycle machinery runs; these tests pin the expansion on the packaged HRRR
v4 recipe (the headline shape), the loader's acceptance of what it writes,
the planner's per-slot price, the merge retirement and the spawn cadence.
"""

from __future__ import annotations

import tomllib
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import storm_nests

RECIPE = Path(__file__).resolve().parents[1] / "gpuwm" / "data" / "recipes" / "hrrr_v4_gsd41.toml"


def _recipe(extra: str = "", run_seconds: float = 21600.0) -> dict:
    text = RECIPE.read_text(encoding="utf-8")
    raw = tomllib.loads(text + "\n" + extra)
    raw["experiment"]["start_time"] = datetime(2024, 4, 27, 18)
    raw["experiment"]["run_seconds"] = run_seconds
    return raw


def test_hrrr_recipe_expands_to_one_km_dormant_slots_that_load():
    raw = _recipe('[storm_nests]\nslots = 3\npoints = [{lat = 41.25, lon = -96.0, at = "2024-04-27T19:00:00"}]\n')
    doc, receipt = storm_nests.expand(raw)
    assert "storm_nests" not in doc
    slots = doc["domain"][1:]
    assert [d["grid_id"] for d in slots] == [2, 3, 4, 5]
    assert receipt["shape"]["ratio"] == 3 and receipt["shape"]["child_n"] == 240
    # The on-command slot fires at its time, the others watch 2-5 km UH.
    assert slots[0]["spawn"] == {"trigger": "time", "at_s": 3600.0}
    for slot in slots[1:]:
        assert slot["spawn"]["trigger"] == "uh"
        assert slot["spawn"]["threshold"] == 75.0
        assert slot["spawn"]["cadence_s"] == 900.0
        assert slot["rearm"]["max_firings"] == 4
    for slot in slots:
        assert slot["follow"]["field"] == "uh"
        assert slot["retire"]["merge_overlap"] == 0.5
        # The suite's lake model and terrain drag it keeps.
        assert "sf_lake_physics" not in slot and "gwd_opt" not in slot
    # How often the nests look leaves the parent's history as asked.
    assert doc["domain"][0]["history_interval_s"] == raw["domain"][0]["history_interval_s"]

    from gpuwm.domain_wizard import _render_table, experiment_from_text
    from gpuwm.experiment import dormant_domain_ids
    from gpuwm.runtime import _spawn_leg_seconds
    from gpuwm.static.corridor import planned_corridor

    text = storm_nests._emit(doc, _render_table)
    exp = experiment_from_text(text, source="storm-nests-test.toml")
    assert dormant_domain_ids(exp) == (2, 3, 4, 5)
    assert _spawn_leg_seconds(exp) == 900.0
    plan = planned_corridor(exp, exp.domains[1])
    # The timed point starts at a known location. Six hours at 40 m/s
    # plus one eight-cell move cover 296 parent cells in each direction.
    assert plan.reach["whole_frame"] is False
    assert plan.reach["movers"][0]["reach_parent_cells"] == 296
    assert plan.window == (1815, 885, 2016, 2016)
    # A field trigger can still fire anywhere on the parent.
    root = doc["domain"][0]
    for child in exp.domains[2:]:
        plan = planned_corridor(exp, child)
        assert plan.reach["whole_frame"] is True
        assert plan.window == (0, 0, int(root["nx"]) * 3, int(root["ny"]) * 3)


def test_fixed_nests_survive_and_slots_beside_them_are_refused():
    # A config with its own fixed nests lost them whenever the expansion ran
    # (a 3-domain tree re-stated as 1 domain).
    raw = _recipe()
    root = raw["domain"][0] if isinstance(raw["domain"], list) else raw["domain"]
    nest = {**{k: v for k, v in root.items()
               if k not in ("grid_id", "parent_id", "nx", "ny", "dx", "dy",
                            "i_parent_start", "j_parent_start",
                            "parent_grid_ratio")},
            "grid_id": 2, "parent_id": 1, "parent_grid_ratio": 3,
            "i_parent_start": 100, "j_parent_start": 100, "nx": 240, "ny": 240}
    raw["domain"] = [root, nest]
    doc, receipt = storm_nests.expand(raw, slots_override=0)
    assert [d["grid_id"] for d in doc["domain"]] == [root["grid_id"], 2]
    assert receipt["slot_grid_ids"] == []
    # Slots go inside the finest fixed nest, and 1 km slots cannot go inside a 1 km grid.
    with pytest.raises(storm_nests.StormNestsRefusal, match=r"grid 2's 1 km"):
        storm_nests.expand(raw, slots_override=2)


def _nine_three(*, nests=1):
    """A 9 km root with fixed 3 km nests, the recipe's physics."""
    raw = _recipe()
    root = raw["domain"][0] if isinstance(raw["domain"], list) else raw["domain"]
    root.update(dx=9000.0, dy=9000.0, nx=600, ny=360, time_step=60)
    keep = {k: v for k, v in root.items()
            if k not in ("grid_id", "parent_id", "nx", "ny", "dx", "dy", "time_step",
                         "i_parent_start", "j_parent_start", "parent_grid_ratio",
                         "parent_time_step_ratio")}
    raw["domain"] = [root] + [
        {**keep, "grid_id": 2 + n, "parent_id": 1, "parent_grid_ratio": 3,
         "parent_time_step_ratio": 3, "i_parent_start": 60 + 280 * n,
         "j_parent_start": 60, "nx": 600, "ny": 480}
        for n in range(nests)]
    return raw


@pytest.mark.parametrize("detector", ["uh", "reflectivity"])
def test_both_detectors_load(detector):
    """``detector = "reflectivity"`` was refused by the loader: the expansion gave it the echo fallback of rotation."""
    from gpuwm.domain_wizard import _render_table, experiment_from_text
    doc, _ = storm_nests.expand(_recipe(f'[storm_nests]\nslots = 1\ndetector = "{detector}"\n'))
    tracker = experiment_from_text(storm_nests._emit(doc, _render_table), source="detector.toml").domains[1].follow.tracker
    assert tracker.field == detector and (tracker.fallback_threshold is None) == (detector == "reflectivity")


def test_the_parents_history_interval_stands_as_asked():
    """Breakage: the root of a table with followers wrote a file at every look, and its own interval was gone."""
    raw = _recipe("[storm_nests]\nslots = 1\nfollow_cadence_s = 300.0\n")
    raw["domain"][0]["history_interval_s"] = 3600.0
    doc, receipt = storm_nests.expand(raw)
    assert doc["domain"][0]["history_interval_s"] == 3600.0
    assert not [line for line in receipt["notes"] if "history" in line]


def test_a_follow_cadence_between_two_root_steps_stays_as_asked():
    raw = _recipe("[storm_nests]\nslots = 1\nfollow_cadence_s = 301.0\n")
    assert storm_nests.expand(raw)[0]["domain"][1]["follow"]["cadence_seconds"] == 301.0


def test_storm_nests_hang_off_a_fixed_nest():
    """12-3 km with 1 km storm chasers was refused outright (item 156)."""
    raw = _nine_three()
    chain = storm_nests._chain(raw)
    assert [d["grid_id"] for d in chain] == [1, 2]
    lat, lon = (float(v) for v in storm_nests._host_grid(raw, chain).ij_to_latlon(300.0, 240.0))
    doc, receipt = storm_nests.expand(
        {**raw, "storm_nests": {"size_km": 120.0}}, slots_override=2,
        points_override=[{"lat": lat, "lon": lon, "at_s": 3600.0}])
    assert [(d["grid_id"], d["parent_id"]) for d in doc["domain"]] == [
        (1, 0), (2, 1), (3, 2), (4, 2), (5, 2)]
    assert receipt["slot_grid_ids"] == [3, 4, 5]
    point = doc["domain"][2]
    assert (point["parent_grid_ratio"], point["nx"]) == (3, 120)
    # The point's slot is centred where it was asked, on the 3 km grid.
    assert abs(point["i_parent_start"] + 20 - 300) <= 1
    assert abs(point["j_parent_start"] + 20 - 240) <= 1
    # The host of the nests keeps the history it was asked for.
    assert doc["domain"][1]["history_interval_s"] == raw["domain"][1]["history_interval_s"]

    from gpuwm.domain_wizard import _render_table, experiment_from_text
    from gpuwm.experiment import dormant_domain_ids
    exp = experiment_from_text(storm_nests._emit(doc, _render_table),
                               source="storm-nests-under-a-nest.toml")
    assert dormant_domain_ids(exp) == (3, 4, 5)
    assert {int(exp.domain(g).parent_id) for g in (3, 4, 5)} == {2}


def test_a_branching_tree_names_the_grid_the_storm_nests_hang_off():
    raw = _nine_three(nests=2)
    with pytest.raises(storm_nests.StormNestsRefusal, match=r"parent = <grid_id>"):
        storm_nests.expand(raw, slots_override=1)
    doc, _ = storm_nests.expand({**raw, "storm_nests": {"parent": 3, "size_km": 120.0}},
                                slots_override=1)
    assert [(d["grid_id"], d["parent_id"]) for d in doc["domain"]][-1] == (4, 3)
    with pytest.raises(storm_nests.StormNestsRefusal, match=r"parent = 9 names no"):
        storm_nests.expand({**raw, "storm_nests": {"parent": 9}}, slots_override=1)


def test_point_lands_on_its_parent_cell():
    raw = _recipe('[storm_nests]\nslots = 0\npoints = [{lat = 38.5, lon = -97.5, at_s = 1200}]\n')
    doc, _ = storm_nests.expand(raw)
    slot = doc["domain"][1]
    # The HRRR grid is centred on 38.5N 97.5W: the nest is centred there too.
    centre_i = slot["i_parent_start"] + 40
    centre_j = slot["j_parent_start"] + 40
    root = doc["domain"][0]
    assert abs(centre_i - int(root["nx"]) / 2) <= 2
    assert abs(centre_j - int(root["ny"]) / 2) <= 2
    assert slot["spawn"] == {"trigger": "time", "at_s": 1200.0}


@pytest.mark.parametrize("lat, lon, side", [
    (38.5, -150.0, "west"), (5.0, -97.5, "south"), (60.0, -97.5, "north"),
    (51.5, 0.0, "east"), (-33.9, 151.2, "edge")])
def test_a_point_outside_the_domain_stops_by_name(lat, lon, side):
    """A nest asked for outside the domain was born at the domain's edge
    instead, without a word."""
    raw = _recipe(f'[storm_nests]\nslots = 0\npoints = [{{lat = {lat}, lon = {lon}}}]\n')
    with pytest.raises(storm_nests.StormNestsRefusal, match="outside grid 1") as stop:
        storm_nests.expand(raw)
    assert f"{lat:g},{lon:g}" in str(stop.value) and side in str(stop.value)


def test_a_point_near_the_edge_says_how_far_its_nest_is_moved(capsys):
    """The 240 km nest was moved into the domain and nothing said so."""
    shape = storm_nests.slot_shape(_recipe(), storm_nests.resolve_options({}))
    grid = storm_nests._host_grid(_recipe(), storm_nests._chain(_recipe()))
    # Ten cells from the west edge, half way up: a nest of 80 cells keeps
    # its clearance and starts there.
    lat, lon = (float(v) for v in grid.ij_to_latlon(10.0, shape["root_ny"] / 2.0))
    doc, receipt = storm_nests.expand({**_recipe(), "storm_nests": {
        "slots": 0, "points": [{"lat": lat, "lon": lon}]}})
    assert doc["domain"][1]["i_parent_start"] == shape["clear"]
    asked = int(round(10.0 - shape["parent_cells"] / 2.0))
    km = (shape["clear"] - asked) * shape["root_dx_km"]
    (row,) = receipt["point_shifts"]
    assert row["grid_id"] == 2 and row["shift_km"] == row["east_km"] == pytest.approx(km)
    assert row["north_km"] == 0.0
    said = capsys.readouterr().err
    assert f"is born {km:g} km east of that point" in said
    # The placement that needs no shift says nothing, in the receipt too.
    _doc, receipt = storm_nests.expand(
        _recipe('[storm_nests]\nslots = 1\npoints = [{lat = 38.5, lon = -97.5}]\n'))
    assert receipt["point_shifts"] == []
    assert "of that point" not in capsys.readouterr().err


def test_unknown_keys_and_bad_values_refuse_by_name():
    with pytest.raises(storm_nests.StormNestsRefusal, match="nest_size"):
        storm_nests.expand(_recipe("[storm_nests]\nnest_size = 3\n"))
    with pytest.raises(storm_nests.StormNestsRefusal, match="dx_km"):
        storm_nests.expand(_recipe("[storm_nests]\ndx_km = 2.0\n"))
    with pytest.raises(storm_nests.StormNestsRefusal, match="outside"):
        storm_nests.expand(_recipe('[storm_nests]\npoints = [{lat = 40, lon = -95, at_s = 99999}]\n'))
    assert storm_nests.parse_point("41.2,-96.0@2024-04-27T19:00") == {
        "lat": 41.2, "lon": -96.0, "at": "2024-04-27T19:00"}
    assert storm_nests.parse_point("41.2,-96.0@600") == {"lat": 41.2, "lon": -96.0, "at_s": 600.0}


def test_auto_slots_are_priced_from_the_card():
    raw = _recipe('[storm_nests]\nslots = "auto"\nmax_slots = 6\n')
    _doc, receipt = storm_nests.expand(raw, free_bytes=96 * 2**30)
    pricing = receipt["pricing"]
    assert pricing["slot_bytes"] > 0
    assert receipt["automatic_slots"] == pricing["slots"]
    assert 1 <= pricing["slots"] <= 6
    with pytest.raises(storm_nests.StormNestsRefusal, match="free memory"):
        storm_nests.expand(raw)


def _child(gid, i, j, n=240, r=3, parent=1):
    return SimpleNamespace(grid_id=gid, parent_id=parent, i_parent_start=i,
                           j_parent_start=j, parent_grid_ratio=r,
                           run=SimpleNamespace(nx=n, ny=n), nx=n, ny=n)


def test_merged_storms_retire_the_younger_nest():
    from gpuwm.core.nest_lifecycle import RetireConfig, merged_retirements

    retire = RetireConfig(trigger="uh", threshold=25.0, merge_overlap=0.5)
    live = {2: (_child(2, 100, 100), retire),
            3: (_child(3, 120, 110), retire),
            4: (_child(4, 400, 400), retire)}
    rows = merged_retirements(live, birth_times={2: 900.0, 3: 1800.0, 4: 900.0}, t=3600.0)
    assert [(r["grid_id"], r["merged_into"], r["stop_reason"]) for r in rows] == [(3, 2, "merged")]
    assert rows[0]["overlap_fraction"] == pytest.approx((60 * 70) / (80 * 80))
    # Off unless asked: a slot without merge_overlap never merges.
    plain = RetireConfig(trigger="uh", threshold=25.0)
    assert merged_retirements({2: (_child(2, 100, 100), plain), 3: (_child(3, 101, 101), plain)},
                              birth_times={}, t=0.0) == []
    # The spawn runner hands its RetirementWatch objects (the 6 h CONUS run died on
    # "'RetirementWatch' object has no attribute 'merge_overlap'" at the first merge check).
    from gpuwm.core.nest_lifecycle import RetirementWatch
    watched = {g: (cfg, RetirementWatch(r)) for g, (cfg, r) in live.items()}
    assert merged_retirements(watched, birth_times={2: 900.0, 3: 1800.0, 4: 900.0},
                              t=3600.0) == rows
    with pytest.raises(ValueError, match="merge_overlap"):
        RetireConfig(trigger="uh", threshold=25.0, merge_overlap=1.5)


def test_spawn_cadence_sets_the_leg_and_is_refused_on_a_time_trigger():
    from gpuwm.core.nest_spawn import SpawnConfig

    cfg = SpawnConfig(trigger="uh", threshold=75.0, earliest_s=0.0,
                      latest_s=3600.0, cadence_s=600.0)
    assert cfg.to_json()["cadence_s"] == 600.0
    assert "cadence_s" not in SpawnConfig(trigger="uh", threshold=75.0, earliest_s=0.0,
                                          latest_s=3600.0).to_json()
    with pytest.raises(ValueError, match="cadence_s"):
        SpawnConfig(trigger="time", at_s=60.0, cadence_s=60.0)


def test_go_front_door_re_states_the_config(tmp_path):
    from gpuwm.go_cli import _at_flag_storm_nests

    text = RECIPE.read_text(encoding="utf-8").replace(
        "start_time = 2026-10-02T21:00:00", "start_time = 2024-04-27T18:00:00")
    config = tmp_path / "hrrr.toml"
    config.write_text(text, encoding="utf-8")
    args = SimpleNamespace(config=config, storm_nests="2", nest_at=["41.2,-96.0@1200"],
                           outdir=tmp_path / "out")
    _at_flag_storm_nests(args)
    raw = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    assert [d["grid_id"] for d in raw["domain"]] == [1, 2, 3, 4]
    assert (Path(args.config).parent / "storm-nests.json").is_file()
    # Without the table or a flag the config is untouched.
    untouched = SimpleNamespace(config=config, storm_nests=None, nest_at=None, outdir=None)
    _at_flag_storm_nests(untouched)
    assert untouched.config == config


def test_the_nest_copy_finds_the_files_the_config_names_beside_itself(tmp_path):
    """A configuration made from ERA5 names its inputs relative to itself.

    The copy with the storm nests lies in the run folder, so each is written
    in full; left relative, the launch looked for its WPS namelist and its
    forcing under ``run/storm-nests`` and ended in a traceback.  The forcing
    is not there yet: ``gpuwm go`` downloads it after the copy is made.
    """
    raw = _recipe()
    raw["fetch"] = {"source": "era5", "cycle": "2024042718", "out": "data/2024042718"}
    raw["case_data"] = {
        "forcing": ["data/2024042718/combined.nc"], "vtable": "Vtable.ERA5_CDO",
        "wps_namelist": "era5.namelist.wps", "geog_root": "WPS_GEOG",
        "sfcp_to_sfcp": True, "output_title": "a case"}
    raw["static"] = {"highres": {"enabled": False, "cache_root": "tiles"}}
    (tmp_path / "tiles").mkdir()
    config = tmp_path / "era5.toml"
    config.write_text(storm_nests._emit(raw), encoding="utf-8")
    out, _receipt = storm_nests.expand_config_file(
        config, tmp_path / "run" / "storm-nests" / "era5.toml", slots_override=1)
    copy = tomllib.loads(out.read_text(encoding="utf-8"))
    here = tmp_path.resolve()
    case = copy["case_data"]
    assert Path(case["wps_namelist"]) == here / "era5.namelist.wps"
    assert Path(case["vtable"]) == here / "Vtable.ERA5_CDO"
    assert [Path(p) for p in case["forcing"]] == [here / "data/2024042718/combined.nc"]
    assert Path(copy["fetch"]["out"]) == here / "data" / "2024042718"
    assert Path(copy["static"]["highres"]["cache_root"]) == here / "tiles"
    assert case["output_title"] == "a case"


def test_inland_daily_mean_takes_each_time_on_its_own_grid():
    """An analysis initial state on its own grid ahead of a boundary model's
    times (HRRR f00 + RAP boundaries): the initial time's inland-water air
    temperature is its own T2, the boundary times' the mean of theirs."""
    import numpy as np

    from gpuwm.ingest import horiz

    field = horiz._INLAND_AIR_FIELD
    t0 = datetime(2024, 4, 27, 18)
    from datetime import timedelta

    series = [SimpleNamespace(valid_time=t0 + timedelta(hours=h),
                              latitude=np.arange(3), longitude=np.arange(4), projection=None,
                              fields={field: np.full((3, 4), 280.0 + h),
                                      "SKINTEMP": np.zeros((3, 4))})
              for h in range(3)]
    provider = horiz.DailyMeanAirTemperature(series)
    same, receipt = provider(series[0])
    assert np.allclose(same, 281.0) and "3 forcing time" in receipt["window"]
    analysis = SimpleNamespace(valid_time=t0, latitude=np.arange(5),
                               longitude=np.arange(6), projection=None, fields={
        field: np.full((5, 6), 290.0), "SKINTEMP": np.zeros((5, 6))})
    own, receipt = provider(analysis)
    assert own.shape == (5, 6) and np.allclose(own, 290.0)
    assert "own 2 m air temperature" in receipt["window"]


def test_a_spawned_nest_keeps_the_declared_tick():
    """THE DEFECT the box C runs hit (2026-10-21): the startup tree (root
    only) resolved its clock to 1 tick per second, the tree with a ratio-3
    nest needs 3, and the leg walk carried integer ticks across, so a nest
    born at 1800 s read model second 600 (fixed clock: CarrierContractError,
    GLW stale) or never started (adaptive: tick-exact sync violated).  The
    startup clock now takes the declared tree's tick."""
    from gpuwm.core.clock import resolve_clock
    from gpuwm.domain_wizard import experiment_from_text
    from gpuwm.experiment import pre_spawn_experiment

    doc, _ = storm_nests.expand(_recipe("[storm_nests]\nslots = 1\n"))
    exp = experiment_from_text(storm_nests._emit(doc), source="tick.toml")
    startup = pre_spawn_experiment(exp)
    declared = resolve_clock(exp, lbc_interval_s=3600).tick_den
    assert resolve_clock(startup, lbc_interval_s=3600).tick_den != declared
    assert resolve_clock(startup, lbc_interval_s=3600,
                         tick_den_floor=declared).tick_den == declared
    import inspect

    from gpuwm.core import model
    from gpuwm import prepared_domain_tree_forecast as tree
    from gpuwm import runtime
    assert "tick_den_floor=" in inspect.getsource(model.build_experiment)
    assert "tick_den_floor=" in inspect.getsource(tree.run_prepared_tree)
    assert "tick_den_floor=previous_den" in inspect.getsource(runtime._retarget_tree_schedule)


def test_a_nest_takes_its_parents_adaptive_step_over_its_ratio():
    """THE DEFECT (box D, 2026-10-21): HRRR's [shared] pins the adaptive
    clock's starting/min/max steps at 20 s, those are per-domain keys, and a
    1 km nest stepped at the parent's 20 s and went non-finite within eight
    steps.  The loader now gives a child that sets no bound its parent's over
    parent_time_step_ratio; a child that sets its own keeps it."""
    from gpuwm.domain_wizard import experiment_from_text

    doc, _ = storm_nests.expand(_recipe("[storm_nests]\nslots = 1\n"))
    exp = experiment_from_text(storm_nests._emit(doc), source="adaptive.toml")
    child = exp.domains[1].run
    for name in ("starting_time_step", "max_time_step", "min_time_step"):
        assert (getattr(child, name), getattr(child, f"{name}_den")) == (20, 3)
    doc["domain"][1]["max_time_step"] = 10
    doc["domain"][1]["max_time_step_den"] = 1
    exp = experiment_from_text(storm_nests._emit(doc), source="adaptive.toml")
    assert (exp.domains[1].run.max_time_step, exp.domains[1].run.max_time_step_den) == (10, 1)
    assert (exp.domains[1].run.min_time_step, exp.domains[1].run.min_time_step_den) == (20, 3)



def test_slots_sharing_whole_frame_ground_link_one_corridor_cache(tmp_path):
    """Every dormant slot of a CONUS 1 km whole frame wrote and hashed its own
    10 GB corridor on one core (box D, 2026-10-21). A slot whose corridor is
    another's ground links that cache: same bytes, same digest, one inode."""
    import os

    import numpy as np

    from gpuwm.static.corridor import CorridorBuild, write_statics_corridor_set

    fields = {"HGT_M": np.arange(12.0).reshape(3, 4)}
    builds = [CorridorBuild(grid_id=2, fields=fields, entry={"corridor_nx": 4}),
              CorridorBuild(grid_id=3, fields=fields,
                            entry={"corridor_nx": 4, "shared_ground_with": "d02"})]
    receipt = write_statics_corridor_set(tmp_path / "set", builds)
    d02, d03 = (receipt["domains"][k]["cache"] for k in ("d02", "d03"))
    assert d03 == {**d02, "path": "d03.npz"}
    assert os.stat(tmp_path / "set" / "d02.npz").st_ino == os.stat(tmp_path / "set" / "d03.npz").st_ino
    assert np.load(tmp_path / "set" / "d03.npz")["HGT_M"].tolist() == fields["HGT_M"].tolist()


def test_nest_lives_reads_the_relocation_runners_moves_and_the_run_end(tmp_path):
    """The 1 h door run (box D, 2026-10-21) said "0 moves, stopped 2700 s" for
    two nests that moved and lived to 3600 s: the summary looked for keys the
    relocation runner does not write and stamped the last spawn boundary."""
    import json

    from gpuwm.nest_lives import nest_lives

    (tmp_path / "spawn_receipts.jsonl").write_text("\n".join(json.dumps(row) for row in (
        {"elapsed_seconds": 900.0, "born": [{"grid_id": 2, "episode": 1, "placement": [742, 362]}]},
        {"elapsed_seconds": 2700.0},
    )) + "\n", encoding="utf-8")
    (tmp_path / "relocation_receipts.d02.json").write_text(json.dumps({"receipts": [
        {"event": "relocated", "elapsed_seconds": 1800.0, "grid_id": 2,
         "placement_from": {"i_parent_start": 742, "j_parent_start": 362},
         "placement_to": {"i_parent_start": 734, "j_parent_start": 370}},
        {"event": "held", "elapsed_seconds": 2700.0, "grid_id": 2},
    ]}), encoding="utf-8")
    (life,) = nest_lives(tmp_path, run_end_s=3600.0)
    assert [(row["event"], row["placement"]) for row in life["track"]] == [
        ("spawn", [742, 362]), ("move", [734, 370])]
    assert (life["stop_s"], life["stop_reason"]) == (3600.0, "run-ended")


def test_a_rearmed_slot_keeps_its_earlier_lifes_move_receipts(tmp_path):
    """The 6 h storm-nest run (box D, 2026-10-21) lost d03's first life of
    moves: its second life's fresh runner rewrote relocation_receipts.d03.json
    with only its own rows."""
    import json
    from types import SimpleNamespace

    from gpuwm.core.relocation_runner import (
        RelocationRunner, RelocationRunnerCollection, _GrowingReceipts)

    path = tmp_path / "relocation_receipts.d03.json"

    def runner(rows):
        return SimpleNamespace(
            config=SimpleNamespace(grid_id=3, receipt=lambda: {"grid_id": 3}),
            receipts=list(rows), receipts_path=path, provider=None,
            _receipts_file=_GrowingReceipts())

    first = runner([{"event": "relocated", "elapsed_seconds": 2700.0}])
    collection = RelocationRunnerCollection()
    collection.runners[3] = first
    collection.drop_absent(SimpleNamespace(nodes_by_grid_id={}))
    second = runner([])
    collection.merge_from(second)
    assert collection.runners[3] is second
    RelocationRunner._record(second, SimpleNamespace(_relocation_runner=None),
                             {"event": "relocated", "elapsed_seconds": 9900.0})
    rows = json.loads(path.read_text(encoding="utf-8"))["receipts"]
    assert [row["elapsed_seconds"] for row in rows] == [2700.0, 9900.0]


def _tree_12_3(extra: str = "", *, nest: str = "") -> dict:
    """The packaged 3 km recipe with a fixed nest of a third its spacing (1 km)."""
    raw = _recipe(extra)
    root = raw["domain"][0]
    raw["domain"].append({"grid_id": 2, "parent_id": 1, "parent_grid_ratio": 3, "nx": 240, "ny": 240,
                          "i_parent_start": 60, "j_parent_start": 60, "e_we": 241, "e_sn": 241,
                          "history_interval_s": root.get("history_interval_s", 3600.0)})
    for key in ("e_we", "e_sn") if "nx" in root else ("nx", "ny"):
        raw["domain"][1].pop(key)
    return raw


def test_storm_nests_leave_a_fixed_nest_its_fine_terrain():
    """THE BREAKAGE: storm nests switched the default fine terrain off for the whole tree, and only a file said so."""
    from gpuwm.static.highres_production import default_row_of, overlay_active, resolve_static_highres
    from types import SimpleNamespace

    raw = _tree_12_3("[storm_nests]\nslots = 2\ndx_km = 0.25\nsize_km = 40.0\n")
    doc, receipt = storm_nests.expand(raw)
    config = resolve_static_highres(doc, source="tree", base_dir=".")
    assert default_row_of(config) is not None and config.min_dx_m == 1000.0
    reached = [overlay_active(config, SimpleNamespace(dx=dx)) for dx in (3000.0, 1000.0, 250.0)]
    assert reached == [False, True, False]
    note = next(line for line in receipt["notes"] if "terrain" in line)
    assert "own domains of 1000 m to 1000 m keep their fine terrain" in note and "enabled = true" in note
    assert receipt["nest_terrain"] == note


def test_a_fixed_nest_as_fine_as_the_storm_nests_keeps_its_terrain_too():
    """THE BREAKAGE: the two were told apart by their spacing, so a fixed 1 km nest beside 1 km storm nests stood on
    other ground than without them."""
    from types import SimpleNamespace

    from gpuwm.static.highres_production import default_row_of, overlay_active, resolve_static_highres

    for size, reached in (("dx_km = 1.0\n", [(1, 3000.0, False), (2, 1000.0, True), (3, 1000.0, False), (4, 1000.0, False)]),
                          ("dx_km = 0.25\n", [(1, 3000.0, False), (2, 1000.0, True), (3, 250.0, False), (4, 250.0, False)])):
        doc, receipt = storm_nests.expand(_tree_12_3("[storm_nests]\nslots = 2\nparent = 1\nsize_km = 48.0\n" + size))
        assert receipt["slot_grid_ids"] == [3, 4]
        config = resolve_static_highres(doc, source="tree", base_dir=".")
        assert default_row_of(config) is not None
        for gid, dx, wanted in reached:
            assert overlay_active(config, SimpleNamespace(dx=dx), gid) is wanted, (size, gid)
        assert "own domains of 1000 m to 1000 m keep their fine terrain" in receipt["nest_terrain"]


def test_the_way_to_fine_ground_for_storm_nests_works_as_printed():
    """THE BREAKAGE: the line named `enabled = true` alone, and that table was refused for its missing cache_root."""
    import re
    from types import SimpleNamespace

    from gpuwm.static.highres_production import overlay_active, resolve_static_highres

    raw = _tree_12_3("[storm_nests]\nslots = 2\nparent = 1\ndx_km = 1.0\nsize_km = 48.0\n")
    line = storm_nests.expand(raw)[1]["nest_terrain"]
    enabled, cache = re.search(r"enabled = (\w+) and cache_root = '([^']+)'", line).groups()
    raw["static"] = {"highres": {"enabled": enabled == "true", "cache_root": cache.replace("\\\\", "\\")}}
    doc, receipt = storm_nests.expand(raw)
    assert receipt["nest_terrain"] is None and doc["static"] == raw["static"]
    config = resolve_static_highres(doc, source="tree", base_dir=".")
    assert all(overlay_active(config, SimpleNamespace(dx=dx), gid) for gid, dx in ((2, 1000.0), (3, 1000.0), (4, 1000.0)))


def test_ground_beyond_the_fine_data_is_said_on_the_terminal_of_go():
    """THE BREAKAGE: the line did not open as an advisory, so `gpuwm go` kept it in the stage's log."""
    from gpuwm.command_output import AdvisoryLines
    from gpuwm.static.highres import coverage_warning

    line = coverage_warning(3, {"HGT_M": {"cells_outside_coverage": 5, "cell_count": 10, "source": "x"}})
    assert "d03" in line and "5 of 10 cells" in line
    assert AdvisoryLines().shown("    " + line) == line


def test_storm_nests_that_watch_the_echo_load():
    """THE BREAKAGE: every such table was written with the echo a rotation tracker falls back on, and refused for it."""
    from gpuwm.domain_wizard import _render_table, experiment_from_text

    table = '[storm_nests]\nslots = 1\ndetector = "reflectivity"\nspawn_threshold = 45.0\nfollow_threshold = 40.0\nretire_threshold = 30.0\n'
    for more, said in (("", 0), ("fallback_threshold = 20.0\n", 1)):
        doc, receipt = storm_nests.expand(_recipe(table + more))
        nest = experiment_from_text(storm_nests._emit(doc, _render_table), source="storm-nests-test.toml").domains[1]
        tracker = nest.follow.tracker
        assert (nest.spawn.trigger, tracker.field, tracker.threshold) == ("reflectivity", "reflectivity", 40.0)
        assert tracker.fallback_threshold is None
        assert sum(line.startswith("fallback_threshold is not used") for line in receipt["notes"]) == said


@pytest.mark.parametrize("size_km, moves", [(30.0, (1, 1)), (48.0, (2, 2)), (240.0, (2, 8))])
def test_a_small_storm_nest_loads_and_moves_a_cell_at_a_time(size_km, moves):
    """THE BREAKAGE: it was written with a dead band of two cells and a largest move of one, and refused for that."""
    from gpuwm.domain_wizard import _render_table, experiment_from_text

    doc, _receipt = storm_nests.expand(_recipe(f"[storm_nests]\nslots = 1\nsize_km = {size_km}\n"))
    tracker = experiment_from_text(storm_nests._emit(doc, _render_table), source="storm-nests-test.toml").domains[1].follow.tracker
    assert (tracker.min_shift_cells, tracker.max_shift_cells) == moves


def test_the_domains_the_fine_terrain_leaves_out_are_checked():
    from types import SimpleNamespace

    from gpuwm.static.highres_production import (overlay_active, parse_sealed_static_highres, parse_static_table,
                                                 static_highres_identity)

    def parsed(**more):
        return parse_static_table({"highres": {"enabled": True, "cache_root": "tiles", **more}}, source="x", base_dir=".")

    config = parsed(except_domains=[4, 3])
    assert [overlay_active(config, SimpleNamespace(dx=500.0), gid) for gid in (1, 3, 4, None)] == [True, False, False, True]
    assert "except_domains" not in parsed().echo()
    sealed = parse_sealed_static_highres(static_highres_identity(config), source="x", base_dir=".")
    assert sealed.except_domains == (3, 4)
    for wrong in (3, [0], [True], ["3"], [3, 3]):
        with pytest.raises(ValueError, match="except_domains"):
            parsed(except_domains=wrong)


def test_storm_nests_say_which_terrain_they_take():
    raw = _recipe("[storm_nests]\nslots = 2\n")
    raw["shared"]["nwp_diagnostics"] = 1
    raw["domain"][0]["history_interval_s"] = 3600.0
    doc, receipt = storm_nests.expand(raw)
    assert doc["static"]["highres"]["enabled"] is False
    terrain, = receipt["notes"]
    assert terrain.startswith("storm nests (1000 m) take the WPS 30-arc-second terrain")
    assert doc["domain"][0]["history_interval_s"] == 3600.0
    # Nothing to say where nothing was changed.
    raw["domain"][0]["history_interval_s"] = 300.0
    raw["static"] = {"highres": {"enabled": True, "cache_root": "tiles"}}
    assert storm_nests.expand(raw)[1]["notes"] == []


def test_the_lower_limit_of_the_fine_terrain_is_checked():
    from gpuwm.static.highres_production import parse_static_table

    table = {"enabled": True, "cache_root": "tiles", "max_dx_m": 1000.0}
    assert parse_static_table({"highres": {**table, "min_dx_m": 300}}, source="x", base_dir=".").echo()["min_dx_m"] == 300.0
    assert "min_dx_m" not in parse_static_table({"highres": table}, source="x", base_dir=".").echo()
    for wrong in (0, -5.0, True, 1500.0, "1 km"):
        with pytest.raises(ValueError, match="min_dx_m"):
            parse_static_table({"highres": {**table, "min_dx_m": wrong}}, source="x", base_dir=".")


@pytest.mark.parametrize("asked", [9, 12])
def test_the_asked_number_of_slots_runs(asked, tmp_path, capsys):
    """12 asked storm nests became 8 (the limit of slots = "auto"), and the
    start line and the receipt went on to say 12."""
    from gpuwm.domain_wizard import _render_table, experiment_from_text
    from gpuwm.experiment import dormant_domain_ids
    from gpuwm.go_cli import _at_flag_storm_nests

    ids = tuple(range(2, 2 + asked))
    doc, receipt = storm_nests.expand(_recipe(), slots_override=asked)
    assert receipt["automatic_slots"] == asked
    assert tuple(receipt["slot_grid_ids"]) == ids
    exp = experiment_from_text(storm_nests._emit(doc, _render_table), source="many-slots.toml")
    assert dormant_domain_ids(exp) == ids

    config = tmp_path / "hrrr.toml"
    config.write_text(RECIPE.read_text(encoding="utf-8").replace(
        "start_time = 2026-10-02T21:00:00", "start_time = 2024-04-27T18:00:00"), encoding="utf-8")
    args = SimpleNamespace(config=config, storm_nests=str(asked), nest_at=None,
                           outdir=tmp_path / "out")
    _at_flag_storm_nests(args)
    raw = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    assert [d["grid_id"] for d in raw["domain"]] == [1, *ids]
    assert f"{asked} automatic slot(s) and 0 on-command" in capsys.readouterr().out


def test_a_max_slots_in_the_table_holds_the_asked_number_and_says_so():
    raw = _recipe("[storm_nests]\nslots = 6\nmax_slots = 4\n")
    doc, receipt = storm_nests.expand(raw)
    assert receipt["automatic_slots"] == len(doc["domain"]) - 1 == 4
    assert "6 asked for; max_slots = 4" in storm_nests.slots_held_back(receipt)
    _doc, receipt = storm_nests.expand(raw, slots_override=3)
    assert receipt["automatic_slots"] == 3
    assert storm_nests.slots_held_back(receipt) == ""


def test_automatic_slots_say_when_the_limit_and_not_the_card_decides():
    raw = _recipe('[storm_nests]\nslots = "auto"\n')
    _doc, receipt = storm_nests.expand(raw, free_bytes=4096 * 2**30)
    fits = receipt["pricing"]["slots_that_fit"]
    assert receipt["automatic_slots"] == 8 < fits
    assert f"room for {fits}; max_slots = 8" in storm_nests.slots_held_back(receipt)
    # One slot at most: the price of a slot is still asked, so none runs
    # where none fits.  It was priced as nothing, and one always "fitted".
    _doc, receipt = storm_nests.expand(
        _recipe('[storm_nests]\nslots = "auto"\nmax_slots = 1\n'), free_bytes=2**30)
    assert receipt["pricing"]["slot_bytes"] > 0
    assert receipt["automatic_slots"] == 0


def test_a_run_left_without_storm_nests_still_starts(tmp_path, capsys):
    """``--storm-nests off`` stopped with a TypeError in the start line."""
    from gpuwm.go_cli import _at_flag_storm_nests

    config = tmp_path / "hrrr.toml"
    config.write_text(RECIPE.read_text(encoding="utf-8"), encoding="utf-8")
    args = SimpleNamespace(config=config, storm_nests="off", nest_at=None, outdir=tmp_path / "out")
    _at_flag_storm_nests(args)
    raw = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    assert len(raw["domain"]) == 1
    assert "0 automatic slot(s) and 0 on-command nest(s); config" in capsys.readouterr().out


def _fine_nests(table="", shared=None, tiles=None):
    raw = _recipe(f"[storm_nests]\nslots = 2\ndx_km = 0.25\nsize_km = 60.0\n{table}")
    raw["shared"].update(shared or {})
    raw.pop("tiles", None)
    if tiles is not None:
        raw["tiles"] = {"mode": tiles}
    doc, receipt = storm_nests.expand(raw)
    return doc["domain"][1:], [note for note in receipt["notes"] if "boundary layer" in note], doc, receipt


def test_a_nest_at_250_m_takes_the_large_eddy_setup_of_gpuwm_domain():
    """Up to 3.1.4 it ran the configuration's boundary layer scheme, beside the eddies its grid resolves."""
    from gpuwm.domain_wizard import DEFAULT_LES_BELOW_M, LES_CLOSURE, experiment_from_text, with_les_closure

    assert storm_nests.DEFAULTS["les_below_m"] == DEFAULT_LES_BELOW_M
    slots, said, doc, receipt = _fine_nests()
    assert receipt["large_eddy"] is True
    keys = {**dict(LES_CLOSURE), "gwd_opt": 0, "inflow_perturbation": True}
    assert all({key: slot.get(key) for key in keys} == keys for slot in slots)
    assert said == ["d02 and d03 at 250 m run the large-eddy setup gpuwm domain writes at that spacing: 3-D Smagorinsky (km_opt 3) "
                    "and no boundary layer scheme. [storm_nests] les_below_m = 0 keeps the configuration's scheme there"]
    nests = experiment_from_text(storm_nests._emit(doc), source="storm-nests-test.toml").domains[1:]
    assert [(nest.run.bl_pbl_physics, nest.run.km_opt, nest.run.gwd_opt) for nest in nests] == [(0, 3, 0)] * 2
    # The same keys as gpuwm domain writes on a nest of this spacing.
    _slots, _said, plain, _receipt = _fine_nests("les_below_m = 0\n")
    written = tomllib.loads(with_les_closure(storm_nests._emit(plain), DEFAULT_LES_BELOW_M))["domain"][1]
    assert {**{key: value for key, value in written.items() if key not in plain["domain"][1]}, "gwd_opt": 0} == keys


@pytest.mark.parametrize("table, shared, tiles, km_opt, said", [
    ("les_below_m = 0\n", {}, None, None, "with the configuration's boundary layer scheme (bl_pbl_physics = 5, MYNN) and km_opt = 4"),
    ("les_below_m = 100\n", {}, None, None, "with the configuration's boundary layer scheme (bl_pbl_physics = 5, MYNN) and km_opt = 4"),
    ('les_closure = "tke"\n', {}, None, 2, "1.5-order prognostic TKE (km_opt 2) and no boundary layer scheme"),
    ("", {"bl_pbl_physics": 0, "km_opt": 2}, None, None, "as the configuration says: without a boundary layer scheme"),
    ("", {}, "auto", 3, "3-D Smagorinsky"),
])
def test_what_a_nest_at_250_m_runs_with_can_be_chosen(table, shared, tiles, km_opt, said):
    slots, words, _doc, receipt = _fine_nests(table, shared, tiles)
    assert [slot.get("km_opt") for slot in slots] == [km_opt] * 2 and receipt["large_eddy"] is (km_opt is not None)
    assert len(words) == 1 and said in words[0]
    assert all(("inflow_perturbation" in slot) is (km_opt is not None and tiles is None) for slot in slots)


@pytest.mark.parametrize("own, scheme, km_opt, said", [
    ("bl_pbl_physics = 5", 5, None, "with the configuration's boundary layer scheme (bl_pbl_physics = 5, MYNN) and km_opt = 4"),
    ("bl_pbl_physics = 0", 0, 3, "without a boundary layer scheme (bl_pbl_physics = 0) and with km_opt = 3"),
    ("km_opt = 2", 0, 2, "without a boundary layer scheme (bl_pbl_physics = 0) and with km_opt = 2"),
    ("c_s = 0.18", 0, 3, "3-D Smagorinsky (km_opt 3) and no boundary layer scheme"),
])
def test_the_nests_own_table_wins_over_the_large_eddy_setup(own, scheme, km_opt, said):
    """The setup was laid over [storm_nests.domain], so a scheme or closure written there had no effect."""
    slots, words, doc, receipt = _fine_nests(f"[storm_nests.domain]\n{own}\n")
    key, value = own.split(" = ")
    assert all(slot[key] == float(value) for slot in slots)
    assert [(slot.get("bl_pbl_physics"), slot.get("km_opt")) for slot in slots] == [(scheme, km_opt)] * 2
    assert len(words) == 1 and said in words[0]
    assert receipt["large_eddy"] is (key == "c_s")


def test_coarser_storm_nests_keep_the_boundary_layer_scheme_and_a_wrong_closure_is_named():
    doc, receipt = storm_nests.expand(_recipe("[storm_nests]\nslots = 2\n"))
    assert not receipt["large_eddy"] and not any("km_opt" in slot or "bl_pbl_physics" in slot for slot in doc["domain"][1:])
    assert not [note for note in receipt["notes"] if "boundary layer" in note]
    with pytest.raises(storm_nests.StormNestsRefusal, match="les_closure must be one of"):
        _fine_nests('les_closure = "none"\n')


@pytest.mark.parametrize("begun_with", ["scheme", "large eddies"])
def test_a_run_carried_on_keeps_what_its_nests_began_with(tmp_path, capsys, begun_with):
    """A run begun up to 3.1.4 was refused with its own command, as another configuration."""
    import json

    from gpuwm.experiment import experiment_config_document, load_experiment
    from gpuwm.go_cli import _at_flag_storm_nests

    config = tmp_path / "hrrr.toml"
    config.write_text(RECIPE.read_text(encoding="utf-8") + "\n[storm_nests]\nslots = 1\ndx_km = 0.25\nsize_km = 60.0\n",
                      encoding="utf-8")
    ran, _ = storm_nests.expand_config_file(config, tmp_path / "ran" / "hrrr.toml",
                                            les_below_m=0 if begun_with == "scheme" else None)
    folder = tmp_path / "run"
    (folder / "run").mkdir(parents=True)
    checkpoint = folder / "run" / "gpuwmrst_d01_2024-05-21_19_00_00.npz"
    checkpoint.write_bytes(b"")
    (folder / "events.jsonl").write_text(json.dumps(
        {"event": "resolved_plan", "configuration": {"experiment": experiment_config_document(load_experiment(ran))}},
        default=str) + "\n", encoding="utf-8")

    def nest(restart):
        args = SimpleNamespace(config=config, storm_nests=None, nest_at=None, outdir=tmp_path / "out", restart=restart)
        _at_flag_storm_nests(args)
        return tomllib.loads(Path(args.config).read_text(encoding="utf-8"))["domain"][1]

    assert ("bl_pbl_physics" in nest(checkpoint)) is (begun_with == "large eddies")
    assert ("les_below_m = 0 keeps" in capsys.readouterr().out) is (begun_with == "large eddies")
    assert nest(None)["bl_pbl_physics"] == 0          # a run from its start takes the large-eddy setup


@pytest.mark.parametrize("size_km,steps", [(30.0, (1, 1)), (45.0, (2, 2)), (240.0, (2, 8))])
def test_a_small_storm_nest_follows_one_parent_cell_at_a_time(size_km, steps):
    raw = _recipe(f"[storm_nests]\nslots = 1\nsize_km = {size_km}\n")
    doc, _receipt = storm_nests.expand(raw)
    follow = doc["domain"][1]["follow"]
    assert (follow["min_shift_cells"], follow["max_shift_cells"]) == steps
    from gpuwm.domain_wizard import _render_table, experiment_from_text
    assert len(experiment_from_text(storm_nests._emit(doc, _render_table), source="storm-nests-test.toml").domains) == 2


WPS = """&share
 wrf_core = 'ARW',
 max_dom = 1,
 start_date = '2024-04-27_18:00:00',
 interval_seconds = 3600,
/
&geogrid
 parent_id = 1, 1,
 parent_grid_ratio = 1, 3,
 i_parent_start = 1, 24,
 j_parent_start = 1, 19,
 e_we = {e_we}, 133,
 e_sn = {e_sn}, 109,
 geog_data_res = 'modis_lakes+default', 'default',
 dx = {dx!r}, dy = {dx!r}, map_proj = '{map_proj}',
 ref_lat = {ref_lat!r}, ref_lon = {ref_lon!r},
 truelat1 = {truelat1!r}, truelat2 = {truelat2!r}, stand_lon = {stand_lon!r},
/
"""


def _with_wps(tmp_path, **changed):
    """The recipe as a configuration that names its own namelist.wps, which knows the user's grid and no storm nest."""
    raw = _recipe("[storm_nests]\nslots = 2\n")
    root = storm_nests._root(raw)
    values = {**raw["projection"], "dx": float(root["dx"]), "e_we": root["nx"] + 1, "e_sn": root["ny"] + 1, **changed}
    raw["case_data"] = {"wps_namelist": "own.namelist.wps"}
    (tmp_path / "own.namelist.wps").write_text(WPS.format(**values), encoding="utf-8")
    config = tmp_path / "own.toml"
    config.write_text(storm_nests._emit(raw), encoding="utf-8")
    return config


def test_the_copy_is_the_same_in_every_folder(tmp_path):
    """A run carried on into another folder was refused its own checkpoint: the copy named a namelist.wps of that folder."""
    import json

    config, copies = _with_wps(tmp_path), []
    for name in ("first", "second"):
        copies.append(storm_nests.for_door(config, tmp_path / name))
        assert not copies[-1].with_name("namelist.wps").exists()
    first, second = (path.read_text(encoding="utf-8") for path in copies)
    assert first == second
    assert Path(tomllib.loads(first)["case_data"]["wps_namelist"]) == tmp_path / "own.namelist.wps"
    # The number of automatic nests is that of the run the checkpoint is from, whatever the card has free now.
    config.write_text(storm_nests._emit(_recipe('[storm_nests]\nslots = "auto"\n')), encoding="utf-8")
    began = storm_nests.for_door(config, tmp_path / "third", vram_gib=48.0)
    count = json.loads(began.with_name("storm-nests.json").read_text(encoding="utf-8"))["automatic_slots"]
    goes_on = storm_nests.for_door(config, tmp_path / "fourth", vram_gib=1.0, again=True,
                                   restart=tmp_path / "third" / "gpuwmrst_d01_2024-04-27_19_00_00.npz")
    assert count > 0 and goes_on.read_text(encoding="utf-8") == began.read_text(encoding="utf-8")


def test_the_namelist_wps_of_a_preparation_names_the_storm_nests(tmp_path):
    """``gpuwm prep --wps-namelist`` ended with "domain_id=2 is absent from namelist.wps domain IDs (1,)"."""
    from gpuwm.fortran_namelist import parse_namelist
    from gpuwm.domain_wizard import experiment_from_text
    from gpuwm.native_wrf_contract import validate_wps_geometry

    config = _with_wps(tmp_path)
    own = (tmp_path / "own.namelist.wps").read_bytes()
    copy = storm_nests.for_door(config, tmp_path / "run")
    named = storm_nests.wps_for_copy(tmp_path / "own.namelist.wps", copy)
    assert named == copy.with_name("namelist.wps") and (tmp_path / "own.namelist.wps").read_bytes() == own
    doc = tomllib.loads(copy.read_text(encoding="utf-8"))
    doc.pop("case_data")
    exp = experiment_from_text(storm_nests._emit(doc), source="copy.toml")
    assert len(exp.domains) == 3
    validate_wps_geometry(exp, named, source_name="hrrr")         # the engine's own comparison, exact
    tables = parse_namelist(named)
    assert tables["geogrid"]["geog_data_res"] == ["modis_lakes+default"] * 3
    assert tables["share"]["start_date"] == ["2024-04-27_18:00:00"] * 3 and tables["share"]["interval_seconds"] == [3600]
    # A file that names every grid is used as it is.
    assert storm_nests.wps_for_copy(named, copy) == named


def test_a_namelist_wps_of_another_grid_is_still_refused(tmp_path):
    from gpuwm.domain_wizard import experiment_from_text
    from gpuwm.native_wrf_contract import validate_wps_geometry

    copy = storm_nests.for_door(_with_wps(tmp_path, e_we=77), tmp_path / "run")
    doc = tomllib.loads(copy.read_text(encoding="utf-8"))
    named = storm_nests.wps_for_copy(doc.pop("case_data")["wps_namelist"], copy)
    with pytest.raises(ValueError, match="geometry mismatch"):
        validate_wps_geometry(experiment_from_text(storm_nests._emit(doc), source="copy.toml"), named, source_name="hrrr")


def test_a_pinned_manifest_binds_the_copys_namelist_wps(tmp_path):
    import hashlib
    import json

    def bound(path):
        return {"name": Path(path).name, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}

    config, own = _with_wps(tmp_path), tmp_path / "own.namelist.wps"
    copy = storm_nests.for_door(config, tmp_path / "run")
    made = storm_nests.wps_for_copy(own, copy)
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps({"files": {"experiment_config": bound(config), "wps_namelist": bound(own),
                                              "grib-f000": {"name": "a", "sha256": "0" * 64}}}), encoding="utf-8")
    out, digest = storm_nests.pinned_manifest(
        manifest, bound(manifest)["sha256"], config, copy, namelists=(own, made))
    files = json.loads(Path(out).read_text(encoding="utf-8"))["files"]
    assert digest == bound(out)["sha256"] and files["grib-f000"] == {"name": "a", "sha256": "0" * 64}
    assert files["experiment_config"] == bound(copy) and files["wps_namelist"] == bound(made) != bound(own)


def test_the_grid_the_nests_look_at_computes_its_rotation():
    """A run from WRF's namelist (nwp_diagnostics = 0) ended at the first look: no 'uh_spawn_window' plane."""
    raw = _recipe("[storm_nests]\nslots = 1\n")
    raw["shared"]["nwp_diagnostics"] = 0
    doc, receipt = storm_nests.expand(raw)
    assert doc["shared"]["nwp_diagnostics"] == 1 and raw["shared"]["nwp_diagnostics"] == 0
    assert any(note.startswith("the run takes nwp_diagnostics = 1 (0 asked for)") for note in receipt["notes"])
    from gpuwm.domain_wizard import experiment_from_text
    exp = experiment_from_text(storm_nests._emit(doc), source="rotation.toml")
    assert [domain.run.nwp_diagnostics for domain in exp.domains] == [1, 1]
    # The echo needs no rotation, a grid that has it is left alone, and so is a run without a nest.
    for table, given in (('[storm_nests]\nslots = 1\ndetector = "reflectivity"\n', 0), ("[storm_nests]\nslots = 1\n", 1),
                         ("[storm_nests]\nslots = 0\n", 0)):
        raw = _recipe(table)
        raw["shared"]["nwp_diagnostics"] = given
        doc, receipt = storm_nests.expand(raw)
        assert doc["shared"]["nwp_diagnostics"] == given
        assert not any("nwp_diagnostics" in note for note in receipt["notes"])


@pytest.mark.parametrize("given", [0, 1])
def test_a_run_without_storm_nests_keeps_its_rotation_setting(tmp_path, given):
    """Only storm nests switch nwp_diagnostics on: every other run has the value it asked for, at every door."""
    from gpuwm.config_authority import read_config_tables
    from gpuwm.domain_wizard import experiment_from_text
    raw = _recipe("")
    raw["shared"]["nwp_diagnostics"] = given
    text = storm_nests._emit(raw)
    config = tmp_path / "plain.toml"
    config.write_text(text, encoding="utf-8")
    assert storm_nests.for_door(config, tmp_path / "out") == config and config.read_text(encoding="utf-8") == text
    assert not (tmp_path / "out").exists()
    assert [domain.run.nwp_diagnostics for domain in experiment_from_text(text, source="plain").domains] == [given]
    # The table with no nest in it is such a run too.
    config.write_text(text + "\n[storm_nests]\nslots = 0\n", encoding="utf-8")
    copy = storm_nests.for_door(config, tmp_path / "out")
    assert read_config_tables(copy)["shared"]["nwp_diagnostics"] == given


@pytest.mark.parametrize("route", ["PreparedTreeSpawnChildPreparer", "RealSpawnChildPreparer"])
def test_a_nest_born_whole_takes_its_thermal_reference(monkeypatch, route):
    """diff_opt = 1: a nest born in the run stopped at its first step, "missing its original thermal reference"."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from gpuwm import native_wrf_contract, runtime
    from gpuwm.core import physics_continuation, radiation_composition
    from gpuwm.ingest import moved_lakes, nest_spawn_init

    taken = []
    monkeypatch.setattr(physics_continuation, "prime_coordinate_reference", lambda state, cfg: taken.append((state, cfg)))
    monkeypatch.setattr(physics_continuation, "seed_birth_accumulations", lambda *a, **k: {})
    monkeypatch.setattr(nest_spawn_init, "spawn_land_state_from_parent", lambda *a, **k: {"fields": {}, "receipt": {}})
    monkeypatch.setattr(native_wrf_contract, "native_landuse_identity", lambda static: {})
    monkeypatch.setattr(radiation_composition, "attach_modern_workspace", lambda *a: None)
    monkeypatch.setattr(moved_lakes, "carry_lakes", lambda *a, **k: None)
    for name, answer in (("_ground_in_force", {}), ("_birth_window", nullcontext()), ("rebuild_child_driver_from_land_state", 0.0)):
        monkeypatch.setattr(runtime, name, lambda *a, _answer=answer, **k: _answer)
    monkeypatch.setattr(runtime, "GeogSelection", SimpleNamespace(
        from_case_data=lambda *a, **k: SimpleNamespace(landuse_global_attrs=dict)), raising=False)
    preparer = object.__new__(getattr(runtime, route))
    preparer.exp = preparer.data = preparer._radiation_workspace = None
    preparer.model = SimpleNamespace(_prepared_by_grid_id={1: SimpleNamespace(static_fields={"HGT_M": 0})})
    preparer._landuse, preparer._slab_snow = {}, {}
    monkeypatch.setattr(preparer, "_publish", lambda *a: None, raising=False)
    state, run = SimpleNamespace(physics=None), SimpleNamespace(diff_opt=1)
    born = SimpleNamespace(state=state, static_fields={"HGT_M": 0})
    child, parent = SimpleNamespace(grid_id=2, run=run), SimpleNamespace(cfg=SimpleNamespace(grid_id=1))
    prepare = getattr(preparer, "_prepare", None) or preparer.prepare
    prepare(born, child, parent)
    assert taken == [(state, run)]
    prepare(born, child, parent, window=(slice(0, 4), slice(0, 4)))
    assert taken == [(state, run)]


def test_the_packaged_hrrr_recipe_with_storm_nests_computes_their_rotation(tmp_path):
    """``gpuwm go`` with ``--storm-nests`` writes this recipe out; it has nwp_diagnostics = 0 and stopped at the first look."""
    from gpuwm.config_authority import read_config_tables
    recipe = Path(storm_nests.__file__).parent / "data" / "recipes" / "hrrr_v4_gsd41.toml"
    assert read_config_tables(recipe)["shared"]["nwp_diagnostics"] == 0
    out, receipt = storm_nests.expand_config_file(recipe, tmp_path / "recipe.toml", slots_override=2)
    written = read_config_tables(out)
    assert written["shared"]["nwp_diagnostics"] == 1 and len(written["domain"]) == 3
    assert any(note.startswith("the run takes nwp_diagnostics = 1 (0 asked for)") for note in receipt["notes"])
