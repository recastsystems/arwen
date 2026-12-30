"""A WRF namelist column written in an experiment file is refused by name."""
import copy
import datetime

import pytest

from gpuwm.experiment import build_experiment, build_experiment_from_config_tables


def _tables():
    return {
        "experiment": {"name": "lists", "start_time": datetime.datetime(2026, 3, 15),
                       "run_seconds": 3600.0, "restart_interval_s": 0.0},
        "shared": {"nz": 20, "ztop": 16000.0, "sf_sfclay_physics": 1, "sf_surface_physics": 2,
                   "bl_pbl_physics": 1, "mp_physics": 8, "moist": True, "ra_physics": 4},
        "domain": [
            {"grid_id": 1, "parent_id": 0, "i_parent_start": 1, "j_parent_start": 1, "parent_grid_ratio": 1,
             "parent_time_step_ratio": 1, "nx": 60, "ny": 60, "time_step": 15, "dx": 3000.0,
             "history_interval_s": 3600.0},
            {"grid_id": 2, "parent_id": 1, "i_parent_start": 20, "j_parent_start": 20, "parent_grid_ratio": 3,
             "parent_time_step_ratio": 3, "nx": 45, "ny": 45, "history_interval_s": 3600.0}]}


@pytest.mark.parametrize("key,column,said", [
    ("mp_physics", [8, 8], "write mp_physics = 8 there, and a domain that differs states mp_physics in its own"),
    ("cu_physics", [1, 0], r"write cu_physics = 1 there and cu_physics = 0 in the \[\[domain\]\] table of d02"),
    ("bl_pbl_physics", [5, 0], r"bl_pbl_physics = 0 in the \[\[domain\]\] table of d02"),
    ("lightning_option", [1], "write lightning_option = 1 there"),
    ("diff_6th_opt", [2, 0], r"diff_6th_opt = 0 in the \[\[domain\]\] table of d02"),
    ("moist", [True, True], "write moist = true there"),
    ("sf_surface_physics", [2, 2], "write sf_surface_physics = 2 there, one value for the whole tree")])
@pytest.mark.parametrize("fetch", [None, {"source": "hrrr"}])
def test_a_namelist_column_in_shared_says_where_each_value_goes(tmp_path, key, column, said, fetch):
    raw = _tables()
    raw["shared"][key] = column
    if fetch is not None:
        raw["fetch"] = fetch
    with pytest.raises(ValueError, match=said):
        build_experiment_from_config_tables(raw, source="case.toml", base_dir=tmp_path)


def test_a_column_in_a_domain_table_names_the_domain():
    raw = _tables()
    raw["domain"][1]["cu_physics"] = [1, 0]
    with pytest.raises(ValueError, match=r"cu_physics in \[\[domain\]\] grid_id=2 of case.toml must be one number, "
                                         r"not a list, got \[1, 0\]; .* write that domain's one value"):
        build_experiment(raw, source="case.toml")


def test_every_column_of_a_case_file_is_named_at_once(tmp_path):
    from gpuwm.case_data import load_experiment_case_bytes
    with pytest.raises(ValueError) as refused:
        load_experiment_case_bytes(b"[shared]\nmp_physics = [8, 8]\nmoist = [true, false]\n[[domain]]\ngrid_id = 1\n"
                                   b"[[domain]]\ngrid_id = 2\n", source="case.toml", base_dir=tmp_path)
    said = str(refused.value)
    assert "mp_physics in [shared] of case.toml must be one number, not a list, got [8, 8]; write mp_physics = 8" in said
    assert "moist = true there and moist = false in the [[domain]] table of d02" in said


def test_the_remedy_loads_and_lists_that_are_lists_stay():
    raw = _tables()
    raw["shared"].update(cu_physics=1, eta_levels=[1 - k / 20 for k in range(21)], p_top=5000.0,
                         chem_sets=[], press_levels=[85000.0, 50000.0])
    raw["domain"][1]["cu_physics"] = 0
    exp = build_experiment(copy.deepcopy(raw), source="case.toml")
    assert [domain.run.cu_physics for domain in exp.domains] == [1, 0]
    assert exp.root.run.press_levels == (85000.0, 50000.0)
