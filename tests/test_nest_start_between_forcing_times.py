"""A nest whose start_time lies between two forcing times is born from its running parent.

The run was refused: a late nest starts from the analysis of its start time, and between two forcing times there is
none.  Its parent has the weather of that time.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from gpuwm.experiment import build_experiment, load_experiment, validate_boundary_timing

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "moving_nest_20110427_static_2km.toml"
START = "2011-04-27T06:00:00"


def _case(tmp_path, nest="", *, cadence="cadence = 6", extra=""):
    text = CONFIG.read_text(encoding="utf-8")
    text = text[:text.index("[case_data]")].replace("grid_id = 2\n", f"grid_id = 2\n{nest}\n")
    assert START in text and "cadence = 6" in text
    path = tmp_path / "late.toml"
    path.write_text(text.replace("cadence = 6", cadence) + extra, encoding="utf-8")
    return path


def test_a_start_between_two_forcing_times_becomes_a_birth_at_that_time(tmp_path, capsys):
    exp = load_experiment(_case(tmp_path, "start_time = 2011-04-27T07:30:00"))
    nest = exp.domains[1]
    assert (nest.spawn.trigger, nest.spawn.at_s) == ("time", 5400.0)
    assert "born from d01 as it runs then" in capsys.readouterr().err
    validate_boundary_timing(exp, 21600)


def test_a_start_on_a_forcing_time_keeps_its_own_analysis(tmp_path, capsys):
    path = _case(tmp_path, "start_time = 2011-04-27T07:00:00", cadence="cadence = 1")
    nest = load_experiment(path).domains[1]
    assert nest.spawn is None and nest.start_time.hour == 7
    assert "born from" not in capsys.readouterr().err


def test_a_start_before_a_filtered_forecast_begins(tmp_path):
    """dfi_opt = 1 begins the forecast in the middle of its pass; the run found out behind the filter."""
    def check(start, dfi):
        path = _case(tmp_path, f"start_time = 2011-04-27T{start}:00", cadence="cadence = 1")
        path.write_text(path.read_text(encoding="utf-8").replace("[shared]\n", "[shared]\ndfi_time_dim = 5000\n" + dfi, 1),
                        encoding="utf-8")
        validate_boundary_timing(load_experiment(path), 3600)

    long = "dfi_fwdstop_seconds = 9000\n"
    with pytest.raises(ValueError, match="d02 starts 3600 s into the run, and with dfi_opt = 1 the forecast begins at 4500 s"):
        check("07:00", "dfi_opt = 1\n" + long)
    check("08:00", "dfi_opt = 1\n" + long)
    check("07:00", "dfi_opt = 1\ndfi_fwdstop_seconds = 7200\n")       # just as the forecast begins
    check("07:00", "dfi_opt = 3\ndfi_bckstop_seconds = -3600\n" + long)
    check("07:10", "dfi_opt = 1\n" + long)                            # between two forcing times: born from its parent


@pytest.mark.parametrize("start, filtered", [("", {1, 2}), ("start_time = 2011-04-27T07:00:00", {1}),
                                             ("start_time = 2011-04-27T07:10:00", {1})])
def test_only_a_nest_that_starts_with_the_run_is_priced_with_the_filter(tmp_path, start, filtered):
    from gpuwm.core.preflight import estimate_experiment
    path = _case(tmp_path, start, cadence="cadence = 1")
    path.write_text(path.read_text(encoding="utf-8").replace(
        "[shared]\n", "[shared]\ndfi_opt = 1\ndfi_fwdstop_seconds = 600\n", 1), encoding="utf-8")
    estimate = estimate_experiment(load_experiment(path))
    assert {one.grid_id for one in estimate.domains if any(item.category == "dfi" for item in one.items)} == filtered


def test_a_run_whose_nests_all_start_with_it_is_the_same_experiment(tmp_path):
    whole = load_experiment(_case(tmp_path))
    from gpuwm.experiment import born_between_forcing_times
    raw = {"experiment": {"start_time": whole.start_time, "run_seconds": whole.run_seconds},
           "domain": [{"grid_id": 1, "parent_id": 0}, {"grid_id": 2, "parent_id": 1}]}
    before = {key: repr(value) for key, value in raw.items()}
    assert born_between_forcing_times(raw, 21600.0, "x") == ()
    assert {key: repr(value) for key, value in raw.items()} == before


def test_a_case_file_goes_by_its_own_interval(tmp_path):
    """``[case_data] forcing_interval_s`` is the spacing of a run that names its own files."""
    from gpuwm.experiment import declared_forcing_interval

    assert declared_forcing_interval({"source": "gfs", "cadence": 6}, {"forcing_interval_s": 10800.0}) == 10800.0
    assert declared_forcing_interval({"source": "gfs", "cadence": 6}, {}) is None
    assert declared_forcing_interval({"source": "gfs", "cadence": 6}, None) == 21600.0
    assert declared_forcing_interval(None, None) is None


def test_where_only_the_files_know_the_spacing_the_stop_names_the_setting(tmp_path):
    import tomllib

    raw = tomllib.loads(_case(tmp_path, "start_time = 2011-04-27T07:30:00").read_text(encoding="utf-8"))
    for name in ("fetch", "static", "ingest"):
        raw.pop(name, None)
    exp = build_experiment(raw, "x")
    with pytest.raises(ValueError, match=r'write spawn = \{ trigger = "time", at_s = 5400.0 \}') as stopped:
        validate_boundary_timing(exp, 21600)
    assert "born from d01 as it runs" in str(stopped.value)


def test_its_own_moves_count_from_a_birth_at_a_time(tmp_path):
    move = "moves = [ { at_seconds = 7200.0, di_parent_cells = 2, dj_parent_cells = 1 } ]"
    nest = load_experiment(_case(tmp_path, f"start_time = 2011-04-27T07:30:00\n{move}")).domains[1]
    assert nest.spawn.at_s == 5400.0 and nest.follow.moves[0].di_parent_cells == 2
    with pytest.raises(ValueError, match="comes before d02 starts, 5400 s into the run"):
        load_experiment(_case(tmp_path, "start_time = 2011-04-27T07:30:00\n" + move.replace("7200", "3600")))
    with pytest.raises(ValueError, match="placed where its storm forms"):
        load_experiment(_case(
            tmp_path, 'spawn = { trigger = "uh", threshold = 50.0, earliest_s = 0.0, latest_s = 7200.0 }\n' + move))


INNER = """
[[domain]]
grid_id = 3
parent_id = 2
i_parent_start = 20
j_parent_start = 20
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 60
ny = 60
specified = false
nested = true
history_interval_s = 3600.0
cu_physics = 0
"""


def _two(tmp_path, outer, inner):
    path = _case(tmp_path, outer)
    path.write_text(path.read_text(encoding="utf-8") + INNER + inner + "\n", encoding="utf-8")
    return path


def test_a_nest_inside_it_is_born_from_it(tmp_path, capsys):
    exp = load_experiment(_two(
        tmp_path, "start_time = 2011-04-27T07:30:00", "start_time = 2011-04-27T07:30:00"))
    assert [dc.spawn.at_s for dc in exp.domains[1:]] == [5400.0, 5400.0]
    assert "inside d02, which is born during the run" in capsys.readouterr().err
    # On a forcing time or not: the grid around it has no analysis of its own to share.
    exp = load_experiment(_two(
        tmp_path, "start_time = 2011-04-27T07:30:00", "start_time = 2011-04-27T12:00:00"))
    assert [dc.spawn.at_s for dc in exp.domains[1:]] == [5400.0, 21600.0]


def test_a_nest_that_would_start_before_the_one_around_it_waits_for_it(tmp_path):
    """WRF starts it with its parent (nests_to_open); so does the spawn runner (tests/test_spawn_cascade.py)."""
    for inner, at_s in (("", 0.0), ("start_time = 2011-04-27T07:00:00", 3600.0)):
        exp = load_experiment(_two(tmp_path, "start_time = 2011-04-27T07:30:00", inner))
        assert [dc.spawn.at_s for dc in exp.domains[1:]] == [5400.0, at_s]
