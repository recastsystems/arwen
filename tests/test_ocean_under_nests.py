"""Which sea a nest may ask for in its file."""
from __future__ import annotations

import pytest


def _file(*, nest="", more=""):
    return f"""
[experiment]
name = "sea"
start_time = 2024-02-03T00:00:00
run_seconds = 3600.0
restart_interval_s = 0.0
[projection]
map_proj = "lambert"
ref_lat = 46.0
ref_lon = -58.0
truelat1 = 36.0
truelat2 = 56.0
stand_lon = -58.0
[shared]
nz = 49
ztop = 20000.0
sf_sfclay_physics = 1
ocean_config = "outer.toml"
[[domain]]
grid_id = 1
parent_id = 0
i_parent_start = 1
j_parent_start = 1
parent_grid_ratio = 1
parent_time_step_ratio = 1
nx = 120
ny = 120
time_step = 60
dx = 12000.0
specified = true
nested = false
history_interval_s = 3600.0
[[domain]]
grid_id = 2
parent_id = 1
i_parent_start = 40
j_parent_start = 40
parent_grid_ratio = 3
parent_time_step_ratio = 3
nx = 102
ny = 102
specified = false
nested = true
history_interval_s = 3600.0
{nest}
{more}
"""


def _load(tmp_path, text):
    from gpuwm.experiment import load_experiment

    for name in ("outer.toml", "nest.toml"):
        (tmp_path / name).write_text("[ocean]\nprepared = 'sea'\n")
    path = tmp_path / "case.toml"
    path.write_text(text)
    return load_experiment(path)


MOVE = "[relocation]\nenabled = true\ngrid_id = 2\n[[relocation.move]]\nat_seconds = 1800.0\ndi_parent_cells = 2\ndj_parent_cells = 0\n"


def test_a_fixed_nest_may_name_its_own_sea(tmp_path):
    exp = _load(tmp_path, _file(nest='ocean_config = "nest.toml"'))
    assert [domain.run.ocean_config.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] for domain in exp.domains] == ["outer.toml", "nest.toml"]


def test_a_moving_nest_runs_over_the_outer_sea_and_not_over_one_of_its_own(tmp_path):
    assert _load(tmp_path, _file(more=MOVE)).domains[1].run.ocean_config.endswith("outer.toml")
    with pytest.raises(ValueError, match="prepared for one place"):
        _load(tmp_path, _file(nest='ocean_config = "nest.toml"', more=MOVE))
