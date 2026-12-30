"""[hydro] grid_id: the rivers of a nest over the catchment, and a line for every grid that runs without.

The hydrology used to belong to grid 1 by a fixed number; a nest ran without rivers and nothing said so.
"""
from types import SimpleNamespace

import pytest

from gpuwm.hydro import door, runtime
from gpuwm.hydro.driver import ResidentHydroDriver, Stage

TREE = """
[experiment]
name = "catchment"
start_time = 2023-03-31T18:00:00
run_seconds = 1800.0
restart_interval_s = 0

[projection]
map_proj = "lambert"
ref_lat = 37.0
ref_lon = -91.0
truelat1 = 38.0
truelat2 = 39.0
stand_lon = -97.5

[shared]
nz = 40
ztop = 20000.0
sf_surface_physics = 2
sf_sfclay_physics = 1
bl_pbl_physics = 1
mp_physics = 8
moist = true
ra_lw_physics = 4
ra_sw_physics = 4

[[domain]]
grid_id = 1
parent_id = 0
i_parent_start = 1
j_parent_start = 1
parent_grid_ratio = 1
parent_time_step_ratio = 1
history_interval_s = 900.0
nx = 60
ny = 50
dx = 9000.0
dy = 9000.0
time_step = 36

[[domain]]
grid_id = 2
parent_id = 1
i_parent_start = 15
j_parent_start = 12
parent_grid_ratio = 3
parent_time_step_ratio = 3
history_interval_s = 900.0
nx = 60
ny = 48
"""


def tree(tmp_path, *more):
    path = tmp_path / "experiment.toml"
    path.write_text(TREE + "\n".join(more))
    return path


def load(path):
    from gpuwm.experiment import load_experiment
    return load_experiment(path)


def test_the_door_cuts_the_network_out_for_the_chosen_grid(tmp_path):
    path = tree(tmp_path, "[hydro]", "enabled = true", "grid_id = 2")
    outer, nest = door.domain_geometry(path), door.domain_geometry(path, 2)
    assert (outer["nx"], outer["ny"], outer["dx_m"]) == (60, 50, 9000.0) and "grid_id" not in outer
    assert (nest["nx"], nest["ny"], nest["dx_m"], nest["interval_seconds"]) == (60, 48, 3000.0, 12.0)
    assert outer["south"] < nest["south"] < nest["north"] < outer["north"]
    assert nest["parent_grid_contract"] != outer["parent_grid_contract"] and nest["grid_key"] != outer["grid_key"]
    asked = door.decide(settings=runtime.read_settings(path), requested=None, config_path=path)
    assert asked["footprint"]["grid_id"] == 2 and asked["footprint"]["dx_m"] == 3000.0
    assert "grid 2" in runtime.check_line(path)


@pytest.mark.parametrize("value", ["0", "true", "2.0", '"d02"'])
def test_a_grid_is_a_number_of_the_forecast(tmp_path, value):
    with pytest.raises(ValueError, match=r"grid_id .* must be the number of one of the forecast's grids"):
        load(tree(tmp_path, "[hydro]", "enabled = true", f"grid_id = {value}"))


def test_a_grid_the_forecast_does_not_have_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r"grid_id = 3 .* has no such grid. It has 1, 2\."):
        load(tree(tmp_path, "[hydro]", "enabled = true", "grid_id = 3"))


def moving(**more):
    grid = lambda number, parent, **kw: SimpleNamespace(
        grid_id=number, parent_id=parent, follow=kw.get("follow"), spawn=kw.get("spawn"), run=SimpleNamespace(dt=1.0))
    return SimpleNamespace(relocation=None, domains=[
        grid(1, 0), grid(2, 1), grid(3, 1, follow=object()), grid(4, 3), grid(5, 1, spawn=object())])


@pytest.mark.parametrize("grid, why", [
    (3, "this nest moves, and a river network does not move with a storm"),
    (4, "this nest moves with d03, the nest around it, and a river network does not move"),
    (5, "this nest is born during the forecast")])
def test_a_nest_that_does_not_stay_cannot_carry_the_rivers(grid, why):
    exp = moving()
    with pytest.raises(ValueError, match=why) as stop:
        runtime.check_grid(grid, exp.domains, None, source="run.toml")
    assert "leave grid_id out: the outermost grid covers this nest's ground" in str(stop.value)
    runtime.check_grid(2, exp.domains, None, source="run.toml")


def test_every_grid_without_rivers_gets_a_line():
    exp = moving()
    assert runtime.grid_lines(exp) == []
    with runtime.settings_scope({"enabled": True}):
        lines = runtime.grid_lines(exp)
        assert [line[:29] for line in lines] == [f"hydro: d0{n} feeds no rivers; the"[:29] for n in (2, 3, 4, 5)]
        assert lines[0].endswith("set [hydro] grid_id = 2.") and lines[1].endswith(
            "This nest moves, and a river network does not move with a storm; d01 covers its ground.")
        assert runtime.grid_lines(SimpleNamespace(domains=exp.domains[:1], relocation=None)) == []
    with runtime.settings_scope({"enabled": True, "grid_id": 2}):
        assert runtime.grid_lines(exp)[0].startswith("hydro: d01 feeds no rivers; the hydrology takes its runoff from d02.")
    with runtime.settings_scope({"enabled": True, "grid_id": 3}), pytest.raises(ValueError, match="does not move"):
        runtime.grid_lines(exp)


def test_the_chosen_grid_gets_the_hydrology_and_the_others_none(monkeypatch):
    made = []

    def prepare(settings, *, state, physics, device_id, mode):
        made.append(settings["grid_id"])
        stage = SimpleNamespace(arrays={}, restart_identity={}, advance=lambda dt, stream=None: None)
        return ResidentHydroDriver(device_id=0, interval_seconds=12.0, identity={}, parent_grid_id=settings["grid_id"],
                                   after=[Stage("runoff", stage, stage.advance)])

    monkeypatch.setattr(runtime, "prepare", prepare)
    monkeypatch.setattr("gpuwm.hydro.cost.attach", lambda physics: None)
    field = SimpleNamespace(device=SimpleNamespace(id=0))
    with runtime.settings_scope({"enabled": True, "grid_id": 2}):
        for grid in (1, 2, 3):
            physics = SimpleNamespace(hydro=None, fields={"t2": field}, noahmp_geometry=None, bldt_seconds=12.0)
            hydro = runtime.attach_parent(physics, None, SimpleNamespace(grid_id=grid, sf_surface_physics=2, ny=4, nx=4))
            assert (hydro is not None) is (grid == 2) and physics.hydro is hydro
    assert made == [2] and hydro is None


def test_reports_and_prices_follow_the_chosen_grid(monkeypatch):
    from gpuwm import runtime as routes
    from gpuwm.hydro import memory
    blocks = {f"d0{n}": {"hydro_cost": n, "hydro_products": n} for n in (1, 2)}
    assert routes._hydro_run_receipts(blocks)["hydro_cost"] == 1
    asked = []
    monkeypatch.setattr(memory, "plan", lambda settings, context: asked.append(context.parent_shape) or memory.HydroMemoryPlan(context, (), (), ""))
    monkeypatch.setattr(runtime, "resolve_settings", lambda settings: dict(settings, numerics="fast"))
    grids = [SimpleNamespace(grid_id=n, run=SimpleNamespace(dt=9.0, bldt=0.0, nz=40, ny=10 * n, nx=20 * n)) for n in (1, 2)]
    exp = SimpleNamespace(domains=grids, root=grids[0], run_seconds=60.0)
    with runtime.settings_scope({"enabled": True, "grid_id": 2}):
        assert routes._hydro_run_receipts(blocks)["hydro_cost"] == 2
        memory.forecast_plan(exp)
        assert memory.forecast_plan(SimpleNamespace(domains=grids[:1], root=grids[0], run_seconds=60.0)) is None
    with runtime.settings_scope({"enabled": True}):
        memory.forecast_plan(exp)
    assert asked == [(40, 20, 40), (40, 10, 20)]
