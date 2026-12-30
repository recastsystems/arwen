"""Which files a forecast leaves beside its history does not depend on the loop that steps it.

One small domain with stations, pressure and height levels, means and extremes, through both loops of ``gpuwm run``:
the one of a single domain on a fixed step and the executor that takes nests, an adaptive step and the prepared runs of
``gpuwm go`` and ``gpuwm sim``.  THE BREAKAGE: up to 3.1.3 the first of them took every one of these settings and left
none of the files, and the second put the level files into the folder above the run's.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gpu

SECONDS = 120.0


def _case(folder):
    from idealised_parent_fixture import _experiment, _parent_run, _synthetic_land, _terrain, _wire
    from gpuwm.core.grid import make_vertical_coord

    (folder / "stations").write_text("#\n# 24 characters for name | pfx |  LAT  |   LON  |\n#\n"
                                     "Near the middle           mid1   35.000  -97.000\n")
    run = replace(_parent_run(), run_seconds=SECONDS, output_interval_s=60.0, tslist=str(folder / "stations"),
                  p_lev_diags=1, press_levels=(85000.0, 50000.0), auxhist23_interval_s=60.0,
                  z_lev_diags=1, z_levels=(500.0, 3000.0), auxhist22_interval_s=60.0,
                  mean_diag=1, mean_freq=2, mean_interval=1, output_diagnostics=1, auxhist3_interval=1)
    exp = _experiment(run)
    exp = replace(exp, run_seconds=SECONDS, domains=(replace(exp.root, run=run, history_interval_s=60.0),))
    model, root, *_ = _wire(exp, attach_nest=False)
    static, surface, _ = _synthetic_land(run, _terrain(run))
    prepared = SimpleNamespace(
        cfg=run, grid=root.grid, static_fields=static, surface=surface, streamed_store=None, geog_selection=None,
        initialization_receipt=None, initial_result=SimpleNamespace(
            state=root.state, coord=make_vertical_coord(run.nz), initial_perturbation=None))
    return exp, prepared, model


def _fixed(folder):
    from gpuwm import runtime
    exp, prepared, _ = _case(folder)
    runtime.integrate_prepared_case(folder / "run", prepared, start_time=exp.start_time, output_title="side files",
                                    run_seconds=SECONDS, history_interval_s=60.0)


def _scheduled(folder):
    from gpuwm import runtime
    exp, prepared, model = _case(folder)
    model._prepared_by_grid_id = {1: prepared}
    runtime._run_built_experiment(exp, SimpleNamespace(output_title="side files"), folder / "run", model)


def _beside(folder):
    """The side files of the run's folder, by name; any that lie elsewhere are named with their place."""
    return sorted(str(path.relative_to(folder)).removeprefix("run/") for path in folder.rglob("*")
                  if path.is_file() and path.parent.name != "ready" and path.name.startswith(("auxhist", "mid1.")))


def test_both_loops_leave_the_same_files_in_the_folder_of_the_run(tmp_path):
    left = {}
    for name, loop in (("fixed", _fixed), ("scheduled", _scheduled)):
        (tmp_path / name).mkdir()
        loop(tmp_path / name)
        left[name] = _beside(tmp_path / name)
    stamps = [f"2024-05-21_21:0{minute}:00" for minute in range(3)]
    assert left["fixed"] == left["scheduled"] == sorted(
        [f"auxhist{stream}_d01_{stamp}" for stream in (3, 22, 23) for stamp in stamps]
        + [f"auxhist5_d01_{stamp}" for stamp in stamps[1:]] + ["auxhist-level-output.json"]
        + [f"mid1.d01.{kind}" for kind in ("PH", "PR", "QV", "TH", "TS", "UU", "VV", "WW")])
