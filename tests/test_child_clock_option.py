"""``gpuwm downscale --clock adaptive``: a derived child on the clock of a main domain, held by the ground under it.

THE BREAKAGE: a child derived with ``--point`` or ``--follow`` had a fixed step of 5 s per km whatever its parent ran,
720 steps an hour at 1 km where a main domain of the same suite took 309, and the variable step of a child with a file of
its own was held to nothing over steep ground.
"""
from dataclasses import fields, replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import downscale, offline_child_clock as clock
from gpuwm.config import RunConfig
from gpuwm.core.adaptive_clock import carries_storm_scale_step, storm_scale_max_step
from test_downscale_arwen_plus import child
from test_downscale_child_settings import _parsed


def derived(ratio=3, parent_dx=3000.0, *, adaptive=True, **parent):
    ran = child(use_theta_m=0, num_soil_layers=9, dt=5.0 * parent_dx / 1000.0)
    settings = {field.name: getattr(ran, field.name) for field in fields(RunConfig)}
    settings.update(dx=parent_dx, dy=parent_dx, **parent)
    return RunConfig(**downscale._derive_child_run_config(
        settings, parent={"dx": parent_dx, "dy": parent_dx}, ratio=ratio, child_nx=180, child_ny=150, run_seconds=3600.0,
        output_interval_s=900.0, clock_seconds=(60.0, 900.0), adaptive=adaptive))


@pytest.mark.parametrize("parent_dx, ratio, step, longest", [
    (3000.0, 3, 5.0, 12), (1000.0, 2, 2.5, 6), (1000.0, 3, 5 / 3, 4), (9000.0, 3, 15.0, 36), (12000.0, 2, 30.0, -1)])
@pytest.mark.parametrize("parent_adaptive", [False, True])
def test_the_childs_clock_is_a_main_domains_at_its_own_spacing(parent_dx, ratio, step, longest, parent_adaptive):
    cfg = derived(ratio, parent_dx, use_adaptive_time_step=parent_adaptive,
                  **(dict(target_cfl=0.7, max_time_step=9, min_time_step=9, starting_time_step=9) if parent_adaptive else {}))
    assert cfg.use_adaptive_time_step and cfg.dt == pytest.approx(step) and cfg.max_time_step == longest
    assert (cfg.starting_time_step, cfg.min_time_step, cfg.adaptive_nest_lattice) == (-1, -1, False)
    assert carries_storm_scale_step(cfg) == (longest > 0)
    long_step = (2.5, 1.10, 1, 2.2) if longest > 0 else (1.2, 0.84, 0, 1.0)
    assert (cfg.target_cfl, cfg.target_hcfl, cfg.zadvect_implicit, cfg.w_crit_cfl) == long_step


@pytest.mark.parametrize("parent_adaptive", [False, True])
def test_without_the_option_the_child_is_what_it_was(parent_adaptive):
    cfg = derived(adaptive=False, use_adaptive_time_step=parent_adaptive)
    assert not cfg.use_adaptive_time_step and cfg.dt == 5.0 and cfg.zadvect_implicit == 0 and cfg.max_time_step == -1


@pytest.mark.parametrize("dx, adaptive", [(3000.0, True), (1000.0, True), (500.0, True), (1000 / 3, True), (250.0, False)])
def test_the_new_suite_brings_its_child_the_adaptive_clock(dx, adaptive):
    """THE BREAKAGE: without the option a 1 km child of the suite took 88 s an hour where 43 do."""
    from gpuwm.named_suite import SUITES, adaptive_child_by_default

    ran = child(use_theta_m=0, num_soil_layers=9)
    assert not adaptive_child_by_default(ran, dx)       # every other suite keeps its fixed step
    for rows in SUITES.values():
        assert adaptive_child_by_default(SimpleNamespace(**rows), dx) is adaptive
        assert adaptive_child_by_default(SimpleNamespace(**{**rows, "rad_shade": False}), dx) is adaptive


def test_a_spacing_without_bounds_is_refused():
    with pytest.raises(ValueError, match="--clock adaptive cannot run this grid"):
        derived(3, 333.0)


def test_the_option_is_one_of_the_childs_settings():
    assert downscale.given_child_settings(_parsed("--clock", "adaptive")) == {"use_adaptive_time_step": True}
    assert downscale.given_child_settings(_parsed("--clock", "fixed")) == {"use_adaptive_time_step": False}
    with pytest.raises(downscale.OfflineChildContractError, match="--clock.*--child-config"):
        downscale.refuse_settings_beside_a_file(_parsed("--child-config", "c.toml", "--clock", "adaptive"))


class Winds(clock.ParentWinds):
    """The parent's files, as arrays: a wind of ``speed`` everywhere and in the last file ``later``."""
    speed, later, read = 20.0, 20.0, 0

    def _read(self, dataset, name, *, rows=0, cols=0):
        ny, nx, nz = 24, 30, 12
        if name == "HGT":
            return np.full((ny, nx), 300.0, np.float32)
        if name in ("U", "V"):
            return np.full((nz, ny + rows, nx + cols), dataset if name == "U" else 0.0, np.float32)
        heights = 9.81 * np.linspace(300.0, 16000.0, nz + 1, dtype=np.float32)[:, None, None]
        return np.broadcast_to(heights if name == "PHB" else 0.0 * heights, (nz + 1, ny, nx)).copy()


def on_the_ground(monkeypatch, cfg, *, slope=0.05, speed=20.0, later=None, geography=None, asked=None):
    from gpuwm import netcdf_bridge
    start = datetime(2024, 5, 21, 18)
    frames = tuple(SimpleNamespace(path=path, valid_time=start + timedelta(minutes=15 * n))
                   for n, path in enumerate((speed, speed, speed, speed, later or speed, 900.0)))
    opened = []

    class Open:
        def __init__(self, path):
            opened.append(path)
            self.path = path

        def __enter__(self):
            return self.path

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(netcdf_bridge, "open_dataset", Open)
    monkeypatch.setattr(clock, "ParentWinds", Winds)
    placement = SimpleNamespace(i_parent_start=10, j_parent_start=10, parent_grid_ratio=3, child_nx=90, child_ny=72)
    out = clock.clock_on_the_ground(
        cfg, SimpleNamespace(reading=SimpleNamespace(slope=slope)), SimpleNamespace(frames=frames, start_time=start),
        placement, geography=geography, asked=asked)
    assert 900.0 not in opened      # the file after the child's end is not its weather
    return out


def test_a_child_on_a_fixed_step_is_left_alone(monkeypatch):
    cfg = derived(adaptive=False)
    assert on_the_ground(monkeypatch, cfg, slope=0.9)[0] is cfg


@pytest.mark.parametrize("mode", ["pinned", "measured", "local_face"])
def test_steep_ground_and_a_strong_wind_hold_the_step(monkeypatch, mode):
    cfg = replace(derived(), terrain_clock=mode)
    calm, (reading,) = on_the_ground(monkeypatch, cfg, slope=0.02, speed=8.0)
    assert calm.max_time_step == storm_scale_max_step(1000.0) == 12 and reading.crest is not None
    steep, _ = on_the_ground(monkeypatch, cfg, slope=0.7, speed=45.0)
    assert 0 < steep.max_time_step / max(steep.max_time_step_den, 1) <= 8 and steep.dt <= cfg.dt


def test_the_wind_of_a_later_file_counts(monkeypatch):
    """The storm's own jet arrives after the start: |u| + |v| = 140 m/s holds 1.25 * 1000 / 140 = 8.92 s."""
    held, _ = on_the_ground(monkeypatch, replace(derived(), terrain_clock="pinned"), slope=0.02, speed=20.0, later=140.0)
    assert held.max_time_step / held.max_time_step_den == pytest.approx(8.92)


def test_the_childs_own_steeper_ground_is_read_again(monkeypatch):
    asked = replace(derived(), terrain_clock="pinned")
    first, _ = on_the_ground(monkeypatch, asked, slope=0.02, speed=45.0)
    assert first.max_time_step == 12

    def ground(rise):
        terrain = np.zeros((72, 90), np.float32)
        terrain[:, 45:] = rise
        return SimpleNamespace(terrain=terrain, fields={"HGT_M": terrain})

    flat, none = on_the_ground(monkeypatch, first, slope=0.02, speed=45.0, geography=ground(1.0), asked=asked)
    assert flat is first and none == ()
    steep, (reading,) = on_the_ground(monkeypatch, first, slope=0.02, speed=45.0, geography=ground(800.0), asked=asked)
    assert steep.max_time_step == 8 and steep.dt == first.dt and reading.slope > 0.5
