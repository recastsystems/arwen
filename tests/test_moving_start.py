"""A moving child's start is made around the ground the carry replaces, with the words of a whole start."""

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import moving_analysis, moving_start, moving_window
from gpuwm import offline_child as child
from gpuwm.offline_child_carry import _plan

#: Made for every column: no checkpoint holds the terrain, the base state or the map.
EVERYWHERE = {"MUB", "PB", "PHB", "HGT", "MU", "MAPFAC_M", "MAPFAC_U", "MAPFAC_V", "F", "E", "SINALPHA", "COSALPHA",
              "XLAT", "XLONG"}


def _case(tmp_path, *, moist, pressure, nx=63, ny=54, width=5, nz=12, mp=8, numbers=None, **settings):
    import netCDF4
    from test_offline_child_vertical import _cfg, _deep_history, _ladder, _physics_binding

    rng, paths = np.random.default_rng(26), []
    for step in range(2):
        paths.append(tmp_path / f"parent{step}.nc")
        _deep_history(paths[-1], datetime(2001, 1, 1) + timedelta(minutes=step), nz=8, nx=35, ny=33)
        with netCDF4.Dataset(paths[-1], "a") as held:
            for name in ("MU", "U", "V"):
                held[name][:] += rng.normal(size=held[name].shape).astype("f4")
            for name in ("QRAIN", "QSNOW"):
                held[name][:] = rng.uniform(0, 5e-3, size=held[name].shape)
            if moist:
                held.USE_THETA_M = 1
                held.createVariable("THM", "f4", held["T"].dimensions)[:] = held["T"][:]
            for name, value in (numbers or {}).items():
                if name not in held.variables:
                    held.createVariable(name, "f4", held["MU" if name.endswith("2D") else "T"].dimensions)
                held[name][:] = value
    levels = _ladder(nz, 2.2)
    cfg = _cfg(nz, nx=nx, ny=ny, spec_zone=1, relax_zone=width - 1, spec_bdy_width=width, eta_levels=levels,
               use_theta_m=moist, mp_physics=mp, **settings)
    ground = SimpleNamespace(terrain=rng.uniform(250, 450, size=(ny, nx)), receipt={}, keeps_parent_pressure=pressure == "parent",
                             weighs_all_water=pressure == "all-water")
    binding = _physics_binding(tmp_path, mp=mp)
    place = child.OfflineChildPlacement(35, 33, nx, ny, 3, 6, 6)
    options = dict(child_cfg=cfg, child_eta_levels=levels, geography=ground, backend="cpu")

    def start(**more):
        return child.interpolate_parent_initial_state(paths[0], place, physics_binding=binding, **options, **more)

    def edges(initial):
        contract = child.validate_parent_history(paths, max_boundary_interval_seconds=60, physics_binding=binding)
        return child.build_offline_lateral_boundaries(contract, place, spec_bdy_width=width, spec_zone=1,
                                                      relax_zone=width - 1, initial_state=initial, **options)
    return cfg, start, edges


def _same_where_it_is_read(cfg, shift, whole, part):
    kept = moving_start.kept_ground(cfg, shift)
    assert set(part.fields) == set(whole.fields) and set(part.microphysics) == set(whole.microphysics)
    left_out = 0
    for name, value in {**whole.fields, **whole.microphysics}.items():
        value, other = np.asarray(value), np.asarray(part.fields.get(name, part.microphysics.get(name)))
        assert (other.shape, other.dtype) == (value.shape, value.dtype), name
        if value.ndim < 2 or name in EVERYWHERE:
            assert other.tobytes() == value.tobytes(), name
            continue
        read = np.ones(value.shape[-2:], bool)
        read[kept] = False
        assert np.array_equal(other[..., read], value[..., read]), name
        left_out += not np.array_equal(other, value)
        # The carry replaces every cell that was left out, and the ring rule never asks for one.
        window = _plan(cfg, shift).window(value.shape)
        replaced = np.zeros(value.shape[-2:], bool)
        replaced[window[0][0], window[1][0]] = True
        assert (read | replaced).all(), name
    assert left_out > 3
    assert part.receipt["terrain"]["columns_made"] == cfg.nx * cfg.ny - (
        (kept[0].stop - kept[0].start) * (kept[1].stop - kept[1].start))


@pytest.mark.parametrize("moist", [0, 1])
@pytest.mark.parametrize("pressure", [None, "parent", "all-water"])
@pytest.mark.parametrize("shift", [(0, 0), (6, 3), (-9, 3), (3, -12), (-3, -6), (0, 9)])
def test_every_column_the_new_place_reads_has_the_words_of_a_whole_start(tmp_path, moist, pressure, shift):
    cfg, start, edges = _case(tmp_path, moist=moist, pressure=pressure)
    whole, part = start(), start(_kept=moving_start.kept_ground(cfg, shift))
    _same_where_it_is_read(cfg, shift, whole, part)
    assert whole.receipt["terrain"].get("pressure") == part.receipt["terrain"].get("pressure")
    assert ("weight" in str(whole.receipt["terrain"].get("pressure"))) == (pressure == "all-water")
    first, second = edges(whole).boundaries, edges(part).boundaries
    for one, other in zip(first.intervals, second.intervals, strict=True):
        assert one.end_frame_sha256 == other.end_frame_sha256
        for name, held in one.fields.items():
            for side in ("west", "east", "south", "north"):
                a, b = getattr(held, side), getattr(other.fields[name], side)
                assert a.value.tobytes() == b.value.tobytes() and a.tendency.tobytes() == b.tendency.tobytes(), (name, side)


#: What a parent of the scheme writes beside the fields every parent here has.
WRITTEN = {18: ("QHAIL", "QNDROP", "QNRAIN", "QNICE", "QNSNOW", "QNGRAUPEL", "QNHAIL", "QVGRAUPEL", "QVHAIL"),
           28: ("QNCLOUD", "QNRAIN", "QNICE", "QNWFA2D", "QNIFA2D")}


def test_a_rime_factor_is_limited_by_the_parents_largest(tmp_path):
    ice, factor = np.full((33, 35), 1e-5, "f4"), _in_the_middle(40.0)
    ice[::3] = 0.0
    factor[::2, ::5] = 7.0
    cfg, start, _edges = _case(tmp_path, moist=0, pressure=None, mp=5, numbers={"QICE": ice, "F_RIMEF_PHY": factor})
    whole, part = start(), start(_kept=moving_start.kept_ground(cfg, (6, 3)))
    assert np.asarray(whole.fields["F_RIMEF_PHY"]).max() > 8 and np.asarray(whole.fields["F_RIMEF_PHY"]).min() == 1
    _same_where_it_is_read(cfg, (6, 3), whole, part)


@pytest.mark.parametrize("pressure", [None, "parent", "all-water"])
@pytest.mark.parametrize("own", [{"etac": 0.3}, {"hybrid_opt": 0}])
def test_a_child_on_its_own_coordinate(tmp_path, pressure, own):
    cfg, start, _edges = _case(tmp_path, moist=1, pressure=pressure, **own)
    whole, part = start(), start(_kept=moving_start.kept_ground(cfg, (6, 3)))
    assert whole.receipt["vertical_remap"]["parent_hybrid_opt"] == 2
    assert all(whole.receipt[name] == value for name, value in own.items())
    _same_where_it_is_read(cfg, (6, 3), whole, part)


def _in_the_middle(value):
    out = np.zeros((33, 35), "f4")
    out[14:18, 15:19] = value
    return out


@pytest.mark.parametrize("mp,numbers,made_whole", [
    (18, {"QNCCN": 4.08e8}, False),
    (18, {"QNCCN": _in_the_middle(4.08e8)}, True),
    (18, {"QNCCN": 0.0}, True),
    (28, {"QNWFA": 3e8, "QNIFA": 1e6}, False),
    (28, {"QNWFA": 3e8, "QNIFA": _in_the_middle(1e6)}, True)])
def test_a_number_a_scheme_judges_by_its_largest_is_judged_as_after_a_whole_start(tmp_path, mp, numbers, made_whole):
    cfg, start, _edges = _case(tmp_path, moist=0, pressure=None, mp=mp,
                               numbers={**dict.fromkeys(WRITTEN[mp], 0.0), **numbers})
    whole, part = start(), start(_kept=moving_start.kept_ground(cfg, (6, 3)))
    assert ("columns_made" not in part.receipt["terrain"]) == made_whole
    judged = [name for name in ("qnn", "nwfa", "nifa") if name in whole.microphysics]
    assert len(judged) == len(numbers)
    for name in judged:
        assert (np.asarray(part.microphysics[name]).max() >= 1) == (np.asarray(whole.microphysics[name]).max() >= 1), name
    if made_whole:
        for name, value in {**whole.fields, **whole.microphysics}.items():
            other = part.fields.get(name, part.microphysics.get(name))
            assert np.asarray(other).tobytes() == np.asarray(value).tobytes(), name


@pytest.mark.parametrize("shift", [(40, 0), (0, -30), (63, 54), (200, 0)])
def test_a_far_move_starts_whole(shift):
    assert moving_start.kept_ground(SimpleNamespace(nx=63, ny=54, spec_zone=1, spec_bdy_width=5, grid_id=2), shift) is None


@pytest.mark.parametrize("shift,served", [((6, 3), True), ((3, 6), False), ((0, 0), False), (None, False)])
def test_a_part_of_a_start_serves_its_own_move_only(tmp_path, monkeypatch, shift, served):
    from gpuwm.core import regional_speed

    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(moving_analysis, "_identity", lambda *given: "same")
    path = tmp_path / "frame"
    path.write_bytes(b"parent")
    cfg = SimpleNamespace(nx=63, ny=54, spec_zone=1, spec_bdy_width=5, grid_id=2, eta_levels=(1.0, 0.0))
    frame, ground = SimpleNamespace(path=path), object()
    contract = SimpleNamespace(frames=[frame], physics_binding=SimpleNamespace(receipt=dict))
    from dataclasses import make_dataclass
    initial, tables = make_dataclass("I", ["receipt"])({}), make_dataclass("T", ["frame_receipts"])(({},))
    with moving_window.window_scope(True):
        slot = moving_window._current.get()
        slot.ready = "same", ground, (moving_window._stamp(path),), initial, tables
        slot.kept = moving_start.kept_ground(cfg, (6, 3))
        taken = moving_analysis.take(contract, None, cfg, "cpu", ground, SimpleNamespace(policy="linear"), shift=shift)
    assert (taken is not None) == served
