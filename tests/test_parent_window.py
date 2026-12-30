"""A nest prepared from the part of its parent under it, against one prepared from the whole files."""

from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm import offline_child as child
from gpuwm import parent_window
from gpuwm.io import ncdata
from test_offline_child import _physics_binding
from test_offline_child_vertical import _cfg, _deep_history, _ladder

NX, NY, NZ = 46, 41, 7


def _packed(path):
    """The same file as the model writes it by default: compressed, in blocks."""
    out = path.with_suffix(".packed")
    with netCDF4.Dataset(path) as source, netCDF4.Dataset(out, "w", format="NETCDF4_CLASSIC") as target:
        target.setncatts({name: source.getncattr(name) for name in source.ncattrs()})
        for name, dimension in source.dimensions.items():
            target.createDimension(name, len(dimension))
        for name, variable in source.variables.items():
            chunks = [min(16, n) if d.startswith(("south", "west")) else n
                      for d, n in zip(variable.dimensions, variable.shape)]
            made = target.createVariable(name, variable.dtype, variable.dimensions, zlib=True, shuffle=True,
                                         chunksizes=chunks or None)
            made.setncatts({key: variable.getncattr(key) for key in variable.ncattrs()})
            made[...] = variable[...]
    out.replace(path)


def _archive(tmp_path, *, mp=8, packed=False, change=None, place=(17, 13), nest=(33, 27)):
    paths = [tmp_path / f"parent-{i}.nc" for i in range(3)]
    for i, path in enumerate(paths):
        _deep_history(path, datetime(2000, 1, 1) + timedelta(minutes=5 * i), nz=NZ, nx=NX, ny=NY)
        with netCDF4.Dataset(path, "a") as ds:
            rng = np.random.default_rng(300 + i)
            for name in ("U", "V", "W", "PH", "MU", "MUB", "T", "PB"):
                field = ds[name]
                field[:] = field[:] + rng.uniform(-0.2, 0.2, field.shape)
            for name in ("QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP"):
                field = ds[name]
                field[:] = rng.choice([0.0, 0.0, 1.0], size=field.shape) * 10.0 ** rng.uniform(-12, -4, field.shape)
                # The largest value lies far from the nest: the clamp's scale is still the whole parent's.
                field[0, 2, 2, 3] = 7.0e-3
            if change is not None:
                change(ds, i)
        if packed:
            _packed(path)
    contract = child.validate_parent_history(
        paths, max_boundary_interval_seconds=900, physics_binding=_physics_binding(tmp_path, mp=mp))
    placement = child.OfflineChildPlacement(parent_nx=NX, parent_ny=NY, child_nx=nest[0], child_ny=nest[1],
                                            parent_grid_ratio=3, i_parent_start=place[0], j_parent_start=place[1])
    return contract, placement


def _same(actual, expected, what):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, what
    assert actual.tobytes() == expected.tobytes(), what


def _told(receipt):
    """A receipt without its clock."""
    return {name: value for name, value in dict(receipt).items() if name != "seconds"}


def _compare(contract, placement, backend, *, terrain=False, remap=False, target=8, batch_levels=None):
    levels = _ladder(11) if remap else None
    nx, ny = placement.child_nx, placement.child_ny
    cfg = replace(_cfg(11 if remap else NZ, eta_levels=levels), nx=nx, ny=ny, mp_physics=target)
    opts = dict(target_mp_physics=target, child_cfg=cfg, child_eta_levels=levels, backend=backend,
                batch_levels=batch_levels)
    if terrain:
        opts["geography"] = SimpleNamespace(terrain=np.full((ny, nx), 400.0), receipt={})
    frames = parent_window.ParentFrames.of(contract, placement, cfg)
    assert frames is not None
    read = []
    whole_way = frames._read
    frames._read = lambda path: read.append(path) or whole_way(path)
    first = contract.frames[0].path
    for build in (child.interpolate_parent_initial_state, child.interpolate_parent_boundary_snapshot):
        kwargs = dict(opts, physics_binding=contract.physics_binding)
        whole, part = build(first, placement, **kwargs), build(first, placement, _frames=frames, **kwargs)
        for kind in ("fields", "microphysics"):
            expected, actual = getattr(whole, kind, {}), getattr(part, kind, {})
            assert actual.keys() == expected.keys()
            for name in expected:
                _same(actual[name], expected[name], name)
        assert _told(part.receipt).keys() == _told(whole.receipt).keys()
        for name in ("hybrid_opt", "etac", "p_top", "geometry_sha256", "vertical_remap"):
            assert part.receipt.get(name) == whole.receipt.get(name), name
        # In how many bands of rows the conversion went follows from the rows there are.
        converted = [{name: value for name, value in dict(one.receipt.get("conversion") or {}).items()
                      if name not in ("chunk_rows", "chunks", "host_chunked")} for one in (part, whole)]
        assert converted[0] == converted[1]
        clamps = [{name: (entry["cells"], entry["peak"], entry["most_negative"]) for name, entry in
                   dict(one.receipt["positive_definite_clamp"]).items()} for one in (part, whole)]
        assert clamps[0] == clamps[1]
        for name, entry in dict(part.receipt["positive_definite_clamp"]).items():
            assert entry["reference_peak"] <= whole.receipt["positive_definite_clamp"][name]["reference_peak"]
    whole = child.build_offline_lateral_boundaries(contract, placement, **opts)
    part = child.build_offline_lateral_boundaries(contract, placement, frames=frames, **opts)
    assert len(part.boundaries.intervals) == len(whole.boundaries.intervals) == 2
    for one, other in zip(part.boundaries.intervals, whole.boundaries.intervals):
        assert one.fields.keys() == other.fields.keys()
        for name in other.fields:
            for side in ("west", "east", "south", "north"):
                a, b = getattr(one.fields[name], side), getattr(other.fields[name], side)
                _same(a.value, b.value, (name, side, "value"))
                _same(a.tendency, b.tendency, (name, side, "tendency"))
    assert sorted(set(read)) == sorted(read) == [frame.path for frame in contract.frames]
    return frames


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("terrain, remap", [(False, False), (True, False), (False, True)])
def test_the_part_under_a_nest_gives_the_words_of_the_whole_parent(tmp_path, packed, terrain, remap):
    contract, placement = _archive(tmp_path, packed=packed)
    frames = _compare(contract, placement, "cpu", terrain=terrain, remap=remap)
    # Masses did land below zero, or the test shows nothing of the clamp.
    assert terrain or frames.below_zero
    assert {read["field"] for read in frames.whole_reads} <= {"QCLOUD", "QRAIN", "QICE", "QSNOW", "QGRAUP", "QVAPOR"}


def _spikes(ds, _):
    """Next to nothing under the nest, a great deal far from it, and a value below zero only that peak excuses."""
    for name in ("QCLOUD", "QRAIN", "QICE"):
        field = ds[name]
        field[:] = np.where(np.random.default_rng(4).random(field.shape) < 0.3, 1.0e-12, 0.0)
        field[0, 2, 2, 3] = 7.0e-1


@pytest.mark.parametrize("backend, target", [
    ("cpu", 8), pytest.param("cuda", 8, marks=[pytest.mark.gpu, requires_gpu]),
    pytest.param("cuda", 28, marks=[pytest.mark.gpu, requires_gpu])])
def test_a_value_the_peak_under_the_nest_does_not_cover_has_its_field_read_whole(
        tmp_path, monkeypatch, backend, target):
    contract, placement = _archive(tmp_path, packed=True, change=_spikes)
    # The measured undershoot is a few units of the last place; the peak under the nest is made to excuse none.
    asked = parent_window.ParentFrames.peaks

    def strict(self, part, here, nest, **how):
        return asked(self, part, {name: here[name] * np.float32(1.0e-6) for name in here}, nest, **how)

    monkeypatch.setattr(parent_window.ParentFrames, "peaks", strict)
    frames = _compare(contract, placement, backend, target=target)
    assert frames.below_zero and frames.whole_reads
    named = {read["field"] for read in frames.whole_reads}
    assert named == {"every field, converted"} if target != 8 else named <= {"QCLOUD", "QRAIN", "QICE", "QSNOW",
                                                                            "QGRAUP", "QVAPOR"}


def test_the_clamps_scales_are_those_of_the_whole_parent(tmp_path):
    contract, placement = _archive(tmp_path, packed=True)
    cfg = replace(_cfg(NZ), nx=33, ny=27)
    frames = parent_window.ParentFrames.of(contract, placement, cfg)
    part = frames.take(contract.frames[1].path)
    raw, moisture, (coeffs, *_) = child._initial_parent_fields(contract.frames[1].path, 8, 0)
    coupled, _, chm = child._couple_parent(raw, moisture, coeffs, "cpu")
    assert frames.mass_scale(part) == child._greatest_magnitude(chm)
    # Values far below zero, which no peak covers: the whole field is asked.
    below = {name: np.full(3, -1.0e30, np.float32) for name in moisture}
    plain, mass = frames.peaks(part, moisture, below), frames.peaks(part, coupled, below, coupled=True)
    for name in ("qv", "qc", "qr", "qi", "qs", "qg"):
        assert plain[name](child._greatest_magnitude) == child._greatest_magnitude(moisture[name])
        assert mass[name](child._greatest_magnitude) == child._greatest_magnitude(coupled[name])
        assert name == "qv" or np.abs(part.moisture[name]).max() < np.abs(moisture[name]).max()


@pytest.mark.parametrize("place, nest", [((4, 4), (33, 27)), ((30, 28), (33, 27)), ((4, 28), (15, 27)),
                                         ((4, 4), (111, 96))])
def test_a_nest_at_the_parents_edge_has_the_same_words(tmp_path, place, nest):
    contract, placement = _archive(tmp_path, place=place, nest=nest)
    _compare(contract, placement, "cpu")


def test_a_nest_in_level_batches_has_the_same_words(tmp_path):
    contract, placement = _archive(tmp_path)
    _compare(contract, placement, "cpu", batch_levels=3)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("target, terrain, remap, batch_levels", [
    (8, False, False, None), (8, False, True, 3), (18, False, False, None), (28, False, True, None),
    (28, False, False, 3), (18, True, False, None)])
def test_the_part_under_a_nest_gives_the_words_of_the_whole_parent_on_a_card(
        tmp_path, target, terrain, remap, batch_levels):
    contract, placement = _archive(tmp_path, packed=True)
    frames = _compare(contract, placement, "cuda", terrain=terrain, remap=remap, target=target,
                      batch_levels=batch_levels)
    assert terrain or frames.below_zero


def test_a_nest_that_moves_keeps_the_whole_reader():
    """Its later windows stand on other columns, so what it refuses and when stays as it was."""
    import inspect

    from gpuwm import moving_downscale, offline_child_run

    source = inspect.getsource(offline_child_run)
    made = source.index("ParentFrames.of(")
    assert 'if strip is None and not getattr(args, "moving_child", False):' in source[made - 250:made]
    assert "namespace.moving_child = True" in inspect.getsource(moving_downscale._segment_args)


@pytest.mark.parametrize("where", ["far", "under"])
def test_longitudes_that_jump_anywhere_in_the_parent_are_interpolated_on_the_circle(tmp_path, where):
    def change(ds, _):
        lon = np.linspace(100.0, 101.0, NX) if where == "far" else np.linspace(179.0, 181.0, NX)
        lon = np.broadcast_to(np.where(lon > 180.0, lon - 360.0, lon), (NY, NX)).copy()
        if where == "far":
            lon[0, 0] = -179.0
        ds["XLONG"][0] = lon

    contract, placement = _archive(tmp_path, change=change)
    _compare(contract, placement, "cpu")


def _damage(value, where, frame, name="T"):
    def change(ds, i):
        if i == frame:
            ds[name][(0, 3, *where)] = value
    return change


@pytest.mark.parametrize("frame", [0, 1])
@pytest.mark.parametrize("value, name", [(np.nan, "T"), (9.969209968386869e36, "T"), (-1.0e-3, "QRAIN")])
def test_a_bad_value_under_the_nest_is_refused_in_the_same_words(tmp_path, value, name, frame):
    contract, placement = _archive(tmp_path, change=_damage(value, (20, 24), frame, name))
    cfg = replace(_cfg(NZ), nx=33, ny=27)
    opts = dict(target_mp_physics=8, child_cfg=cfg, backend="cpu")
    said = []
    for frames in (None, parent_window.ParentFrames.of(contract, placement, cfg)):
        with pytest.raises(child.OfflineChildContractError) as refusal:
            child.build_offline_lateral_boundaries(contract, placement, frames=frames, **opts)
        said.append(str(refusal.value))
    assert said[0] == said[1] and ({"T": "/T ", "QRAIN": " qr "}[name] in said[0])


def test_a_bad_value_no_nest_cell_reads_stops_nothing(tmp_path):
    contract, placement = _archive(tmp_path, change=_damage(np.nan, (1, 1), 1))
    cfg = replace(_cfg(NZ), nx=33, ny=27)
    frames = parent_window.ParentFrames.of(contract, placement, cfg)
    made = child.build_offline_lateral_boundaries(contract, placement, frames=frames, target_mp_physics=8,
                                                  child_cfg=cfg, backend="cpu")
    assert len(made.boundaries.intervals) == 2


def test_a_file_with_packed_values_is_read_whole(tmp_path):
    contract, placement = _archive(tmp_path)
    with netCDF4.Dataset(contract.frames[1].path, "a") as ds:
        ds["T"].scale_factor = 1.0
    assert parent_window.ParentFrames.of(contract, placement, replace(_cfg(NZ), nx=33, ny=27)) is None


def test_the_land_surface_has_the_words_of_the_helper_program(tmp_path, monkeypatch):
    from test_downscale_cli import _add_parent_surface
    from test_offline_child import _history

    path = tmp_path / "wrfout_d01_2025-12-22_12_00_00"
    _history(path, datetime(2025, 12, 22, 12), ny=18, nx=20)
    _add_parent_surface(path, ny=18, nx=20)
    with netCDF4.Dataset(path, "a") as ds:
        for name in ("TSK", "TMN", "TSLB", "SMOIS"):
            ds[name][:] = ds[name][:] + np.random.default_rng(3).uniform(0.0, 0.01, ds[name].shape)
    place = child.OfflineChildPlacement(parent_nx=20, parent_ny=18, child_nx=12, child_ny=9, parent_grid_ratio=3,
                                        i_parent_start=6, j_parent_start=6)

    def derived():
        return child.derive_child_surface_from_parent(path, placement=place, num_soil_layers=4)

    here = derived()
    monkeypatch.setattr(parent_window.ParentFile, "plain", lambda self, names: False)
    there = derived()
    assert here.fields.keys() == there.fields.keys() and dict(here.receipt) == dict(there.receipt)
    for name in there.fields:
        _same(here.fields[name], there.fields[name], name)


def test_a_frame_written_again_is_read_again(tmp_path):
    contract, placement = _archive(tmp_path)
    frames = parent_window.ParentFrames.of(contract, placement, replace(_cfg(NZ), nx=33, ny=27))
    path = contract.frames[0].path
    first = frames.take(path)
    assert frames.take(path) is first
    with netCDF4.Dataset(path, "a") as ds:
        ds["T"][:] = ds["T"][:] + 1.0
    again = frames.take(path)
    assert again is not first and not np.array_equal(again.raw["T"], first.raw["T"])


def test_only_the_columns_under_the_nest_are_read(tmp_path, monkeypatch):
    contract, placement = _archive(tmp_path)
    frames = parent_window.ParentFrames.of(contract, placement, replace(_cfg(NZ), nx=33, ny=27))
    asked = {}
    read = ncdata.Dataset.read_many

    def watched(self, wanted, threads=0, parts=None):
        out = read(self, wanted, threads, parts)
        asked.update({name: values.shape for name, values in out.items()})
        return out

    monkeypatch.setattr(ncdata.Dataset, "read_many", watched)
    frames.take(contract.frames[0].path)
    grid = frames.placement
    assert (grid.parent_ny, grid.parent_nx) == (9 + 7, 11 + 7)
    assert asked["T"] == (1, NZ, grid.parent_ny, grid.parent_nx)
    assert asked["U"] == (1, NZ, grid.parent_ny, grid.parent_nx + 1)
    assert asked["V"] == (1, NZ, grid.parent_ny + 1, grid.parent_nx)
    assert asked["MU"] == (1, NY, NX)


def test_a_part_of_many_variables_is_what_slicing_each_gives(tmp_path):
    contract, _ = _archive(tmp_path, packed=True)
    with ncdata.Dataset(contract.frames[0].path) as ds:
        parts = {"T": (Ellipsis, slice(3, 20), slice(5, 41)), "U": (slice(None), slice(1, 4))}
        got = ds.read_many(["T", "U", "MU"], parts=parts)
        for name in ("T", "U", "MU"):
            whole = np.asarray(ds.variables[name][...])
            _same(got[name], np.ascontiguousarray(whole[parts.get(name, Ellipsis)]), name)
        with pytest.raises(ValueError, match="slices"):
            ds.read_many(["T"], parts={"T": 0})
