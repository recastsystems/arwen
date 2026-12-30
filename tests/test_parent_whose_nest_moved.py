"""A parent whose ground changes under a two-way nest of its own is one run, for a child that stands still and one that follows.

THE BREAKAGE: with feedback a parent takes its nest's terrain.  Where such a nest moved, was born or ended, ``gpuwm
downscale`` read two runs, or a parent that moved, and refused every child of that parent, also one far from the nest.
"""

import json
from datetime import timedelta

import netCDF4
import numpy as np
import pytest

from conftest import requires_netcdf_bridge
from gpuwm import nest_ground
from gpuwm import offline_child as oc
from gpuwm.moving_downscale import MovingDownscaleRefusal, crop_segment
from gpuwm.moving_ground import blended_rows
from test_moving_ground import (LADDER, MOVES, NZ, ROWS, START, _columns, _frame, _Grid, _name, _own, _plan,
                                _read_cells)

pytestmark = requires_netcdf_bridge

NX, NY = 90, 80
NEST = 12                                   # the nest's size in parent cells
PLACES = ((30, 30), (36, 33), (42, 36))     # its corner at each frame, 0-based
AT = (45.0, 40.0)                           # a child on the ground it left and came to
NAMES = ("HGT", "P", "PB", "PH", "PHB", "MU", "MUB", "T", "QVAPOR", "PSFC", "TSK", "U", "V")


def _hill(i, j):
    return 60.0 + 45.0 * np.sin(i / 2.0) * np.cos(j / 3.0)


def _parent(folder, places=PLACES, *, feedback="experimental", files=True, moves=None, hill=_hill, origins=None):
    """Frames of a parent (d02) that takes the ground of the nest (d03) at ``places``; None: no nest yet."""
    frames, stood = [], []
    for k, place in enumerate(places):
        origin = (0, 0) if origins is None else origins[k]
        stood = [*stood, place] if origins is None else [place]     # a parent that moves takes its own ground again

        def own(i, j):
            height = _own(i, j)
            for at in stood:
                if at is not None:
                    a, b = at[0] + origin[0], at[1] + origin[1]
                    height = np.where((i > a) & (i < a + NEST - 1) & (j > b) & (j < b + NEST - 1),
                                      _own(i, j) + hill(i, j), height)
            return height

        frame = _frame(folder / _name(k), START + timedelta(minutes=k), origin=origin, nx=NX, ny=NY, own=own,
                       blend=None if origins is None else 5)
        frames.append(frame)
        with netCDF4.Dataset(frame.path, "a") as ds:
            ds.setncatts({"GRID_ID": np.int32(2), "PARENT_ID": np.int32(1), "TITLE": "gpuwm" if feedback else "OUTPUT FROM WRF"})
            if feedback is not None:
                ds.setncattr("GPUWM_FEEDBACK", feedback)
            ds.createVariable("ZNU", "f4", ("Time", "bottom_top"))[0] = 0.5 * (LADDER[1:] + LADDER[:-1])
        if files and place is not None:
            with netCDF4.Dataset(folder / frame.path.name.replace("d02", "d03"), "w") as ds:
                ds.createDimension("south_north", 3 * NEST)
                ds.createDimension("west_east", 3 * NEST)
                ds.setncatts({"GRID_ID": np.int32(3), "PARENT_ID": np.int32(2), "PARENT_GRID_RATIO": np.int32(3),
                              "I_PARENT_START": np.int32(place[0] + 1), "J_PARENT_START": np.int32(place[1] + 1)})
    if moves is not None:
        rows = [{"placement_to": {"grid_id": 3, "i_parent_start": i + 1, "j_parent_start": j + 1}} for i, j in moves]
        (folder / "relocation_receipts.json").write_text(json.dumps({"receipts": [{"event": "held"}, *rows]}))
    return frames


def _still(frames):
    """The frames as a child that stands still takes them."""
    return oc.validate_parent_history([frame.path for frame in frames], max_boundary_interval_seconds=60.0)


def _follow(frames, folder, at=AT):
    segment, = _plan(frames, at, blend=None)
    return segment, crop_segment(segment, folder, _Grid())


def _fields(path, names=NAMES, opener=None):
    with oc._ParentHistory(path, opener) as dataset:
        return {name: np.asarray(oc._read_record(dataset, name), np.float64) for name in names}


def _raw(path, names=NAMES):
    with netCDF4.Dataset(path) as dataset:
        return {name: np.asarray(dataset[name][0], np.float64) for name in names}


# --- both children take it ---

def test_the_child_that_stands_still_reads_every_frame_on_the_first_ones_ground(tmp_path, capsys):
    frames = _parent(tmp_path)
    ground = _still(frames).nest_ground
    assert "a two-way nest changed the parent's ground in" in capsys.readouterr().err
    first = _raw(frames[0].path)
    assert all(np.array_equal(value, first[name]) for name, value in _fields(frames[0].path).items())
    truth = _columns(first["HGT"])
    for frame in frames[1:]:
        was, got = _raw(frame.path), _fields(frame.path)
        changed = was["HGT"] != first["HGT"]
        assert changed.sum() > 40 and np.abs(was["HGT"] - first["HGT"]).max() > 60.0
        assert np.array_equal(got["HGT"], first["HGT"])
        assert np.abs(got["P"] + got["PB"] - truth["P"] - truth["PB"]).max() < 5.0
        assert np.abs(got["MU"] + got["MUB"] - truth["MU"] - truth["MUB"]).max() < 5.0
        assert np.abs(was["MU"] + was["MUB"] - truth["MU"] - truth["MUB"]).max() > 500.0    # what reached the edge
        assert np.abs(got["PH"] + got["PHB"] - truth["PH"] - truth["PHB"]).max() < 0.7 * 9.81
        for name in ("MUB", "PB", "PHB"):
            assert np.array_equal(got[name], np.float64(np.float32(truth[name]))), name
        # A column whose ground did not change is the file's, word for word.
        for name in NAMES[:-2]:
            assert np.array_equal(got[name][..., ~changed], was[name][..., ~changed]), name
    receipt = ground.receipt()
    assert receipt["nests"] == {"d03": [30, 30, 54, 48]} and receipt["frames"] == [f.path.name for f in frames[1:]]


def test_the_child_that_follows_reads_the_same_words(tmp_path):
    frames = _parent(tmp_path / "parent")
    segment, cut = _follow(frames, tmp_path / "cut")
    assert max(row["on_shared_ground"]["columns"] for row in cut["frames"]) > 40
    _still(frames)
    here = slice(segment.window_j, segment.window_j + segment.window_ny), slice(
        segment.window_i, segment.window_i + segment.window_nx)
    for frame in frames:
        still, follows = _fields(frame.path, NAMES[:-2]), _raw(tmp_path / "cut" / frame.path.name, NAMES[:-2])
        for name in still:
            assert np.array_equal(still[name][(..., *here)], follows[name]), name


def test_the_columns_under_a_small_child_are_the_whole_parents(tmp_path):
    from gpuwm.parent_window import ParentFile, donor_window

    frames = _parent(tmp_path)
    whole = {}
    _still(frames)
    for frame in frames:
        whole[frame.path] = _fields(frame.path)
    _still(frames)
    place = oc.OfflineChildPlacement(parent_nx=NX, parent_ny=NY, child_nx=24, child_ny=24, parent_grid_ratio=3,
                                     i_parent_start=34, j_parent_start=33)
    window = donor_window(place)
    grid, (j0, i0) = window
    for frame in frames:
        part = _fields(frame.path, opener=lambda path: ParentFile(path, window))
        for name, value in part.items():
            ny, nx = int(grid.parent_ny) + (name == "V"), int(grid.parent_nx) + (name == "U")
            there = whole[frame.path][name][..., j0:j0 + ny, i0:i0 + nx]
            inner = (..., slice(1, -1), slice(1, -1))
            if value.ndim == 3:
                assert np.array_equal(value[inner], there[inner]), name


def test_a_child_the_nest_never_touched_reads_the_words_of_a_parent_without_it(tmp_path):
    from gpuwm.parent_window import ParentFile, donor_window

    nested, alone = _parent(tmp_path / "nested"), _parent(tmp_path / "alone", (None,) * 3)
    assert _still(nested).nest_ground is not None and _still(alone).nest_ground is None
    place = oc.OfflineChildPlacement(parent_nx=NX, parent_ny=NY, child_nx=24, child_ny=24, parent_grid_ratio=3,
                                     i_parent_start=65, j_parent_start=60)
    window = donor_window(place)
    for with_nest, without in zip(nested, alone):
        with_nest, without = (_fields(frame.path, opener=lambda path: ParentFile(path, window))
                              for frame in (with_nest, without))
        assert all(np.array_equal(with_nest[name], without[name]) for name in NAMES if with_nest[name].ndim == 3)
    for frames, folder in ((nested, "a"), (alone, "b")):
        segment, _ = _follow(frames, tmp_path / folder, (72.0, 20.0))
    i, j, ni, nj = _read_cells(segment)
    i, j = i - segment.window_i, j - segment.window_j
    for frame in nested:
        a, b = (_raw(tmp_path / folder / frame.path.name) for folder in "ab")
        for name in NAMES:
            read = (..., slice(j, j + nj + (name == "V")), slice(i, i + ni + (name == "U")))
            assert np.array_equal(a[name][read], b[name][read]), name


# --- where the nest stood ---

@pytest.mark.parametrize("how", [
    dict(places=(None, (36, 33), (42, 36))),                                   # born late
    dict(files=False),                                                         # its files lie elsewhere
    dict(places=((20, 30), (50, 30), (20, 30)), moves=((20, 30), (50, 30))),   # there and back
    dict(feedback=None),                                                       # a WRF run says nothing of feedback
])
def test_the_ground_is_explained_by_where_the_nest_stood(tmp_path, how):
    frames = _parent(tmp_path / "parent", **how)
    assert _still(frames).nest_ground.cells > 40
    _follow(frames, tmp_path / "cut")


def test_a_place_between_two_frames_is_read_off_the_list_of_moves(tmp_path):
    frames = _parent(tmp_path / "a", ((20, 30), (20, 30), (20, 30)))
    seen = _parent(tmp_path / "b", ((20, 30), (55, 30), (20, 30)))
    (tmp_path / "b" / seen[1].path.name.replace("d02", "d03")).unlink()
    with pytest.raises(oc.OfflineChildContractError, match="no nest of this parent stood"):
        _still(seen)
    (tmp_path / "b" / "relocation_receipts.json").write_text(json.dumps(
        {"receipts": [{"placement_to": {"grid_id": 3, "i_parent_start": 56, "j_parent_start": 31}}]}))
    assert _still(seen).nest_ground is not None and _still(frames).nest_ground is None


def test_the_blended_rows_of_a_moving_parent_are_counted_beside_its_own_nest(tmp_path):
    # Its nest changes the ground inside more than a move changes the parent's edge.
    frames = _parent(tmp_path, ((30, 30), (30, 35), (30, 35)), origins=MOVES, hill=lambda i, j: 400.0 + 0.0 * i)
    assert blended_rows(frames, ROWS) == ROWS


# --- the checks that stay ---

def _both_refuse(frames, tmp_path, match, follows=None):
    with pytest.raises(oc.OfflineChildContractError, match=match):
        _still(frames)
    with pytest.raises(MovingDownscaleRefusal, match=follows or match):
        _follow(frames, tmp_path / "cut")
    for frame in frames:
        assert np.array_equal(_fields(frame.path, ("HGT",))["HGT"], _raw(frame.path, ("HGT",))["HGT"])


def test_frames_of_two_runs_are_refused_with_the_nests_place(tmp_path):
    frames = _parent(tmp_path / "parent")
    _frame(frames[1].path, frames[1].valid_time, origin=(0, 0), nx=NX, ny=NY, blend=None,
           own=lambda i, j: _own(i, j) + 45.0 * np.sin(i / 9.0))
    with netCDF4.Dataset(frames[1].path, "a") as ds:
        ds.setncatts({"GRID_ID": np.int32(2), "GPUWM_FEEDBACK": "experimental"})
        ds.createVariable("ZNU", "f4", ("Time", "bottom_top"))[0] = 0.5 * (LADDER[1:] + LADDER[:-1])
    _both_refuse(frames, tmp_path, r"d03 in i 31-54 and j 31-48\): they are not frames of one run")


def test_a_run_without_feedback_cannot_change_its_ground(tmp_path):
    _both_refuse(_parent(tmp_path / "parent", feedback="disabled"), tmp_path, "of a run without feedback",
                 "disagree on HGT.*not frames of one run")


def test_a_ground_that_changes_up_to_the_edge_without_a_nests_file_is_refused(tmp_path):
    frames = _parent(tmp_path / "parent", ((30, 30), (30, 30), (4, 30)), files=False)
    with pytest.raises(oc.OfflineChildContractError, match="No wrfout file of a nest of this parent.*not frames of one run"):
        _still(frames)


def test_a_parent_that_moved_itself_is_refused_for_a_child_that_stands_still(tmp_path):
    frames = _parent(tmp_path / "parent", ((30, 30),) * 3, origins=MOVES)
    with pytest.raises(oc.OfflineChildContractError, match="a moving parent.*--follow"):
        _still(frames)


def test_another_series_of_the_same_files_is_read_as_they_are(tmp_path):
    frames = _parent(tmp_path, ((30, 30), (36, 33), (36, 33)))
    assert _still(frames).nest_ground is not None
    assert _still(frames[1:]).nest_ground is None
    assert np.array_equal(_fields(frames[2].path, ("MU",))["MU"], _raw(frames[2].path, ("MU",))["MU"])
    nest_ground.serve([frame.path for frame in frames], None)
    assert NZ == 24


# --- a change of 25 m at most under a child that follows: it always ran ---

def _cut_under(value, frames, folder, monkeypatch, capsys):
    """What the child reads under ``value`` of the constant, and the line about the ground."""
    monkeypatch.setattr(nest_ground, "SMALL_CHANGE_UNDER_A_FOLLOWING_CHILD", value)
    capsys.readouterr()
    segment, _ = _follow(frames, folder / value)
    return segment, [folder / value / frame.path.name for frame in frames], capsys.readouterr().out


def test_a_small_change_under_a_following_child_is_taken_as_it_was_until_the_constant_says_otherwise(
        tmp_path, monkeypatch, capsys):
    assert nest_ground.SMALL_CHANGE_UNDER_A_FOLLOWING_CHILD == "as-it-is"
    frames = _parent(tmp_path / "parent", hill=lambda i, j: 20.0 + 0.0 * i)
    segment, kept, line = _cut_under("as-it-is", frames, tmp_path, monkeypatch, capsys)
    assert "is taken as it is (the change is 20 m at most)" in line
    _, moved, line = _cut_under("one-ground", frames, tmp_path, monkeypatch, capsys)
    assert "is put on that ground" in line
    here = (slice(segment.window_j, segment.window_j + segment.window_ny),
            slice(segment.window_i, segment.window_i + segment.window_nx))
    first = _raw(frames[0].path)
    truth = _columns(first["HGT"])
    mass = (truth["MU"] + truth["MUB"])[here]
    for frame, as_it_is, on_one in zip(frames[1:], kept[1:], moved[1:]):
        was, as_it_is, on_one = _raw(frame.path), _raw(as_it_is), _raw(on_one)
        assert ((was["HGT"] != first["HGT"])[here]).sum() > 40
        for name in NAMES[1:-2]:        # the height of the first frame, everything else as the file has it
            assert np.array_equal(as_it_is[name], was[name][(..., *here)]), name
        assert np.array_equal(as_it_is["HGT"], first["HGT"][here]) and np.array_equal(on_one["HGT"], first["HGT"][here])
        assert np.abs(on_one["MU"] + on_one["MUB"] - mass).max() < 5.0
        assert np.abs(as_it_is["MU"] + as_it_is["MUB"] - mass).max() > 150.0


def test_a_parent_that_was_refused_is_put_on_one_ground_under_either_value(tmp_path, monkeypatch, capsys):
    frames = _parent(tmp_path / "parent")
    _, one, line = _cut_under("as-it-is", frames, tmp_path, monkeypatch, capsys)
    assert "is put on that ground" in line and _still(frames).nest_ground is not None
    _, other, again = _cut_under("one-ground", frames, tmp_path, monkeypatch, capsys)
    assert again == line and [a.read_bytes() for a in one] == [b.read_bytes() for b in other]


@pytest.mark.parametrize("west, height, value, old", [
    (6, 24.0, "as-it-is", True),             # beside the edge: the rows were counted on over the nest's place
    (6, 24.0, "one-ground", False),
    (30, 400.0, "as-it-is", False),          # refused before
])
def test_a_moving_parent_that_ran_keeps_the_rows_it_was_read_with(tmp_path, monkeypatch, west, height, value, old):
    from gpuwm import moving_downscale as moving

    monkeypatch.setattr(nest_ground, "SMALL_CHANGE_UNDER_A_FOLLOWING_CHILD", value)
    frames = _parent(tmp_path, ((west, 30), (west, 35), (west, 35)), origins=MOVES, hill=lambda i, j: height + 0.0 * i)
    before = blended_rows(frames, ROWS, beside_nests=False)
    assert before != ROWS
    rows = moving._rows_without_own_ground(
        lambda rows: _plan(frames, AT, blend=moving.Blend(rows) if rows else None), frames, ROWS)
    assert rows == (before if old else ROWS)


def test_a_parents_files_may_have_any_name(tmp_path):
    frames = _parent(tmp_path / "parent")
    renamed = [frame.path.rename(tmp_path / f"{k}.nc") for k, frame in enumerate(frames)]
    contract = oc.validate_parent_history(renamed, max_boundary_interval_seconds=60.0)
    assert contract.nest_ground.cells > 40
    with netCDF4.Dataset(renamed[1], "a") as ds:
        ds["HGT"][:] += 40.0
    with pytest.raises(oc.OfflineChildContractError, match="geometry/static state changes between frames: .*not frames of one run"):
        oc.validate_parent_history(renamed, max_boundary_interval_seconds=60.0)
