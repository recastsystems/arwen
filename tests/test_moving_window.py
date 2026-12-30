"""Move-ahead reads are private, checked and fully joined on exit."""

from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from threading import Event, Timer, current_thread
from types import SimpleNamespace

import pytest

from gpuwm import moving_window
from gpuwm.moving_downscale import Footprint, Segment
from gpuwm.moving_inputs import moving_inputs
from gpuwm.moving_window import after_admission, cut, geography
from gpuwm.offline_child import OfflineChildPlacement


@pytest.fixture
def route(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    monkeypatch.setattr("gpuwm.core.build_spill.available_host_bytes", lambda: 8 << 30)
    when = datetime(2000, 1, 1)
    parent = tmp_path / "parent"
    parent.write_bytes(b"first")
    frames = (Footprint(parent, when, 0, 0, 60, 60),)
    first = Segment(0, when, when + timedelta(minutes=2), frames,
                    6, 6, 30, 30, 0, 0, 42, 42, False, (0., 0.))
    second = replace(first, index=1, start=first.end, child_i=7, window_i=1)
    where = OfflineChildPlacement(42, 42, 90, 90, 3, 7, 7)
    cfg = SimpleNamespace(nx=90, ny=90, nz=80, grid_id=2, dx=100., dy=100.)
    return first, second, where, cfg


def crop(seg, directory, grid, *, one_ground):
    directory.mkdir()
    source = seg.frames[0].path
    f = directory / source.name
    f.write_bytes(source.read_bytes())
    return {"frames": [{"source": str(source), "target": str(f)}]}


@pytest.mark.parametrize("carry", [False, True])
def test_private_cut_and_ground_on_worker(tmp_path, route, carry):
    first, second, where, cfg = route
    initial, following = tmp_path / "first", tmp_path / "next"
    seen = []
    ready, release = Event(), Event()

    def build(frame, place, config, policy, *, valid_time, _local_only=False):
        assert place == where
        seen.append((current_thread(), valid_time))
        if len(seen) == 2:
            ready.set()
            assert release.wait(5)
        return frame.read_bytes()

    with moving_inputs():
        cut(crop, first, initial, None, second, one_ground=carry)
        try:
            assert geography(build, initial / "parent", where, cfg, None, valid_time=first.start) == b"first"
            assert not ready.is_set()
            after_admission(None, cfg)
            assert ready.wait(5)
            assert not following.exists()
        finally:
            release.set()
        row = cut(crop, second, following, None, None, one_ground=carry)["frames"][0]
        assert Path(row["target"]) == following / "parent"
        time = first.start if carry else second.start
        assert geography(build, following / "parent", where, cfg, None, valid_time=time) == b"first"
        assert len(seen) == 2
        assert seen[1][0] is not current_thread()
        assert seen[1][1] == time
    assert not seen[1][0].is_alive()
    assert not list(tmp_path.glob(".follow-*"))


@pytest.mark.parametrize("change", ["input", "output", "config", "failure", "stop"])
def test_invalid_or_abandoned_lookahead(tmp_path, route, change):
    first, second, where, cfg = route
    initial, following = tmp_path / "first", tmp_path / "next"
    calls, ready = [], Event()

    def build(frame, place, config, policy, *, valid_time, _local_only=False):
        calls.append(frame)
        if len(calls) == 2:
            ready.set()
            if change == "failure":
                raise OSError("disk full")
        return frame.read_bytes()

    with moving_inputs():
        cut(crop, first, initial, None, second, one_ground=False)
        geography(build, initial / "parent", where, cfg, None, valid_time=first.start)
        after_admission(None, cfg)
        assert ready.wait(5)
        if change == "input":
            first.frames[0].path.write_bytes(b"new payload")
        if change != "stop":
            cut(crop, second, following, None, None, one_ground=False)
            if change == "output":
                (following / "parent").write_bytes(b"new payload")
            if change == "config":
                cfg = SimpleNamespace(**vars(cfg), sf_lake_physics=1)
            value = geography(build, following / "parent", where, cfg, None, valid_time=second.start)
            assert len(calls) == 3
            assert value == (b"new payload" if change in ("input", "output") else b"first")
    assert not list(tmp_path.glob(".follow-*"))
    assert following.exists() == (change != "stop")


def test_a_cut_that_fails_gives_its_disk_back_at_once(tmp_path, route):
    """Half-written files stayed to the segment's end, and the running child's own history found the disk full."""
    first, second, _, cfg = route
    failed = Event()

    def full(seg, folder, grid, *, one_ground):
        if seg is not second or failed.is_set():
            return crop(seg, folder, grid, one_ground=one_ground)
        folder.mkdir()
        (folder / "half").write_bytes(b"half")
        failed.set()
        raise OSError(28, "No space left on device")

    with moving_inputs():
        cut(full, first, tmp_path / "a", None, second, one_ground=False)
        after_admission(None, cfg)
        assert failed.wait(5)
        slot = moving_window._current.get()
        with pytest.raises(OSError):
            slot.pending.result(timeout=5)
        assert not list(tmp_path.glob(".follow-*/*"))
        cut(full, second, tmp_path / "b", None, None, one_ground=False)
        assert moving_window.used() == {"cut": False, "start": False}
    assert (tmp_path / "b" / "parent").read_bytes() == b"first"


@pytest.mark.parametrize("room, ahead", [(0, False), (5, False), (6, True)])
def test_a_cut_ahead_asks_for_its_disk_first(tmp_path, route, monkeypatch, room, ahead):
    first, second, _, cfg = route
    monkeypatch.setattr(moving_window.shutil, "disk_usage",
                        lambda path: SimpleNamespace(free=moving_window.DISK_LEFT_BYTES + room))   # the frame has 5
    with moving_inputs():
        cut(crop, first, tmp_path / "a", None, second, one_ground=False)
        after_admission(None, cfg)
        assert (moving_window._current.get().pending is not None) is ahead
        cut(crop, second, tmp_path / "b", None, None, one_ground=False)
        assert moving_window.used() == {"cut": ahead, "start": False}
    assert moving_window.used() is None


def test_a_stopped_run_waits_for_one_frame_and_says_so(tmp_path, route, monkeypatch, capsys):
    from gpuwm import moving_downscale as moving

    first, second, _, cfg = route
    second = replace(second, frames=tuple(replace(second.frames[0], path=second.frames[0].path) for _ in range(6)))
    begun, release, frames = Event(), Event(), []

    def one(*a, **k):
        frames.append(a)
        begun.set()
        assert release.wait(5)
        return {}
    monkeypatch.setattr(moving, "crop_frame", one)
    monkeypatch.setattr(moving, "_segment_geometry", lambda segment: ({}, {}))
    monkeypatch.setattr(moving, "_typed_attrs", lambda path: {})
    monkeypatch.setattr(moving, "_workers", lambda count: 1)
    grid = SimpleNamespace(ij_to_latlon=lambda x, y: (0., 0.), ref_lat=0., ref_lon=0., known_x=1., known_y=1.)

    def either(seg, folder, grid):
        return crop(seg, folder, grid, one_ground=False) if seg is first else moving.crop_segment(seg, folder, grid)

    with pytest.raises(KeyboardInterrupt), moving_inputs():
        cut(either, first, tmp_path / "a", grid, second)
        after_admission(None, cfg)
        assert begun.wait(5)
        slot = moving_window._current.get()
        slot.stop.set()
        Timer(0.2, release.set).start()
        raise KeyboardInterrupt
    assert len(frames) == 1
    assert "is finished first" in capsys.readouterr().out
    assert not list(tmp_path.glob(".follow-*"))


def test_repeated_map_fields_have_one_decode_and_private_arrays(route, tmp_path):
    import numpy as np
    from gpuwm.moving_window import share_map_planes

    first, _, _, _ = route
    folder = tmp_path / "cut"
    calls = []

    def decode(names):
        calls.append(names)
        return {k: (np.array([len(calls)]), ()) for k in names}

    def read(path):
        variables = {k: SimpleNamespace(_values=None) for k in ("T", "XLAT", "HGT")}
        dataset = SimpleNamespace(path=path, variables=variables, _decode=decode)
        share_map_planes(dataset)
        assert variables["T"]._values is None
        return variables["XLAT"]._values

    with moving_inputs():
        cut(crop, first, folder, None, None, one_ground=False)
        path = folder / "parent"
        assert read(first.frames[0].path) is None
        read(path)[0] = 15
        assert read(path)[0] == 1
        assert calls == [["XLAT", "HGT"]]
        path.write_bytes(b"changed")
        assert read(path)[0] == 2
    assert read(path) is None


@pytest.mark.parametrize("space", [True, False])
def test_parent_terrain_crops_only_after_admission(tmp_path, route, monkeypatch, space):
    first, second, _, cfg = route
    thread_names = []
    ready = Event()

    def mark(seg, folder, grid, *, one_ground):
        result = crop(seg, folder, grid, one_ground=one_ground)
        thread_names.append(current_thread())
        if seg is second:
            ready.set()
        return result

    if not space:
        monkeypatch.setattr("gpuwm.core.build_spill.available_host_bytes", lambda: 0)
    with moving_inputs():
        cut(mark, first, tmp_path / "a", None, second, one_ground=False)
        assert not ready.is_set()
        after_admission(None, cfg)
        if space:
            assert ready.wait(5)
        cut(mark, second, tmp_path / "b", None, None, one_ground=False)
    assert len(thread_names) == 2
    assert (thread_names[1] is not current_thread()) == space


def test_changed_land_source_invalidates_prepared_ground(tmp_path, route):
    first, second, where, cfg = route
    a, b = tmp_path / "a", tmp_path / "b"
    data = tmp_path / "map"
    data.write_bytes(b"old")
    ready = Event()

    def build(frame, place, config, policy, *, valid_time, _local_only=False):
        if _local_only:
            ready.set()
        return SimpleNamespace(receipt={"highres": {"path": str(data), "sha256": "digest"}},
                               result=data.read_bytes())

    with moving_inputs():
        cut(crop, first, a, None, second, one_ground=False)
        geography(build, a / "parent", where, cfg, None, valid_time=first.start)
        after_admission(None, cfg)
        assert ready.wait(5)
        cut(crop, second, b, None, None, one_ground=False)
        data.write_bytes(b"updated")
        current = geography(build, b / "parent", where, cfg, None, valid_time=second.start)
        assert current.result == b"updated"


def test_private_progress_replayed_only_after_promotion(capsys):
    from gpuwm.moving_publication import announce, holding
    from gpuwm.progress import prep_stage

    with holding() as abandoned:
        announce("discard")
    assert abandoned
    with holding() as events:
        announce("ground")
        with prep_stage("static_terrain_window"):
            pass
    assert capsys.readouterr() == ("", "")
    for publish in events:
        publish()
    out, err = capsys.readouterr()
    assert out == "ground\n"
    assert err.index('"started"') < err.index('"finished"')


def test_speculative_receipt_waits_for_reader(tmp_path):
    from types import SimpleNamespace
    from gpuwm.moving_publication import holding
    from gpuwm.static.highres_production import _write_receipt

    cfg = SimpleNamespace(terrain_source="auto", fields="terrain", cache_root=tmp_path)
    receipt = {"grid": {"domain_id": 4}}
    with holding() as events:
        path = _write_receipt(cfg, receipt)
        assert not path.exists()
    for publish in events:
        publish()
    assert path.is_file()
    assert receipt["receipt_path"] == str(path)


def test_nested_soil_changed_while_building_discards_ground(tmp_path, route):
    from gpuwm.offline_child_geography import _watch_selection

    first, second, place, cfg = route
    a, b = tmp_path / "a", tmp_path / "b"
    soil = tmp_path / "tree" / "soilgrids" / "texture_bottom"
    soil.mkdir(parents=True)
    data = soil / "tile"
    data.write_bytes(b"first")
    selection = SimpleNamespace(root=tmp_path / "tree", path=lambda key: soil,
                                orographic=(), lake_depth=False)

    def build(frame, where, config, policy, *, valid_time, _local_only=False):
        if _local_only:
            _watch_selection(selection)
        value = data.read_bytes()
        if _local_only:
            data.write_bytes(b"new")
        return value

    with moving_inputs():
        cut(crop, first, a, None, second, one_ground=False)
        geography(build, a / "parent", place, cfg, None, valid_time=first.start)
        after_admission(None, cfg)
        cut(crop, second, b, None, None, one_ground=False)
        assert geography(build, b / "parent", place, cfg, None, valid_time=second.start) == b"new"


def test_cold_miss_cannot_start_a_download(tmp_path):
    from gpuwm.moving_publication import holding
    from gpuwm.static.highres_fetch import fetch_file

    def forbidden(*a, **kw):
        pytest.fail("speculative request attempted a download")

    with holding(), pytest.raises(RuntimeError, match="source acquisition"):
        fetch_file("https://example.invalid/terrain", tmp_path / "missing", urlopen=forbidden)
    assert not list(tmp_path.iterdir())


def _rain(work, first):
    def write(segment, target):
        work.append((segment, current_thread()))
        target.write_bytes(b"rain")
        return target
    return first, write


@pytest.mark.parametrize("change", [None, "first frame", "no rain", "fails", "taken from elsewhere"])
def test_the_rain_of_new_ground_is_read_beside_the_segment_before(tmp_path, route, change):
    # Cost: every move of a storm nest stood still for 0.3 s while two parent files were read for it.
    first, second, where, cfg = route
    start, work = tmp_path / "start", []
    start.write_bytes(b"dry")
    rain = _rain(work, start)
    if change == "no rain":
        rain = start, lambda segment, target: work.append((segment, current_thread()))
    if change == "fails":
        def broken(segment, target):
            work.append((segment, current_thread()))
            target.write_bytes(b"ra")
            raise OSError("the disk is full")
        rain = start, broken
    with moving_inputs():
        cut(crop, first, tmp_path / "s0", None, second, one_ground=True, rain=rain)
        assert moving_window.strip(tmp_path / "s0") is None and work == []      # the first segment is no move
        after_admission(None, cfg)
        moving_window._current.get().pending.result(timeout=5)
        if change == "first frame":
            start.write_bytes(b"another run")
        folder = tmp_path / "s1"
        cut(crop, second, folder, None, None, one_ground=True)
        assert (folder / "parent").read_bytes() == b"first"                     # the cut is taken in every case
        assert [segment for segment, _thread in work] == [second] and work[0][1] is not current_thread()
        asked = tmp_path / "s0" if change == "taken from elsewhere" else folder
        if change is None:
            assert moving_window.strip(asked) == folder / moving_window.STRIP_FILE
            assert moving_window.strip(asked).read_bytes() == b"rain"
        else:
            assert moving_window.strip(asked) is None
        if change in ("no rain", "fails"):
            assert not (folder / moving_window.STRIP_FILE).exists()
    assert moving_window.strip(folder) is None                                  # nothing prepares any more
