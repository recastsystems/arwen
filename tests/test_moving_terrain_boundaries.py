"""A moving child on its own terrain keeps the same boundary words."""

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import moving_publication, moving_terrain_boundaries
from gpuwm import offline_child as child
from gpuwm.parent_strip import _Window


@pytest.mark.parametrize("ratio", [1, 2, 3, 6])
@pytest.mark.parametrize("stagger", ["", "x", "y"])
def test_pair_preserves_sint_phase(ratio, stagger):
    place = child.OfflineChildPlacement(37, 34, 24 * ratio, 21 * ratio, ratio, 6, 7)
    full = place.registration(stagger, wrapper="interp")
    source = np.random.default_rng(17).normal(size=(4, full.nyp, full.nxp)).astype("f4")
    reference = child.sint(source, full)
    for axis, length in enumerate((full.nxc, full.nyc)):
        pair = _Window(place, 5, axis).registration(stagger, wrapper="interp")
        held = child.sint(source, pair)
        for ix in (np.arange(5), np.arange(-5, 0)):
            assert np.take(held, ix, axis=-1-axis).tobytes() == np.take(
                reference, ix, axis=-1-axis).tobytes()


def test_number_budget_uses_a_peak_outside_the_strips():
    place = child.OfflineChildPlacement(37, 34, 72, 63, 3, 6, 7)
    source = np.zeros((2, 34, 37), dtype=np.float32)
    source[:, 17, 18] = 1e6
    refs = moving_terrain_boundaries._number_reference({"nr": source}, place, "cpu")
    paired = {"nr": np.array([-0.01, 0.0, 1.0], dtype=np.float32)}
    original = paired["nr"].copy()
    child.clamp_sint_undershoot_mapping(paired, reference_fields=refs)
    assert paired["nr"][0] == 0
    child.clamp_sint_undershoot_mapping({"nr": original})
    assert original[0] < 0


@pytest.mark.parametrize("ratio,width,nz,moist,batch", [
    (1, 1, 8, 0, None), (2, 5, 12, 1, None), (3, 7, 14, 0, None), (3, 5, 12, 1, 3)])
def test_own_ground_move_matches_every_side(tmp_path, monkeypatch, ratio, width, nz, moist, batch):
    import netCDF4
    from test_offline_child_vertical import _cfg, _deep_history, _ladder, _physics_binding

    paths = []
    rng = np.random.default_rng(26)
    for step in range(3):
        path = tmp_path / f"parent{step}.nc"
        _deep_history(path, datetime(2001, 1, 1) + timedelta(minutes=step),
                      nz=8, nx=35, ny=33)
        with netCDF4.Dataset(path, "a") as ds:
            for name in ("MU", "U", "V"):
                field = ds[name]
                field[:] += rng.normal(size=field.shape).astype("f4")
            if moist:
                ds.USE_THETA_M = 1
                ds.createVariable("THM", "f4", ds["T"].dimensions)[:] = ds["T"][:]
        paths.append(path)
    binding = _physics_binding(tmp_path)
    contract = child.validate_parent_history(
        paths, max_boundary_interval_seconds=60, physics_binding=binding)
    nx, ny = 21 * ratio, 18 * ratio
    place = child.OfflineChildPlacement(35, 33, nx, ny, ratio, 6, 6)
    levels = _ladder(nz, 2.2)
    cfg = _cfg(nz, nx=nx, ny=ny, spec_zone=1, relax_zone=width-1, spec_bdy_width=width,
               eta_levels=levels, use_theta_m=moist)
    terrain = SimpleNamespace(terrain=rng.uniform(250, 450, size=(ny, nx)), receipt={})
    opts = dict(child_cfg=cfg, child_eta_levels=levels, geography=terrain, backend="cpu")
    first = child.interpolate_parent_initial_state(paths[0], place, physics_binding=binding, **opts)

    def tables(enabled):
        monkeypatch.setattr(moving_publication, "active", lambda: enabled)
        return child.build_offline_lateral_boundaries(
            contract, place, initial_state=first, spec_bdy_width=width,
            spec_zone=1, relax_zone=width-1, batch_levels=batch if enabled else None, **opts)

    reference = tables(False)
    calls = []
    original = moving_terrain_boundaries.terrain_sides

    def observe(frame, *args, **kwargs):
        calls.append(frame.path)
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(moving_terrain_boundaries, "terrain_sides", observe)
    candidate = tables(True)
    assert calls == paths[1:]
    assert len(reference.boundaries.intervals) == len(candidate.boundaries.intervals) == 2
    for before, after in zip(reference.boundaries.intervals, candidate.boundaries.intervals):
        assert before.end_frame_sha256 == after.end_frame_sha256
        assert before.fields.keys() == after.fields.keys()
        for name in before.fields:
            for side in ("west", "east", "south", "north"):
                for part in ("value", "tendency"):
                    left = getattr(getattr(before.fields[name], side), part)
                    right = getattr(getattr(after.fields[name], side), part)
                    assert left.dtype == right.dtype
                    assert left.shape == right.shape
                    assert left.tobytes() == right.tobytes(), (name, side, part)


@pytest.mark.parametrize("owned", [False, True])
def test_reference_peak_is_taken_once_only_for_an_undershoot(monkeypatch, owned):
    from gpuwm import moving_analysis

    place = child.OfflineChildPlacement(37, 34, 72, 63, 3, 6, 7)
    source = np.zeros((4, 34, 37), dtype=np.float32)
    source[2, 17, 18] = 1e6
    full = child._sint_parent(source, place.registration("", wrapper="interp"), "cpu", 2)
    original = child._sint_parent
    calls = []

    def count(*args):
        calls.append(args[0])
        return original(*args)

    monkeypatch.setattr(child, "_sint_parent", count)
    monkeypatch.setattr(moving_analysis, "copy_to_host", lambda: owned)
    refs = moving_terrain_boundaries._number_reference(
        {"nr": source, "ni": source.copy()}, place, "cpu", 2)
    positive = {"nr": np.array([1, 2], dtype=np.float32)}
    assert not child.clamp_sint_undershoot_mapping(positive, reference_fields=refs)
    assert not calls
    for size in (3, 5):
        strip = np.arange(size, dtype=np.float32)
        strip[0] = -0.01
        expected = strip.copy()
        eager = child.clamp_sint_undershoot_mapping(
            {"nr": expected}, reference_fields={"nr": full})
        actual = child.clamp_sint_undershoot_mapping({"nr": strip}, reference_fields=refs)
        assert eager and actual == eager
        assert expected.tobytes() == strip.tobytes()
    assert len(calls) == 1 and calls[0] is source


def _parent_series(tmp_path):
    frames = []
    for i in range(3):
        path = tmp_path / f"parent-{i}"
        path.write_bytes(bytes([i]))
        frames.append(SimpleNamespace(path=path, dimensions={"bottom_top": 6}))
    return SimpleNamespace(frames=tuple(frames), source_mp_physics=18)


def test_one_later_read_at_a_time_preserves_file_identity(tmp_path, monkeypatch):
    from gpuwm import child_inputs
    from gpuwm.core import build_spill

    contract = _parent_series(tmp_path)
    _, second, third = contract.frames
    calls = []

    def load(path, mp, moist):
        calls.append((path, mp, moist))
        return path.read_bytes()

    cfg = SimpleNamespace(use_theta_m=1)
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 1000)
    monkeypatch.setattr(child_inputs, "_settled", lambda info: True)
    monkeypatch.setattr(child, "_initial_parent_fields", load)
    with child_inputs.input_reads():
        reader = moving_terrain_boundaries._BoundaryReads(contract, cfg, 999)
        reader.start()
        assert reader.take(second) == bytes([1])
        assert calls == [(second.path, 18, 1)]
        reader.start()
        reader.pending[1]._reader.result()
        changed = tmp_path / "replacement"
        changed.write_bytes(bytes([7]))
        changed.replace(third.path)
        assert reader.take(third) is None
        reader.start()
        assert reader.pending is None
    assert calls == [(second.path, 18, 1), (third.path, 18, 1)]


@pytest.mark.parametrize("room", [False, True])
def test_later_frame_refusal_is_diagnosed_in_order(tmp_path, monkeypatch, room):
    from gpuwm import child_inputs
    from gpuwm.core import build_spill

    contract = _parent_series(tmp_path)
    frame = contract.frames[1]
    calls = []

    def read(path, mp, moist):
        calls.append(path)
        raise child.OfflineChildContractError("invalid donor record")

    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 1000 + int(room))
    monkeypatch.setattr(child_inputs, "_settled", lambda info: True)
    monkeypatch.setattr(child, "_initial_parent_fields", read)
    monkeypatch.setattr(child, "inspect_parent_history_frame", lambda *a, **kw: None)
    cfg = SimpleNamespace(use_theta_m=0)
    with child_inputs.input_reads():
        reader = moving_terrain_boundaries._BoundaryReads(contract, cfg, 1000)
        reader.start()
        with pytest.raises(child.OfflineChildContractError, match="invalid donor record"):
            moving_terrain_boundaries.terrain_sides(
                frame, contract, None, width=2, reader=reader, child_cfg=cfg)
    assert calls == [frame.path] * (1 + int(room))


def test_boundary_reader_needs_a_spare_cpu_or_device_interpolation(tmp_path, monkeypatch):
    from gpuwm.ingest import cpu_backend, preparation_workers

    contract = _parent_series(tmp_path)
    cfg = SimpleNamespace(nx=72, ny=63, nz=6, mp_physics=18, spec_bdy_width=5, use_theta_m=1)
    place = child.OfflineChildPlacement(37, 34, 72, 63, 3, 6, 7)
    monkeypatch.setattr(moving_publication, "active", lambda: True)
    monkeypatch.setattr(preparation_workers, "cpu_budget", lambda: {"available_cpus": 2})
    monkeypatch.setattr(cpu_backend, "automatic_workers", lambda: 2)
    read = moving_terrain_boundaries.start_reads
    assert read(contract, place, cfg) is None
    assert read(contract, place, cfg, backend="cuda") is not None
    monkeypatch.setattr(cpu_backend, "automatic_workers", lambda: 1)
    assert read(contract, place, cfg) is not None
    monkeypatch.setattr(moving_publication, "active", lambda: False)
    assert read(contract, place, cfg) is None
