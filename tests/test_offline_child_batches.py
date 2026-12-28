"""Bitwise comparisons of whole and level-batched archived child preparation."""

from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace

import netCDF4
import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm import offline_child as child
from gpuwm.ingest.preparation_price import price_downscale_interpolation
from test_offline_child import _physics_binding
from test_offline_child_vertical import _cfg, _deep_history, _ladder


def test_batched_price_counts_interfaces_conversion_and_one_child_field():
    cfg = SimpleNamespace(nx=699, ny=630, nz=49)
    shape = dict(parent_nx=1799, parent_ny=1059, parent_nz=49,
                 parent_fields=16, child_cfg=cfg)
    whole = price_downscale_interpolation(**shape)
    staged = dict(batch_levels=4, target_species=16, conversion_band_cells=2 * 49 * 1799)
    price = price_downscale_interpolation(**shape, **staged)
    assert whole.need_bytes > (16 << 30)
    assert price.need_bytes < (5 << 30)
    assert price.terms["parent_fields"] == 4 * (8 + 47 * 5) * 1799 * 1060
    assert price.terms["child_fields"] == 4 * 5 * 699 * 631
    assert price.need_bytes == sum(price.terms.values())
    # On the child's own terrain only one parent field is staged beside
    # the child field. A larger conversion band is priced separately.
    own = price_downscale_interpolation(**shape, **staged, own_terrain=True)
    assert own.terms["parent_fields"] == max(4 * 5 * 1799 * 1060,
                                            4 * 36 * 2 * 49 * 1799)
    with pytest.raises(ValueError, match="batch_levels"):
        price_downscale_interpolation(**shape, batch_levels=0)
    with pytest.raises(ValueError, match="row band"):
        price_downscale_interpolation(**shape, batch_levels=4)


def _same_words(actual, expected, field):
    assert actual.shape == expected.shape, field
    assert actual.dtype == expected.dtype, field
    assert actual.tobytes() == expected.tobytes(), field


def _archive(tmp_path):
    paths = [tmp_path / f"parent-{i}.nc" for i in range(2)]
    start = datetime(2000, 1, 1)
    for i, path in enumerate(paths):
        _deep_history(path, start + timedelta(minutes=5 * i), nz=7, nx=21, ny=19)
        with netCDF4.Dataset(path, "a") as ds:
            # Distinct adjacent levels and neighbouring columns.  The last
            # group has just one mass level and the two upper interfaces.
            rng = np.random.default_rng(300 + i)
            for name in ("U", "V", "W", "PH", "MU", "T"):
                field = ds[name]
                field[:] = field[:] + rng.uniform(-0.2, 0.2, field.shape)
            for name in ("QCLOUD", "QRAIN", "QICE"):
                field = ds[name]
                field[:] = rng.choice([0.0, 1.e-8, 1.e-5], size=field.shape)
    binding = _physics_binding(tmp_path, mp=8)
    contract = child.validate_parent_history(
        paths, max_boundary_interval_seconds=900, physics_binding=binding)
    placement = child.OfflineChildPlacement(
        parent_nx=21, parent_ny=19, child_nx=33, child_ny=27,
        parent_grid_ratio=3, i_parent_start=4, j_parent_start=4)
    return paths[0], contract, placement


def _compare(tmp_path, backend, *, terrain=False, remap=False, target=8):
    path, contract, placement = _archive(tmp_path)
    levels = _ladder(11) if remap else None
    cfg = replace(_cfg(11 if remap else 7, eta_levels=levels),
                  nx=33, ny=27, mp_physics=target)
    opts = dict(target_mp_physics=target, child_cfg=cfg,
                child_eta_levels=levels, backend=backend)
    if terrain:
        opts["geography"] = SimpleNamespace(
            terrain=np.full((27, 33), 400.0), receipt={})
    for build in (child.interpolate_parent_initial_state,
                  child.interpolate_parent_boundary_snapshot):
        kwargs = dict(opts, physics_binding=contract.physics_binding)
        whole = build(path, placement, **kwargs)
        batched = build(path, placement, batch_levels=3, **kwargs)
        for attr in ("fields", "microphysics"):
            expected = getattr(whole, attr, {})
            actual = getattr(batched, attr, {})
            assert actual.keys() == expected.keys()
            for name in expected:
                _same_words(actual[name], expected[name], name)
        assert (batched.receipt.get("positive_definite_clamp")
                == whole.receipt.get("positive_definite_clamp"))
        if target != 8:
            assert batched.receipt["conversion"]["chunks"] > 1
            assert not whole.receipt["conversion"]["host_chunked"]
    build = child.build_offline_lateral_boundaries
    whole = build(contract, placement, **opts)
    batched = build(contract, placement, batch_levels=3, **opts)
    expected = whole.boundaries.intervals[0].fields
    actual = batched.boundaries.intervals[0].fields
    assert actual.keys() == expected.keys()
    for name in expected:
        for side in ("west", "east", "south", "north"):
            a, b = getattr(actual[name], side), getattr(expected[name], side)
            _same_words(a.value, b.value, (name, side, "value"))
            _same_words(a.tendency, b.tendency, (name, side, "tendency"))


@pytest.mark.parametrize("terrain, remap", [(False, False), (True, False), (False, True)])
def test_level_batches_match_whole_archive(tmp_path, terrain, remap):
    _compare(tmp_path, "cpu", terrain=terrain, remap=remap)


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("target, terrain, remap", [(8, False, True), (18, False, False),
                                                   (18, True, False)])
def test_cuda_level_batches_match_whole_archive(tmp_path, monkeypatch, target, terrain, remap):
    monkeypatch.setattr(child, "CONVERSION_CHUNK_CELLS", 7 * 21 * 3)
    _compare(tmp_path, "cuda", terrain=terrain, remap=remap, target=target)


def test_batched_strip_preserves_restart_identity(tmp_path):
    import hashlib
    from gpuwm import parent_strip
    from test_parent_strip import _archive as strip_archive

    cfg, placement, contract = strip_archive(tmp_path)
    strip = parent_strip.select_strip("auto", contract, placement, cfg)
    options = dict(child_cfg=parent_strip.use_strip(strip, cfg, announce=False),
                   backend="cpu", geography=None)

    def read(levels):
        prepared, _ = parent_strip.strip_boundaries(
            strip, contract, placement, batch_levels=levels, **options)
        intervals = prepared.boundaries.intervals
        try:
            return (intervals.setup_digest(hashlib.sha256()),
                    tuple(interval.end_frame_sha256 for interval in intervals))
        finally:
            intervals.close()

    assert read(1) == read(None)


@pytest.mark.parametrize("detached", [False, True])
@pytest.mark.parametrize("own_terrain", [False, True])
def test_select_batches_only_when_whole_interpolation_does_not_fit(
        monkeypatch, detached, own_terrain):
    from gpuwm import local_gpu
    from gpuwm.offline_child_run import _interpolation_backend, _interpolation_price

    monkeypatch.setattr(local_gpu, "no_local_gpu", lambda: False)
    frame = SimpleNamespace(dimensions={"bottom_top": 49},
                            variables=[f"Q{n}" for n in range(8)])
    contract = SimpleNamespace(frames=[frame], source_mp_physics=8)
    placement = SimpleNamespace(parent_nx=1799, parent_ny=1059)
    cfg = replace(_cfg(49), nx=699, ny=630, mp_physics=18)
    price = _interpolation_price(contract, placement, cfg, own_terrain=own_terrain)
    assert price.need_bytes > (16 << 30)

    def select(free):
        from gpuwm.ingest.preprocess_backend import decide_preparation_device
        whole = decide_preparation_device(
            "auto", price, overflows=True, probe={"free_bytes": free, "total_bytes": free})
        return _interpolation_backend(
            "auto", contract, placement, cfg, detached=detached,
            own_terrain=own_terrain, whole=whole)

    backend, selection, levels = select(price.need_bytes)
    assert backend == "cuda" and levels is None
    assert selection["device_fit"]["need_bytes"] == price.need_bytes
    backend, selection, levels = select(16 << 30)
    assert backend == "cuda" and 1 <= levels <= 8
    assert selection["whole_need_bytes"] == price.need_bytes
    assert selection["device_fit"]["need_bytes"] < (5 << 30)
    assert selection["device_fit"]["fits"] is True


def test_archive_table_price_counts_mass_and_staggered_edges(tmp_path):
    _, contract, placement = _archive(tmp_path)
    result = child.build_offline_lateral_boundaries(contract, placement)
    interval = result.boundaries.intervals[0]
    measured = sum(
        side.value.nbytes + side.tendency.nbytes
        for fields in interval.fields.values()
        for side in (fields.west, fields.east, fields.south, fields.north))
    cfg = replace(_cfg(7), nx=33, ny=27, spec_bdy_width=5)
    assert child._child_lateral_host_bytes(cfg, 1) == measured


def test_archive_host_price_follows_parent_extent_and_store_phase(monkeypatch):
    from tilestream import hostroom

    cfg = replace(_cfg(49), nx=75, ny=69)
    frame = SimpleNamespace(dimensions={"bottom_top": 49})
    contract = SimpleNamespace(frames=[frame, frame], source_mp_physics=8)
    large = SimpleNamespace(parent_nx=1799, parent_ny=1059)
    small = SimpleNamespace(parent_nx=193, parent_ny=161)
    free = hostroom.host_room(total_bytes=32 << 30, available_bytes=10 << 30)
    monkeypatch.setattr(hostroom, "host_room", lambda **_: free)
    check = child.require_child_host_room
    check(cfg, contract, small, strip=None, options=None)
    with pytest.raises(child.OfflineChildContractError, match="preparation"):
        check(cfg, contract, large, strip=None, options=None)
    # The store is allocated after interpolation. Its pageable share is
    # also charged even though the page-locked part would fit easily.
    forecast = SimpleNamespace(host_bytes=11 << 30, boundary_table_bytes=1 << 20,
                               pinned_bytes=1 << 20)
    with pytest.raises(child.OfflineChildContractError, match="forecast"):
        check(cfg, contract, small, strip=None, options=None, forecast=forecast)


def test_downscale_refuses_insufficient_ram_before_geography(
        tmp_path, monkeypatch, capsys):
    from gpuwm import downscale
    from gpuwm.cli import main
    from test_offline_child_geography import _door
    from tilestream import hostroom

    free = hostroom.host_room(total_bytes=32 << 30, available_bytes=1)
    monkeypatch.setattr(hostroom, "host_room", lambda **_: free)
    monkeypatch.setattr(downscale, "_own_geography_plan",
                        lambda *a, **k: pytest.fail("geography reached before refusal"))
    assert main(_door(tmp_path, "--render-products", "none", "--vram-gib", "16")) == 2
    message = capsys.readouterr().err
    assert "host RAM" in message and "reserved" in message
    assert not (tmp_path / "child-run").exists()


@pytest.mark.parametrize("policy", ["steering", "auto"])
def test_experimental_motion_does_not_claim_only_a_sint_batch(policy):
    cfg = replace(_cfg(49), nx=699, ny=630, mp_physics=18)
    frame = SimpleNamespace(dimensions={"bottom_top": 49})
    contract = SimpleNamespace(frames=[frame, frame], source_mp_physics=18)
    placement = SimpleNamespace(parent_nx=1799, parent_ny=1059)
    with pytest.raises(child.OfflineChildContractError, match=f"Child transport {policy}"):
        child.require_child_motion_room(cfg, contract, placement, policy, 8 << 30)
    assert child.require_child_motion_room(cfg, contract, placement, "linear", 8 << 30) == 0
