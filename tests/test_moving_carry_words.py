"""CPU word proof for the moving child's mass, surface and staggered donors."""

from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm import child_inputs
from gpuwm import offline_child_carry as carry
from gpuwm.ingest.host_arrays import carry_donors
from gpuwm.ingest.relocation_init import donor_fill_plan
from gpuwm.offline_child_warm import _seed_strip, _strip_mask
import numpy_references as references


@pytest.mark.parametrize("upload", (False, True))
def test_warm_start_copies_only_the_shared_rows_with_the_native_library(monkeypatch, upload):
    import sys
    from gpuwm.ingest import host_arrays
    from gpuwm.offline_child_warm import _stamp

    cfg = SimpleNamespace(nx=39, ny=30, grid_id=2, spec_zone=1)
    plan = carry._plan(cfg, (3, -2))
    source = np.arange(36 * 30 * 39, dtype="u4").reshape(36, 30, 39).view("f4")
    source.view("u4")[..., 3, 7:9] = [0x80000000, 0x7fc00012]
    actual = np.full_like(source, -1.)
    expected = actual.copy()
    expected[:, 2:, :-3] = source[:, :-2, 3:]
    calls = []
    operation = "crop_fields" if upload else "carry_window"
    native = getattr(host_arrays, operation)

    def record(*args, **kwargs):
        calls.append(operation)
        return native(*args, **kwargs)

    class Device:
        __cuda_array_interface__ = {}

        def __setitem__(self, index, chunk):
            assert chunk.shape == (36, 28, 36) and chunk.flags.c_contiguous
            actual[index] = chunk

    monkeypatch.setattr(host_arrays, operation, record)
    if upload:
        monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(asarray=np.asarray))
    target = Device() if upload else actual
    assert _stamp(target, source, plan) == 28 * 36
    assert _stamp(target, source, carry._plan(cfg, (40, 0))) == 0
    assert calls == [operation]
    assert actual.tobytes() == expected.tobytes()


def test_ties_choose_lowest_flat_index_in_surface_class():
    inside = np.zeros((5, 7), dtype=bool)
    inside[1, 3] = inside[2, 2] = inside[2, 4] = inside[3, 3] = True
    land = np.ones(inside.shape)
    # An earlier row wins even when another row has a smaller x.
    assert carry_donors(inside, land)[2, 3] == 10
    # Two donors in the same row: take the one to the left.
    land[1, 3] = land[3, 3] = 0.
    assert carry_donors(inside, land)[2, 3] == 16
    # No donors of this class: the same first-tie rule on all donors.
    land[inside] = 0.
    assert carry_donors(inside, land)[2, 3] == 10


@pytest.mark.parametrize("shape", [(1, 23), (33, 1), (12, 17), (41, 38)])
def test_row_candidates_equal_full_search(shape):
    rng = np.random.default_rng(841)
    land = rng.integers(2, size=shape)
    for _ in range(6):
        inside = rng.random(shape) < .35
        inside.flat[0] = True
        expected, counts = references.donor_fill_plan(inside, land)
        actual = donor_fill_plan(overlap_mask=inside, landmask=land)
        assert actual.donor_flat.dtype == expected.dtype
        assert actual.donor_flat.tobytes() == expected.tobytes()
        assert actual.counts == counts


def test_a_surface_without_a_column_inside_takes_the_nearest_of_any():
    inside = np.zeros((40, 300), dtype=bool)
    inside[5:33, 7:290] = True
    for land in (np.ones(inside.shape), np.zeros(inside.shape), (~inside).astype(float), inside.astype(np.float32)):
        expected, counts = references.donor_fill_plan(inside, land)
        actual = donor_fill_plan(overlap_mask=inside, landmask=land)
        assert actual.donor_flat.tobytes() == expected.tobytes()
        assert actual.counts == counts
    assert carry_donors(np.zeros((3, 4), bool), np.ones((3, 4))) is None


@pytest.mark.parametrize("shift", [(0, 0), (3, -2), (-7, 5), (40, 0), (0, -31)])
def test_the_strip_and_its_seed_are_the_old_statements(shift):
    cfg = SimpleNamespace(nx=39, ny=30, grid_id=2, spec_zone=1)
    plan = carry._plan(cfg, shift)
    rng = np.random.default_rng(3)
    for shape in ((30, 39), (31, 39), (30, 40)):
        for ring in (0, 1, 4):
            mask = _strip_mask(plan, shape, ring=ring)
            np.testing.assert_array_equal(mask, references.strip_mask(plan, shape, ring))
            total, seeded = rng.random((2, *shape)).astype(np.float32), rng.random(shape)
            expected = total.copy()
            expected[..., mask] = seeded.astype(np.float32)[mask]
            _seed_strip(total, mask, seeded)
            assert total.tobytes() == expected.tobytes()


@pytest.mark.parametrize("shift,ring", [((0, 0), 0), ((0, 0), 1), ((3, -2), 2),
                                       ((-5, 4), 1), ((10, -8), 2)])
def test_gather_matches_original_overwrite(shift, ring):
    ny, nx = 9, 11
    cfg = SimpleNamespace(nx=nx, ny=ny, grid_id=2, spec_zone=ring)
    plan = carry._plan(cfg, shift)
    di, dj = shift
    inside = ~_strip_mask(plan, (ny, nx), ring=ring)
    land = np.random.default_rng(15).integers(2, size=inside.shape)
    donor = references.donor_fill_plan(inside, land)[0] if inside.any() else None
    live = {"fields/xland": 2.0 - land}
    for h, w in ((ny, nx), (ny + 1, nx), (ny, nx + 1)):
        old = np.arange(2 * 3 * h * w, dtype="u4").reshape(2, 3, h, w).view("f4")
        old.view("u4")[..., 3, 3] = 0x7FC00019
        old.view("u4")[..., 4, 4] = 0x80000000
        if (h, w) == (ny, nx) and donor is not None:
            y, x = np.divmod(donor, w)
            y, x = np.clip(y + dj, 0, h - 1), np.clip(x + di, 0, w - 1)
        else:
            y = np.clip(np.arange(h) + dj, ring, h - 1 - ring)[:, None]
            x = np.clip(np.arange(w) + di, ring, w - 1 - ring)[None, :]
        fill = old[..., y, x]
        (j, sj), (i, si) = plan.window(old.shape)
        for key in ("fields/glw", "driver/heat"):
            expected = fill.copy()
            expected[..., j, i] = old[..., sj, si]
            if key == "fields/glw" and (h, w) == (ny, nx):
                expected[..., ~inside] = fill[..., ~inside]
            moved, source = carry.merge_payload({key: old}, live, plan, cfg)
            assert source[key] == "nearest"
            assert not np.shares_memory(moved[key], old)
            assert moved[key].tobytes() == expected.tobytes()


def test_large_gathers_keep_checkpoint_order(monkeypatch):
    cfg = SimpleNamespace(nx=125, ny=31, grid_id=2, spec_zone=1)
    plan = carry._plan(cfg, (2, -4))
    old = np.arange(80 * cfg.nx * cfg.ny, dtype="i4").reshape(80, cfg.ny, cfg.nx)
    stored = {f"driver/field_{i}": old + i for i in range(5)}
    expected, sources = carry.merge_payload(stored.copy(), {}, plan, cfg)
    called = []
    submit = child_inputs.read_beside

    def record(*args):
        called.append(True)
        return submit(*args)

    monkeypatch.setattr(child_inputs, "read_beside", record)
    with child_inputs.input_reads():
        moved, filled = carry.merge_payload(stored.copy(), {}, plan, cfg)
    assert called and list(moved) == list(stored)
    assert filled == sources
    for key in moved:
        assert moved[key].tobytes() == expected[key].tobytes()


def test_start_and_empty_fields_keep_the_shared_words_but_not_the_old_ring():
    ny, nx = 21, 34
    cfg = SimpleNamespace(nx=nx, ny=ny, grid_id=2, spec_zone=2)
    plan = carry._plan(cfg, (4, -3))
    inside = ~references.strip_mask(plan, (ny, nx), 2)
    rng = np.random.default_rng(9)
    for key, shape, kind in (("fields/tsk", (ny, nx), "f4"), ("state/u", (5, ny, nx + 1), "f4"),
                             ("fields/isltyp", (ny, nx), "i4"), ("cumulus/rate", (3, ny, nx), "f8"),
                             ("fields/tslb", (4, ny, nx), "f4"), ("driver/pending_rainbl", (ny, nx), "f4")):
        old, new = ((rng.random((2, *shape)) * 1000).astype(kind))
        (j, sj), (i, si) = plan.window(shape)
        source = carry._source(key)
        expected = new.copy() if source == "start" else np.zeros_like(old)
        kept = expected.copy()
        expected[..., j, i] = old[..., sj, si]
        if key.startswith("fields/"):
            expected[..., ~inside] = kept[..., ~inside]
        live = {key: new.copy()}
        moved, filled = carry.merge_payload({key: old}, live, plan, cfg)
        assert filled[key] == source and moved[key].dtype == old.dtype
        assert moved[key].tobytes() == expected.tobytes(), key
        assert live[key].tobytes() == new.tobytes(), "the newborn child's own array is not written"


class _OnTheCard:
    """An array of the card as the carry reads one: a part of it, then ``get``; counts the words fetched."""

    fetched = 0
    __cuda_array_interface__ = {}

    def __init__(self, value):
        self.value, self.shape, self.dtype, self.ndim = value, value.shape, value.dtype, value.ndim

    def __getitem__(self, at):
        return _OnTheCard(self.value[at])

    def get(self):
        _OnTheCard.fetched += self.value.size
        return np.ascontiguousarray(self.value)


@pytest.mark.parametrize("shift", [(4, -3), (-2, 0), (0, 5), (0, 0), (30, 2), (-20, 11)])
@pytest.mark.parametrize("ring", [0, 1, 2])
def test_only_the_bands_the_old_child_leaves_open_come_from_the_card(shift, ring, monkeypatch):
    # Cost: a move of a 270 x 270 x 64 nest fetched the whole newborn child, 0.3 s, to keep a strip of it.
    ny, nx = 41, 64
    cfg = SimpleNamespace(nx=nx, ny=ny, grid_id=2, spec_zone=ring)
    plan, rng = carry._plan(cfg, shift), np.random.default_rng(4)
    stored, live = {}, {"fields/xland": 1.0 + rng.integers(2, size=(ny, nx)).astype("f4")}
    for key, shape, kind, made in (
            ("state/u", (6, ny, nx + 1), "f4", "f4"), ("state/v", (6, ny + 1, nx), "f4", "f4"),
            ("state/qv", (6, ny, nx), "f4", "f8"), ("fields/tsk", (ny, nx), "f4", "f4"),
            ("fields/isltyp", (ny, nx), "i4", "i4"), ("fields/tslb", (4, ny, nx), "f4", "f4"),
            ("fields/canwat", (ny, nx), "f4", "f4"), ("driver/heat", (6, ny, nx), "f4", "f4")):
        stored[key] = (rng.random(shape) * 1000).astype(kind)
        live[key] = (rng.random(shape) * 1000).astype(made)
    stored["state/qv"][0, 3, 3], live["state/qv"][0, 0, 0] = np.nan, np.nan
    expected, sources = carry.merge_payload(dict(stored), live, plan, cfg)
    monkeypatch.setattr(_OnTheCard, "fetched", 0)
    moved, filled = carry.merge_payload(dict(stored), {key: _OnTheCard(value) for key, value in live.items()}, plan, cfg)
    assert list(moved) == list(expected) and filled == sources
    for key, value in expected.items():
        assert moved[key].dtype == value.dtype and moved[key].tobytes() == value.tobytes(), key
    whole = sum(value.size for key, value in live.items() if key != "driver/heat")
    assert _OnTheCard.fetched < (whole / 3 if shift in ((-2, 0), (0, 0), (4, -3)) else 1.2 * whole)
