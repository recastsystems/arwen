"""A window's turn must not make the host wait for the card.

A 12 km domain in six windows on an RTX 5070 Ti spent 275 of 482 ms a step in three such waits per window: the count
of its lake cells, the lake model's stop flag, and the copy of the latitudes that legacy RRTMG and Noah-MP keep in
host memory, which was queued behind the card's work.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tilestream import gather, spec as tile_spec


def _windows(periodic):
    return tile_spec.plan_tiles(37, 29, 21, 15, 4, periodic=periodic)


@pytest.mark.parametrize("periodic", [False, True])
def test_the_processor_copy_fills_a_window_like_the_reference(periodic):
    rng = np.random.default_rng(4)
    for shape, dtype in (((29, 37), np.float32), ((5, 29, 37), np.float32), ((29, 37), np.int64)):
        full = (rng.random(shape)*1000).astype(dtype)
        for spec in _windows(periodic):
            want = np.zeros(shape[:-2] + (spec.cny, spec.cnx), dtype)
            got = np.full_like(want, 7)
            for part in spec.gather("mass"):
                part.copy_to_tile(full, want)
                height, width = part.shape
                gather._copy_on_host(gather._FieldCopy(
                    "x", "mass", full.itemsize, 0, full.shape, got.shape, part.full_y.start, part.full_x.start,
                    part.tile_y.start, part.tile_x.start, height, width, int(np.prod(shape[:-2], dtype=int))), full, got)
            assert np.array_equal(got, want)


@pytest.mark.parametrize("periodic", [False, True])
def test_lake_cells_are_the_ones_the_card_counts(periodic):
    from gpuwm.core.lake import lake_cells

    mask = (np.random.default_rng(9).random((29, 37)) < 0.2).astype(np.float32)
    for spec in _windows(periodic):
        window = np.zeros((spec.cny, spec.cnx), np.float32)
        for part in spec.gather("mass"):
            part.copy_to_tile(mask, window)
        cells = lake_cells({"fields/lakemask": mask}, spec)
        assert cells.dtype == np.int32 and np.array_equal(cells, np.flatnonzero(window.reshape(-1) == 1))
    assert lake_cells({}, spec) is None
    assert lake_cells({"fields/lakemask": SimpleNamespace()}, spec) is None


def test_the_deferred_lake_stop_names_wrfs_line():
    from gpuwm.core import lake

    lake._refuse_columns(0)
    for line in lake.LAKE_STOP_LINES:
        with pytest.raises(FloatingPointError, match=rf"module_sf_lake\.F:{line}\b"):
            lake._refuse_columns(line)
    with pytest.raises(FloatingPointError, match="798, 1624"):
        lake._refuse_columns(798 | 1624)


def test_the_stop_lines_are_the_kernels():
    import pathlib
    import re

    from gpuwm.core import lake

    text = (pathlib.Path(lake.__file__).parent/"kernels"/"lake_wrf.cuh").read_text()
    assert tuple(sorted({int(n) for n in re.findall(r"\berror = (\d+);", text)} - {0})) == lake.LAKE_STOP_LINES


def _radiation_with_latitudes(monkeypatch, value):
    from tilestream import driver

    scheme = SimpleNamespace(latitude_deg=value, longitude_deg=value.copy())
    monkeypatch.setattr(driver, "_scheme_geography_owners", lambda d: [("radiation/", scheme)])
    driver._own_scheme_geography(SimpleNamespace(physics=None))
    return scheme


@pytest.mark.gpu
def test_a_window_keeps_its_latitudes_when_the_next_one_is_copied(monkeypatch):
    """The upload of a window's latitudes waits behind the card's work; the next window's are written at once."""
    import cupy as cp

    work = cp.ones((3000, 3000), cp.float32)
    first, second = np.full((348, 434), 1, np.float32), np.full((348, 434), 2, np.float32)

    def uploaded(plane):
        plane[...] = first
        for _ in range(40):
            work @ work
        sent = cp.asarray(plane)
        plane[...] = second
        return sent.get()

    page_locked = gather.pinned_copy(first)
    scheme = _radiation_with_latitudes(monkeypatch, page_locked)
    assert not gather.is_pinned(scheme.latitude_deg) and scheme.latitude_deg is not page_locked
    uploaded(scheme.latitude_deg)
    assert (uploaded(scheme.latitude_deg) == 1).all()
    assert (uploaded(page_locked) == 2).any(), "the case does not show the fault it is here for"


@pytest.mark.gpu
def test_known_cells_give_the_same_work_and_read_nothing(monkeypatch):
    import cupy as cp

    from gpuwm.core import health_ledger, lake

    rng = np.random.default_rng(3)
    mask = (rng.random((29, 37)) < 0.3).astype(np.float32)
    fields = {"lakemask": cp.asarray(mask), "lake_latitude": cp.asarray(rng.random(mask.shape), cp.float32),
              "lake_columns": cp.asarray(rng.random((lake.LAKE_STATE_WORDS, *mask.shape)), cp.float32),
              "lake_static": cp.asarray(rng.random((lake.LAKE_STATIC_WORDS, *mask.shape)), cp.float32)}
    counted, known = (lake.LakeModel(None, None, None, None, None, None, None) for _ in range(2))
    counted.refresh_columns(fields)
    monkeypatch.setattr(cp, "flatnonzero", lambda *a: pytest.fail("the card counted the lake cells"))
    known.invalidate_columns(np.flatnonzero(mask.reshape(-1) == 1).astype(np.int32))
    known.refresh_columns(fields)
    for name in ("indices", "columns", "static", "latitude"):
        assert cp.array_equal(getattr(counted, name), getattr(known, name)), name
    ledger = health_ledger.HealthLedger(8)
    known.errors[3] = 1624
    with health_ledger.deferring(ledger):
        known.check_errors()
    with pytest.raises(FloatingPointError, match="1624"):
        ledger.drain()
    with pytest.raises(RuntimeError, match="1624"):
        known.check_errors()


@pytest.mark.gpu
@pytest.mark.parametrize("bad", [None, *((window, value) for window in range(4) for value in (np.nan, -1.0))])
def test_a_bad_cell_of_any_window_is_refused_at_its_step(monkeypatch, bad):
    """The full check made behind each window gives the verdict of the scan of the whole store, cell and rule named."""
    from types import SimpleNamespace

    import cupy as cp

    from gpuwm.core import health, streaming
    from test_store_health_gate import NX, NY, NZ, ROWS, _state, _store

    template, carriers = _state(ROWS)
    monkeypatch.setattr(streaming, "streamed_store_inventory", lambda: lambda state, names: getattr(state, "carriers", carriers))
    store = _store()
    if bad is not None:
        store["state/qv"][1, bad[0] * ROWS + 1, 2] = bad[1]
    run = SimpleNamespace(window_health=None, ranked=False)
    bundle = SimpleNamespace(template=template, store=store, _owner=SimpleNamespace(tiled_run=run), base=SimpleNamespace(
        thb=np.full((NZ, NY, NX), 296., np.float32), mub=np.full((NY, NX), 90000., np.float32), p_top=10000.))
    check = health.StoreHealthValidator(bundle, SimpleNamespace(ny=NY, nx=NX))
    scan = check.validate(phase="step 4")
    assert "window" not in str(check.coverage.get("road"))

    check.expect_in_step()
    for itile in range(NY // ROWS):
        tile, named = _state(ROWS)
        tile.carriers = {}
        for key, array in named.items():
            rows = slice(itile * ROWS, itile * ROWS + array.shape[-2])
            tile.carriers[key] = cp.asarray(np.ascontiguousarray(store[key][..., rows, :]))
        for holder in (vars(tile), tile.physics.fields, tile._scratch):
            for name, value in list(holder.items()):
                key = next((k for k, v in named.items() if v is value), None)
                if key is not None:
                    holder[name] = tile.carriers[key]
        tile.thb, tile.mub2d = cp.asarray(tile.thb), cp.asarray(tile.mub2d)
        with cp.cuda.Stream() as stream:
            run.window_health.window(tile, itile, NY // ROWS, stream)
    report = check.validate(phase="step 4")
    assert (report.ok, report.status_bits, str(report)) == (scan.ok, scan.status_bits, str(scan))
    assert report.ok is (bad is None)
    assert ("window" in str(check.coverage.get("road"))) is (bad is None)
    if bad is not None:
        with pytest.raises(health.HealthCheckError, match="qv"):
            check.require_healthy(phase="step 4")


def _checked_with_overlap(monkeypatch, own=(), overlap=(), planted="state/qv", outside="state/qv"):
    """The regular check of a domain in four windows with a row of overlap on both sides: the report, the whole-store scan's, and
    what was read from the store.  ``own`` holds (row, column, value) of the domain, ``overlap`` (window, column, value)
    of a window's first overlap row, which is written nowhere.  They are put into the fields ``planted`` and ``outside``."""
    import cupy as cp

    from gpuwm.core import health, streaming
    from test_store_health_gate import NX, NY, NZ, ROWS, _state as dry, _store

    def _state(rows):
        state, carriers = dry(rows)
        state.qvolg = carriers["state/qvolg"] = np.full((NZ, rows, NX), 1e-4, np.float32)
        return state, carriers

    template, carriers = _state(ROWS)
    monkeypatch.setattr(streaming, "streamed_store_inventory", lambda: lambda state, names: getattr(state, "carriers", carriers))
    store = _store(**{"state/qvolg": np.full((NZ, NY, NX), 1e-4, np.float32)})
    for row, column, value in own:
        store[planted][1, row, column] = value
    run = SimpleNamespace(window_health=None, ranked=False)
    bundle = SimpleNamespace(template=template, store=store, _owner=SimpleNamespace(tiled_run=run), base=SimpleNamespace(
        thb=np.full((NZ, NY, NX), 296., np.float32), mub=np.full((NY, NX), 90000., np.float32), p_top=10000.))
    check = health.StoreHealthValidator(bundle, SimpleNamespace(ny=NY, nx=NX))
    scan = check.validate(phase="step 4")
    whole, read = health.validate_store_fields, []
    monkeypatch.setattr(health, "validate_store_fields", lambda *a, **k: read.append("the whole store") or whole(*a, **k))
    check.expect_in_step()
    for itile in range(NY // ROWS):
        tile, named = _state(ROWS + 2)
        tile.carriers = {}
        for key, array in named.items():
            rows = np.arange(itile * ROWS - 1, itile * ROWS - 1 + array.shape[-2]) % store[key].shape[-2]
            window = np.ascontiguousarray(store[key][..., rows, :])
            for at, column, value in overlap:
                if at == itile and key == outside:
                    window[1, 0, column] = value
            tile.carriers[key] = cp.asarray(window)
        for holder in (vars(tile), tile.physics.fields, tile._scratch):
            for name, value in list(holder.items()):
                key = next((k for k, v in named.items() if v is value), None)
                if key is not None:
                    holder[name] = tile.carriers[key]
        tile.thb, tile.mub2d = cp.asarray(tile.thb), cp.asarray(tile.mub2d)
        with cp.cuda.Stream() as stream:
            run.window_health.window(tile, itile, NY // ROWS, stream)
    return check.validate(phase="step 4"), scan, read, check


@pytest.mark.gpu
@pytest.mark.parametrize("value", [np.nan, -1.0, 2.0])
def test_a_bad_value_of_the_overlap_alone_reads_its_own_class_and_no_more(monkeypatch, value):
    """The hail volume of a window's outer rows sent every check of a domain in tiles to the whole-store scan."""
    report, scan, read, check = _checked_with_overlap(monkeypatch, overlap=[(1, 2, value), (3, 0, value)])
    assert scan.ok and report.ok and report.status_bits == scan.status_bits and not read
    assert check.coverage["road"] == "each window was scanned on the card"
    assert set(check.coverage["read_again_in_the_store"]) == {"qv", "qc"}


@pytest.mark.gpu
@pytest.mark.parametrize("value", [np.nan, -1.0, 2.0])
@pytest.mark.parametrize("cell", [(0, 1), (7, 2), (0, 0), (7, 3), (3, 1), (4, 0)],
                         ids=["first row", "last row", "corner", "far corner", "inside", "first row of a window"])
@pytest.mark.parametrize("overlap", [(), ((1, 2, np.nan), (2, 0, -1.0))], ids=["overlap good", "overlap bad"])
def test_a_bad_value_of_an_own_cell_is_named_whatever_the_overlap_holds(monkeypatch, cell, value, overlap):
    report, scan, read, check = _checked_with_overlap(monkeypatch, own=[(*cell, value)], overlap=overlap)
    assert not report.ok and report.first_bad_field == "qv" and report.first_bad_index == (1, *cell)
    assert str(report) == str(scan) and report.status_bits == scan.status_bits and read == ["the whole store"]


@pytest.mark.gpu
@pytest.mark.parametrize("row", range(8))
@pytest.mark.parametrize("column", [0, 1, 3], ids=["west edge", "inside", "east edge"])
@pytest.mark.parametrize("planted,value", [("state/u", 900.0), ("state/w", np.nan), ("state/qvolg", 2.0)])
def test_the_domains_cell_is_named_while_another_window_has_its_usual_overlap(monkeypatch, planted, value, row, column):
    """Two rows a window: row 2n is the first and row 2n + 1 the last of window n.  A hail volume out of range lies in the
    overlap of the next window in the same check."""
    other = (row // 2 + 1) % 4
    report, scan, read, _ = _checked_with_overlap(
        monkeypatch, own=[(row, column, value)], overlap=[(other, 2, 2.0)], planted=planted, outside="state/qvolg")
    assert not report.ok and report.first_bad_field == planted.split("/")[1]
    assert report.first_bad_index == (1, row, column)
    assert str(report) == str(scan) and report.status_bits == scan.status_bits and read == ["the whole store"]


@pytest.mark.gpu
def test_a_healthy_sweep_carries_no_status_bits(monkeypatch):
    """The kernel sets a class's bit for a value that fails and for nothing else, so a pass has none to report."""
    report, scan, read, check = _checked_with_overlap(monkeypatch)
    assert report.ok and scan.ok and report.status_bits == scan.status_bits == 0 and not read
    assert check.coverage["read_again_in_the_store"] == ()


def test_several_cards_never_take_the_check_by_windows():
    """A split domain's slabs are scanned by their own road, so no window of another card can be missing from this one."""
    from gpuwm.core import health

    run = SimpleNamespace(window_health=None, ranked=True)
    check = object.__new__(health.StoreHealthValidator)
    check.bundle, check.device = SimpleNamespace(_owner=SimpleNamespace(tiled_run=run)), False
    check.expect_in_step()
    assert run.window_health is None


@pytest.mark.parametrize("nx,ny,tile_nx,tile_ny,halo", [(37, 29, 21, 15, 4), (449, 369, 225, 185, 19), (449, 369, 225, 369, 19)])
def test_the_own_parts_of_the_windows_are_the_whole_domain(nx, ny, tile_nx, tile_ny, halo):
    """What the store is written from: every cell and face once, so a value bad in the domain is bad in the store."""
    for variant, extra_y, extra_x in (("mass", 0, 0), ("u", 0, 1), ("v", 1, 0)):
        written = np.zeros((ny + extra_y, nx + extra_x), np.int32)
        for spec in tile_spec.plan_tiles(nx, ny, tile_nx, tile_ny, halo, periodic=False):
            for part in spec.scatter(variant):
                written[part.full_y, part.full_x] += 1
        assert (written == 1).all(), variant


@pytest.mark.gpu
def test_a_field_the_last_step_kept_back_sends_the_check_to_the_whole_store(monkeypatch):
    """What failed on the card and is not in the store cannot be read again there: the old road decides."""
    from gpuwm.core import health

    wanted = health._store_health_descriptors
    def without(*args, device=False, **kwargs):
        fields, coverage = wanted(*args, device=device, **kwargs)
        return (fields if device else tuple(f for f in fields if f.name != "qc")), coverage
    monkeypatch.setattr(health, "_store_health_descriptors", without)
    report, _, read, _ = _checked_with_overlap(monkeypatch, overlap=[(1, 2, np.nan)])
    assert report.ok and read == ["the whole store"]


def test_the_edge_values_of_a_window_go_up_in_single_precision_without_numpy(monkeypatch):
    """The parent's edges stand in double precision; NumPy rounded each side of them for every window."""
    from gpuwm.ingest import lateral_bc

    rng, wanted, sides = np.random.default_rng(2), {}, ("west", "east", "south", "north")
    special = np.array([np.nan, np.inf, -0.0, 1e300, 1e-320, 1 + 2.0**-24, 1 + 3 * 2.0**-24])

    def interval(make):
        return SimpleNamespace(fields={name: SimpleNamespace(**{side: SimpleNamespace(
            value=make(name, side, 0), tendency=make(name, side, 1), time_law=None) for side in sides}) for name in ("u", "t")})

    def host(name, side, which):
        value = rng.normal(0, 1e3, (5, 49, 101))
        value.reshape(-1)[:7] = special
        with np.errstate(over="ignore"):
            wanted[name, side, which] = value.astype(np.float32)
        return value

    given, card = interval(host), interval(lambda *_: np.zeros((5, 49, 101), np.float32))

    def up(value, dtype=None):
        assert value.dtype == np.float32, "the rounding was left to NumPy"
        return value
    lateral_bc._upload_field_sides(SimpleNamespace(asarray=up, float32=np.float32), card, given)
    for (name, side, which), value in wanted.items():
        got = getattr(getattr(card.fields[name], side), "tendency" if which else "value")
        assert np.array_equal(got.view(np.uint32), value.view(np.uint32))


@pytest.mark.parametrize("height", [0.0, -0.0, 250.0])
@pytest.mark.parametrize("hybrid_opt", [0, 2])
def test_the_base_state_over_level_ground_is_one_column(height, hybrid_opt):
    """A tile buffer's own base state: 49 levels of every cell were worked out in NumPy to be one column each."""
    from gpuwm.core import grid
    from gpuwm.verify.cases.wk82 import wk82_sounding

    for shape in ((1, 7), (23, 31), (70, 66)):
        (one, told), (every, column) = (
            (coord, grid.make_base_state(coord, lambda z: wk82_sounding(z)[0], 1.0e5, 20000.0, terrain_z=ground))
            for coord, ground in ((grid.make_vertical_coord(49, hybrid_opt=hybrid_opt, etac=0.2), ground)
                                  for ground in (np.full(shape, height), np.broadcast_to(np.float64(height), shape))))
        assert one.p_top == every.p_top and np.array_equal(one.c2f, every.c2f)
        assert told.p_top == column.p_top
        for name in ("mub", "pb", "alb", "thb", "phb", "terrain_z"):
            a, b = getattr(told, name), getattr(column, name)
            assert a.shape == b.shape and a.dtype == b.dtype and b.flags.c_contiguous and b.flags.writeable
            assert np.array_equal(a.view(np.uint64), b.view(np.uint64)), name


def test_the_lake_cells_of_a_padded_store():
    from gpuwm.core.lake import lake_cells
    from gpuwm.ingest.host_arrays import cells_that_hold

    rng = np.random.default_rng(6)
    for dtype in (np.float32, np.float64, np.int32):
        whole = np.ones((29, 64), dtype)                  # what lies between two rows is a lake cell to whoever reads it
        whole[:, :37] = rng.random((29, 37)) < 0.3
        for spec in _windows(True):
            window = np.zeros((spec.cny, spec.cnx), dtype)
            for part in spec.gather("mass"):
                part.copy_to_tile(whole[:, :37], window)
            assert np.array_equal(lake_cells({"fields/lakemask": whole[:, :37]}, spec), np.flatnonzero(window.reshape(-1) == 1))
    assert not cells_that_hold(np.ones((4, 4), np.float32), 1.0, [], (3, 3)).size
    with pytest.raises(RuntimeError, match="gpuwm_cells_that_hold failed"):
        cells_that_hold(np.ones((4, 4), np.float32), 1.0, [(2, 0, 0, 0, 3, 3)], (3, 3))


def test_a_prepared_start_goes_into_a_padded_store_without_numpy(monkeypatch):
    """The rows of a prepared start are laid into the store, and compared on a shared face, by the library."""
    from gpuwm.core import health
    from gpuwm.ingest import host_arrays, prepared_store

    rng = np.random.default_rng(8)
    monkeypatch.setattr(np, "copyto", lambda *a, **k: pytest.fail("NumPy copied a field"))
    for shape in ((5, 30, 41), (30, 41), (70, 60, 90)):
        for dtype in (np.float32, np.float64, np.int32, np.bool_):
            source, whole = (rng.random(shape) * 9).astype(dtype), np.full((*shape[:-1], shape[-1] + 7), 1, dtype)
            want = whole.copy()
            want[..., 2:, :shape[-1]] = source[..., 2:, :]
            assert host_arrays.put(whole[..., 2:, :shape[-1]], source[..., 2:, :]) is not None
            assert np.array_equal(whole, want)
    closed = np.zeros((4, 9), np.float32)[:, :5]
    closed.flags.writeable = False
    monkeypatch.undo()
    with pytest.raises(ValueError, match="read-only"):
        host_arrays.put(closed, np.ones((4, 5), np.float32))
    for dtype in (np.float32, np.float64, np.int32):
        for levels in ((), (6,)):
            store = np.zeros((*levels, 21, 48), dtype)[..., :40]
            store[...] = rng.integers(0, 3, store.shape)
            slab = store[..., 10:21, :].copy()
            assert prepared_store._seam_disagreement(store, slab, 10, 10) == 0
            slab[..., 0, 3:9] += 1
            assert prepared_store._seam_disagreement(store, slab, 10, 10) == 6 * int(np.prod(levels, dtype=int))
    store, slab = np.zeros((3, 21, 48), np.float32)[..., :40], np.zeros((3, 11, 40), np.float32)
    slab[1, 0, 4], store[2, 10, 5], slab[2, 0, 5] = -0.0, np.nan, np.nan       # judged by their bits
    assert prepared_store._seam_disagreement(store, slab, 10, 10) == 1
    base = SimpleNamespace(thb=rng.random((4, 9, 11)) * 300, mub=rng.random((9, 11)) * 9e4)
    told = health.prepared_store_health_auxiliaries(SimpleNamespace(base=base), SimpleNamespace(ny=9, nx=11))
    assert told["thp"].dtype == told["mup"].dtype == np.float32
    assert np.array_equal(told["thp"], base.thb.astype(np.float32)) and np.array_equal(told["mup"], base.mub.astype(np.float32))
