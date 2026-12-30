"""Admission and bitwise gates for host-retained CUDA preparation."""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu
from gpuwm.ingest import preprocess_backend as backend
from gpuwm.ingest.bounded_cuda import BoundedCudaPreprocessBackend
from gpuwm.ingest.preparation_price import price_preparation, SourceInventory


def test_own_grid_admission_uses_chunks_on_32_gib(monkeypatch):
    monkeypatch.setattr("gpuwm.ingest.preparation_workers.host_available_bytes", lambda: 128 * 1024**3)
    monkeypatch.setattr("gpuwm.ingest.boundary_stream.process_memory_bytes", lambda: (3 * 1024**3, 5 * 1024**3))
    from gpuwm.config import RunConfig
    cfg = RunConfig(nx=1797, ny=1057, nz=50, dx=3000, dy=3000,
                    dt=10, run_seconds=60, ztop=20000, moist=True,
                    terrain_opt=1, mp_physics=8)
    inventory = SourceInventory(levels=39, level_fields=11, surface_planes=29,
                                source_points=1799 * 1059, device_real_columns=True)
    price = price_preparation("mapped", [cfg], inventory, platform="linux")
    assert price.need_bytes > 32 * 1024**3
    original = backend.CudaPreprocessBackend(host_workers=1)
    original.selection = {"requested": "auto"}
    chosen = backend.admit_preparation(original, price,
        probe={"free_bytes": 31 * 1024**3, "total_bytes": 32 * 1024**3})
    assert isinstance(chosen, BoundedCudaPreprocessBackend)
    assert chosen.array_module is np
    assert chosen.selection["device_fit"]["fits"]
    assert chosen.selection["device_fit"]["need_bytes"] < 2 * 1024**3
    assert chosen.selection["device_fit"]["unchunked_need_bytes"] == price.need_bytes
    assert chosen.selection["host_fit"]["fits"]
    assert chosen.selection["host_fit"]["producer_rss_bytes"] == 3 * 1024**3
    assert chosen.selection["host_fit"]["producer_peak_bytes"] == (
        3 * 1024**3 + chosen.selection["host_fit"]["need_bytes"])
    from types import SimpleNamespace
    from gpuwm.ingest.preparation_price import price_preparation_floor
    floor = price_preparation_floor("mapped", SimpleNamespace(domains=[SimpleNamespace(run=cfg)]))
    before_decode = backend.admit_preparation(original, floor,
        probe={"free_bytes": 31 * 1024**3, "total_bytes": 32 * 1024**3})
    monkeypatch.setattr("gpuwm.ingest.boundary_stream.process_memory_bytes", lambda: (7 * 1024**3, 9 * 1024**3))
    binding = backend.admit_preparation(before_decode, price,
        probe={"free_bytes": 31 * 1024**3, "total_bytes": 32 * 1024**3})
    assert binding.selection["host_fit"]["producer_rss_bytes"] == 7 * 1024**3
    monkeypatch.setattr("gpuwm.ingest.boundary_stream.process_memory_bytes", lambda: (13 * 1024**3, 15 * 1024**3))
    binding = backend.admit_preparation(binding, price,
        probe={"free_bytes": 31 * 1024**3, "total_bytes": 32 * 1024**3})
    assert binding.selection["host_fit"]["producer_rss_bytes"] == 7 * 1024**3
    monkeypatch.setattr("gpuwm.ingest.preparation_workers.host_available_bytes", lambda: 8 * 1024**3)
    from gpuwm.ingest.memory_refusal import InitializationMemoryRefused
    with pytest.raises(InitializationMemoryRefused, match="exhaust host memory"):
        backend.admit_preparation(original, price,
            probe={"free_bytes": 31 * 1024**3, "total_bytes": 32 * 1024**3})


def test_a_build_that_fits_the_card_stays_on_the_card_when_the_host_cannot_retain_it(
        monkeypatch, capsys):
    """THE BREAKAGE: 2.8.5 staging refused single-card runs 2.8.4 prepared.

    Every mapped CUDA preparation above the 1 GiB pool took the
    host-retained bounded path, which needs the whole array envelope in
    host RAM and refused when the host had less, although the whole build
    fit the card and the full-device preparation retains nothing on the
    host.  The case is the one the 2.8.5 review reproduced: 700x600x50,
    priced near 14.3 GiB, 22 GiB free on the card, 6 GiB of host RAM.
    """
    from types import SimpleNamespace
    from gpuwm.config import RunConfig
    from gpuwm.ingest.memory_refusal import InitializationMemoryRefused
    from gpuwm.ingest.preparation_price import price_preparation_floor

    gib = 1024**3
    monkeypatch.setattr("gpuwm.ingest.preparation_workers.host_available_bytes", lambda: 6 * gib)
    monkeypatch.setattr("gpuwm.ingest.boundary_stream.process_memory_bytes", lambda: (3 * gib, 5 * gib))
    cfg = RunConfig(nx=700, ny=600, nz=50, dx=3000, dy=3000,
                    dt=10, run_seconds=60, ztop=20000, moist=True,
                    terrain_opt=1, mp_physics=8)
    inventory = SourceInventory(levels=39, level_fields=11, surface_planes=29,
                                source_points=702 * 602, device_real_columns=True)
    price = price_preparation("mapped", [cfg], inventory, platform="linux")
    card = {"free_bytes": 22 * gib, "total_bytes": 24 * gib}
    # The whole build fits the card; the host cannot retain its envelope.
    assert 6 * gib < price.need_bytes - price.terms["cuda_context"]
    assert price.need_bytes < card["free_bytes"]

    def named(requested):
        original = backend.CudaPreprocessBackend(host_workers=1)
        original.selection = {"requested": requested}
        return original

    for requested in ("cuda", "auto"):
        chosen = backend.admit_preparation(named(requested), price, probe=card)
        # The full-device backend 2.8.4 admitted, with its whole price.
        assert type(chosen) is backend.CudaPreprocessBackend
        assert chosen.selection["requested"] == requested
        assert chosen.selection["device_fit"]["fits"] is True
        assert chosen.selection["device_fit"]["need_bytes"] == price.need_bytes
        # No bounded contract is published for a chained forecast to read.
        assert "chunking" not in chosen.selection
        host_fit = chosen.selection["host_fit"]
        assert host_fit["fits"] is False
        assert host_fit["available_bytes"] == 6 * gib
        assert host_fit["route"].startswith("full-device preparation")
    assert capsys.readouterr().err.count("preparing on the card") == 2

    # The mapped door's own order: the floor is admitted before the decode
    # (bounded, while the host still holds that envelope), and the decoded
    # price after it.  Nothing was built on the floor's contract, so the
    # decoded build still takes the card.
    floor = price_preparation_floor(
        "mapped", SimpleNamespace(domains=[SimpleNamespace(run=cfg)]))
    monkeypatch.setattr("gpuwm.ingest.preparation_workers.host_available_bytes", lambda: 128 * gib)
    before_decode = backend.admit_preparation(named("cuda"), floor, probe=card)
    assert isinstance(before_decode, BoundedCudaPreprocessBackend)
    assert before_decode.selection["host_fit"]["price_is_floor"] is True
    monkeypatch.setattr("gpuwm.ingest.preparation_workers.host_available_bytes", lambda: 6 * gib)
    after_decode = backend.admit_preparation(before_decode, price, probe=card)
    assert type(after_decode) is backend.CudaPreprocessBackend
    assert after_decode.host_workers == 1
    assert "chunking" not in after_decode.selection
    assert after_decode.selection["device_fit"]["need_bytes"] == price.need_bytes
    # A second admission of the same decision says its line once.
    capsys.readouterr()
    again = backend.admit_preparation(after_decode, price, probe=card)
    assert type(again) is backend.CudaPreprocessBackend
    assert "preparing on the card" not in capsys.readouterr().err

    # The two refusals that stand, each naming its breakage.  Neither the
    # card nor the host holds the build:
    with pytest.raises(InitializationMemoryRefused, match="exhaust host memory"):
        backend.admit_preparation(
            named("cuda"), price,
            probe={"free_bytes": 12 * gib, "total_bytes": 24 * gib})
    # and a bounded backend already admitted on a decoded price, whose one
    # batch a chained forecast may have reserved the card against:
    monkeypatch.setattr("gpuwm.ingest.preparation_workers.host_available_bytes", lambda: 128 * gib)
    bounded = backend.admit_preparation(named("cuda"), price, probe=card)
    assert isinstance(bounded, BoundedCudaPreprocessBackend)
    assert bounded.selection["host_fit"]["price_is_floor"] is False
    monkeypatch.setattr("gpuwm.ingest.preparation_workers.host_available_bytes", lambda: 6 * gib)
    with pytest.raises(InitializationMemoryRefused, match="exhaust host memory"):
        backend.admit_preparation(bounded, price, probe=card)


def _equal(left, right):
    left = left.get() if hasattr(left, "get") else left
    right = right.get() if hasattr(right, "get") else right
    assert left.shape == right.shape
    assert left.dtype == right.dtype
    assert left.tobytes() == right.tobytes()


def test_a_start_built_on_the_host_gives_its_geopotential_in_binary64():
    """The blend of two starts takes its heights from this array; the state's own words are binary32 on every route."""
    from test_real_init import _analyzed_hrrr_real_init
    result, _ = _analyzed_hrrr_real_init(8, shape=(11, 13), terrain_m=100.0)
    assert result.total_geopotential.dtype == np.float64
    assert np.array_equal(result.total_geopotential, np.asarray(result.state.phb + result.state.php, dtype=np.float64))


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("cells", [23, 192, 4096])
def test_bounded_real_state_and_boundaries_are_bit_identical(cells):
    from test_real_init import _analyzed_hrrr_real_init
    from gpuwm.ingest.lateral_bc import StateBoundaryFrames
    ordinary = backend.CudaPreprocessBackend(host_workers=1)
    bounded = BoundedCudaPreprocessBackend(device_budget_bytes=1024**3, host_workers=1)
    bounded.chunk_cells = cells
    frames = []
    reference_results = None
    for engine in (ordinary, bounded):
        result_states = []
        boundary = StateBoundaryFrames(spec_bdy_width=3, spec_zone=1, relax_zone=2)
        for index in range(2):
            result, cfg = _analyzed_hrrr_real_init(
                8, shape=(11, 13), terrain_m=100.0 + index,
                preprocess_backend=engine, state_backend="preprocess")
            if reference_results is not None:
                expected = reference_results[index]
                for name, value in vars(expected.state).items():
                    if hasattr(value, "shape") and hasattr(value, "dtype"):
                        _equal(value, getattr(result.state, name))
                for name in ("surface_pressure", "surface_qv", "dry_mass", "dry_pressure",
                             "total_pressure", "total_geopotential", "total_specific_volume",
                             "integrated_moisture_pressure"):
                    _equal(getattr(expected, name), getattr(result, name))
                assert expected.hydrometeor_initialization == result.hydrometeor_initialization
                assert expected.surface_moisture_floor == result.surface_moisture_floor
            result_states.append(result)
            boundary.add_state(result.state, index=index)
        if reference_results is None:
            reference_results = result_states
        frames.append(boundary._frames)
    for index in frames[0]:
        for side in frames[0][index]:
            for field in frames[0][index][side]:
                _equal(frames[0][index][side][field], frames[1][index][side][field])


def _start_from_pressure_levels(engine, *, use_sh_qv, seed=5, shape=(37, 41)):
    """A start with weather in it: warm and cold ground, our ground above and below the source's, night and day."""
    from datetime import datetime
    from gpuwm.config import RunConfig
    from gpuwm.core.grid import make_vertical_coord
    from gpuwm.ingest.horiz import HorizontalSnapshot
    from gpuwm.ingest.real import initialize_real
    rng, (ny, nx), nz = np.random.default_rng(seed), shape, 12
    levels = np.array([100.0, 200.0, 300.0, 500.0, 700.0, 850.0, 925.0, 1000.0])
    pressure = np.broadcast_to(levels[:, None, None] * 100.0, (levels.size, ny, nx))
    flat = lambda low, high, shape=(ny, nx): rng.uniform(low, high, shape).astype(np.float32)
    warm = flat(-12.0, 12.0)
    source_ground = flat(0.0, 900.0).astype(np.float64)
    fields = {
        "PRES": pressure, "TT": 215.0 + 75.0 * (pressure / 1.0e5) ** 0.22 + warm + flat(-2.0, 2.0, pressure.shape),
        "SPFH": 0.012 * (pressure / 1.0e5) ** 3 * flat(0.3, 1.0, pressure.shape),
        "GHT": -7900.0 * np.log(pressure / 1.013e5), "UU": flat(-25.0, 25.0, (levels.size, ny, nx + 1)),
        "VV": flat(-25.0, 25.0, (levels.size, ny + 1, nx)), "PSFC": 1.013e5 * np.exp(-source_ground / 7900.0),
        "T2": 288.0 + warm + flat(-8.0, 8.0), "Q2": flat(0.001, 0.010), "SKINTEMP": 287.0 + warm + flat(-9.0, 9.0),
        "U10": flat(-9.0, 9.0, (ny, nx + 1)), "V10": flat(-9.0, 9.0, (ny + 1, nx)),
        **{name: flat(0.0, 1.0e-4, pressure.shape) for name in ("QC", "QR", "QI", "QS", "QG")}}
    snapshot = HorizontalSnapshot(
        valid_time=datetime(2026, 7, 20, 6), levels_hpa=levels, horizontal_operators=None,
        fields={name: np.ascontiguousarray(value, dtype=np.float32) for name, value in fields.items()})
    cfg = RunConfig(nx=nx, ny=ny, nz=nz, dx=12000.0, dy=12000.0, ztop=18000.0, dt=30.0, run_seconds=60.0,
                    hybrid_opt=2, etac=0.2, moist=True, terrain_opt=1, mp_physics=8)
    return initialize_real(
        snapshot, cfg, make_vertical_coord(nz, hybrid_opt=2, etac=0.2, eta_levels=np.linspace(1.0, 0.0, nz + 1) ** 1.3),
        np.maximum(source_ground + flat(-300.0, 300.0), 0.0), source_orography=source_ground, p_top=10000.0,
        use_sh_qv=use_sh_qv, preprocess_backend=engine, state_backend="preprocess",
        landmask=np.ones((ny, nx), dtype=np.float32))


def _whole_and_batches(cells):
    bounded = BoundedCudaPreprocessBackend(device_budget_bytes=1024**3, host_workers=1)
    bounded.chunk_cells = cells
    return backend.CudaPreprocessBackend(host_workers=1), bounded


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("use_sh_qv", [False, True])
@pytest.mark.parametrize("cells", [331, 10**6])
def test_the_air_at_the_ground_has_the_card_s_last_digits_in_batches(cells, use_sh_qv, monkeypatch):
    """The steps near the ground (a logarithm, a power, an exponential) ran on the processor in batches and on the card in one
    piece: the 2 m temperature of an ERA5 start on 500 x 500 points differed in its last digits."""
    import gpuwm.numerics as numerics
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    whole, batched = (_start_from_pressure_levels(engine, use_sh_qv=use_sh_qv) for engine in _whole_and_batches(cells))
    assert whole.surface_temperature is not None
    _equal(whole.surface_temperature, batched.surface_temperature)
    for name, value in vars(whole.state).items():
        if hasattr(value, "shape") and hasattr(value, "dtype"):
            _equal(value, getattr(batched.state, name))


@requires_gpu
@pytest.mark.gpu
def test_no_formula_at_the_ground_is_worked_out_on_the_processor_in_batches(monkeypatch):
    """Every one of them is watched during two whole starts whose arrays lie in main memory."""
    import gpuwm.numerics as numerics
    from gpuwm.ingest import host_arrays, real
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    where = {}

    def watch(module, name):
        own = getattr(module, name)

        def watched(*arrays, xp=np, **options):
            where.setdefault(name, set()).add(xp.__name__)
            return own(*arrays, xp=xp, **options)
        monkeypatch.setattr(module, name, watched)

    def on_the_processor(name, *_, **__):
        raise AssertionError(f"worked out on the processor: {name}")

    formulas = ("two_metre_temperature_on_our_ground", "inversion_above_the_ground", "ground_values_under_mixed_air",
                "_humidity_of_changed_ground", "temperature_under_an_inversion", "_humidity_with_the_same_vapour",
                "wind_above_ten_metres")
    monkeypatch.setattr(host_arrays, "near_ground", on_the_processor)
    monkeypatch.setattr(host_arrays, "keep_vapour", lambda *_, **__: on_the_processor("keep_vapour"))
    for name in formulas:
        watch(real, name)
    watch(real, "place_column_cloud")
    for use_sh_qv in (False, True):
        _start_from_pressure_levels(_whole_and_batches(331)[1], use_sh_qv=use_sh_qv)
    assert where == {name: {"cupy"} for name in (*formulas, "place_column_cloud")}


def _near_the_ground(rng, shape):
    """Columns of all kinds: warm and cold ground, source and target grounds above and below each other."""
    levels, ny, nx = shape
    flat = lambda low, high: rng.uniform(low, high, (ny, nx))
    ground = flat(6.5e4, 1.02e5)
    pressure = ground * np.linspace(0.985, 0.2, levels)[:, None, None] * rng.uniform(0.99, 1.0, (1, ny, nx))
    temperature = flat(255.0, 305.0) * (pressure / ground) ** 0.19
    target = ground * np.linspace(0.998, 0.3, 3 * levels)[:, None, None]
    return SimpleNamespace(
        two_metre=flat(250.0, 310.0), skin=flat(245.0, 315.0), surface=ground, ours=ground * flat(0.9, 1.08),
        temperature=temperature, pressure=pressure, target=target, qv=flat(1.0e-4, 0.02), first_qv=flat(1.0e-4, 0.02),
        inversion=flat(0.0, 1.0), column=rng.uniform(240.0, 310.0, target.shape), humidity=flat(1.0, 100.0),
        wind=rng.uniform(-30.0, 30.0, target.shape).astype(np.float32), ten_metre=flat(-15.0, 15.0).astype(np.float32),
        first_wind=flat(-30.0, 30.0).astype(np.float32))


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("cells", [200, 5000, 10**6])
def test_each_formula_at_the_ground_gives_one_answer_whole_and_in_batches(cells):
    import cupy as cp
    from gpuwm.ingest import real
    a = _near_the_ground(np.random.default_rng(7), (9, 61, 67))
    bounded = BoundedCudaPreprocessBackend(device_budget_bytes=1024**3, host_workers=1)
    bounded.chunk_cells = cells
    first = (a.temperature[0], a.pressure[0])
    under = lambda: real.temperature_under_an_inversion(
        a.column, a.two_metre, a.skin, *first, a.surface, a.target, a.inversion)
    for formula, arrays in (
            (real.two_metre_temperature_on_our_ground, (a.two_metre, a.temperature, a.pressure, a.surface, a.ours)),
            (real.inversion_above_the_ground, (a.two_metre, first[0], a.surface, first[1])),
            (real.ground_values_under_mixed_air, (a.two_metre, a.qv, a.surface, first[0], a.first_qv, first[1])),
            (real._humidity_of_changed_ground, (a.humidity, a.qv, a.first_qv, a.two_metre, a.skin)),
            (real.temperature_under_an_inversion,
             (a.column, a.two_metre, a.skin, *first, a.surface, a.target, a.inversion)),
            (real._humidity_with_the_same_vapour, (a.column, under(), 0.3 * a.column)),
            (real.wind_above_ten_metres,
             (a.wind, a.ten_metre, a.first_wind, first[1], a.surface, a.target, a.inversion))):
        whole = formula(*(cp.asarray(value) for value in arrays), xp=cp)
        batched = bounded.real_ops.on_card(formula, *arrays)
        for one, other in zip(whole if isinstance(whole, tuple) else (whole,),
                              batched if isinstance(batched, tuple) else (batched,)):
            assert isinstance(other, np.ndarray)
            _equal(one, other)


@requires_gpu
@pytest.mark.gpu
def test_cloud_known_by_column_is_placed_on_the_card_in_batches_too():
    import cupy as cp
    from gpuwm.ingest.source_cloud import place_column_cloud
    rng = np.random.default_rng(11)
    ny, nx, nz = 23, 31, 20
    faces = np.linspace(1.0, 0.0, nz + 1)
    coord = SimpleNamespace(c1h=np.ones(nz), c2h=np.zeros(nz), dnw=np.diff(faces))
    pressure = 9.5e4 * (0.5 * (faces[1:] + faces[:-1]))[:, None, None] + rng.uniform(4.0e3, 6.0e3, (1, ny, nx))
    temperature = 295.0 * (pressure / 1.0e5) ** 0.19 + rng.uniform(-3.0, 3.0, pressure.shape)
    fields = {"TQC": rng.uniform(0.0, 0.4, (ny, nx)), "TQI": rng.uniform(0.0, 0.2, (ny, nx)),
              "CLDT": rng.uniform(0.0, 1.0, (ny, nx)), "TQR": rng.uniform(0.0, 0.3, (ny, nx)),
              "TQS": rng.uniform(0.0, 0.3, (ny, nx))}
    bounded = BoundedCudaPreprocessBackend(device_budget_bytes=1024**3, host_workers=1)
    bounded.chunk_cells = 4 * nz * nx
    same = dict(temperature=temperature, pressure=pressure, qv=0.6 * 0.01 * (pressure / 1.0e5) ** 3,
                dry_mass=np.full((ny, nx), 9.5e4), coord=coord)
    whole = place_column_cloud(fields, **same, xp=cp)
    batched = place_column_cloud(fields, **same, **bounded.real_ops.on_card_by_itself())
    assert whole[0].keys() == batched[0].keys() and sum(float(v.sum()) for v in whole[0].values()) > 0.0
    for name, value in whole[0].items():
        _equal(value, batched[0][name])
    _equal(whole[1], batched[1])
    assert whole[2] == batched[2]


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("method", ["nearest", "bilinear", "parabolic"])
def test_bounded_horizontal_level_and_row_batches(method):
    rng = np.random.default_rng(284)
    lat, lon = np.arange(17, dtype=np.float64), np.arange(19, dtype=np.float64)
    ty, tx = np.meshgrid(np.linspace(0, 16, 23), np.linspace(0, 18, 21), indexing="ij")
    fields = rng.normal(size=(7, 17, 19)).astype(np.float32)
    fields.flat[:4] = [0.0, -0.0, np.nextafter(np.float32(0), np.float32(1)),
                       np.nextafter(np.float32(0), np.float32(-1))]
    full = backend.CudaPreprocessBackend().regular_plan(lat, lon, ty, tx)
    bounded = BoundedCudaPreprocessBackend(device_budget_bytes=1024**3)
    bounded.chunk_cells = 53
    small = bounded.regular_plan(lat, lon, ty, tx)
    _equal(full.apply(fields, method=method, source_support=True),
           small.apply(fields, method=method, source_support=True))


@requires_gpu
@pytest.mark.gpu
def test_bounded_stagger_retains_neighbor_rows_and_special_words():
    from gpuwm.ingest import real_device
    rng = np.random.default_rng(285)
    words = rng.integers(0, 2**64 - 1, (3, 7, 11), dtype=np.uint64)
    words.flat[:8] = [0, 0x8000000000000000, 1, 0x8000000000000001,
                     0x7ff8000000001234, 0xfff8000000005678,
                     0x7ff0000000000000, 0xfff0000000000000]
    pressure = words.view(np.float64)
    bounded = BoundedCudaPreprocessBackend(device_budget_bytes=1024**3)
    bounded.chunk_cells = 40
    for name in ("_pressure_at_u", "_pressure_at_v"):
        _equal(getattr(real_device, name)(pressure), getattr(bounded.real_ops, name)(pressure))


@requires_gpu
@pytest.mark.gpu
def test_bounded_rh_initialization_retains_ordinary_cuda_bits():
    from test_real_init import _synthetic_horizontal_snapshot
    from gpuwm.config import RunConfig
    from gpuwm.core.grid import make_vertical_coord
    from gpuwm.ingest.real import initialize_real
    cfg = RunConfig(nx=13, ny=12, nz=7, dx=12000, dy=12000, ztop=16000,
                    dt=30, run_seconds=60, moist=True, terrain_opt=1,
                    hybrid_opt=2, etac=0.2, base_temp=290.0, mp_physics=8)
    source = _synthetic_horizontal_snapshot(np, cfg.ny, cfg.nx)
    terrain = np.zeros((cfg.ny, cfg.nx))
    ordinary = backend.CudaPreprocessBackend(host_workers=1)
    bounded = BoundedCudaPreprocessBackend(device_budget_bytes=1024**3, host_workers=1)
    bounded.chunk_cells = 23
    results = [initialize_real(source, cfg, make_vertical_coord(cfg.nz, hybrid_opt=2,
                    etac=0.2, eta_levels=np.linspace(1.0, 0.0, cfg.nz + 1)), terrain,
                    source_orography=terrain, p_top=10000, preprocess_backend=engine,
                    state_backend="preprocess") for engine in (ordinary, bounded)]
    for name, value in vars(results[0].state).items():
        if hasattr(value, "shape") and hasattr(value, "dtype"):
            _equal(value, getattr(results[1].state, name))


@requires_gpu
@pytest.mark.gpu
def test_bounded_wind_rotation_broadcasts_in_batches():
    rng = np.random.default_rng(286)
    u, v = (rng.normal(size=(7, 5, 11)).astype(np.float32) for _ in range(2))
    angle = rng.uniform(-1.0, 1.0, size=(5, 11))
    sine, cosine = np.sin(angle), np.cos(angle)
    ordinary = backend.CudaPreprocessBackend()
    bounded = BoundedCudaPreprocessBackend(device_budget_bytes=1024**3)
    bounded.chunk_cells = 23
    for expected, actual in zip(ordinary.rotate_earth_to_grid(u, v, sine, cosine),
                                bounded.rotate_earth_to_grid(u, v, sine, cosine)):
        _equal(expected, actual)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("layered", [False, True])
def test_host_retained_aerosol_closure_never_uploads_a_whole_field(monkeypatch, layered):
    import cupy as cp
    from types import SimpleNamespace
    from gpuwm.ingest.closure_device import thompson_cold_start_moment_closure
    shape = (3, 11, 13)
    rng = np.random.default_rng(287)
    fields = {name: rng.uniform(0, 0.001, shape).astype(np.float32)
              for name in ("qc", "qr", "qi")}
    fields.update({name: np.zeros(shape, np.float32) for name in ("nc", "nr", "ni")})
    source = SimpleNamespace(**{name: cp.asarray(value) for name, value in fields.items()})
    target = SimpleNamespace(**{name: value.copy() for name, value in fields.items()})
    cfg = SimpleNamespace(mp_physics=28)
    alt = rng.uniform(0.5, 2.0, shape).astype(np.float32)
    aerosol = rng.uniform(0, 1e8, shape if layered else shape[-2:]).astype(np.float32)
    aerosol.flat[::3] = 0
    land = rng.integers(0, 2, shape[-2:]).astype(np.float32)
    temperature = rng.uniform(230, 300, shape).astype(np.float32)
    expected = thompson_cold_start_moment_closure(source, cp, cfg, alt,
        aerosol_number=aerosol, landmask=land, temperature=temperature)
    upload = cp.asarray
    def bounded_upload(value, *args, **kwargs):
        if isinstance(value, np.ndarray):
            assert value.shape != shape, "uploaded a whole host field"
        return upload(value, *args, **kwargs)
    monkeypatch.setattr(cp, "asarray", bounded_upload)
    actual = thompson_cold_start_moment_closure(target, np, cfg, alt,
        aerosol_number=aerosol, landmask=land, temperature=temperature, chunk_cells=23)
    assert expected == actual
    for name in ("nc", "nr", "ni"):
        _equal(getattr(source, name), getattr(target, name))


@requires_gpu
@pytest.mark.gpu
def test_temperature_gather_accepts_strided_host_arrays_without_flattening():
    import cupy as cp
    from gpuwm.ingest.closure_device import make_temperature_provider
    from gpuwm.ingest.real import _temperature_from_potential_temperature
    class GatherOnly(np.ndarray):
        def ravel(self, *args, **kwargs):
            raise AssertionError("flattened a whole strided host field")
    rng = np.random.default_rng(288)
    theta = rng.uniform(250, 350, (3, 5, 7)).transpose(1, 2, 0)
    pressure = np.broadcast_to(np.array([90000.0, 50000.0, 10000.0]), theta.shape)
    expected = _temperature_from_potential_temperature(theta, pressure).astype(np.float32)
    indices = np.array([0, 1, 6, 29, 55, theta.size - 1])
    provider = make_temperature_provider(theta.view(GatherOnly), pressure.view(GatherOnly))
    _equal(expected.flat[indices], provider(cp.asarray(indices)))


# ------------------------------------------------- a block of rows that stays on the card for the whole column setup

def _rows_on_card(rows, ny):
    """The batches backend of an admission whose budget holds ``rows`` rows of a domain of ``ny``."""
    bounded = BoundedCudaPreprocessBackend(device_budget_bytes=1024**3, host_workers=1)
    bounded.selection = {"device_fit": {"unchunked_need_bytes": 1024**3 * ny // (rows + 1), "terms": {"cuda_context": 0}}}
    return bounded


def _watch_blocks(monkeypatch):
    from gpuwm.ingest import bounded_cuda
    blocks, names = [], bounded_cuda.RowsOnCard.names
    monkeypatch.setattr(bounded_cuda.RowsOnCard, "names", lambda self: blocks.append(self.rows) or names(self))
    return blocks


def _equal_starts(whole, batched):
    for name, value in vars(whole.state).items():
        if hasattr(value, "shape") and hasattr(value, "dtype"):
            _equal(value, getattr(batched.state, name))
    for name in ("surface_pressure", "surface_qv", "dry_mass", "dry_pressure", "total_pressure", "total_geopotential",
                 "total_specific_volume", "integrated_moisture_pressure"):
        _equal(getattr(whole, name), getattr(batched, name))
    assert whole.hydrometeor_initialization == batched.hydrometeor_initialization
    assert whole.surface_moisture_floor == batched.surface_moisture_floor


def test_the_block_takes_its_share_of_the_admitted_budget():
    from gpuwm.ingest.bounded_cuda import RowsOnCard
    assert RowsOnCard.for_domain(_rows_on_card(19, 37), 37).rows == 19
    assert RowsOnCard.for_domain(_rows_on_card(60, 37), 37).rows == 37
    assert RowsOnCard.for_domain(_rows_on_card(5, 37), 37) is None         # too few: formula by formula
    unpriced = BoundedCudaPreprocessBackend(device_budget_bytes=1024**3, host_workers=1)
    assert RowsOnCard.for_domain(unpriced, 37) is None


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("use_sh_qv", [False, True])
@pytest.mark.parametrize("rows, blocks", [(8, 5), (19, 2), (37, 1)])
def test_rows_that_stay_on_the_card_give_the_whole_start(rows, blocks, use_sh_qv, monkeypatch):
    """Each formula made its own way to the card and back: 500 x 500 points took 78 s in batches and 42 in one piece."""
    import gpuwm.numerics as numerics
    from gpuwm.ingest.bounded_cuda import BoundedRealOperations
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    whole = _start_from_pressure_levels(backend.CudaPreprocessBackend(host_workers=1), use_sh_qv=use_sh_qv)
    seen = _watch_blocks(monkeypatch)

    def alone(*_args, **_options):
        raise AssertionError("a formula of the column setup went to the card on its own")
    for name in ("_column_call", "_integrate_moisture", "dry_pressure_ladder", "_stagger", "on_card"):
        monkeypatch.setattr(BoundedRealOperations, name, alone)
    batched = _start_from_pressure_levels(_rows_on_card(rows, 37), use_sh_qv=use_sh_qv)
    assert len(seen) == blocks
    _equal(whole.surface_temperature, batched.surface_temperature)
    _equal_starts(whole, batched)


@requires_gpu
@pytest.mark.gpu
def test_rows_that_stay_on_the_card_give_the_whole_start_of_model_level_files(monkeypatch):
    from test_real_init import _analyzed_hrrr_real_init
    seen = _watch_blocks(monkeypatch)
    whole, batched = (_analyzed_hrrr_real_init(8, shape=(11, 13), terrain_m=100.0, preprocess_backend=engine,
                                               state_backend="preprocess")[0]
                      for engine in (backend.CudaPreprocessBackend(host_workers=1), _rows_on_card(8, 11)))
    assert len(seen) == 2
    _equal_starts(whole, batched)


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("negative", [False, True])
def test_the_floor_s_numbers_are_the_same_from_the_card(negative):
    import cupy as cp
    from gpuwm.ingest.bounded_cuda import RowsOnCard
    from gpuwm.ingest.real import _sh_vertical_undershoot_stats
    rng = np.random.default_rng(3)
    qv = rng.uniform(1.0e-6, 0.01, (9, 17, 13))
    if negative:
        qv[2, 5, 4] = qv[6, 5, 4] = qv[7, 1, 1] = -3.0e-5                  # the first of equal ones is named
        qv[3, 9, 9] = -1.0e-6
    pressure = np.linspace(9.0e4, 2.0e3, 9)[:, None, None] + rng.uniform(0.0, 10.0, qv.shape)
    rows = slice(1, None)
    assert (RowsOnCard.undershoot_stats(cp.asarray(qv)[:, rows], cp.asarray(pressure)[:, rows], row_offset=40)
            == _sh_vertical_undershoot_stats(qv[:, rows], pressure[:, rows], row_offset=40))


@requires_gpu
@pytest.mark.gpu
def test_a_refused_column_is_named_by_its_row_in_the_whole_grid(monkeypatch):
    from gpuwm.ingest import real_device
    integrate = real_device._integrate_moisture

    def no_level(qv, pressure, temperature, height, psfc, *rest, **options):
        return integrate(qv, pressure, temperature, height, psfc * 1.0e-6, *rest, **options)
    monkeypatch.setattr(real_device, "_integrate_moisture", no_level)
    from gpuwm.ingest import real
    host = real._integrate_moisture
    monkeypatch.setattr(real, "_integrate_moisture",
                        lambda q, p, t, z, ps, *rest, **options: host(q, p, t, z, ps * 1.0e-6, *rest, **options))
    with pytest.raises(ValueError, match=r"column \(0, 0\)"):
        _start_from_pressure_levels(_rows_on_card(19, 37), use_sh_qv=False)
