"""Opt-in and shared-memory bounds for the deep LES fallout route."""
from hashlib import sha256
import re
import sys
from types import SimpleNamespace

import pytest
from gpuwm.core import nssl2_fast


def _case(**changes):
    values = dict(radt=.2, diff_6th_opt=2, diff_6th_factor=.12, open_x=False, open_y=False,
                  tke_budget=0, mix_full_fields=False, moist=True, moist_cq=True, chem_sets="",
                  tracer_opt=0, dfi_opt=0, nssl_icdx=6, nssl_icdxhl=6, nx=450, ny=450, nz=80, grid_id=3, km_opt=3, mp_physics=18,
                  dt=0.4, dx=100., dy=100., time_step_sound=4, mix_isotropic=1,
                  use_theta_m=1, diff_opt=2, bl_pbl_physics=0, specified=True,
                  nested=False, moist_adv_opt=1, scalar_adv_opt=1,
                  h_sca_adv_order=5, v_sca_adv_order=3, zadvect_implicit=0,
                  enable_severe_diagnostics=False, cu_physics=0,
                  nwp_diagnostics=0, use_adaptive_time_step=False,
                  nssl_2moment_on=-1, nssl_ccn_on=-1, nssl_density_on=-1,
                  nssl_hail_on=-1, nssl_cccn=.5e9, nssl_alphah=0., nssl_alphahl=1.,
                  nssl_3moment=0, h_mom_adv_order=5, v_mom_adv_order=3,
                  momentum_adv_opt=1, tke_adv_opt=1, spec_zone=1, relax_zone=6,
                  lake_state_source="forcing", sf_sfclay_physics=5, sf_surface_physics=3,
                  ra_physics=4, ra_rrtmg_variant="rte-rrtmgp", uh_layers=0, gsd_diagnostics=0)
    values.update(changes)
    return SimpleNamespace(**values)


def test_deep_child_mixing(monkeypatch):
    from gpuwm.core import arwen_plus, les_fast

    monkeypatch.setenv("GPUWM_LES_FAST", "1")
    monkeypatch.setattr(arwen_plus, "_OFFLINE_CHILD", SimpleNamespace(get=lambda: (True, None), suite=lambda: None))
    assert les_fast._qualified(_case()) == {"ROUTES", "SCALAR_STRESS"}
    monkeypatch.setattr(arwen_plus, "_OFFLINE_CHILD", SimpleNamespace(get=lambda: (False, None), suite=lambda: None))
    assert not les_fast._qualified(_case())


def test_block_height():
    """Whole warps of four levels that hold every level."""
    assert [nssl2_fast.fall_height(n) for n in (49, 50, 64, 65, 72, 80)] == [52, 64, 64, 80, 80, 80]
    for nz in range(81, 129):
        height = nssl2_fast.fall_height(nz)
        assert height % 4 == 0 and nz <= height < nz + 4
        for width in (4, 8):
            columns, rows = nssl2_fast._fall_layout(height, width)
            assert columns == width
            assert rows * width % 32 == 0 and rows * width <= 1024
            assert nz <= rows < nz + 32 // width
        assert nssl2_fast._fall_layout(height, None)[0] == (8 if nz <= 96 else 4)
    assert nssl2_fast.fall_height(129) is None


def test_two_column_fall_uses_whole_warps_up_to_the_320_level_tier(monkeypatch):
    from gpuwm.core import preflight

    device = SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: device)
    monkeypatch.setattr(nssl2_fast, "enabled", lambda: True)
    monkeypatch.delenv("GPUWM_NSSL2_DEEP_FALLOUT", raising=False)
    assert nssl2_fast.direct_fall(300) is None
    monkeypatch.setenv("GPUWM_NSSL2_DEEP_FALLOUT", "1")
    for nz in range(129, 321):
        height = nssl2_fast.direct_fall(nz)
        assert height is not None and nz <= height < nz + 16
        assert height % 16 == 0 and height * 2 <= 1024
        assert nssl2_fast._fall_layout(height, None) == (2, height)
        assert nssl2_fast.falls_in_registers(nz, device)
    assert nssl2_fast.direct_fall(321) is None
    for width in (4, 8):
        with pytest.raises(ValueError):
            nssl2_fast._fall_layout(304, width)
    device.compile_platform = ("120", "12.9.86")
    assert nssl2_fast.direct_fall(300) is None
    assert not nssl2_fast.falls_in_registers(300, device)


def test_deep_compiler_gate(monkeypatch):
    from gpuwm.core import preflight

    device = SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: device)
    for nz in range(65, 129):
        assert nssl2_fast.direct_fall(nz) == nssl2_fast.fall_height(nz)
    assert nssl2_fast.direct_fall(129) is None
    device.compile_platform = ("120", "13.3.33")
    assert nssl2_fast.direct_fall(64) == 64
    assert all(nssl2_fast.direct_fall(nz) is None for nz in range(65, 129))


@pytest.mark.parametrize("height,predicted,diagnostic", [
    (52, "69f6e7692fa1043610988b0e446bccde7d76e6e0b455cc6d2a451b650dbc481f",
         "bb672f712d564d749727679f61256b2cba897b6dcb92082522fedf94528c9aa0"),
    (64, "c1f8d75dcdc672d547b961ffbd7e53b6e817e026856e18d542591ec4a0ca56cf",
         "bf3141d1c3b1ba01fb2aeb607e6d09f02119a08b8a7387aaa68500cf2a2342ba"),
    (80, "38df971d67110ea1457d82202ff47a7224e9043c8c925174b95decaa190a6eee",
         "58dd3ff6c8b204e420fe80b3571f441b6625a4ad337f6f5e4f3ddb20c5cb0c81"),
])
def test_prebuilt_registry_sources(monkeypatch, height, predicted, diagnostic):
    from gpuwm import numerics, wrf_exact

    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setattr(wrf_exact, "ENABLED", False)
    for flag, digest in ((False, predicted), (True, diagnostic)):
        source = nssl2_fast._source("nssl2_registry_fall", 8, height, diagnostic=flag)
        assert sha256(source.encode()).hexdigest() == digest


def test_deep_slab():
    text = nssl2_fast._source("nssl2_registry_fall", 8, 80)
    assert "storage[8][428]" in text
    for index, count in enumerate((5, 5, 4, 2, 1, 5)):
        assert text.count(f"shared_sediment + {index * 81};") == count
    assert text.count("j < 20; ++j") == 5
    with pytest.raises(ValueError):
        nssl2_fast._source("nssl2_registry_fall", 4, 80)


@pytest.mark.parametrize("width", (4, 8))
def test_tall_slabs_and_windows(width):
    from gpuwm.core import nssl2_window

    levels = 32 // width
    for height in range(80 + levels, 129, levels):
        warps = height // levels
        faces = height + 1
        source = nssl2_fast._source("nssl2_registry_fall", width, height)
        stride = int(re.search(rf"storage\[{width}\]\[(\d+)\]", source).group(1))
        assert 5 * faces + warps <= stride < 5 * faces + warps + 2 * levels
        assert len({(x * stride + y) % 32 for x in range(width) for y in range(levels)}) == 32
        for rank, count in enumerate((5, 5, 4, 2, 1, 5)):
            assert source.count(f"shared_sediment + {rank * faces};") == count
        assert source.count(f"j < {warps}; ++j") == 5
        window = nssl2_window.source(source, "nssl2_sediment_all_parallel_64")
        assert f"const int left = blockIdx.x * {width};" in window
        assert window.count(f"x0 + {width} <=") == 2
        assert window.index("if (category == 6)") < window.index("const int left =")


def test_registry_launch_layouts(monkeypatch):
    from importlib import import_module
    from gpuwm.core import kernels

    kernel_manifest = import_module("gpuwm.certify.kernel_manifest")
    keys, launches = [], []

    def raw_module(code, options):
        assert "--maxrregcount=40" in options
        return SimpleNamespace(get_function=lambda name: lambda *args: launches.append(args))

    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(RawModule=raw_module))
    monkeypatch.setattr(kernels, "_compile_observed", lambda module, key: keys.append(key))
    monkeypatch.setattr(kernel_manifest, "record_module", lambda *a, **kw: None)
    load = nssl2_fast.kernel.__wrapped__
    for width in (None, 4, 8):
        launch = load("nssl2_registry_fall", "nssl2_sediment_all_parallel_64", 100, fall_width=width)
        launch((37, 7), (64,), ())
    assert keys[0] == keys[1] and keys[0].endswith("_k104_w4")
    assert keys[2].endswith("_k100_w8")
    assert launches == [((10, 7), (4, 104), ())] * 2 + [((5, 7), (8, 100), ())]
    with pytest.raises(ValueError):
        load("nssl2_registry_fall", "nssl2_sediment_all_parallel_64", 128, fall_width=16)


@pytest.mark.parametrize("compiler, checked", [(("120", "13.4.92"), True), (("120", "99.1"), False), (("89", "13.4.92"), False)])
def test_a_deep_storm_is_priced_with_the_stack_it_launches(monkeypatch, compiler, checked):
    # Breakage: the first step alone launched the entries for 256 levels, 15,392 bytes a thread. The card set 3.5 GB
    # aside for them on an RTX 5090, and the severe suite with 80 levels was cut into eight windows instead of four.
    from gpuwm.core import child_price_terms as price
    from gpuwm.core.preflight import DeviceLocalMemoryProfile
    monkeypatch.setattr(nssl2_fast, "enabled", lambda: True)
    device = DeviceLocalMemoryProfile("a card", 170, 1536, compile_platform=compiler)
    frames = {"nssl2": 15504, "nssl2_driver_support": 15504, "rrtmgp_rte": 3600}
    for nz, deep in ((65, True), (80, True), (128, True), (129, False)):
        got = price.launched_nssl(frames, (_case(nz=nz),), device)
        assert (max(got.values()) == 3600) == (deep and checked)
    assert price.launched_nssl(frames, (_case(nz=80), _case(nz=129)), device) == frames
    assert price.launched_nssl(frames, (_case(nz=80, nssl_alphahl=2.),), device) == frames
    monkeypatch.setattr(nssl2_fast, "enabled", lambda: False)
    assert price.launched_nssl(frames, (_case(nz=80),), device) == frames


@pytest.mark.parametrize("height", (80, 84, 100, 128))
def test_the_first_step_s_unit_has_no_serial_solver(height):
    source = nssl2_fast._without_serial_falls(nssl2_fast._source("nssl2_driver_support", *nssl2_fast._fall_layout(height, None)))
    assert "nssl2_sediment_all_parallel_64(" in source and "_sediment_256(" not in source


@pytest.mark.gpu
@pytest.mark.parametrize("predicted", (True, False))
@pytest.mark.parametrize("levels,seconds", [
    (65, 5/27), (72, 1.), (80, .4), (80, 15.),
    (129, .4), (256, 15.), (300, .4), (320, 1.),
    *((nz, dt) for nz in (81, 96, 97, 100, 104, 112, 127, 128) for dt in (5/27, .4, 1., 15.)),
])
def test_deep_fall_words(levels, seconds, predicted, monkeypatch):
    """Compare all concentration and surface words, including padded columns."""
    import numpy as np
    from gpuwm import numerics
    from gpuwm.core import nssl2_driver_support as ds
    from nssl2_sediment_paths import device_or_skip

    # The registers are a fast run's; the tests' own process is a strict one.
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setattr(numerics, "_mode", None)

    cp = device_or_skip()
    if cp.cuda.Device().compute_capability != "120":
        pytest.skip("Requires compute capability 12.0")
    unit = "nssl2_registry_fall" + ("" if predicted else "_diagnostic_ccn")
    if levels > 128:
        monkeypatch.setenv("GPUWM_NSSL2_DEEP_FALLOUT", "1")
        from gpuwm.core.preflight import live_device_local_memory_profile
        if live_device_local_memory_profile().compile_platform != ("120", "13.4.92"):
            pytest.skip("The two-column route is limited to its tested compiler")
    height = nssl2_fast.fall_height(levels)
    tab, ready, _ = ds._velocity_gamma_table(cp.cuda.runtime.getDevice())
    cp.cuda.get_current_stream().wait_event(ready)
    for seed, rows in ((13, 13), (29, 17)):
        shape = (levels, rows, 37)
        rng = np.random.default_rng(seed)

        def volume(low, high):
            return rng.uniform(low, high, shape).astype("f4")

        values = [volume(.35, 1.4), volume(2., 95.), volume(.001, .02)]
        for j in range(15):
            upper = .003 if j < 6 else 3.e7 if j < 13 else .000004
            values.append(volume(-1.e-10, upper))
        for a in values[2:]:
            a[:, :, :5] = 0
            a[:, :, 1] = -np.float32(0.)
            a.view("u4")[5, 2, 6:12] = [0x80000000, 1, 0x80000001, 0x7fc00021,
                                         0x7f800000, 0xff800000]
            a[1, 0, 5:8] = [1.e-12, 1.e-13, 1.e-8]
        # A whole dry block and one row per isolated falling species.
        for species, mass in enumerate(values[3:9]):
            mass[:, 1] = 0
            for row in range(3, 9):
                if row != species + 3:
                    mass[:, row] = 0
        values[1][0, 7:9, 12:18] = .5
        rho, dz, *fields = map(cp.asarray, values)
        temp = cp.asarray(volume(210., 306.))
        step = np.float32(seconds)
        with monkeypatch.context() as serial:    # The entries for 256 levels are the reference.
            serial.setattr(nssl2_fast, "first_fall", lambda nz: None)
            ref = ds.gather_initialize_and_sediment(rho, dz, *fields, step, temperature_k=temp,
                                                    predicted_ccn=predicted)
        original = (ref.state, ref.category_surface_export, ref.ignored_accumulator)
        words = [cp.asnumpy(a.view("u4")) for a in original]
        # The same call as a run makes it on its first step: the gather, then the parallel solvers.
        assert nssl2_fast.first_fall(levels) == height
        first = ds.gather_initialize_and_sediment(rho, dz, *fields, step, temperature_k=temp, predicted_ccn=predicted)
        for a, b in zip(words, (first.state, first.category_surface_export, first.ignored_accumulator)):
            np.testing.assert_array_equal(a, cp.asnumpy(b.view("u4")))
        result = [cp.empty_like(a) for a in original]
        args = (*fields, rho, temp, result[0], dz, result[2], result[1], tab, step, *map(np.int32, shape))
        for width in ((2,) if levels > 128 else (4, 8) if levels > 80 else (8,)):
            for windowed in (False, True):
                func = nssl2_fast.kernel(unit, "nssl2_sediment_all_parallel_64", height,
                                         fall_width=width, windowed=windowed)
                for a in result:
                    a.view("u4").fill(0xffc00033)
                bounds = (10, 26, 1, rows - 2) if windowed else ()
                func((rows * 37, 7), (64,), (*map(np.int32, bounds), *args))
                expected = words
                if windowed:
                    # Row-crossing blocks always run. Vapour and CCN are global.
                    y, x = divmod(np.arange(rows * 37).reshape(rows, 37) // width * width, 37)
                    skip = ((x + width <= 37) &
                            ((y < 1) | (y >= rows - 2) | (x + width <= 10) | (x >= 26)))
                    expected = [a.copy() for a in words]
                    for a in expected:
                        a[..., skip] = 0xffc00033
                    expected[0][[0, 13]] = words[0][[0, 13]]
                for a, b in zip(expected, result):
                    np.testing.assert_array_equal(a, cp.asnumpy(b.view("u4")))
