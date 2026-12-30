"""Processor checks for the combined stress gate and tile ownership."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from gpuwm import core
from gpuwm.core import les_fast, les_mixing as lm


@pytest.fixture(params=((18, 16), (8, 8)), ids=("nssl", "thompson"))
def case(monkeypatch, request):
    scheme, moist = request.param
    # Keep the real operator switches, replace platform and launch dependencies.
    for part in ("MARCH", "TKE_DIFFUSION", "BRICK", "SCALAR_TILE", "SCALAR_STRESS", "ROUTES"):
        monkeypatch.delenv("GPUWM_LES_" + part, raising=False)
    monkeypatch.setenv("GPUWM_LES_FAST", "1")
    monkeypatch.setattr(les_fast, "_qualified", lambda cfg: {"SCALAR_STRESS", "SCALAR_TILE", "ROUTES"})
    monkeypatch.setattr(les_fast, "_storm_nest", lambda cfg: True)
    monkeypatch.setattr(lm, "_eligible", lambda cfg: True)
    monkeypatch.setattr(core, "arwen_plus", SimpleNamespace(les_child=lambda cfg: True), raising=False)
    grid = Mock(return_value=())
    monkeypatch.setattr(core, "dycore", SimpleNamespace(_wrf_smag_grid_args=grid), raising=False)
    launch = Mock()
    monkeypatch.setattr(lm, "les_march", launch)
    shape = (4, 7, 8)

    def array():
        return np.empty(shape, np.float32)

    slots = {}

    def scratch(dims, name):
        assert dims == shape
        if name not in slots:
            slots[name] = array()
        return slots[name]

    cfg = SimpleNamespace(km_opt=2, mp_physics=scheme)
    state = SimpleNamespace(tke0=array(), thb=array(), phb=array(), scratch=scratch)
    km, kh, theta = array(), array(), array()
    rows = [(array(), None, kh, None, None, f"row_{n}", "") for n in range(moist)]
    return (state, cfg, km, kh, theta, rows), launch, grid, slots


@pytest.mark.parametrize("spatial", (False, True))
def test_march_gate(case, spatial):
    args, launch, grid, slots = case
    state, cfg, km, kh, theta, rows = args
    if not spatial:
        state.thb = state.thb[:, 0, 0].copy()
        state.phb = np.empty(kh.shape[0] + 1, np.float32)
    assert lm.mix_all(*args) is True
    grid.assert_called_once_with(state, cfg, time_t=True)
    pairs = [(r[0], slots[r[5]]) for r in rows]
    launch.assert_called_once_with((), spatial, kh, slots["smag_khv"], km, slots["smag_kmv"],
                                   theta, state.thb, state.tke0, slots["smag_rth"],
                                   slots["smag_rtke"], pairs)


@pytest.mark.parametrize("part", ("MARCH", "TKE_DIFFUSION", "BRICK", "SCALAR_TILE",
                                  "SCALAR_STRESS", "ROUTES", "FAST"))
def test_switch_veto(case, monkeypatch, part):
    args, launch, grid, _ = case
    monkeypatch.setenv("GPUWM_LES_" + part, "0")
    assert lm.mix_all(*args) is False
    grid.assert_not_called()
    launch.assert_not_called()


def test_march_rejects_partial_passes(case, monkeypatch):
    args, launch, grid, slots = case
    state, cfg, km, kh, theta, rows = args
    assert not lm.mix_all(*args[:-1], rows[:-1])
    assert not lm.mix_all(*args[:-1], [*rows, rows[-1]])
    assert not lm.mix_all(*args[:-1], [])
    for index, value in ((0, kh[:, :, :-1]), (0, kh[:, :, ::-1]), (0, kh.astype("f8")),
                         (2, km), (5, "smag_rth"), (5, "smag_rtke"), (5, rows[0][5]), (6, "z")):
        row = list(rows[-1])
        row[index] = value
        assert not lm.mix_all(*args[:-1], [*rows[:-1], row])
    for obj, attr, value in ((cfg, "km_opt", 3), (cfg, "mp_physics", 28),
                             (state, "thb", theta[0]), (state, "tke0", theta.astype("f8")),
                             (lm, "_eligible", lambda cfg: False)):
        with monkeypatch.context() as patch:
            patch.setattr(obj, attr, value)
            assert not lm.mix_all(*args)
    for name in ("smag_khv", "smag_kmv", "smag_rtke", "smag_rth", rows[-1][5]):
        with monkeypatch.context() as patch:
            patch.setitem(slots, name, kh[:, :, ::-1])
            assert not lm.mix_all(*args)
    grid.assert_not_called()
    launch.assert_not_called()


def test_march_launch(monkeypatch):
    monkeypatch.setattr("cupy.cuda.Device", lambda *_: SimpleNamespace(id=0))     # holds without a card too
    module = Mock()
    compile_source = Mock(return_value=module)
    kernels = SimpleNamespace(compile_diffusion_source=compile_source, DIFFUSION_OPTIONS=object())
    monkeypatch.setattr(core, "kernels", kernels, raising=False)
    monkeypatch.setattr(lm, "_grid_source", lambda: "")
    shape = (49, 19, 65)

    def buffer(ptr):
        return SimpleNamespace(data=SimpleNamespace(ptr=ptr), shape=shape, ndim=3)

    fields = [buffer(100 + n) for n in range(18)]
    outputs = [buffer(200 + n) for n in range(18)]
    runs = [(count, *variant) for count in lm._MARCH_GROUP for variant in lm._MARCH_VARIANTS
            if count % variant[0] == 0]
    assert {variant[1:] for variant in runs} == set(lm._MARCH_VARIANTS)
    kh, khv, km, kmv, thb = map(buffer, range(5))
    lm._march_module.cache_clear()
    try:
        for count, group, sx, sy in runs:
            pairs = list(zip(fields[2:count], outputs[2:count]))
            for _ in range(2):
                lm.les_march(("grid",), False, kh, khv, km, kmv, fields[0], thb, fields[1],
                             outputs[0], outputs[1], pairs, group, sx, sy)
            source, key, options = compile_source.call_args.args
            assert "void les_march(" in source
            assert "volatile" not in source       # NVRTC 12.9.86 loads such a parameter from address 0
            assert key == f"gpuwm.core.les_march_{group}_{sx}_{sy}"
            assert options is kernels.DIFFUSION_OPTIONS
            module.get_function.assert_called_with("les_march")
            grid, block, args = module.get_function.return_value.call_args.args
            assert grid == lm._march_grid(shape, count, group, sx, sy)
            assert block == (sx, sy, 1)
            assert args[:6] == ("grid", kh, khv, km, kmv, thb)
            pointers = args[6].view(np.uint64).reshape(2, -1)
            np.testing.assert_array_equal(pointers[0, :count], np.arange(100, 100 + count))
            np.testing.assert_array_equal(pointers[1, :count], np.arange(200, 200 + count))
            assert not pointers[:, count:].any()
            assert args[7:] == (1, *shape, 0)
        assert compile_source.call_count == len(lm._MARCH_VARIANTS)
        for bad in (fields[2:9], fields[2:]):
            with pytest.raises(ValueError):
                lm.les_march((), False, kh, khv, km, kmv, fields[0], thb, fields[1], outputs[0], outputs[1],
                             list(zip(bad, bad)), 5 if len(bad) == 16 else None)
        for count, group in lm._MARCH_GROUP.items():
            assert count % group == 0 and (group, 32, 8) in lm._MARCH_VARIANTS
    finally:
        lm._march_module.cache_clear()


@pytest.mark.parametrize("group,sx,sy", lm._MARCH_VARIANTS)
def test_march_tiles(group, sx, sy):
    count = 18 if 18 % group == 0 else 10
    sizes = (*range(7, 71), 324, 405, 450, 460)
    # Check each axis separately. The tile and the store mask are Cartesian products.
    def check_axis(length, width, blocks):
        hits = [0] * length
        for block in range(blocks):
            base = block * (width - 2) - 1
            faces = [min(max(base + t, 0), length - 1) for t in range(width)]
            for t in range(1, width - 1):
                cell = base + t
                if cell >= length:
                    continue
                hits[cell] += 1
                if 0 < cell < length - 1:
                    assert faces[t-1:t+2] == [cell-1, cell, cell+1]
        assert hits == [1] * length

    for nx in sizes:
        bx, _, _ = lm._march_grid((4, 7, nx), count, group, sx, sy)
        check_axis(nx, sx, bx)
    for ny in sizes:
        _, by, _ = lm._march_grid((128, ny, 7), count, group, sx, sy)
        check_axis(ny, sy, by)
    for nx in sizes:
        for ny in sizes:
            grid = lm._march_grid((64, ny, nx), count, group, sx, sy)
            assert grid == ((nx - 1) // (sx - 2) + 1, (ny - 1) // (sy - 2) + 1, count // group)
    assert [b*group+n for b in range(grid[2]) for n in range(group)] == list(range(count))


@pytest.mark.parametrize("platform", [("86", "13.4.92"), ("86", "12.9.86"), ("89", "12.9.86"), None])
def test_where_the_scalars_go_joined_or_not_at_all(case, monkeypatch, platform):
    """Where a row says march_only, heat, turbulence energy and moisture go joined; without that step they stay ordinary."""
    from gpuwm.core import preflight

    (state, cfg, km, kh, theta, rows), _, _, _ = case
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: platform and SimpleNamespace(compile_platform=platform))
    monkeypatch.setattr(lm, "_thermal_launch", Mock())
    monkeypatch.setattr(lm, "_launch", Mock())
    apart = platform is None or platform[0] != "86"
    assert lm.mix_all(state, cfg, km, kh, theta, rows) is True
    assert lm.mix_thermal(state, cfg, km, kh, theta) is apart
    assert bool(lm.mix_moisture(state, cfg, kh, rows)) is apart
    assert lm._thermal_launch.called is apart and lm._launch.called is apart
