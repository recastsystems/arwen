"""GSFC shortwave above 128 layers: the same scheme text with a longer workspace."""
from __future__ import annotations

import re

import numpy as np
import pytest

from gpuwm.core import gsfcsw


def _units():
    from gpuwm.core.kernels import _KDIR, module_source
    composed = module_source("gsfcsw")
    return {"composed": composed, "strict": (_KDIR / "gsfcsw.cu").read_text(encoding="utf-8")}


@pytest.mark.parametrize("unit", ("composed", "strict"))
def test_at_128_layers_the_text_is_the_shipped_one(unit):
    text = _units()[unit]
    assert gsfcsw.deep_source(text, 128) == (text, gsfcsw.WORKSPACE_WORDS)


@pytest.mark.parametrize("unit", ("composed", "strict"))
@pytest.mark.parametrize("nlay", (150, 200, 300))
def test_a_deeper_column_gets_longer_slots_and_nothing_else(unit, nlay):
    shipped = _units()[unit]
    text, words = gsfcsw.deep_source(shipped, nlay)
    slots = [(int(m[1]), int(m[2])) for m in re.finditer(r"\(workspace \+ (\d+)\),32\); .* \+ (\d+);", text)]
    # A slot of n elements holds 2n+16 words and begins n+8 words in: apart and inside the column.
    for (at, shift), (after, _) in zip(slots, slots[1:]):
        assert at % 32 == 0 and at // 32 + 2 * shift <= after // 32
    assert slots[-1][0] // 32 + 2 * slots[-1][1] <= words
    numbers = lambda s: re.sub(r"\d+", "#", s)
    assert numbers(text) == numbers(shipped)
    changed = [(a, b) for a, b in zip(shipped.splitlines(), text.splitlines()) if a != b]
    assert all("workspace + " in a or "GSFC_WORKSPACE_WORDS" in a or "zero[129]" in a for a, _ in changed)


def test_a_deeper_launch_stays_inside_the_shipped_bytes():
    """Fewer columns a launch: the price of the workspace does not move."""
    for nlay in (150, 200, 400):
        _, words = gsfcsw._deep_text(nlay)
        for columns in (4096, 12_000):
            taken = gsfcsw.launch_columns(columns, words)
            assert taken % 32 == 0 and taken * words * 4 <= gsfcsw.workspace_bytes(columns)


def test_the_configuration_takes_a_deep_column():
    from gpuwm.config import RunConfig
    cfg = RunConfig(nx=4, ny=4, nz=200, dx=3000.0, dy=3000.0, ztop=20000.0, dt=15.0, run_seconds=90.0, mp_physics=8,
                    ra_lw_physics=0, ra_sw_physics=2, radt=1.0)
    assert cfg.nz == 200


# -- on a card ---------------------------------------------------------------

@pytest.fixture
def cp():
    cupy = pytest.importorskip("cupy")
    if cupy.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("no CUDA device")
    return cupy


def _columns(nlay, count=70):
    """Clear and cloudy columns from the ground to 50 hPa, sun low and high."""
    rng = np.random.default_rng(nlay)
    rows = []
    for col in range(count):
        p8 = 1.0e5 * (0.05 + 0.95 * np.linspace(1, 0, nlay + 1) ** 1.3)
        p = 0.5 * (p8[1:] + p8[:-1])
        ex = (p / 1e5) ** 0.2857
        t = np.maximum(300 * ex + rng.normal(0, 0.2, nlay), 205.0)
        qv = 0.014 * (p / 1e5) ** 3
        cloud = (col % 3 > 0) * np.exp(-((p - rng.uniform(4e4, 9e4)) / 6e3) ** 2)
        ice = (col % 3 > 1) * np.exp(-((p - 3e4) / 5e3) ** 2)
        layer = [t, p, ex, qv, 4e-4 * cloud, 4e-5 * ice, np.clip(cloud + ice, 0, 1), 0 * p]
        layer = [np.r_[a, 0.0] for a in layer]
        rows.append(np.concatenate([layer[0], layer[1], p8, *layer[2:], [rng.uniform(0.05, 1.0), 0.2]]))
    return np.asarray(rows, "f4")


def _run(cp, inputs, nlay, **more):
    return cp.asnumpy(gsfcsw.packed_columns(cp.asarray(inputs), nlay, julday=172, solcon=1361.0, center_lat=37.0,
                                            f_qndrop=False, **more))


@pytest.mark.gpu
@pytest.mark.parametrize("nlay", (60, 128))
def test_the_longer_workspace_gives_the_shipped_words(cp, monkeypatch, nlay):
    inputs = _columns(nlay)
    shipped = _run(cp, inputs, nlay)
    own = gsfcsw._deep_module, gsfcsw._deep_text
    monkeypatch.setattr(gsfcsw, "MAX_LAYERS", 2)
    for room in (nlay, 200):
        monkeypatch.setattr(gsfcsw, "_deep_module", lambda n, room=room: own[0](room))
        monkeypatch.setattr(gsfcsw, "_deep_text", lambda n, room=room: own[1](room))
        np.testing.assert_array_equal(_run(cp, inputs, nlay).view("u4"), shipped.view("u4"))


@pytest.mark.gpu
@pytest.mark.parametrize("nlay", (150, 200))
def test_a_deep_column_reads_nothing_outside_its_slots(cp, monkeypatch, nlay):
    """Its own room and a longer one give the same words, whatever lay in the workspace."""
    inputs = _columns(nlay)
    clean = _run(cp, inputs, nlay)
    assert np.isfinite(clean).all()
    n = nlay + 1
    words = gsfcsw._deep_text(nlay)[1]
    for fill in (float("nan"), 3e30):
        room = cp.full((96, words), fill, dtype=cp.float32)
        np.testing.assert_array_equal(_run(cp, inputs, nlay, workspace=room).view("u4"), clean.view("u4"))
    own = gsfcsw._deep_module, gsfcsw._deep_text
    monkeypatch.setattr(gsfcsw, "_deep_module", lambda _: own[0](nlay + 60))
    monkeypatch.setattr(gsfcsw, "_deep_text", lambda _: own[1](nlay + 60))
    np.testing.assert_array_equal(_run(cp, inputs, nlay).view("u4"), clean.view("u4"))
    # The sun at the ground of a clear column is what 100 layers of the same air give.
    coarse = _run(cp, _columns(100), 100)
    sun, sun100 = clean[::3, 3 * n], coarse[::3, 3 * 101]
    scale = inputs[::3, -2], _columns(100)[::3, -2]
    assert abs(np.mean(sun) / np.mean(scale[0]) / (np.mean(sun100) / np.mean(scale[1])) - 1) < 0.05
