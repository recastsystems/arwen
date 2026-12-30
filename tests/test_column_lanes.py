"""Columns deeper than a unit's own arrays run from a workspace (gpuwm.core.column_lanes)."""
from __future__ import annotations

import re
import sys
from types import SimpleNamespace

import pytest

from gpuwm.core import column_lanes as lanes
from gpuwm.core.kernels import module_source_int_defines

UNITS = sorted(lanes.UNITS)


@pytest.fixture(autouse=True)
def _no_room_of_an_earlier_admission():
    lanes.plan_room(0)


def _beyond(unit, nz):
    """As many levels past the unit's own arrays as ``nz`` lies past 128: Lin keeps its arrays to 256."""
    return nz + max(0, lanes.shipped(unit) - 128)


def _define(unit, depth):
    return ((lanes.macro(unit), depth),)


@pytest.mark.parametrize("unit", UNITS)
def test_a_column_the_unit_holds_keeps_its_text(unit):
    held = lanes.shipped(unit)
    assert lanes.defines(unit, held) == ()
    assert lanes.workspace_bytes(unit, held, 10_000) == 0
    text = module_source_int_defines(unit, _define(unit, held))
    assert "gpuwm_lane" not in text and "GpuwmLane" not in text


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("nz", (150, 200, 300))
def test_a_deeper_column_moves_every_array(unit, nz):
    nz = _beyond(unit, nz)
    depth = lanes.capacity(unit, nz)
    assert nz <= depth < nz + lanes.DEEP_STEP and lanes.defines(unit, nz) == _define(unit, depth)
    text = module_source_int_defines(unit, lanes.defines(unit, nz))
    code = re.sub(r"//[^\n]*", "", text)
    assert not re.search(r"\w+[ \t]*\[[^\]\n]*\b(?:%s|KMAX)\b[^\]\n]*\]" % lanes.macro(unit), code)
    # Every entry takes the workspace and its first column.
    entries = re.findall(r'extern "C" __global__ void \w+\(', text)
    assert entries and code.count("char* gpuwm_lane_param, int gpuwm_col0") == len(entries)
    assert code.count("gpuwm_col0 + blockIdx.x") == len(entries)


@pytest.mark.parametrize("unit", UNITS)
def test_the_arrays_do_not_lie_on_each_other(unit):
    """Offsets of one entry and the device functions: apart, aligned, inside the column's bytes."""
    depth = _beyond(unit, 224)
    text = module_source_int_defines(unit, _define(unit, depth))
    stride = int(re.search(r"#define GPUWM_LANE_BYTES (\d+)ull", text).group(1))
    assert stride == lanes.stride_bytes(unit, _beyond(unit, 200))
    sizes = {"float": 4, "real": 4, "double": 8, "bool": 1, "unsigned char": 1, "int": 4}
    starts = [m.start() for m in re.finditer(r'extern "C" __global__', text)] + [len(text)]
    placed = {}
    for m in re.finditer(r"const GpuwmLane<([a-z ]+)> \w+ = gpuwm_lane<\1>\((\d+)ull\);", text):
        scope = sum(m.start() >= s for s in starts) if m.start() >= starts[0] else 0
        placed.setdefault(scope, []).append((int(m.group(2)), sizes[m.group(1)] * depth))
    shared = placed.pop(0, [])
    for own in placed.values() or [[]]:
        spans = sorted(shared + own)
        assert all(a % 8 == 0 for a, _ in spans)
        assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:]))
        assert spans[-1][0] + spans[-1][1] <= stride


def test_only_what_is_moved_differs():
    """The arithmetic between the declarations is the shipped text's."""
    shipped = module_source_int_defines("myjpbl", _define("myjpbl", 128))
    moved = module_source_int_defines("myjpbl", _define("myjpbl", 160))
    strip = lambda s: {line.strip() for line in s.splitlines()}
    gone = strip(shipped) - strip(moved) - {")", "{"}
    assert all("[MYJ_KMAX" in line or "real* var =" in line or "blockIdx.x * blockDim.x" in line
               or line.startswith("#define MYJ_KMAX") for line in gone), gone


@pytest.mark.parametrize("unit", UNITS)
def test_a_launch_stays_inside_its_workspace(unit, monkeypatch):
    nz = _beyond(unit, 200)
    for columns in (1, 127, 10_000, 2_000_000):
        chunk = lanes.chunk_columns(unit, nz, columns)
        assert chunk % 128 == 0 and chunk >= min(columns, 128)
        assert lanes.workspace_bytes(unit, nz, columns) <= lanes.WORKSPACE_BUDGET_BYTES
    calls = []
    monkeypatch.setattr(lanes, "held_workspace", lambda nbytes: nbytes)
    lanes.launch(lambda grid, block, args: calls.append((grid[0] * block[0], args[-1])), unit, nz, 300_000, (), block=32)
    # Every column once, in order.
    chunk = lanes.chunk_columns(unit, nz, 300_000)
    assert [int(first) for _, first in calls] == list(range(0, 300_000, chunk))
    assert all(count >= min(chunk, 300_000 - int(first)) for count, first in calls)


def _experiment(nz, **selectors):
    from gpuwm.config import RunConfig
    from types import SimpleNamespace
    run = RunConfig(nz=nz, nx=200, ny=160, dx=3000.0, dy=3000.0, ztop=20000.0, dt=15.0, run_seconds=60.0, **selectors)
    return SimpleNamespace(domains=(SimpleNamespace(run=run, name="d01", grid_id=1, parent_id=0),))


@pytest.mark.parametrize("unit, selectors", (
    ("myjpbl", dict(bl_pbl_physics=2, sf_sfclay_physics=2)),
    ("qnsepbl", dict(bl_pbl_physics=4, sf_sfclay_physics=4)),
    ("boulac", dict(bl_pbl_physics=8, sf_sfclay_physics=1)),
))
def test_the_plan_prices_the_workspace(unit, selectors):
    from gpuwm.core import preflight as pf
    assert pf.generated_column_workspace_bytes(_experiment(128, **selectors)) == 0
    assert (pf.generated_column_workspace_bytes(_experiment(200, **selectors))
            == lanes.workspace_bytes(unit, 200, 32_000) > 0)


@pytest.mark.parametrize("unit", sorted(lanes.UNITS))
def test_a_deep_text_keeps_the_width_of_the_shipped_one(unit):
    """THE BREAKAGE THIS PREVENTS: Lin's radar leaves the other schemes' entries out of its deep text, and with them went the
    one kernel by which gpuwm.fp32 knew the unit. It ran in binary64, at 1/64 of the rate."""
    from gpuwm import fp32
    define, shipped = lanes.UNITS[unit]
    assert (fp32.named(module_source_int_defines(unit, ((define, 320),)))
            == fp32.named(module_source_int_defines(unit, ((define, shipped),))))


def _launches(monkeypatch, left, *, free=1 << 40):
    """(columns a launch, bytes of the workspace) of a QNSE call over 90,000 columns after an admission left ``left``."""
    from gpuwm.core import card_memory
    calls, held = [], []
    def hold(nbytes):
        held.append(int(nbytes))
        return nbytes
    pool = SimpleNamespace(free_bytes=lambda: 0)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(get_default_memory_pool=lambda: pool, cuda=SimpleNamespace(
        runtime=SimpleNamespace(getDevice=lambda: 0),
        get_current_stream=lambda: SimpleNamespace(ptr=0, is_capturing=lambda: False))))
    monkeypatch.setattr(card_memory, "free_and_total", lambda: (free, free))
    monkeypatch.setattr(lanes, "_HELD", {})
    monkeypatch.setattr(lanes, "held_workspace", hold)
    lanes.plan_room(left)
    try:
        lanes.launch(lambda grid, block, args: calls.append((grid[0] * block[0], int(args[-1]))), "qnsepbl", 304, 90_000,
                     (), block=32)
    finally:
        lanes.plan_room(0)
    assert sum(count for count, _ in calls) >= 90_000 and calls[0][1] == 0
    assert [first for _, first in calls] == [k * calls[0][0] for k in range(len(calls))]
    return len(calls), held


def test_a_whole_run_takes_room_its_admission_left(monkeypatch):
    """The plan prices 1 GiB; the workspace grows to 3 where that much and a margin were left, and never otherwise."""
    gib = 1 << 30
    priced = lanes.workspace_bytes("qnsepbl", 304, 90_000)
    few, wide = _launches(monkeypatch, 9 * gib)
    many, narrow = _launches(monkeypatch, 0)
    assert narrow == [priced] and priced <= gib < wide[0] <= 3 * gib and few < many
    assert _launches(monkeypatch, gib) == (many, narrow)                    # only the margin was left
    assert gib < _launches(monkeypatch, 2 * gib + gib // 2)[1][0] <= 2 * gib + gib // 2
    assert _launches(monkeypatch, 9 * gib, free=wide[0]) == (many, narrow)  # another program took it since
    assert lanes.workspace_bytes("qnsepbl", 304, 90_000) == priced


def test_the_admission_hands_its_room_over(monkeypatch):
    from gpuwm.core import streaming
    gib, machine = 1 << 30, SimpleNamespace(vram_bytes=15 << 30)
    estimate = SimpleNamespace(peak_envelope_bytes=12 * gib, domains=())
    def left(exp=None, decision=None, **given):
        streaming.admit_resident_road(exp, decision, machine=machine, estimate=estimate, **given)
        return lanes._ROOM["bytes"]
    try:
        assert left() == 2 * gib                    # 15 - 12, less the margin
        assert left(pin_width=False) == 2 * gib     # a question changes nothing
        estimate.peak_envelope_bytes = 14 * gib + 1
        assert left() == 0
        whole = streaming.StreamingDecision(False, "fits", resident_bytes=9 * gib, budget_bytes=12 * gib)
        assert left(decision=whole) == 2 * gib
        assert left(decision=streaming.StreamingDecision(True, "tiles", resident_bytes=gib, budget_bytes=12 * gib)) == 0
    finally:
        lanes.plan_room(0)
