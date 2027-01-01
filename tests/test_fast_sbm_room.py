"""The arrays of the scheme's 64 bit routines stand in work memory (gpuwm/core/fast_sbm_room.py), and its work arrays in the
physics block of a whole domain.

The breakages these prevent: an array left on the stack, for which the driver holds back memory for every thread the card can
run at once; a room smaller than what a thread writes; two pieces of a loan on the same bytes; a plan that prices the block
below what the step takes of it.
"""
from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.core import fast_sbm_room as room
from gpuwm.core.transient_block import TransientBlock


def test_the_text_keeps_no_array_of_bins_on_the_stack():
    text, need = room.built()
    assert need % 8 == 0 and 4096 < need < 65536
    body = text[text.index("namespace lanes {"):]
    assert "room.take<" in body
    left = [line.strip() for line in body.splitlines() if re.match(r"\s*(double|float|R|int)\b[^;(]*\[[^\]]*FSBM_NKR", line)]
    assert not left, left


@pytest.mark.parametrize("cells", [32, 2048, 600_000, 40_000_000])
def test_the_room_lets_whole_warps_through(cells):
    warps, words = room.room_shape(cells)
    assert 64 <= warps <= 1024 and words * 8 == 32 * room.built()[1]
    assert room.warps(warps * words * 8, cells) == min(warps, (cells + 31) // 32)
    assert room.warps(words * 8 - 1, cells) == 0


def _state(capacity):
    block = TransientBlock(np)
    return SimpleNamespace(_scratch_arena=None, transient_block=lambda: block, scratch=lambda shape, name, dtype=None: name), block


def test_a_loan_hands_each_name_its_own_bytes_once(monkeypatch):
    monkeypatch.setattr(room, "borrows", lambda cfg: True)
    state, block = _state(0)
    cfg = SimpleNamespace(bl_mynn_version="gsd_41")
    loan = room.Loan(state, cfg, "fast_sbm", 1 << 20)
    a = loan((100, 7), "fsbm_work"); b = loan((33,), "fsbm_hold", np.float64)
    assert loan((100, 7), "fsbm_work") is a and loan((4,), "fsbm_tally") == "fsbm_tally"      # read behind the step: not lent
    rest = loan.rest()
    ends = [(v.ctypes.data, v.ctypes.data + v.nbytes) for v in (a, b, rest)]
    assert all(x[1] <= y[0] for x, y in zip(ends, ends[1:])) and block.overflow_bytes == 0
    assert ends[-1][1] == block.buffer.ctypes.data + block.capacity
    with pytest.raises(RuntimeError, match="holds it"):
        block.lease("mynn_pbl")
    loan.close()
    block.lease("mynn_pbl").close()


def test_a_tile_or_a_nest_keeps_arrays_of_its_own(monkeypatch):
    monkeypatch.setattr(room, "borrows", lambda cfg: True)
    cfg = SimpleNamespace(bl_mynn_version="gsd_41")
    for changes in (dict(_tile_buffer=True), dict(_scratch_arena=object())):
        state, _ = _state(0)
        vars(state).update(changes)
        assert room.Loan(state, cfg, "fast_sbm", 1 << 20)((5,), "fsbm_work") == "fsbm_work"


def test_the_transport_takes_wider_groups_only_where_the_block_holds_them_anyway(monkeypatch):
    """The plan prices the narrow ones; a block that another part of the step made larger is used, never made larger for them."""
    from gpuwm.config import RunConfig
    from gpuwm.core import fast_sbm_groups as transport
    monkeypatch.setattr(transport, "planned", lambda cfg: True)
    monkeypatch.setattr(room, "borrows", lambda cfg: True)
    cfg = RunConfig(nx=64, ny=48, nz=40, dx=3000., dy=3000., ztop=12000., dt=15., run_seconds=60., moist=True, mp_physics=30,
                    specified=True, spec_zone=1)
    need = {bins: transport.loan_bytes(cfg, bins) for bins in (transport.GROUP, *transport.WIDER)}
    assert transport.WIDER == tuple(sorted(transport.WIDER, reverse=True)) and all(bins % transport.SIDE == 0 for bins in need)
    for bins, size in need.items():
        assert transport.widest(cfg, size) == bins and transport.widest(cfg, size - 1) < max(bins, transport.GROUP + 1)
    assert transport.widest(cfg, 0) == transport.GROUP
    state, _ = _state(0)
    loan = room.Loan(state, SimpleNamespace(bl_mynn_version="gsd_41"), "fast_sbm_transport", need[transport.GROUP])
    assert need[transport.GROUP] <= loan.capacity() < need[24]
    loan.close()
    vars(state).update(_tile_buffer=True)
    assert room.Loan(state, SimpleNamespace(bl_mynn_version="gsd_41"), "fast_sbm_transport", need[24]).capacity() == 0


def test_the_plan_prices_what_a_step_takes(monkeypatch):
    from gpuwm.config import RunConfig
    from gpuwm.core import fast_sbm_groups as transport
    monkeypatch.setattr(transport, "planned", lambda cfg: True)
    cfg = RunConfig(nx=64, ny=48, nz=40, dx=3000., dy=3000., ztop=12000., dt=15., run_seconds=60., moist=True, mp_physics=30,
                    specified=True, spec_zone=1)
    steps = room.loan_bytes(transport.scratch_slots(cfg).values())
    assert room.work_bytes(cfg) == max(steps, room.scheme_bytes(cfg))
    assert room.declared_bytes(cfg) == steps + room.scheme_bytes(cfg, room=False) < 2 * room.work_bytes(cfg)


def test_the_plan_takes_the_bins_at_their_size_and_the_land_models_arrays_once():
    """One allocation of 142 fields takes its size and no share of the pool's margin; the land model's work arrays stand in the
    block the bins' transport and the scheme borrow too."""
    import math
    from dataclasses import replace
    from gpuwm.config import RunConfig
    from gpuwm.core import preflight
    from gpuwm.experiment import DomainConfig
    cfg = RunConfig(nx=64, ny=48, nz=40, dx=3000., dy=3000., ztop=12000., dt=15., run_seconds=60., moist=True, mp_physics=30,
                    specified=True, spec_zone=1, sf_sfclay_physics=5, sf_surface_physics=3, num_soil_layers=9, bl_pbl_physics=5)
    domain = preflight.estimate_domain(DomainConfig(
        grid_id=1, parent_id=0, i_parent_start=1, j_parent_start=1, parent_grid_ratio=1, parent_time_step_ratio=1,
        history_interval_s=3600.0, run=cfg, time_step=15))
    bins = 142 * 4 * 64 * 48 * 40
    assert domain.held_exact_bytes == bins
    assert preflight.forecast_pool_estimate_bytes(3 * bins, held_exact_bytes=bins, headroom=1.13) == math.ceil(1.13 * 2 * bins) + bins
    listed = {item.name: item.nbytes for item in domain.items}
    assert room.land_bytes(cfg) <= listed["ruc/sfctmp_workspace"] + listed["ruc/sfctmp_outputs"]
    assert room.land_bytes(replace(cfg, sf_surface_physics=2)) == 0
