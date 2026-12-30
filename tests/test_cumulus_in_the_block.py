"""Grell-Freitas works in a window's physics block while nobody else does, and the plan prices it there."""
import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from gpuwm.config import RunConfig
from gpuwm.core import gfl, gfl_873b414, gfl_lanes, resident_workspace
from gpuwm.core.transient_block import TransientBlock
from tilestream import autoplan

NZ, NX, NY, PROCESSORS = 49, 164, 237, 70


def _buffer(blocks=1):
    state = SimpleNamespace(_transient_block=TransientBlock(np))
    state.transient_block = lambda: state._transient_block
    if blocks:
        gfl_lanes.work_in_block(state, SimpleNamespace(nz=NZ, nx=NX, ny=NY), blocks, PROCESSORS)
    return state


def test_a_window_lends_its_block_only_where_the_plan_said_so_and_nobody_holds_it():
    assert resident_workspace.idle_block(_buffer(blocks=None)) is None
    state = _buffer()
    block = resident_workspace.idle_block(state)
    assert block is state._transient_block
    lease = block.lease("mynn_pbl", 4096)
    assert block.capacity >= gfl_lanes.block_bytes(NZ, NX * NY, PROCESSORS, 1)    # The first tenant takes it whole.
    assert resident_workspace.idle_block(state) is None
    lease.close()
    assert resident_workspace.idle_block(state) is block and block.grows == 1


@pytest.mark.parametrize("blocks", (1, 2, 3))
def test_the_priced_block_holds_the_level_fields_and_the_lanes_it_was_priced_for(blocks):
    state, n, kme = _buffer(blocks), NX * NY, NZ + 1
    lease = gfl._lend_block(gfl_873b414, resident_workspace.idle_block(state), n, kme, NZ)
    level = lease.array((gfl_lanes.LEVEL_FIELDS,) + gfl_873b414.lane_shape(n, kme), np.float32)
    slabs = min(-(-n // gfl_lanes.LANES), blocks * PROCESSORS)
    scratch = lease.take(slabs * gfl._slab_bytes(gfl_873b414, kme, NZ))
    lease.close()
    block = state._transient_block
    assert block.grows == 1 and not block.overflow_bytes
    assert np.shares_memory(level, block.buffer) and np.shares_memory(scratch, block.buffer)
    assert not np.shares_memory(level, scratch)


def test_the_level_fields_are_counted_as_the_scheme_makes_them():
    assert gfl_lanes.LEVEL_FIELDS == len(gfl._LEVEL_IN) + len(gfl._LEVEL_OUT)


def test_a_block_too_small_for_the_launch_is_not_borrowed():
    state = _buffer()
    state._transient_block.high_water = 1 << 20
    assert gfl._lend_block(gfl_873b414, resident_workspace.idle_block(state), NX * NY, NZ + 1, NZ) is None
    assert state._transient_block.active is None


def test_the_launch_finds_its_lanes_in_the_block_and_leaves_no_view_of_them(monkeypatch):
    import sys
    runtime = SimpleNamespace(getDevice=lambda: 0, getDeviceProperties=lambda d: {"multiProcessorCount": PROCESSORS})
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)))
    monkeypatch.setattr(gfl_873b414, "_stream_key", lambda device: (device, 7))
    monkeypatch.setattr(gfl_873b414, "_SCRATCH", {})
    seen = []

    def launch(fields, *, ncol, nz, closed_heat):
        seen.append(gfl_873b414._SCRATCH[0, 7])
        if fields is None:
            raise RuntimeError("a launch that stops")

    monkeypatch.setattr(gfl_873b414, "launch_lane_columns", launch)
    state, n, kme = _buffer(2), NX * NY, NZ + 1
    for fields in ({}, None):
        lease = gfl._lend_block(gfl_873b414, resident_workspace.idle_block(state), n, kme, NZ)
        lease.array((gfl_lanes.LEVEL_FIELDS,) + gfl_873b414.lane_shape(n, kme), np.float32)
        if fields is None:
            with pytest.raises(RuntimeError):
                gfl._launch_in_block(gfl_873b414, lease, fields, n, kme, NZ, False)
        else:
            gfl._launch_in_block(gfl_873b414, lease, fields, n, kme, NZ, False)
        lease.close()
        slabs, capacity, scratch, full = seen[-1]
        assert slabs == 2 * PROCESSORS and full and capacity == gfl_873b414._share_bytes(kme, NZ)
        assert np.shares_memory(scratch, state._transient_block.buffer) and not gfl_873b414._SCRATCH


def _whole(monkeypatch, capacity, *, columns=NX * NY, nz=NZ):
    """What the scheme gets from the block of a domain that no plan prepared for it: ``(lease, scratch there)``."""
    import sys
    runtime = SimpleNamespace(getDevice=lambda: 0, getDeviceProperties=lambda d: {"multiProcessorCount": PROCESSORS})
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(runtime=runtime)))
    state = _buffer(blocks=None)
    block = state._transient_block
    block.lease("mynn_pbl", capacity).close()
    return (state, *gfl._lend_spare(gfl_873b414, resident_workspace.spare_block(state), columns, nz + 1, nz))


def test_a_domain_kept_whole_lends_its_idle_block_and_the_block_keeps_its_size(monkeypatch):
    # THE BREAKAGE: 394 x 316 x 49 whole made 522 MiB of level fields beside a block of 1.8 GiB that nobody used, and
    # stopped there in its first cumulus call.
    level = gfl_lanes.level_bytes(NZ, NX * NY)
    slab = gfl._slab_bytes(gfl_873b414, NZ + 1, NZ)
    for slabs, there in ((PROCESSORS, True), (PROCESSORS // 3, False)):
        state, lease, lanes_here = _whole(monkeypatch, level + slabs * slab + 1024)
        block = state._transient_block
        asked, capacity = block.beside_radiation, block.capacity
        assert lanes_here is there
        fields = lease.array((gfl_lanes.LEVEL_FIELDS,) + gfl_873b414.lane_shape(NX * NY, NZ + 1), np.float32)
        assert np.shares_memory(fields, block.buffer)
        assert resident_workspace.spare_block(state) is None                    # Cumulus holds it now.
        lease.close()
        assert (block.capacity, block.beside_radiation, block.grows, block.overflow_bytes) == (capacity, asked, 1, 0)
    assert _whole(monkeypatch, level // 2)[1:] == (None, False)


def test_a_block_with_the_steps_own_arrays_in_it_is_not_lent():
    state = _buffer(blocks=None)
    assert resident_workspace.spare_block(state) is None                        # Nobody has made it yet.
    state._transient_block.lease("mynn_pbl", 1 << 20).close()
    assert resident_workspace.spare_block(state) is state._transient_block
    state._transient_block.keeps_views = True
    assert resident_workspace.spare_block(state) is None


CFG = RunConfig(nx=434, ny=348, nz=NZ, dx=12000., dy=12000., dt=60., moist=True, mp_physics=8, specified=True,
                cu_physics=3, sf_surface_physics=3, bl_pbl_physics=5, sf_sfclay_physics=5, num_soil_layers=9,
                ztop=20000., run_seconds=600.)


def test_the_plan_offers_fewer_columns_in_flight_for_their_time():
    walks = autoplan.gf_walks(CFG, SimpleNamespace(root_route=True), 67545)
    assert [blocks for blocks, _ in walks] == [3, 2, 1]
    assert walks[0][1] == 0. < walks[1][1] < 1.5 and 3. < walks[2][1] < 6.5             # Read: 0.5 and 3.8 ms.
    assert autoplan.gf_walks(CFG, SimpleNamespace(root_route=True), 67545, 170)[2][1] < walks[2][1] / 2
    for cfg, route in ((CFG, False), (replace(CFG, cu_physics=0), True), (replace(CFG, cu_gf_version="wrf_461"), True)):
        assert autoplan.gf_walks(cfg, SimpleNamespace(root_route=route), 67545) == ((None, 0.),)


@pytest.fixture
def model(monkeypatch, tmp_path):
    from tests.test_root_tile_price import GRELL_FREITAS, HRRR, _model
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    return _model(tmp_path, "RTX 5070 Ti", HRRR, GRELL_FREITAS, (434, 348, 12000.0))


def _experiment(domains=1, **words):
    from datetime import datetime

    from gpuwm.experiment import experiment_from_run_config
    exp = experiment_from_run_config(replace(CFG, **{"nx": 394, "ny": 316, "mp_physics": 28, **words}), datetime(2025, 7, 29))
    return replace(exp, domains=exp.domains * domains) if domains > 1 else exp


def test_the_price_has_the_level_fields_and_takes_off_what_the_block_holds(monkeypatch):
    from gpuwm.core import preflight as pf
    card = pf.DeviceLocalMemoryProfile("NVIDIA GeForce RTX 5090", 170, 1536)
    columns = 394 * 316
    level, rows = gfl_lanes.level_bytes(NZ, columns), gfl_lanes.surface_bytes(columns)
    assert level == 4 * 23 * 50 * 128 * math.ceil(columns / 128) and level > 520 << 20
    exp = _experiment(ra_physics=4, ra_rrtmg_variant="rrtmg_legacy")
    scratch = pf.gf_column_workspace_bytes(exp, profile=card)
    assert pf.cumulus_fields_bytes(exp) == level + rows
    assert pf.column_workspace_bytes(exp, profile=card) == scratch + level + rows          # A window without the plan.
    # Outside the pool: the heap a deep column spills to, and what its stack needs beyond the other kernels'.
    beside = gfl_lanes.SPILL_HEAP_BYTES + max(0, card.reservation_bytes(gfl_lanes.stack_bytes(card))
                                              - pf.kernel_local_memory_bytes(exp, profile=card))
    assert pf.cumulus_whole_bytes(exp, profile=card) == rows + beside
    whole = pf.price_cumulus_whole(_Estimate(card, level + rows + scratch), exp)
    assert whole.column_workspace_bytes == whole.non_pool_device_bytes == rows + beside
    assert pf.ReservePolicy.n0_alloc(exp, profile=card).device_overhead_bytes == (
        card.cuda_context_bytes + pf.kernel_local_memory_bytes(exp, profile=card) + rows + beside)
    # Nobody lends: another boundary layer, a second domain, the step's own arrays in the block. The older radiation
    # takes its arrays from the pool there and has given them back.
    older = dict(ra_physics=4, ra_rrtmg_variant="rrtmg_legacy")
    for other, fields in ((_experiment(bl_pbl_physics=1, sf_sfclay_physics=1, **older), 0), (_experiment(domains=2, **older), 0),
                          (_experiment(mp_physics=8, **older), level), (_experiment(mp_physics=8, ra_physics=0), level)):
        assert not pf.gf_lent_bytes(other, profile=card)
        heap_and_stack = gfl_lanes.SPILL_HEAP_BYTES + max(0, card.reservation_bytes(gfl_lanes.stack_bytes(card))
                                                          - pf.kernel_local_memory_bytes(other, profile=card))
        assert pf.cumulus_whole_bytes(other, profile=card) == scratch + rows + fields + heap_and_stack
    # RTE has that much room in its own price (12,073 MiB priced and 9,301 held with 394 x 316 x 49 and Thompson).
    assert pf.cumulus_whole_bytes(_experiment(mp_physics=8, ra_physics=4, ra_rrtmg_variant="rte-rrtmgp"), profile=card) == scratch
    assert not pf.cumulus_whole_bytes(_experiment(cu_physics=0), profile=card) and not pf.gf_lent_bytes(_experiment(cu_physics=0))
    # A block with room for the level fields and few columns beside: the scratch stays the launch's own.
    slab = gfl._slab_bytes(gfl_873b414, NZ + 1, NZ)
    for slabs, lent in ((130, level + scratch), (120, level)):
        monkeypatch.setattr(pf, "_transient_block_parts", lambda exp, **k: (0, level + 512 + slabs * slab, 0, 0, 0))
        assert pf.gf_lent_bytes(exp, profile=card) == lent


@dataclass(frozen=True)
class _Estimate:
    """The three words of an estimate that the block changes."""
    local_memory_profile: object
    column_workspace_bytes: int
    non_pool_device_bytes: int = 0

    def __post_init__(self):
        if not self.non_pool_device_bytes:
            object.__setattr__(self, "non_pool_device_bytes", self.column_workspace_bytes)


@pytest.mark.parametrize("words, launched, mib", (
    ({"cu_gf_version": "wrf_461"}, "a launch of the older Grell-Freitas", 745), ({"cu_physics": 93}, "Grell-Devenyi", 466),
    ({"cu_physics": 5}, "Grell 3D", 629)))
def test_the_other_grell_schemes_have_their_level_fields_in_the_price(words, launched, mib):
    from gpuwm.core import g3, gf, preflight as pf
    card = pf.DeviceLocalMemoryProfile("NVIDIA GeForce RTX 5090", 170, 1536)
    exp = _experiment(ra_physics=4, ra_rrtmg_variant="rrtmg_legacy", **words)
    fields = pf.cumulus_fields_bytes(exp)
    assert abs(fields / 2**20 - mib) < 20, launched
    scratch = pf.gf_column_workspace_bytes(exp, profile=card)
    assert not pf.gf_lent_bytes(exp, profile=card)
    assert pf.cumulus_whole_bytes(exp, profile=card) == scratch + fields          # The block holds the radiation's arrays.
    without = pf.column_workspace_bytes(replace(exp, domains=(replace(exp.domains[0], run=replace(
        exp.domains[0].run, cu_physics=0)),)), profile=card)
    assert pf.column_workspace_bytes(exp, profile=card) >= without + scratch + fields
    assert (gf.LAUNCH_FIELDS, gf.GD_LAUNCH_FIELDS, g3.LAUNCH_FIELDS) == (32, 20, 27)


def test_less_free_memory_makes_the_scratch_smaller_in_either_price_of_a_whole_domain(tmp_path, monkeypatch):
    from gpuwm.core import preflight as pf
    from tests.test_root_tile_price import HRRR, _experiment as from_file
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    card = pf.DeviceLocalMemoryProfile("NVIDIA GeForce RTX 5080", 84, 1536, compile_platform=("120", "13.4.92"))
    suite = {**HRRR, "mp_physics": 8, "aer_init_opt": 0, "wif_input_opt": 0, "aer_opt": 0,
             "thompson_version": "wrf_461", "thompson_fork_snow_fall": "blend", "cu_gf_version": "gfl_873b414"}
    exp = from_file(tmp_path, suite, {"cu_physics": 3}, (394, 316, 12000.0))
    kinds = set()
    for full in (pf.estimate_experiment(exp, profile=card), pf.estimate_experiment(exp, profile=card, allow_main_workspace=False)):
        kinds.add(bool(getattr(full, "whole_pool_bytes", 0)))
        for free in (6500 << 20, 7500 << 20, 9000 << 20):
            small = pf.fit_convection_scratch(full, exp, free)
            cut = full.column_workspace_bytes - small.column_workspace_bytes
            assert cut > 256 << 20
            assert small.peak_envelope_bytes <= full.peak_envelope_bytes - cut
    assert kinds == {True, False}


def test_the_stack_of_the_columns_follows_the_compiler(monkeypatch):
    from gpuwm.core import preflight as pf
    def card(build):
        return pf.DeviceLocalMemoryProfile("NVIDIA GeForce RTX 5090", 170, 1536, compile_platform=("120", build))
    stacks = [gfl_lanes.stack_bytes(card(build)) for build in ("13.4.92", "13.2.86", "12.9.86")]
    assert stacks == [4720, 5064, 5712]
    assert gfl_lanes.stack_bytes(card("14.1.0")) == 5712
    assert gfl_lanes.stack_bytes(replace(card("13.4.92"), compile_platform=("89", "13.4.92"))) == 5352
    for installed, stack in (("13.4.92", 5352), ("12.9.86", 5712), ("", 5712)):            # The card is not known.
        monkeypatch.setattr(gfl_lanes, "_installed_nvrtc", lambda: installed)
        assert gfl_lanes.stack_bytes() == stack
    exp = _experiment(ra_physics=4, ra_rrtmg_variant="rrtmg_legacy")
    older, newer = (pf.cumulus_whole_bytes(exp, profile=card(build)) for build in ("12.9.86", "13.4.92"))
    assert older - newer == (stacks[2] - stacks[0]) * 170 * 1536


def test_the_scratch_a_launch_keeps_is_a_quarter_of_what_its_lease_leaves(monkeypatch):
    # THE BREAKAGE: under a lease of 14,000 MiB on a card with more free, a quarter of the card's free memory was taken.
    import sys
    pool = SimpleNamespace(get_limit=lambda: limit, used_bytes=lambda: 6 << 30)
    runtime = SimpleNamespace(memGetInfo=lambda: (20 << 30, 32 << 30), getDeviceProperties=lambda d: {"multiProcessorCount": 170})
    driver = SimpleNamespace(occupancyMaxActiveBlocksPerMultiprocessor=lambda *a: 3)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        cuda=SimpleNamespace(runtime=runtime, driver=driver), get_default_memory_pool=lambda: pool,
        empty=lambda n, dtype: SimpleNamespace(nbytes=n), uint8=np.uint8))
    monkeypatch.setattr(gfl_873b414, "_stream_key", lambda device: (device, 7))
    slab = gfl._slab_bytes(gfl_873b414, NZ + 1, NZ)
    for limit, taken in ((0, 4 << 30), (12 << 30, (6 << 30) // 4)):
        monkeypatch.setattr(gfl_873b414, "_SCRATCH", {})
        blocks, _ = gfl_873b414._column_scratch(0, SimpleNamespace(ptr=0), 1000, gfl_873b414._share_bytes(NZ + 1, NZ))
        assert blocks == taken // slab


def test_what_the_price_counts_in_the_block_the_run_finds_there():
    # The run asks with its own columns and block; the price leaves it a tenth of the slabs to miss.
    for spare in range(0, 400, 7):
        for columns, processors in ((394 * 316, 170), (160 * 160, 70), (90 * 90, 188)):
            if gfl_lanes.spare_is_enough(spare, columns, processors, least=gfl_lanes.SPARE_LEAST_PRICED):
                assert gfl_lanes.spare_is_enough(math.floor(.9 * spare), columns, processors)
    assert not gfl_lanes.spare_is_enough(None, 1, 1)


def test_the_price_holds_the_lanes_once_and_not_beside_the_block(model):
    from gpuwm.core import preflight as pf
    price = lambda m, buffers=2: m.vram_bytes(NX * NY * NZ, buffers, (NX, NY))
    own = pf.gf_column_workspace_bytes(replace(model.experiment, domains=(replace(
        model.domain_config, run=replace(model.cfg, nx=NX, ny=NY)),)), profile=model.profile)
    beside, inside = price(model), [price(model.with_gf_blocks(b)) for b in (3, 2, 1)]
    assert inside == sorted(inside, reverse=True) and inside[0] < beside
    assert beside - inside[2] > own                       # Two buffers: more than one of the two workspaces is gone.
    terms = model.with_gf_blocks(1).buffer_terms(NX * NY * NZ, (NX, NY))
    assert terms["column_workspace_bytes"] == model.buffer_terms(NX * NY * NZ, (NX, NY))["column_workspace_bytes"] - own


def test_a_wider_walk_of_the_boundary_layer_never_lowers_the_price(model):
    for blocks in (None, 1, 3):
        prices = [model.with_mynn_width(w).with_gf_blocks(blocks).vram_bytes(285 * 237 * NZ, 1, (285, 237))
                  for w in (8192, 16384, 32768)]
        assert prices == sorted(prices), blocks


def test_two_buffers_have_to_win_clearly():
    assert math.isclose(autoplan.TWO_BUFFER_LEAD, 1.08)
