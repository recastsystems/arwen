"""The memory price carries the legacy RRTMG width the call takes on the card.

Breakage (D2, 2026-11-12): ``gpuwm check --met-em`` priced the 150 x 150 x 49
OKC met_em case (Thompson, YSU, legacy RRTMG) at 6.29 GiB, and the forecast
reached 10.40 GiB on an RTX 5090.  The live call widens its engine chunk to
four waves when the card has room (``RRTMGLegacyRadiation._wide_chunk``); the
estimator priced one wave: 2.00 GiB of radiation workspace against 6.0 GiB
live in the pool.  The estimator now asks the same rule with the card's free
bytes, so the price is the width the run takes.

The free figures below are the ones measured on 12 Nov, less the stack
5d65af3602 (29 Nov) released: HAILCAST's arrays left the stack, its frame
went from 7,392 B to 112 B, and the run's largest frame is now 3,528 B, so
the process reserves 3,864 B less on each of the reference card's 261,120
resident threads.  That much more is free at the radiation call for the
same card, so each step the call and the price take sits that much lower.
The peak is the OKC run's own (15 Dec 2026, an RTX 5090, GPUWM_RRTMG_FAST=0 so that the ordinary modules ran, as every run did by default on 12 Nov: 9,856,614,400 B, with all 120 calls at 8,192 columns).
"""
from __future__ import annotations

import ast
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm.config import RunConfig
from gpuwm.core import preflight as pf
from gpuwm.core import rrtmg_legacy as legacy
from gpuwm.core.streaming import planner_machine
from gpuwm.experiment import experiment_from_run_config

GIB = 1 << 30
ROOT = Path(__file__).resolve().parents[1]

#: The local-memory reservation 5d65af3602 released on the reference card:
#: (7,392 - 3,528) B x 261,120 resident threads.
RELEASED_STACK_BYTES = 1_008_967_680
#: The OKC run's whole-process peak (NVML, this process) on an RTX 5090.
PEAK = 9_856_614_400


def _today(free_gib):
    """A card free figure measured on 12 Nov, as the same room reads today."""
    return int(free_gib * GIB) - RELEASED_STACK_BYTES


def _okc_shape():
    """The OKC case's shape and physics: 150 x 150 x 49, mp 8, YSU, RRTMG 4/4."""
    cfg = RunConfig(nx=150, ny=150, nz=49, dx=3000.0, dy=3000.0,
                    ztop=20000.0, dt=12.0, run_seconds=21600.0,
                    moist=True, moist_cq=True, mp_physics=8,
                    bl_pbl_physics=1, ra_lw_physics=4, ra_sw_physics=4,
                    ra_rrtmg_variant="rrtmg_legacy")
    return experiment_from_run_config(cfg, datetime(2024, 5, 25, 18))


def _phases(exp, free_gib, alloc_budget_bytes=None):
    profile = pf.card_local_memory_profile(None)
    machine = (None if free_gib is None else planner_machine(
        vram_bytes=_today(free_gib), name="test card", device_profile=profile))
    leg = {} if alloc_budget_bytes is None else {"alloc_budget_bytes": alloc_budget_bytes}
    return pf.estimate_phases(exp, source=None, forcing_interval_seconds=3600.0,
                              profile=profile, machine=machine, **leg)


def _legacy_call(exp, width):
    dc = exp.domains[0]
    profile = pf.card_local_memory_profile(None)
    return legacy.legacy_radiation_vram_bytes(
        ncol=dc.run.nx * dc.run.ny, nz=dc.run.nz, p_top=exp.vertical.p_top,
        column_chunk=width, resident_threads=profile.resident_thread_capacity)


def test_the_okc_price_is_above_the_peak_the_run_measured():
    """The run reached 10.40 GiB (NVML, this process) on a 5090 with 30.9 GiB
    free on 12 Nov, and 9.18 GiB on the cut head; the check priced 6.29.
    The price must sit above it, a few % up."""
    envelope = _phases(_okc_shape(), 30.9).forecast_envelope_bytes
    assert PEAK < envelope < 1.10 * PEAK


def test_a_card_with_room_is_priced_at_the_four_wave_width_the_call_takes():
    exp = _okc_shape()
    base = legacy.legacy_saturation_chunk(
        pf.card_local_memory_profile(None).resident_thread_capacity)
    assert base == 2048                      # one wave on the reference card
    wide = _phases(exp, 30.9).forecast
    assert wide.legacy_radiation_widths == (4 * base,)
    assert wide.workspace_bytes == _legacy_call(exp, 4 * base)
    # The one-wave price was 2.0 GiB; the four-wave call holds 6.2 GiB, and
    # the run measured 6.0 GiB of radiation transient in the pool.
    assert round(_legacy_call(exp, None) / GIB, 1) == 2.0
    assert round(wide.workspace_bytes / GIB, 1) == 6.2
    # The whole-process envelope now sits above the measured peak.
    assert PEAK < wide.peak_envelope_bytes < 1.10 * PEAK


def test_the_price_steps_down_to_the_width_that_fits_and_never_past_the_budget():
    exp = _okc_shape()
    two = _phases(exp, 9.0)
    assert two.forecast.legacy_radiation_widths == (4096,)
    assert two.forecast.legacy_radiation_take_widths == ()   # the call takes that too
    one = _phases(exp, 7.0)
    assert one.forecast.legacy_radiation_widths == ()
    assert one.forecast.workspace_bytes == _legacy_call(exp, None)
    # Four waves priced in full are over an 11.4 GiB card's whole-process
    # budget, and two fit: the forecast needs the two-wave price.
    assert _phases(exp, 11.4).forecast.legacy_radiation_widths == (4096,)
    # The width never prices a run over the card it was chosen for when one
    # wave fits it.
    for free_gib in (7.0, 9.0, 11.4, 12.0, 16.0, 30.9):
        phases = _phases(exp, free_gib)
        assert phases.forecast_envelope_bytes <= _today(free_gib) - pf.EXTERNAL_MARGIN_BYTES


def test_where_the_price_steps_down_the_width_the_call_still_takes_is_recorded():
    """The call does not step down with the price.  Measured on an
    RTX 5090 (2026-11-12, a ballast leaving 11.40 GiB free): the OKC run
    took 8,192 columns and the process reached 10.40 GiB, where the
    stepped-down price said 7.59 GiB with 3.31 to spare.  With 10.60 GiB
    free it reached the same 10.40 GiB and left 0.20."""
    exp = _okc_shape()
    tight = _phases(exp, 11.4).forecast
    assert tight.legacy_radiation_widths == (4096,)
    assert tight.legacy_radiation_take_widths == (8192,)
    assert tight.peak_envelope_bytes < PEAK                 # the need, which fits
    assert PEAK < tight.legacy_radiation_take_envelope_bytes < 1.10 * PEAK
    # The take's envelope is the price the same call has on a card with room.
    assert (tight.legacy_radiation_take_envelope_bytes
            == _phases(exp, 30.9).forecast_envelope_bytes)
    # One wave priced, two taken.
    small = _phases(exp, 7.8).forecast
    assert small.legacy_radiation_widths == ()
    assert small.legacy_radiation_take_widths == (4096,)
    # No take is recorded where the price already is the take, or where
    # nothing wider than one wave can be taken.
    assert _phases(exp, 30.9).forecast.legacy_radiation_take_widths == ()
    assert _phases(exp, 6.0).forecast.legacy_radiation_take_widths == ()
    note = pf.legacy_take_note(tight)
    assert "d01 8192 columns per engine chunk where 4096 are priced" in note
    assert f"{tight.legacy_radiation_take_envelope_bytes / GIB:.2f} GiB" in note
    assert "d01 4096 columns per engine chunk where one wave is priced" in pf.legacy_take_note(small)
    assert pf.legacy_take_note(_phases(exp, 30.9).forecast) is None


def test_the_free_figure_a_door_read_through_its_own_context_still_finds_the_take():
    """With 10.60 GiB free on the card, `gpuwm check` read 10.11 GiB: its
    own CUDA context held the rest, and the forecast found it free again
    and took four waves (10.40 GiB).  Asked with 10.11 alone, the call's
    rule answers two waves; the door gives the reading with that context
    added back (DeviceLocalMemoryProfile.free_before_own_context)."""
    exp = _okc_shape()
    dc = exp.domains[0]
    profile = pf.card_local_memory_profile(None)
    assert profile.own_context_bytes > 0
    seen = _phases(exp, 10.11 + profile.own_context_bytes / GIB).forecast
    beside = seen.envelope_intercept_bytes + seen.resident_bytes
    terms = dict(ncol=dc.run.nx * dc.run.ny, nz=dc.run.nz, p_top=exp.vertical.p_top,
                 ncol_day=None, base=2048,
                 resident_threads=profile.resident_thread_capacity)
    assert legacy.legacy_wide_chunk_width(
        free_bytes=_today(10.11) - beside, **terms) == 4096
    assert legacy.legacy_wide_chunk_width(
        free_bytes=_today(10.60) - beside, **terms) == 8192
    assert seen.legacy_radiation_take_widths == (8192,)
    assert seen.legacy_radiation_take_envelope_bytes > PEAK


def test_the_width_never_fails_an_allocation_leg_that_one_wave_passes():
    """`gpuwm check` has a second budget, its allocation leg's.  Stepped down
    on the envelope alone, the full CONUS HRRR recipe on a 96 GB card was
    priced at two waves, 89.76 GiB against that leg's 88.97 GiB, and the
    check refused a forecast `gpuwm go` admits
    (test_check_chained_forcing_slots, which the first D2 change broke)."""
    exp = _okc_shape()
    four = _phases(exp, 30.9).forecast.alloc_estimate_bytes
    two = _phases(exp, 9.0).forecast.alloc_estimate_bytes
    one = _phases(exp, None).forecast.alloc_estimate_bytes
    assert one < two < four
    # The card has room for four waves; the leg's budget decides the price.
    roomy = _phases(exp, 30.9, four).forecast
    assert roomy.legacy_radiation_widths == (8192,)
    assert roomy.legacy_radiation_take_widths == ()
    under_four = _phases(exp, 30.9, four - 1).forecast
    assert under_four.legacy_radiation_widths == (4096,)
    assert under_four.alloc_estimate_bytes == two
    assert under_four.legacy_radiation_take_widths == (8192,)
    under_two = _phases(exp, 30.9, two - 1).forecast
    assert under_two.legacy_radiation_widths == ()
    assert under_two.alloc_estimate_bytes == one
    assert under_two.legacy_radiation_take_widths == (8192,)
    # One wave over the leg's budget too: the one-wave price, refused as
    # before, and nothing said about a take.
    refused = _phases(exp, 30.9, one - 1).forecast
    assert refused.legacy_radiation_widths == ()
    assert refused.alloc_estimate_bytes == one
    assert refused.legacy_radiation_take_widths == ()


def test_the_note_names_the_free_memory_where_the_take_is_over_it():
    """A process cannot hold more than the card has free: the note read "can
    come to hold 95.67 GiB" beside "94.42 GiB free" on the HRRR recipe."""
    tight = _phases(_okc_shape(), 11.4).forecast
    take = tight.legacy_radiation_take_envelope_bytes
    under = pf.legacy_take_note(tight, take + 1)
    assert f"can come to hold {take / GIB:.2f} GiB" in under
    assert under == pf.legacy_take_note(tight)
    over = pf.legacy_take_note(tight, _today(10.11))
    assert f"can come to fill the {_today(10.11) / GIB:.2f} GiB this card has free" in over
    assert "place no other job beside it" in over
    assert "can come to hold" not in over
    assert "d01 8192 columns per engine chunk where 4096 are priced" in over


def test_no_card_keeps_the_one_wave_price():
    exp = _okc_shape()
    plain = _phases(exp, None).forecast
    assert plain.legacy_radiation_widths == ()
    assert plain.workspace_bytes == _legacy_call(exp, None)


def test_the_live_call_and_the_price_ask_one_rule():
    """``_wide_chunk`` delegates to ``legacy_wide_chunk_width``; the loop
    that picked the width is not written twice."""
    tree = ast.parse((ROOT / "gpuwm/core/rrtmg_legacy.py").read_text(encoding="utf-8"))
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "_wide_chunk")
    called = {node.func.id for node in ast.walk(method)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert "legacy_wide_chunk_width" in called
    assert not any(isinstance(node, ast.For) for node in ast.walk(method))
    # The rule itself: widest first, margin kept, None when one wave covers.
    kw = dict(nz=49, p_top=5000.0, ncol_day=None, base=2048)
    need4 = legacy.legacy_radiation_vram_bytes(ncol=22500, nz=49, p_top=5000.0,
                                                column_chunk=8192)
    assert legacy.legacy_wide_chunk_width(
        ncol=22500, free_bytes=need4 + (1 << 30), **kw) == 8192
    assert legacy.legacy_wide_chunk_width(
        ncol=22500, free_bytes=need4 + (1 << 30) - 1, **kw) == 4096
    assert legacy.legacy_wide_chunk_width(ncol=2048, free_bytes=1 << 40, **kw) is None
    assert legacy.legacy_wide_chunk_width(ncol=22500, free_bytes=None, **kw) is None


@pytest.mark.parametrize("levels", (64, 129, 300))
def test_a_call_without_room_for_one_wave_takes_the_widest_part_of_it_that_fits(levels):
    """200 x 200 x 129 in two windows: one wave asked for 1.2 GB more than the pool could give, and the run stopped."""
    call = dict(ncol=32096, nz=levels, p_top=5000.0, ncol_day=None, resident_threads=84 * 1536)
    price = lambda width=None: legacy.legacy_radiation_vram_bytes(column_chunk=width, **call)
    width = lambda room: legacy.legacy_narrow_chunk_width(base=1024, room_bytes=room, **call)
    assert price() > price(1024) > price(512) > price(256) == legacy.legacy_least_call_bytes(
        ncol=32096, nz=levels, p_top=5000.0, resident_threads=84 * 1536)
    assert width(None) is None and width(price()) is None      # one wave fits: the call goes on as before
    assert [width(price() - 1), width(price(1024) - 1), width(price(512)), width(price(512) - 1), width(0)] == [
        1024, 512, 512, 256, 256]


@pytest.mark.parametrize("levels,kept", ((64, 0), (107, 0), (108, 1), (200, 1)))
def test_a_deep_call_does_not_take_the_last_of_the_card(monkeypatch, levels, kept):
    """160 x 160 x 200 on 7,168 MiB: the call filled the card to 7 MiB, and what the driver makes itself had no room."""
    from gpuwm.core import rrtmg_sw
    room, keep, mib = SimpleNamespace(bytes=0), kept * legacy.DRIVER_ROOM_BYTES, 2 ** 20
    pool = SimpleNamespace(free_all_blocks=lambda: None, get_limit=lambda: 0, total_bytes=lambda: 0)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(get_default_memory_pool=lambda: pool, cuda=SimpleNamespace(
        get_current_stream=lambda: SimpleNamespace(ptr=0), runtime=SimpleNamespace(memGetInfo=lambda: (room.bytes, 0)))))
    monkeypatch.setattr(rrtmg_sw, "sw_batch_free_device_bytes", lambda cp: room.bytes)
    monkeypatch.setattr(legacy, "_cuda_sw", lambda tables: SimpleNamespace(_fused_sw_ok=lambda: False))
    monkeypatch.setattr("gpuwm.core.rrtmg_fast.sw_fused_limit", lambda: 0)
    monkeypatch.setattr(legacy._lw, "LW_BATCH_COLUMN_CHUNK", 1024)
    monkeypatch.setattr(legacy, "legacy_radiation_vram_bytes", lambda *, column_chunk=None, **_: (column_chunk or 1024) * mib)
    engine = SimpleNamespace(_C=None, longwave=True, shortwave=True, o3input=2, aer_opt=0, _sw_tables=None)

    def width(free):
        room.bytes = free
        return legacy.RRTMGLegacyRadiation._narrow_chunk(engine, 32096, levels, 5000.0, None)
    assert [width(512 * mib + keep), width(512 * mib + keep - 1), width(0)] == [512, 256, 256]


def test_the_live_call_asks_the_narrow_rule_first():
    tree = ast.parse((ROOT / "gpuwm/core/rrtmg_legacy.py").read_text(encoding="utf-8"))
    method = {node.name: ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert method["_wide_chunk"].index("_narrow_chunk(") < method["_wide_chunk"].index("legacy_wide_chunk_width(")
    assert "legacy_narrow_chunk_width(" in method["_narrow_chunk"]


#: The same case on the route fast numerics take by default since 3.0.13, GPUWM_RRTMG_FAST's fused
#: kernels: the whole-process peak (NVML, this process) on an RTX 5090, 15 Dec 2026, 6 h, rc 0.
FAST_PEAK = 5_716_836_352


@pytest.fixture
def fast_numerics(monkeypatch):
    """The process as ArWen's doors run it by default: fast numerics with the fast defaults on."""
    from gpuwm import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    for name in ("GPUWM_RRTMG_FAST", "GPUWM_WRF_EXACT", "GPUWM_FWD_SPEED_ALL"):
        monkeypatch.delenv(name, raising=False)


def test_the_default_route_is_priced_at_the_fused_kernels_it_runs(fast_numerics):
    """Fast numerics run legacy RRTMG's fused kernels (GPUWM_RRTMG_FAST, the default since 3.0.13),
    which take none of the ordinary solver's per-g-point slots.  Priced as the ordinary pair, the OKC
    case was charged 10.01 GiB on a card with room, against the 5.32 GiB the run reached, so a gate
    on that price refuses runs the card holds.  The price must sit above the fused run's peak, a few
    % up."""
    envelope = _phases(_okc_shape(), 30.9).forecast_envelope_bytes
    assert FAST_PEAK < envelope < 1.10 * FAST_PEAK


@pytest.mark.parametrize("ordinary", ["GPUWM_RRTMG_FAST=0", "GPUWM_NUMERICS=strict",
                                      "GPUWM_WRF_EXACT=1"])
def test_every_road_to_the_ordinary_modules_keeps_their_price(fast_numerics, monkeypatch, ordinary):
    """The switch off by name, strict numerics and WRF-exact run the ordinary modules, so they keep
    the ordinary price, above the peak the ordinary run measured."""
    name, value = ordinary.split("=")
    monkeypatch.setenv(name, value)
    envelope = _phases(_okc_shape(), 30.9).forecast_envelope_bytes
    assert PEAK < envelope < 1.10 * PEAK


def _deep_shape(levels):
    from dataclasses import replace
    cfg = replace(_okc_shape().root.run, nx=200, ny=160, nz=levels, run_seconds=3600.0)
    return experiment_from_run_config(cfg, datetime(2023, 3, 31, 18))


def _whole(exp, free_bytes):
    return pf.estimate_experiment(exp, profile=pf.card_local_memory_profile(None), card_free_bytes=int(free_bytes))


@pytest.mark.parametrize("levels", (129, 200, 300))
def test_a_whole_domain_above_107_levels_is_priced_at_the_piece_its_card_gives(fast_numerics, levels):
    """Where one wave does not fit, the price steps down as the call does, and never below what the call takes at least.

    Breakage: 200 x 160 x 200 with the older RRTMG was refused on 12,000 MiB at 13.35 GiB. The run held 8.8 GiB.
    """
    exp = _deep_shape(levels)
    run = exp.root.run
    least = legacy.legacy_least_call_bytes(
        ncol=run.nx * run.ny, nz=run.nz, p_top=exp.vertical.p_top, fast=None,
        resident_threads=pf.card_local_memory_profile(None).resident_thread_capacity)
    wave = pf.estimate_experiment(exp, profile=pf.card_local_memory_profile(None))
    margin = pf.EXTERNAL_MARGIN_BYTES
    tight = _whole(exp, wave.peak_envelope_bytes + margin - 1)
    assert least <= tight.workspace_bytes < wave.workspace_bytes
    assert tight.peak_envelope_bytes < wave.peak_envelope_bytes
    # The widest piece that fits, not the narrowest.
    assert _whole(exp, tight.peak_envelope_bytes + margin).peak_envelope_bytes == tight.peak_envelope_bytes
    smallest = _whole(exp, 1 << 30)
    assert smallest.workspace_bytes == least
    assert _whole(exp, smallest.peak_envelope_bytes + margin).peak_envelope_bytes == smallest.peak_envelope_bytes


def test_a_whole_domain_with_the_fused_kernels_keeps_its_price(fast_numerics):
    """Up to 107 levels no wave is cut: a card too small is told the one-wave price."""
    for levels in (49, 100, 107):
        exp = _deep_shape(levels)
        wave = pf.estimate_experiment(exp, profile=pf.card_local_memory_profile(None))
        assert _whole(exp, 1 << 30).peak_envelope_bytes == wave.peak_envelope_bytes


@pytest.mark.parametrize("levels", (129, 200, 300))
def test_the_start_door_admits_a_whole_domain_at_the_narrower_piece(fast_numerics, levels):
    """The door asked without the card's figure: 200 x 160 x 200 was refused at 13.35 GiB after the check said 9.99."""
    from gpuwm.core import streaming
    exp = _deep_shape(levels)
    profile = pf.card_local_memory_profile(None)
    wave = pf.estimate_experiment(exp, profile=profile).peak_envelope_bytes
    least = _whole(exp, 1 << 30).peak_envelope_bytes
    door = lambda free: streaming.admit_resident_road(
        exp, None, machine=planner_machine(vram_bytes=int(free), name="test card", device_profile=profile),
        forcing_intervals=2, pin_width=False)
    record = door((wave + least) // 2)
    assert record["fits"] and record["need_bytes"] < wave
    with pytest.raises(Exception, match="peak envelope"):
        door(least // 2)


def test_the_tree_door_asks_with_the_card_as_the_check_does(fast_numerics, monkeypatch):
    """`gpuwm run --met-em` with a nest prices the tree by its own function, which has to be given the card's figure.

    Without it the check named the narrower piece and the door the whole wave, and the tree went in tiles.
    """
    from dataclasses import replace
    from gpuwm import prepared_domain_tree_forecast as tree
    from gpuwm.core import streaming
    exp = _deep_shape(200)
    nest = replace(exp.root, grid_id=2, parent_id=1, i_parent_start=40, j_parent_start=30, parent_grid_ratio=3,
                   run=replace(exp.root.run, nx=120, ny=120, dx=1000.0, dy=1000.0, dt=4.0, grid_id=2))
    exp = replace(exp, domains=(exp.root, nest))
    profile = pf.card_local_memory_profile(None)
    price = lambda **card: tree._door_estimate(exp, profile=profile, forcing_intervals=2, **card).peak_envelope_bytes
    wave, least = price(), price(card_free_bytes=1 << 30)
    assert least < wave
    card = planner_machine(vram_bytes=(wave + least) // 2, name="test card", device_profile=profile)
    monkeypatch.setattr(streaming, "cold_admission_machine", lambda *args, **kwargs: card)

    def tiles(*args, **kwargs):
        raise AssertionError("the tree fits whole at the narrower piece")
    monkeypatch.setattr(tree, "_external_door_streams", tiles)
    tree.admit_tiles_before_preparing(exp, door="test door", initialization_type=object,
                                      boundary_interval_seconds=3600.0, forcing_intervals=2)


def _with_a_nest(moves, free_bytes, limit=None):
    """How a main domain with a nest of 300 x 300 is planned in 'auto' on a card with this much free: whole or not."""
    from dataclasses import replace

    from gpuwm.core import streaming as st
    from gpuwm.experiment import load_experiment
    from tilestream.autoplan import Machine

    exp = load_experiment(ROOT / "configs" / "gfs_wrf_hierarchy_proof.toml")
    root, nest = exp.domains
    nest = replace(nest, run=replace(nest.run, nx=300, ny=300, mp_physics=root.run.mp_physics,
                                     ra_lw_physics=4, ra_sw_physics=4))
    exp = replace(exp, domains=(root, nest), feedback=0,
                  tiles=st.StreamingOptions(mode="auto", vram_budget_bytes=limit))
    nodes = st.cold_tree_admission_nodes(exp)
    if moves:
        nodes[1]._streamed_reconstruction_required = True
        nodes[1]._reconstruction_p_top = float(exp.vertical.p_top)
    profile = pf.DeviceLocalMemoryProfile("RTX 5080", 84, 1536, compile_platform=("120", "13.4.92"))
    try:
        tree = st.cold_tree_streaming_decision(exp, nodes, machine=Machine(
            int(free_bytes), 256 * GIB, device_profile=profile, vram_headroom=0.0))
    except st.StreamingRefused:
        return False
    if limit is not None and free_bytes > 2 * limit:
        # The card has room for four waves, and the run is told what the limit leaves its pool.
        room = tree.decided[0][-1].detail["resident_admission"]["pool_room_bytes"]
        assert 0 < room < limit
    return not any(decision.stream for *_, decision in tree.decided)


@pytest.mark.parametrize("moves", [True, False])
def test_what_runs_whole_on_a_card_runs_whole_on_every_larger_one(moves):
    # Before: with a nest that moves whole on 9.5 GB, in windows on 10 and 10.5, whole again on 11.
    whole = [_with_a_nest(moves, half * 5e8) for half in range(14, 27)]
    assert whole[-1] and not whole[0]
    assert whole == sorted(whole)


def test_a_limit_means_the_same_on_a_larger_card():
    # Before: a run that fits whole under a limit of 8.5 GB on a card with 9 went into windows on one with 16.
    found = {card: _with_a_nest(False, card * 1e9, limit=int(8.5e9)) for card in (9, 10, 12, 16, 24)}
    assert found == dict.fromkeys(found, True)


def test_a_call_widens_only_into_what_a_limit_leaves_the_pool(monkeypatch):
    cp = pytest.importorskip("cupy")
    from gpuwm.core import card_room
    call = object.__new__(legacy.RRTMGLegacyRadiation)
    call.__dict__.update(column_chunk=None, longwave=True, shortwave=True, o3input=0, aer_opt=0, _C=legacy._lw_coeffs())
    monkeypatch.setattr(type(call), "_narrow_chunk", lambda *a, **k: None)
    monkeypatch.setattr(legacy._sw, "sw_batch_free_device_bytes", lambda *a, **k: 40 * GIB)
    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: SimpleNamespace(used_bytes=lambda: 2 * GIB))
    monkeypatch.setattr(card_room, "_LIMIT", None)
    ask = lambda: legacy.RRTMGLegacyRadiation._wide_chunk(call, 90_000, 49, 5000.0, 90_000)
    widest = ask()
    card_room.keep_within(3 * GIB)
    assert widest and ask() is None                 # 1 GiB is left: one wave
    card_room.keep_within(40 * GIB)
    assert ask() == widest


def test_a_history_frame_takes_only_what_a_limit_leaves_the_pool(monkeypatch):
    cp = pytest.importorskip("cupy")
    from gpuwm.core import card_room
    from gpuwm.io import wrfout
    monkeypatch.setattr(cp.cuda.runtime, "memGetInfo", lambda: (10 * GIB, 16 * GIB))
    monkeypatch.setattr(cp, "get_default_memory_pool", lambda: SimpleNamespace(total_bytes=lambda: 4 * GIB))
    monkeypatch.setattr(card_room, "_LIMIT", None)
    assert wrfout._history_snapshot_budget() == 9 * GIB
    for limit, frame in ((4.5, 0.5), (4, 0), (3, 0), (40, 9)):
        card_room.keep_within(int(limit * GIB))
        assert wrfout._history_snapshot_budget() == int(frame * GIB)


@pytest.mark.parametrize("nz", [49, 200])
def test_an_estimate_is_within_a_budget_where_the_one_of_a_card_that_small_is(nz):
    from dataclasses import replace

    exp = _okc_shape()
    exp = replace(exp, domains=tuple(replace(dc, run=replace(dc.run, nz=nz)) for dc in exp.domains)) if nz != 49 else exp
    profile = pf.card_local_memory_profile(None)

    def on(free):
        return pf.estimate_experiment(exp, profile=profile, card_free_bytes=int(free))
    large, fits = on(80 * GIB), []
    for half in range(4, 60):
        budget = half * GIB // 2 - pf.EXTERNAL_MARGIN_BYTES
        within = pf.estimate_within(large, budget).peak_envelope_bytes
        fits.append(within <= budget)
        assert fits[-1] == (on(half * GIB // 2).peak_envelope_bytes <= budget)
        if within > budget:
            assert within < large.peak_envelope_bytes           # the narrowest there is
    assert fits == sorted(fits) and fits[-1] and not fits[0]
