"""A program's own CUDA context is charged once: by the price, not by the free memory too."""
from __future__ import annotations

import json
import sys
from dataclasses import fields, replace
from datetime import datetime
from types import SimpleNamespace

import pytest

from gpuwm import downscale_pricing
from gpuwm.config import RunConfig
from gpuwm.core import device_probe, preflight, regional_speed, streaming
from gpuwm.core.device_inventory import CONTEXT_RUNTIME_GROWTH_BYTES
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from gpuwm.experiment import experiment_from_run_config
from gpuwm.physics_compat import single_domain_runtime_switches
from tilestream import autoplan, device_window

MIB = 1 << 20
TOTAL = 16303 * MIB
CARD = replace(preflight.MEASURED_LOCAL_MEMORY_PROFILE, name="test card", multiprocessor_count=84,
               compile_platform=("120", "13.4.92"))
OWN = CARD.own_context_bytes


@pytest.fixture(autouse=True)
def as_a_run_door(monkeypatch):
    monkeypatch.setattr(streaming, "_host_total_bytes", lambda: 128 << 30)
    monkeypatch.setattr(preflight, "host_available_bytes", lambda *a, **k: 120 << 30)
    for name in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT", "GPUWM_NO_LOCAL_GPU"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(regional_speed.FAST_DEFAULTS_ENV, "1")


def _put_in_a_card(monkeypatch, free):
    class Device:
        pci_bus_id = "00000000:04:00.0"

        def __init__(self, number=0):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    runtime = SimpleNamespace(
        memGetInfo=lambda: (free, TOTAL), deviceGetLimit=lambda which: 1024, is_hip=False,
        getDeviceProperties=lambda number: {"name": b"test card", "multiProcessorCount": 84,
                                            "maxThreadsPerMultiProcessor": 1536})
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(Device=Device, runtime=runtime)))
    monkeypatch.setattr(preflight, "cap_free_to_device_wide", lambda free, **_: (free, False))
    monkeypatch.setattr(preflight, "release_unreachable_device_memory", lambda *_: None)
    monkeypatch.setattr(preflight, "read_compile_platform", lambda: CARD.compile_platform)


def _card_that_reads(monkeypatch, free):
    with monkeypatch.context() as only_for_the_reading:
        _put_in_a_card(only_for_the_reading, free)
        return autoplan.Machine.detect(host_bytes=128 << 30)


def test_what_is_added_is_the_context_without_its_growth():
    assert OWN == CARD.cuda_context_bytes - CONTEXT_RUNTIME_GROWTH_BYTES == 2304 * 84 * 1536
    assert CARD.free_before_own_context(8000 * MIB) == 8000 * MIB + OWN
    assert CARD.free_before_own_context(TOTAL - MIB, TOTAL) == TOTAL       # never more than the card has
    assert replace(CARD, backend="hip").own_context_bytes == 0             # no reading there says how much it is


def test_a_domain_that_fits_beside_one_context_runs_whole(monkeypatch):
    """292 x 234 x 200 on a 16 GB card: two tiles, for want of memory that was the program's own."""
    switches = single_domain_runtime_switches("thompson-mp8-mynn-mynn-ruc-monthly-rrtmg-legacy-v1")
    size = dict(nx=292, ny=234, nz=200, dx=3000.0, dy=3000.0, ztop=20000.0, dt=15.0, run_seconds=3600.0, moist=True,
                specified=True)
    exp = experiment_from_run_config(RunConfig(**{**size, **{k: v for k, v in switches.items() if k not in size}}),
                                     datetime(2023, 3, 31, 18))
    exp = replace(exp, vertical=replace(exp.vertical, p_top=5000.0), tiles=streaming.StreamingOptions(mode="auto"))
    options = streaming.options_for_domain(exp.root, exp.tiles)

    def asked(machine):
        with mynn_pricing_memory(total_bytes=TOTAL, free_bytes=int(machine.vram_bytes)):
            estimate = streaming.cold_single_domain_admission(exp, machine=machine, options=options)
            return streaming.cold_single_domain_decision(exp, machine=machine, options=options, estimate=estimate)

    def named(free):
        return streaming.planner_machine(vram_bytes=free, name="named card", device_profile=CARD)

    read = 15450 * MIB
    assert asked(named(read)).stream                                # the answer for a card with only that much free
    assert not asked(_card_that_reads(monkeypatch, read)).stream    # the card had more before the program was on it
    for read in (8000 * MIB, 12000 * MIB):
        run, review = asked(_card_that_reads(monkeypatch, read)), asked(named(read + OWN))
        assert (run.stream, run.ntiles, run.tile_nx, run.tile_ny) == (
            review.stream, review.ntiles, review.tile_nx, review.tile_ny)


@pytest.mark.parametrize("on_card, added", [(True, OWN), (False, 0), (None, 0)])
def test_the_short_probe_gives_the_figure_of_the_run(on_card, added):
    told = {"free_bytes": 8000 * MIB, "total_bytes": TOTAL, "profile": {
        "name": "test card", "multiprocessor_count": 84, "max_threads_per_multiprocessor": 1536,
        "default_stack_limit_bytes": 1024, "compile_platform": ["120", "13.4.92"]}}
    if on_card is not None:
        told["own_context_on_card"] = on_card
    answer = SimpleNamespace(returncode=0, stdout=json.dumps(told) + "\n", stderr="")
    assert device_probe.device_memory_probe_subprocess(run=lambda *a, **k: answer)["free_bytes"] == 8000 * MIB + added


def test_the_windows_of_a_nest_keep_the_room_they_kept(monkeypatch):
    """Their price is measured, with nothing general kept free: the second context was the only room they had."""
    asked = []
    monkeypatch.setattr(device_window, "price", lambda fp, windows: dict(
        build_bytes=0, store_bytes=0, vram_bytes=asked.append(windows) or 8000 * MIB))
    fp = SimpleNamespace(prepared_memory=SimpleNamespace(snapshot_road=True, offline_build_bytes=1))
    monkeypatch.setattr(autoplan, "budget_for", lambda machine, fp: int(machine.vram_bytes))
    cfg = SimpleNamespace(nx=200, ny=200, spec_bdy_width=5, spec_zone=1, relax_zone=4, specified=True, nested=False)
    options = SimpleNamespace(max_redundancy=False)

    def choose(machine):
        monkeypatch.setattr(autoplan, "edge_band", lambda cfg, halo=None: 5)
        return device_window.choose(cfg, options, machine, fp, 16)

    for free, fits in ((7999, False), (8000, True)):
        run = _card_that_reads(monkeypatch, free * MIB)
        review = downscale_pricing.declared_machine(free_bytes=CARD.free_before_own_context(free * MIB), name="card",
                                                    device_profile=CARD, measured=True)
        for machine in (run, review):
            assert machine.vram_bytes == free * MIB + OWN
            assert (choose(machine) is not None) is fits
    named = downscale_pricing.declared_machine(free_bytes=8000 * MIB, name="named card", device_profile=CARD)
    assert choose(named) is not None                                       # a card named by hand is taken at its word


@pytest.mark.parametrize("asked_for_tiles", [True, False])
def test_a_whole_nest_keeps_the_room_of_one_context(asked_for_tiles):
    """Its pool held 529 MiB more than its price for a moment: only what was free beside the context decides."""
    cfg = RunConfig(nx=210, ny=210, nz=129, dx=1000.0, dy=1000.0, ztop=20000.0, dt=5.0, run_seconds=600.0, moist=True,
                    mp_physics=8, ra_lw_physics=4, ra_sw_physics=4, sf_sfclay_physics=1, sf_surface_physics=2,
                    bl_pbl_physics=1, specified=True, spec_bdy_width=21, spec_zone=1, relax_zone=20, moist_cq=True)
    options = streaming.StreamingOptions(mode="auto") if asked_for_tiles else None

    def asked(free, **how):
        machine = downscale_pricing.declared_machine(free_bytes=free, name="card", device_profile=CARD, **how)
        return downscale_pricing.price_child(cfg, options, machine=machine, basis=downscale_pricing.MEASURED_BASIS,
                                             choose_road=True, parent_top_pa=5000.0, _search_smaller=False)

    need = asked(40 << 30).estimate.peak_envelope_bytes
    least = need + (preflight.EXTERNAL_MARGIN_BYTES if asked_for_tiles else 0)
    assert not asked(least).decision.stream                                  # a card named by hand
    assert asked(least, measured=True).decision.stream                       # beside the context there was less
    assert not asked(least + OWN, measured=True).decision.stream


class _Asked(Exception):
    """The door has its answer; the forecast behind it is not wanted."""


def _start(monkeypatch, tmp_path, restart):
    """``run_experiment`` up to its admission, with tiles left to the card and with no word about tiles."""
    from gpuwm import runtime
    from test_admission_one_function import _single_domain_experiment
    seen = []

    def stop(*_args, machine=None, **_kwargs):
        seen.append(machine)
        raise _Asked

    monkeypatch.setattr(streaming, "admit_resident_road", lambda *_a, machine=None, **_k: seen.append(machine))
    monkeypatch.setattr(streaming, "cold_single_domain_decision", stop)
    exp = _single_domain_experiment()
    for number, tiles in enumerate((exp.tiles, streaming.OFF)):
        with pytest.raises(_Asked):
            runtime.run_experiment(replace(exp, tiles=tiles), SimpleNamespace(), tmp_path / f"out{number}", source="gfs",
                                   restart=restart)
    figures = {int(machine.vram_bytes) for machine in seen if machine is not None}
    assert len(figures) == 1 and len(seen) >= 3
    return figures.pop()


def _run(monkeypatch, tmp_path):
    return _start(monkeypatch, tmp_path, None)


def _resume(monkeypatch, tmp_path):
    return _start(monkeypatch, tmp_path, tmp_path / "restart_d01")


def _go(monkeypatch, tmp_path):
    from gpuwm import go_cli
    from test_admission_one_function import _single_domain_experiment
    # The reading of the short program that asks for `gpuwm go`, which has a context of its own as well.
    told = {"free_bytes": READ, "total_bytes": TOTAL, "own_context_on_card": True, "profile": {
        "name": "test card", "multiprocessor_count": 84, "max_threads_per_multiprocessor": 1536,
        "default_stack_limit_bytes": 1024, "compile_platform": ["120", "13.4.92"]}}
    answer = SimpleNamespace(returncode=0, stdout=json.dumps(told) + "\n", stderr="")
    probe = device_probe.device_memory_probe_subprocess
    seen = []

    def stop(*_args, machine=None, **_kwargs):
        seen.append(machine)
        raise _Asked

    monkeypatch.setattr(preflight, "device_memory_probe_subprocess", lambda **_: probe(run=lambda *a, **k: answer))
    monkeypatch.setattr(preflight, "config_forcing_source", lambda *a, **k: "gfs")
    monkeypatch.setattr(preflight, "config_forcing_schedule", lambda *a, **k: (3600.0, 2))
    monkeypatch.setattr(preflight, "estimate_phases", stop)
    with pytest.raises(_Asked):
        go_cli.memory_gate({"config": str(tmp_path / "case.toml")}, experiment=_single_domain_experiment())
    return int(seen[0].vram_bytes)


def _downscale(monkeypatch, tmp_path):
    machine = downscale_pricing.cold_card(streaming.StreamingOptions(mode="auto")).machine
    # A nest that runs whole is held against what is free beside the context; its pool takes more than its price.
    assert downscale_pricing._beside_context(machine).vram_bytes == READ
    return int(streaming.cold_admission_machine(machine).vram_bytes)


def _nested_run(monkeypatch, tmp_path):
    from gpuwm.core import nested_run_price
    seen = []
    monkeypatch.setattr(nested_run_price, "asked", lambda *a: True)
    monkeypatch.setattr(nested_run_price, "decide", lambda *a, budget, **k: seen.append(budget))
    options = streaming.StreamingOptions(mode="auto")
    small = SimpleNamespace(peak_envelope_bytes=0)              # a run that fits: no narrower radiation call is asked for
    streaming._whole_nested_run([], options, [options], None, small, exp=SimpleNamespace())
    return seen[0] + preflight.EXTERNAL_MARGIN_BYTES


def _birth(monkeypatch, tmp_path):
    """Planned for its own room: the run it is born into has paid for the context long ago."""
    from gpuwm.core import nested_run_price, streamed_relocation
    from gpuwm.ingest import streamed_spawn
    seen, rooms = [], []

    def stop(nodes, options, *, decisions, machine):
        seen.append(machine)
        raise _Asked

    monkeypatch.setattr(streaming, "decide_tree", stop)
    monkeypatch.setattr(nested_run_price, "for_a_birth", lambda node, choice, *, exp, machine, room: rooms.append(room))
    monkeypatch.setattr(streaming, "options_for_domain", lambda *a: streaming.StreamingOptions(mode="auto"))
    monkeypatch.setattr(streaming, "_tree_process_overhead_bytes", lambda nodes: 700 * MIB)
    monkeypatch.setattr(streaming, "_tree_radiation_transient_bytes", lambda nodes: 300 * MIB)
    monkeypatch.setattr(streamed_relocation, "mark_reconstruction_nodes", lambda *a: None)
    monkeypatch.setattr(streamed_spawn, "_map_factors", lambda *a: None)
    monkeypatch.setattr(streamed_spawn, "replace", lambda thing, **new: (
        SimpleNamespace(**new) if thing is nest else replace(thing, **new)))
    nest = SimpleNamespace(grid_id=2, run=None)
    exp = SimpleNamespace(tiles=None, vertical=SimpleNamespace(p_top=5000.0))
    with pytest.raises(_Asked):
        streamed_spawn.plan_birth_windows(exp, nest, None, room_bytes=READ + OWN)
    assert rooms == [READ + OWN]                                 # and the faster windows are asked for the same room
    assert seen[0].vram_beside_context_bytes is None
    return int(seen[0].vram_bytes) - 1000 * MIB


READ = 8000 * MIB


@pytest.mark.parametrize("door", [_run, _go, _resume, _downscale, _nested_run, _birth], ids=lambda door: door.__name__[1:])
def test_every_door_counts_the_context_once(monkeypatch, tmp_path, door):
    """8,000 MiB read by a program whose context holds 283: the card had 8,283 for a price with a context in it."""
    _put_in_a_card(monkeypatch, READ)
    assert door(monkeypatch, tmp_path) == READ + OWN


NEST = RunConfig(nx=210, ny=210, nz=129, dx=1000.0, dy=1000.0, ztop=20000.0, dt=5.0, run_seconds=600.0, moist=True,
                 mp_physics=8, ra_lw_physics=4, ra_sw_physics=4, sf_sfclay_physics=1, sf_surface_physics=2,
                 bl_pbl_physics=1, specified=True, spec_bdy_width=21, spec_zone=1, relax_zone=20, moist_cq=True)


def _nest_on(machine, options=None):
    return downscale_pricing.price_child(NEST, options, machine=machine, profile=CARD, choose_road=True,
                                         basis=downscale_pricing.MEASURED_BASIS, parent_top_pa=5000.0, _search_smaller=False)


def _nest_need():
    card = downscale_pricing.declared_machine(free_bytes=14 << 30, name="card", device_profile=CARD)
    return _nest_on(card).estimate.peak_envelope_bytes


def _whole(priced):
    return priced.decision is None or not priced.decision.stream


@pytest.mark.parametrize("room, whole", [(200 * MIB, True), (-MIB, False)])
def test_a_nest_that_moves_adds_what_it_holds_to_both_figures(monkeypatch, room, whole):
    """Whole with 200 MiB to spare beside the context; it went on in tiles where only one figure got its 3 GiB."""
    from gpuwm import moving_resident
    need, held = _nest_need(), 3 << 30
    turn = object.__new__(moving_resident.Turn)
    turn.state, turn.reusable = SimpleNamespace(profile=CARD), held
    with monkeypatch.context() as only_for_the_reading:
        _put_in_a_card(only_for_the_reading, need - held + room)
        machine = turn.price_input(streaming.OFF, NEST).machine
    assert (machine.vram_bytes, machine.vram_beside_context_bytes) == (need + room + OWN, need + room)
    assert _whole(_nest_on(machine)) is whole


def test_a_nest_that_fitted_in_the_review_fits_in_the_run(monkeypatch):
    """1 MiB to spare in the review and 3 MiB less in the run, which keeps to the review's reading."""
    need = _nest_need()
    review, run = (_card_that_reads(monkeypatch, need + more * MIB) for more in (1, -2))
    held = downscale_pricing.card_as_reviewed(downscale_pricing.ColdCard(machine=run, profile=CARD), review.vram_bytes)
    assert held.machine.vram_beside_context_bytes == review.vram_beside_context_bytes
    assert [_whole(_nest_on(machine)) for machine in (review, run, held.machine)] == [True, False, True]


def test_a_refusal_can_name_a_larger_card(monkeypatch):
    """The advice asks the planner with more memory: the reading of this card must not hold it back."""
    def plan_on(machine):
        if min(machine.vram_bytes, machine.vram_beside_context_bytes) < 9000 * MIB:
            raise autoplan.CannotPlan("no tile fits", resource="vram")

    named = streaming._least_card(plan_on, _card_that_reads(monkeypatch, READ), 12000 * MIB)
    assert 0 <= named - (9000 * MIB + OWN) <= (1 << 30) // 100


def test_a_budget_is_no_other_reading(monkeypatch):
    machine = _card_that_reads(monkeypatch, READ)
    assert machine.with_vram(machine.vram_bytes - 500 * MIB).vram_beside_context_bytes == READ - 500 * MIB
    assert replace(machine, vram_bytes=READ + MIB).vram_beside_context_bytes == READ
    assert streaming.planner_machine(vram_bytes=READ, name="named card", device_profile=CARD).with_vram(
        9000 * MIB).vram_beside_context_bytes is None


@pytest.mark.parametrize("suite", ["thompson-mp8-mynn-mynn-ruc-rte-rrtmgp-v1", "thompson-mp8-ysu-mm5-noah-rrtmg-legacy-v1",
                                   "thompson-mp28-mynn-gsd41-mynn-ruc-grell-freitas-rrtmg-legacy-v1"])
@pytest.mark.parametrize("gib", [8, 16])
def test_a_size_for_a_named_card_does_not_know_the_context(monkeypatch, suite, gib):
    """`gpuwm domain --card` reads no card, so there is nothing to put back: the same size as with the rule taken out."""
    from gpuwm import domain_wizard
    from gpuwm.core.device_inventory import DeviceLocalMemoryProfile
    from test_domain_wizard_budget_monotonic import PROJECTION
    budget = domain_wizard.resolve_sizing_budget(None, float(gib))

    def size():
        dims, _exp = domain_wizard.fit_ladder(
            ratios=(), free_bytes=budget.free_bytes, hours=6, start_time=datetime(2023, 3, 31, 18), source="hrrr",
            projection=PROJECTION, name="size", root_dx_m=3000.0, profile=suite,
            vram_gib=float(gib), device_profile=budget.device_profile)
        return dims

    with_the_rule = size()
    monkeypatch.setattr(DeviceLocalMemoryProfile, "own_context_bytes", property(lambda self: 0))
    assert with_the_rule == size()


def _suite(name, nx, ny, nz):
    base = dict(nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, ztop=20000.0, dt=15.0, run_seconds=3600.0, moist=True, specified=True)
    known = {f.name for f in fields(RunConfig)} - set(base)
    exp = experiment_from_run_config(RunConfig(**base, **{
        k: v for k, v in single_domain_runtime_switches(name).items() if k in known}), datetime(2023, 3, 31, 18))
    return replace(exp, vertical=replace(exp.vertical, p_top=5000.0))


@pytest.mark.parametrize("suite, size", [("wsm6-ysu-mm5-noah-osas-rrtmg-legacy-v1", (292, 234, 49)),
                                         ("ccpp-tke-edmf-thompson-mm5-noah-gf-rte-v1", (150, 130, 49))])
def test_what_a_run_takes_from_the_free_memory_follows_its_reading(monkeypatch, suite, size):
    """The older radiation's width and the scratch of Grell-Freitas: at what the run reads on a card that was measured,
    and as before on a card that was only named."""
    from gpuwm.core.device_inventory import DeviceLocalMemoryProfile
    exp, free = _suite(suite, *size), 8000 * MIB

    def price(before, measured):
        machine = streaming.planner_machine(vram_bytes=before, name="card", device_profile=CARD, measured=measured)
        return preflight.admission_estimate(exp, machine=machine).peak_envelope_bytes

    named, run = price(free, False), price(free, True)
    assert run == price(free - OWN, False) < named
    monkeypatch.setattr(DeviceLocalMemoryProfile, "own_context_bytes", property(lambda self: 0))
    assert price(free, False) == named
