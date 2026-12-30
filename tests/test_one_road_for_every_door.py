"""One main domain is stored the same way at every door: `gpuwm go`, `gpuwm run`, `--met-em` and `--wrfinput`.

THE BREAKAGE: the met_em and WRF-input doors run their forecast through the prepared tree, which priced a lone domain
at the plan of gpuwm.core.resident_main (arrays that share memory) and built the ordinary storage, so every such run
stopped before its first step: "shared radiation allocation differs from preflight". These tests drive the doors on
their own input types, on stand-in cards, down to the storage they are about to build.
"""
from __future__ import annotations

import inspect
import re
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import gpuwm.core.model as model_module
from gpuwm import prepared_domain_tree_forecast as tree_door, prepared_single_domain_forecast as single_door, runtime
from gpuwm.core import preflight as pf, resident_main as main, streaming
from gpuwm.ingest.memory_refusal import ResidentMemoryRefused
from test_child_workspace import DEVICE
from test_resident_admission import _cyclone, _handed_in_boundaries, _tree_door, _wrf_door
from test_resident_main import door, root  # noqa: F401  (door is the settings fixture)
from tilestream import autoplan as ap

GIB = 1024 ** 3
MARGIN = pf.EXTERNAL_MARGIN_BYTES


@pytest.fixture(autouse=True)
def _walk_released():
    """A door pins the width of the MYNN walk for its process; the files after this one choose their own."""
    from gpuwm.core import mynn_pbl_scratch as mynn
    published = mynn.MYNN_PBL_COLUMN_CHUNK
    yield
    mynn.pin_mynn_column_chunk(None)
    mynn._publish_column_chunk(published)


class _Storage(Exception):
    """The run's storage is settled: what the door hands its model."""


def _card(monkeypatch, free, host=64 * GIB):
    card = ap.Machine(vram_bytes=int(free), host_bytes=int(host), name="stand-in card", host_source="explicit",
                      device_profile=DEVICE)
    monkeypatch.setattr(ap.Machine, "detect", classmethod(lambda cls, **kwargs: card))
    return card


def _prices(exp):
    """Envelopes of the ordinary storage and of the plan, as every door's admission asks them."""
    machine = SimpleNamespace(vram_bytes=64 * GIB, device_profile=DEVICE)
    with main.ordinary_price():
        ordinary = pf.admission_estimate(exp, machine=machine, source=()).peak_envelope_bytes
    return ordinary, pf.admission_estimate(exp, machine=machine, source=()).peak_envelope_bytes


def _between(exp):
    """A card the plan fits on and the ordinary storage does not."""
    ordinary, plan = _prices(exp)
    assert plan + 64 * 2**20 < ordinary
    return (ordinary + plan) // 2 + MARGIN


def _drive(monkeypatch, tmp_path, exp, door_name, *, change=None, **options):
    """Run one door to its storage: ``(ledger, shared workspaces built, answers of whole_road)``."""
    if door_name == "prepared":
        tree, inputs = _tree_door(monkeypatch, tmp_path, exp)
        initialization = None
    else:
        tree, inputs, initialization = _wrf_door(monkeypatch, tmp_path, exp, door_name, _handed_in_boundaries(
            ("u", "qv"), values=64 * 1024))
    if change is not None:
        change(inputs, initialization)
    from gpuwm.core import state as state_module
    for name, price in (("build_shared_scratch_arena", pf.shared_scratch_arena_bytes),
                        ("build_shared_dycore_state_workspace", pf.shared_dycore_state_workspace_bytes)):
        monkeypatch.setattr(state_module, name, lambda *a, price=price: SimpleNamespace(nbytes=price(*a)))
    built, asked, ledgers = [], [], []
    real_workspace, real_road = model_module.SharedRRTMGPChunkWorkspace, main.whole_road

    def workspace(**kwargs):
        built.append(real_workspace(**kwargs, _array_module=np))
        return built[-1]

    def road(*args, **kwargs):
        asked.append(real_road(*args, **kwargs))
        return asked[-1]

    def ledger(**kwargs):
        ledgers.append(SimpleNamespace(**kwargs))
        raise _Storage()

    monkeypatch.setattr(model_module, "SharedRRTMGPChunkWorkspace", workspace)
    monkeypatch.setattr(model_module, "ModelMemoryLedger", ledger)
    monkeypatch.setattr(main, "whole_road", road)
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(_Storage):
        tree.run_prepared_tree(inputs, output_directory=out, io_mode="none", initialization=initialization, **options)
    return ledgers[0], built, asked


DOORS = ["met_em", "wrfinput", "prepared"]


@pytest.mark.parametrize("mp", [8, 18])
@pytest.mark.parametrize("door_name", DOORS)
def test_one_domain_that_needs_it_shares_memory(door_name, mp, tmp_path, monkeypatch, capsys):
    """Red before: "shared radiation allocation differs from preflight", or cut into tiles."""
    exp = root(mp)
    _card(monkeypatch, _between(exp))
    ledger, built, asked = _drive(monkeypatch, tmp_path, exp, door_name)
    [(plan, price)] = asked
    assert isinstance(plan, main.MainEstimate) and price is None
    assert ledger.estimate is plan and ledger.radiation_workspace is None and not built
    said = capsys.readouterr().out
    assert said.count("main domain: arrays share memory") == 1 and "in tiles" not in said


@pytest.mark.parametrize("door_name", DOORS)
def test_one_domain_with_room_keeps_the_ordinary_storage(door_name, tmp_path, monkeypatch, capsys):
    exp = root(8)
    _card(monkeypatch, 64 * GIB)
    ledger, built, [(plan, _)] = _drive(monkeypatch, tmp_path, exp, door_name)
    assert plan is None and not isinstance(ledger.estimate, main.MainEstimate)
    assert ledger.radiation_workspace is None and not built      # as at the prepared door: no block held through the steps
    assert capsys.readouterr().out.count("main domain: fits without sharing memory") == 1


@pytest.mark.parametrize("door_name", ["met_em", "wrfinput"])
def test_one_domain_too_big_for_the_plan_runs_in_tiles(door_name, tmp_path, monkeypatch, capsys):
    exp = root(8)
    _card(monkeypatch, 0.75 * _prices(exp)[1])
    ledger, built, asked = _drive(monkeypatch, tmp_path, exp, door_name)
    assert not asked and not isinstance(ledger.estimate, main.MainEstimate)
    said = capsys.readouterr().out
    assert "so it streams in tiles" in said and "main domain" not in said


@pytest.mark.parametrize("door_name", ["met_em", "wrfinput"])
def test_the_tiles_of_one_domain_are_the_prepared_doors(door_name, tmp_path, monkeypatch):
    """Decided with the boundary series this run keeps, priced, and the pool held to what the plan leaves it."""
    exp = replace(root(8), tiles=streaming.StreamingOptions(mode="auto", vram_budget_bytes=int(0.75 * _prices(root(8))[1])))
    _card(monkeypatch, 64 * GIB)
    decided, held, limits = [], [], []
    decide, admit = streaming.cold_single_domain_decision, streaming.admit_lone_tiles

    def spy_decide(*args, **kwargs):
        decided.append((decide(*args, **kwargs), kwargs))
        return decided[-1][0]

    def spy_admit(*args, **kwargs):
        held.append((args[2], admit(*args, **kwargs)))
        return held[-1][1]

    monkeypatch.setattr(streaming, "cold_single_domain_decision", spy_decide)
    monkeypatch.setattr(streaming, "admit_lone_tiles", spy_admit)
    monkeypatch.setattr(streaming, "limit_tile_pool", lambda options, decision, **k: limits.append(k))
    monkeypatch.setattr(streaming, "record_before_the_plan", lambda *a: False)      # it measures on the card
    _drive(monkeypatch, tmp_path, exp, door_name)
    [(decision, use)] = held
    assert decision is decided[-1][0] and decision.stream and decided[-1][1]["boundary_bytes"] > 0
    assert use.outside_pool_bytes > 0 and limits[-1]["outside_bytes"] == use.outside_pool_bytes
    assert limits[-1]["planned_bytes"] == use.card_bytes > use.outside_pool_bytes


def test_a_pinned_tiling_that_cannot_fit_is_refused_by_name(tmp_path, monkeypatch):
    """Red before: this door took the pin from the configuration and stopped in a CUDA out-of-memory."""
    exp = replace(root(8), tiles=streaming.StreamingOptions(mode="on", tile_nx=300, tile_ny=270))
    _card(monkeypatch, 3 * GIB)
    with pytest.raises(ap.CannotPlan, match="pins a 300x270 tiling"):
        _drive(monkeypatch, tmp_path, exp, "met_em")


@pytest.mark.parametrize("door_name", DOORS)
@pytest.mark.parametrize("free,shares", [("between", True), ("room", False)])
def test_tiles_auto_shares_memory_before_it_cuts_the_domain(door_name, free, shares, tmp_path, monkeypatch, capsys):
    exp = replace(root(8), tiles=streaming.StreamingOptions(mode="auto"))
    _card(monkeypatch, _between(exp) if free == "between" else 64 * GIB)
    ledger, built, [(plan, _)] = _drive(monkeypatch, tmp_path, exp, door_name)
    assert isinstance(plan, main.MainEstimate) is shares and isinstance(ledger.estimate, main.MainEstimate) is shares
    assert not built and "in tiles" not in capsys.readouterr().out


def test_the_legacy_radiation_keeps_the_ordinary_storage(tmp_path, monkeypatch):
    exp = root(8, ra_rrtmg_variant="rrtmg_legacy", wrf_rrtmg_compatibility=None)
    _card(monkeypatch, 64 * GIB)
    ledger, built, [(plan, _)] = _drive(monkeypatch, tmp_path, exp, "met_em")
    assert plan is None and not built and not isinstance(ledger.estimate, main.MainEstimate)


BESIDE = {
    "an ensemble's members": (None, dict(ensemble_bootstrap=lambda **_: None)),
    "the analysis door's increments": (
        lambda inputs, init: setattr(init, "device_terms", lambda: {"increment": 5}), {}),
    "radar tendencies": (lambda inputs, init: object.__setattr__(inputs, "radar_tendencies", {1: object()}), {}),
}


@pytest.mark.parametrize("beside", list(BESIDE))
def test_what_no_price_knows_keeps_the_ordinary_storage(beside, tmp_path, monkeypatch, capsys):
    """Red before: these stopped with the rest. They keep the shared workspace, at its own price."""
    exp, (change, options) = root(8), BESIDE[beside]
    _card(monkeypatch, 64 * GIB)
    ledger, [workspace], asked = _drive(monkeypatch, tmp_path, exp, "wrfinput", change=change, **options)
    assert not asked and ledger.radiation_workspace is workspace
    assert ledger.estimate.workspace_bytes == workspace.nbytes and not isinstance(ledger.estimate, main.MainEstimate)
    assert "main domain" not in capsys.readouterr().out


@pytest.mark.parametrize("beside", list(BESIDE))
def test_what_no_price_knows_is_not_admitted_at_the_plan(beside, tmp_path, monkeypatch):
    exp, (change, options) = root(8), BESIDE[beside]
    _card(monkeypatch, _between(exp))
    monkeypatch.setattr(tree_door, "_external_door_streams", lambda *a, **k: None)
    with pytest.raises(ResidentMemoryRefused):
        _drive(monkeypatch, tmp_path, exp, "wrfinput", change=change, **options)


@pytest.mark.parametrize("door_name", DOORS)
def test_a_tree_with_a_nest_keeps_its_way(door_name, tmp_path, monkeypatch, capsys):
    exp = replace(_cyclone("off", single=False), tiles=streaming.OFF)
    assert len(exp.domains) > 1
    _card(monkeypatch, 64 * GIB)
    ledger, built, asked = _drive(monkeypatch, tmp_path, exp, door_name)
    assert not asked and "main domain" not in capsys.readouterr().out
    assert ledger.shared_scratch_arena_bytes and ledger.shared_dycore_state_workspace_bytes
    assert [ledger.radiation_workspace] == (built or [None])
    if built:
        assert built[0].nbytes == ledger.estimate.workspace_bytes


@pytest.mark.parametrize("mp", [8, 18])
def test_the_question_before_preparing_is_the_same_one(mp, monkeypatch, capsys):
    """A domain the plan holds is not cut into tiles in advance: this host could not hold their store."""
    exp = root(mp)
    pinned = []
    monkeypatch.setattr("gpuwm.core.mynn_pbl_scratch.pin_mynn_column_chunk", pinned.append)

    def ask():
        tree_door.admit_tiles_before_preparing(
            exp, door="met_em", initialization_type=object, boundary_interval_seconds=3600, forcing_intervals=6)

    _card(monkeypatch, _between(exp), host=GIB)
    ask()
    _card(monkeypatch, 0.75 * _prices(exp)[1], host=GIB)
    with pytest.raises(ValueError, match="before anything was prepared"):
        ask()
    assert not pinned and capsys.readouterr().out == ""


def test_the_answer_is_bound_before_the_first_frame():
    class State:
        pass

    state, model = State(), SimpleNamespace()
    plan = main.MainEstimate.__new__(main.MainEstimate)
    object.__setattr__(plan, "__dict__", {})
    try:
        main.hold(state, None, None, model=model)
        assert not main.direct_history(state) and not hasattr(model, "_resident_main")
        whole = SimpleNamespace(whole_pool_bytes=3, whole_outside_bytes=4)
        main.hold(state, None, whole, model=model, options=streaming.StreamingOptions(mode="auto", vram_budget_bytes=9))
        assert main.direct_history(state) and main._direct[id(state)][1:3] == (7, 9) and not hasattr(model, "_resident_main")
    finally:
        main._direct.pop(id(state), None)


def _page(exp, card, source=None):
    """``gpuwm check``'s page for this card."""
    return pf.estimate_phases(exp, source=None, boundary_source=source, machine=card, profile=DEVICE,
                              vram_gib=card.vram_bytes / GIB)


def _run_answers(monkeypatch, tmp_path, exp, door_name, capsys):
    """What the run door settles on this card: ``(in tiles, bytes it names or None, its line, source it prices)``."""
    uses, sources = [], []
    admit, decide = streaming.admit_lone_tiles, streaming.cold_single_domain_admission
    monkeypatch.setattr(streaming, "admit_lone_tiles", lambda *a, **k: uses.append(admit(*a, **k)) or uses[-1])
    monkeypatch.setattr(streaming, "cold_single_domain_admission",
                        lambda *a, **k: sources.append(k.get("source")) or decide(*a, **k))
    monkeypatch.setattr(streaming, "limit_tile_pool", lambda *a, **k: None)
    monkeypatch.setattr(streaming, "record_before_the_plan", lambda *a: False)      # it measures on the card
    capsys.readouterr()
    _, _, asked = _drive(monkeypatch, tmp_path, exp, door_name)
    line = "".join(re.findall(r"main domain: [^\n]*", capsys.readouterr().out)[:1])
    source = next((s for s in sources if s), None)
    if uses and uses[0] is not None:
        assert not asked and not line
        return True, uses[0].card_bytes, line, source
    [(plan, _)] = asked
    return False, None if plan is None else plan.peak_envelope_bytes, line, source


SUITES = {
    "the plan's suite": ({}, True),
    "122 levels": (dict(nz=122), True),
    "a suite the plan does not take": (dict(ra_rrtmg_variant="rrtmg_legacy", wrf_rrtmg_compatibility=None), False),
    "the plan switched off by the user": ({}, False),
}


@pytest.mark.parametrize("suite", list(SUITES))
@pytest.mark.parametrize("size", ["room", "between", "small"])
@pytest.mark.parametrize("door_name", DOORS)
def test_check_gives_the_answer_and_the_number_of_the_run(door_name, size, suite, tmp_path, monkeypatch, capsys):
    """THE BREAKAGE: 449 x 369 x 122 was whole at one price in the run, at another price in ``gpuwm check``, and in
    tiles at a third; the run stopped out of memory after 11 steps. The price that decides is the price of the way
    the run goes, and the page names it. Red before: with room (the plan's 11.3 GiB for a run that holds 16.3) and in
    tiles (17.2 GiB for the 18.9 the start of the run names)."""
    options, plans = SUITES[suite]
    if "switched off" in suite:
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
    exp = replace(root(8, **options), tiles=streaming.StreamingOptions(mode="auto"))
    ordinary, plan = _prices(exp)
    assert (plan < ordinary) is plans
    card = _card(monkeypatch, {"room": ordinary + MARGIN, "between": (ordinary + plan) // 2 + MARGIN,
                               "small": int(0.75 * plan)}[size])
    tiles, number, line, source = _run_answers(monkeypatch, tmp_path, exp, door_name, capsys)
    assert tiles is (size == "small")
    page = _page(exp, card, source)
    assert (page.streamed is not None) is tiles
    if number is not None:
        assert page.forecast_envelope_bytes == number
    assert page.forecast_envelope_bytes <= card.vram_bytes - MARGIN
    if plans and not tiles:
        assert (number is None) is (size == "room")
        needs = float(re.search(r"needs ([\d.]+) ", line)[1])
        assert f"{page.forecast_envelope_bytes / GIB:.1f}" == f"{needs:.1f}"
        assert main.said(exp, card, source) == line
    else:
        assert not line and main.said(exp, card, source) is None


@pytest.mark.parametrize("pin", [dict(), dict(tile_nx=200, tile_ny=270)])
@pytest.mark.parametrize("door_name", DOORS)
def test_check_names_the_runs_number_for_tiles_asked_for(door_name, pin, tmp_path, monkeypatch, capsys):
    exp = replace(root(8), tiles=streaming.StreamingOptions(mode="on", **pin))
    card = _card(monkeypatch, int(1.2 * _prices(exp)[1]))
    tiles, number, _, source = _run_answers(monkeypatch, tmp_path, exp, door_name, capsys)
    assert tiles and _page(exp, card, source).forecast_envelope_bytes == number


def test_the_domain_that_ran_out_of_memory(tmp_path, monkeypatch, capsys):
    """449 x 369 x 122 at 3 km on a 16 GB card: whole, its arrays sharing memory, at one number everywhere."""
    exp = replace(root(8, nx=449, ny=369, nz=122, dx=3000., dy=3000., dt=15., use_theta_m=1, diff_opt=1, num_soil_layers=9,
                       bl_mynn_version="wrf_461", mynn_sfclay_variant="wrf_461", h_sca_adv_order=5, v_sca_adv_order=3,
                       v_mom_adv_order=3), tiles=streaming.StreamingOptions(mode="auto"))
    card = _card(monkeypatch, 15.26 * GIB)
    # The check first: another process's, and this one keeps the walk of MYNN its run pins.
    page, said = _page(exp, card), main.said(exp, card, None)
    tiles, number, line, source = _run_answers(monkeypatch, tmp_path, exp, "met_em", capsys)
    assert not tiles and page.streamed is None and not source
    assert page.forecast_envelope_bytes == number and line == said
    assert 13 * GIB < number <= card.vram_bytes - MARGIN      # in the narrower walk of MYNN this card has room for
    assert line.startswith("main domain: arrays share memory")


@pytest.mark.parametrize("fits", [True, False])
def test_check_gives_the_answer_of_a_tree_with_a_nest(fits, tmp_path, monkeypatch, capsys):
    """The plan is not for a tree: neither the page nor the run names it, and both hold it whole or both refuse it."""
    exp = replace(_cyclone("off", single=False), tiles=streaming.StreamingOptions(mode="auto"))
    need = pf.admission_estimate(exp, machine=SimpleNamespace(vram_bytes=64 * GIB, device_profile=DEVICE),
                                 source=()).peak_envelope_bytes
    card = _card(monkeypatch, need + 2 * MARGIN if fits else 0.5 * need)      # below the floor of tiles too
    if fits:
        _, _, asked = _drive(monkeypatch, tmp_path, exp, "met_em")
        assert not asked
    else:
        with pytest.raises((streaming.StreamingRefused, ap.CannotPlan, ResidentMemoryRefused)):
            _drive(monkeypatch, tmp_path, exp, "met_em")
    assert "main domain" not in capsys.readouterr().out and main.said(exp, card, ()) is None
    page = _page(exp, card, ())
    assert page.streamed is None and not isinstance(page.forecast, main.MainEstimate)
    assert (page.forecast_envelope_bytes <= card.vram_bytes - MARGIN) is fits and bool(page.tree_road.refusal) is not fits


def test_a_search_for_a_size_is_not_turned_away_by_the_storage_with_room(monkeypatch):
    """The ordinary storage fits this card, not the reserve the search keeps: the least the domain runs in counts."""
    exp = root(8)
    ordinary, plan = _prices(exp)
    card = _card(monkeypatch, ordinary + MARGIN)
    ask = lambda room: pf.estimate_phases(exp, source=None, machine=card, profile=DEVICE, vram_gib=64,
                                          headroom_bytes=room).forecast_envelope_bytes
    named = ask(0)
    assert plan < named <= ordinary
    assert ask(int(card.vram_bytes) - MARGIN - named) == named and ask(int(card.vram_bytes) - MARGIN - named + 1) == plan


@pytest.mark.parametrize("alone", [True, False])
def test_the_fields_planned_for_the_card_stay_on_it(alone, monkeypatch):
    """Red before: this door built its windows with their node, as a tree's; the plan's 2.8 GiB of fields for the card
    went over the bus in every step. A domain with a nest or a parent keeps its node, and its store."""
    from gpuwm.core import tiles_runtime
    built, node = [], SimpleNamespace(state=SimpleNamespace(), clock="clock", cfg=SimpleNamespace(grid_id=1, run="cfg"))
    stepper = SimpleNamespace(store={})

    def builder(bundle, *, node, clock):
        built.append((node, clock))
        return lambda state, cfg, decision: stepper

    monkeypatch.setattr(streaming, "store_domain_builder", builder)
    monkeypatch.setattr(streaming, "make_stepper", lambda state, cfg, *, decision, build: build(state, cfg, decision))
    monkeypatch.setattr("gpuwm.core.streamed_relocation.mark_reconstruction_nodes", lambda *a: None)
    decision = SimpleNamespace(stream=True, store="host", detail={})
    streaming.store_windows(node, SimpleNamespace(), decision, alone=alone)
    tiles = tiles_runtime.runtime_tiles(None, {1: decision}, alone=alone)
    tiles._stores[1] = SimpleNamespace()
    tiles.attach(node)
    assert built == [(None if alone else node, "clock")] * 2 and node.state._streamed_domain is stepper


def test_the_door_says_which_domain_is_alone():
    source = inspect.getsource(tree_door)
    assert "store_windows(node, store_bundle, cold_decisions[domain.grid_id], alone=alone)" in source
    assert re.search(r"runtime_tiles\(exp, \{.*?\}, alone=alone[,)]", source, re.S)


def test_every_door_asks_the_one_function():
    """A copy of these lines in a door is how two doors came to store one domain in two ways."""
    for module, count in ((single_door, 1), (runtime, 1), (tree_door, 1)):
        source = inspect.getsource(module)
        assert len(re.findall(r"resident_main\.whole_road\(", source)) == count, module.__name__
        assert len(re.findall(r"resident_main\.hold\(", source)) == 1, module.__name__
        assert len(re.findall(r"streaming\.admit_lone_tiles\(", source)) == 1, module.__name__
        assert not re.search(r"resident_main\.(admitted|priced_whole|attach_history)\(|widen_resident_mynn\(", source)


@pytest.mark.parametrize("mode", ("auto", "on"))
def test_a_refusal_names_the_least_card_memory_the_domain_runs_on(mode):
    """THE BREAKAGE: 154 x 156 x 49 was told to raise a limit of 1.8 GiB by 1.0, and runs in tiles from 1.9."""
    exp = root(8)
    machine = streaming.planner_machine(vram_bytes=15 * GIB, name="card", device_profile=DEVICE)

    def ask(gib):
        limited = replace(exp, tiles=streaming.StreamingOptions(mode=mode, vram_budget_bytes=int(gib * GIB)))
        options = streaming.options_for_domain(limited.root, limited.tiles)
        estimate = streaming.cold_single_domain_admission(limited, machine=machine, options=options, source=())
        return streaming.cold_single_domain_decision(limited, machine=machine, options=options, estimate=estimate,
                                                     source=())

    def named(error):
        found = re.search(r"to at least ([\d.]+) GiB if the card has it, so it runs in tiles|in tiles on is ([\d.]+) GiB",
                          str(error.value))
        return found and float(found[1] or found[2])

    with pytest.raises(ap.CannotPlan) as refused:
        ask(1.0)
    least = named(refused)
    assert ask(least).stream
    with pytest.raises(ap.CannotPlan) as below:
        ask(least - (0.02 if mode == "auto" else 0.05))       # under "on" the search goes in steps of 0.05 GiB
    assert abs(named(below) - least) <= 0.011
    with pytest.raises(ap.CannotPlan) as searching, streaming.refusals_in_a_search():
        ask(1.0)
    assert named(searching) is None
