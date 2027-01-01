"""One domain streamed over several cards (tilestream.cards).

Named breakage: a domain larger than all its cards together could not run on
them.  ``[devices] count > 1`` beside ``[tiles] mode = "on"`` was refused at
load ("a domain streams on one card or is held whole by several"), and
``auto`` beside a split streamed nothing, so the split's memory admission
refused it ("[devices] memory admission refused before ranks are built")
even when the host held the domain.  Each card now sweeps its share of one
tile plan out of one host store.  The byte-for-byte sweep on the cards is in
``test_tiles_over_cards_gpu.py``.
"""
from __future__ import annotations

import pytest

from gpuwm.core.devices import (DevicesRefused, tiles_beside_split,
                                tiles_set_aside, validate_device_road)
from gpuwm.core.devices import DeviceOptions
from gpuwm.core.streaming import StreamingOptions
from tilestream.cards import CardsRefused, share_tiles


def _devices(count=2):
    return DeviceOptions(count=count)


class _Domain:
    def __init__(self, grid_id, tiles=None):
        self.grid_id = grid_id
        self.tiles = tiles


def test_tiles_are_shared_out_in_contiguous_runs():
    assert share_tiles(7, 3) == [(0, 1, 2), (3, 4), (5, 6)]
    assert share_tiles(4, 4) == [(0,), (1,), (2,), (3,)]
    with pytest.raises(CardsRefused):
        share_tiles(3, 4)


@pytest.mark.parametrize("mode", ["on", "auto"])
def test_a_tiles_table_beside_a_split_is_set_aside_not_refused(mode):
    lines = []
    table = StreamingOptions(mode=mode)
    tiles, _ = tiles_beside_split(_devices(), table, log=lines.append)
    assert tiles.mode == "off" and tiles.beside_cards is table
    assert tiles_set_aside(tiles) == table
    # The pair used to be refused here for "on".
    validate_device_road(_devices(), tiles)
    assert "streams over the cards" in lines[0]


def test_a_tree_of_several_grids_is_still_refused_tiles_on():
    domains = (_Domain(1), _Domain(2))
    tiles, kept = tiles_beside_split(_devices(), StreamingOptions(mode="on"), domains)
    assert tiles.mode == "on"
    with pytest.raises(DevicesRefused, match="2 grids"):
        validate_device_road(_devices(), tiles, kept)


def test_a_road_without_streaming_over_cards_still_refuses_tiles_on():
    with pytest.raises(DevicesRefused, match="streams nothing"):
        validate_device_road(_devices(), StreamingOptions(mode="on"),
                             streams_over_cards=False)


def test_the_route_streams_over_the_cards_when_the_split_does_not_fit(monkeypatch):
    from gpuwm import prepared_single_domain_forecast as route

    picked = []
    monkeypatch.setattr(route, "_cards_stream_decision",
                        lambda exp, cfg, table, *, reason, stream_head=None:
                        picked.append((table.mode, reason)) or "cards")

    class Exp:
        def __init__(self, mode):
            self.tiles, self.domains = tiles_beside_split(
                _devices(), StreamingOptions(mode=mode), (), log=lambda _l: None)

    def too_small():
        raise route.DevicesCardsTooSmall("card 0 REFUSED")

    def host_short():
        raise DevicesRefused("host REFUSED")

    assert route._split_or_stream_over_cards(Exp("on"), None, too_small) == (None, "cards")
    assert route._split_or_stream_over_cards(Exp("auto"), None, too_small) == (None, "cards")
    assert route._split_or_stream_over_cards(Exp("auto"), None, lambda: {"ok": 1}) == ({"ok": 1}, None)
    with pytest.raises(DevicesRefused, match="host"):
        route._split_or_stream_over_cards(Exp("auto"), None, host_short)
    with pytest.raises(route.DevicesCardsTooSmall):
        route._split_or_stream_over_cards(Exp("off"), None, too_small)
    assert [mode for mode, _ in picked] == ["on", "auto"]


def test_the_table_comes_back_when_the_split_is_taken_back():
    """``--devices 1`` over a file with ``[devices] count = 2`` and ``[tiles]``
    left the table set aside, so the run neither split nor streamed."""
    tiles, _ = tiles_beside_split(_devices(), StreamingOptions(mode="on", tile_nx=64, tile_ny=48),
                                  log=lambda _l: None)
    back, _ = tiles_beside_split(DeviceOptions(count=1), tiles)
    assert (back.mode, back.tile_nx, back.beside_cards) == ("on", 64, None)


def _experiment(mode, **tiles):
    from dataclasses import replace
    from pathlib import Path
    from gpuwm.experiment import load_experiment
    config = Path(__file__).with_name("fixtures") / "devices_hrrr_grid_admission.toml"
    return replace(load_experiment(config), devices=_devices(),
                   tiles=StreamingOptions(mode=mode, host_budget_bytes=400 * 2**30, **tiles))


def test_the_stages_of_a_run_hand_the_set_aside_table_on():
    """The launchers forwarded only an enabled table, and beside [devices] the
    table reads off: the forecast stage split the domain or refused it."""
    from gpuwm.core.devices import tiles_as_written
    from gpuwm.stage_cli import streaming_flags
    assert '"mode": "auto"' in streaming_flags("single", tiles=tiles_as_written(_experiment("auto")))[1]
    assert tiles_as_written(_experiment("off")) is None


@pytest.mark.parametrize("mode, short, refuse, road", [
    ("auto", True, False, True), ("on", False, False, True),
    ("auto", False, False, False), ("off", True, True, False)])
def test_the_gate_before_the_download_admits_what_the_forecast_streams(mode, short, refuse, road):
    """`gpuwm go` and `gpuwm check` refused a domain whose split does not fit
    although its [tiles] table streams it over the same cards."""
    from gpuwm.core.devices_memory import include_streaming_over_cards
    exp = _experiment(mode)
    gate = {"refuse": short, "verdict": "split", "devices": {"cards": [
        {"card": card, "admission": "REFUSED" if short else "ADMITTED"} for card in (0, 1)]}}
    include_streaming_over_cards(gate, exp, budgets={0: 24 * 2**30, 1: 20 * 2**30})
    assert gate["refuse"] is refuse, gate["verdict"]
    assert ("tiles_over_cards" in gate) is road
    if road:
        assert gate["tiles_over_cards"]["cards"] == [0, 1]
        assert gate["tiles_over_cards"]["tiles"] >= 4
        # Planned on the card with the least room.
        assert gate["tiles_over_cards"]["card_budget_bytes"] <= 20 * 2**30


@pytest.mark.parametrize("change, cards, said", [
    (dict(store="device"), (0, 1), "one store in host memory"),
    (dict(tile_nx=900, tile_ny=530), (0, 1, 2, 3, 4), "4 tiles for 5 cards")])
def test_a_table_the_cards_cannot_share_is_refused_by_name(change, cards, said):
    from types import SimpleNamespace
    from gpuwm.core import streaming
    exp = _experiment("on", **change)
    machine = streaming.planner_machine(vram_bytes=4000 * 2**30, name="test")
    with pytest.raises(DevicesRefused, match=said):
        streaming.decide_over_cards(exp, tiles_set_aside(exp.tiles, exp.domains), cards,
                                    machine=machine, reason="test")
    chem = SimpleNamespace(grid_id=1, chem_sets="sfire_smoke", ifire=0)
    with pytest.raises(CardsRefused, match="chem_sets = 'sfire_smoke'.*count = 1"):
        streaming.decide_over_cards(_experiment("on"), StreamingOptions(mode="on"), (0, 1),
                                    machine=machine, reason="test", cfg=chem)


@pytest.mark.parametrize("change, cards", [
    (dict(chem_sets="smoke"), (0, 1)), (dict(chem_sets="dust"), (0, 1)), (dict(chem_sets="gocart_primary"), (0, 1)),
    (dict(chem_sets="cams_aq"), (0, 1)), (dict(chem_sets="smoke,dust"), (0,)), (dict(chem_sets="sfire_smoke"), (0,)),
    (dict(ifire=2), (0, 1)), (dict(ifire=2, fs_firebrand_gen_lim=7), (0,))])
def test_chemistry_and_fire_go_over_the_cards_where_they_were_compared(change, cards):
    from types import SimpleNamespace

    from tilestream.cards import cards_that_share
    cfg = SimpleNamespace(**{"grid_id": 1, "chem_sets": "", "chem_sources": "", "ifire": 0, **change})
    assert cards_that_share(cfg, (0, 1)) == cards


def test_a_split_that_names_one_card_twice_still_writes_its_receipt():
    """``ids = [0, 0]`` streams with one worker, whose sweep report holds tile
    objects: the finished run stopped at report.json with a TypeError."""
    import json
    from types import SimpleNamespace
    from gpuwm.prepared_single_domain_forecast import _devices_receipt
    stepper = SimpleNamespace(tiled_run=SimpleNamespace(), report={
        "tiles": 20, "nbuffers": 1, "write_mode": "shadow", "specs": [object()],
        "tile_cfg": object(), "loop_seconds": 0.4})
    receipt = _devices_receipt(SimpleNamespace(devices=DeviceOptions(count=2, ids=(0, 0))), stepper,
                               SimpleNamespace(halo=24, detail={}), {"road": "tiles over cards"}, [], {})
    assert json.loads(json.dumps(receipt))["step_report"]["tiles"] == 20


def test_one_distinct_card_streams_in_the_table_s_own_write_mode():
    """Repeated IDs use one worker. Distinct cards honour the requested write mode."""
    from gpuwm.core import streaming
    machine = streaming.planner_machine(vram_bytes=24 * 2**30, name="test")
    exp = _experiment("on")
    def road(cards):
        found = streaming.decide_over_cards(exp, tiles_set_aside(exp.tiles, exp.domains), cards,
                                            machine=machine, reason="test")
        return found.write_mode, found.cards
    assert road((0, 0)) == ("ring", ())
    assert road((0, 1)) == ("ring", (0, 1))
    exp = _experiment("on", write_mode="shadow")
    assert road((0, 1)) == ("shadow", (0, 1))


@pytest.mark.parametrize("mode", ["auto", "on", "off"])
def test_a_chained_hrrr_forecast_is_handed_both_tables(monkeypatch, tmp_path, mode):
    """The usual `gpuwm go` on one HRRR domain starts its forecast at the
    prepared head, whose published configuration names neither table: that arm
    passed only an enabled [tiles], so [devices] ran on one card."""
    import json
    from types import SimpleNamespace
    from gpuwm import prepared_single_domain_forecast as runner
    from gpuwm import runplan, stage_cli
    from gpuwm.ingest import boundary_stream
    seen = []
    monkeypatch.setattr(runner, "main", lambda argv, observer=None: seen.append(argv) or 0)
    monkeypatch.setattr(stage_cli, "resolve_head_bundle",
                        lambda *_a: {"source_manifest_sha256": None})
    monkeypatch.setattr(boundary_stream, "run_chained",
                        lambda *, forecast, **_k: (None, forecast("0" * 64)))
    observer = SimpleNamespace(events=None, finish_stage=lambda **_k: None,
                               enter_stage=lambda *_a, **_k: None)
    runplan._hrrr_single_chain(prep_root=tmp_path, preparation=None, forecast_dir=tmp_path / "run",
                               exp=_experiment(mode), observer=observer)
    argv = seen[0]
    assert json.loads(argv[argv.index("--devices-table") + 1])["count"] == 2
    if mode == "off":
        assert "--tiles" not in argv
    else:
        assert json.loads(argv[argv.index("--tiles") + 1])["mode"] == mode


def test_a_prepared_bundle_s_forecast_is_handed_the_set_aside_table(tmp_path):
    """`gpuwm go --prepare-only` recorded, and `--prepared-root` read, only an
    enabled [tiles] table: beside [devices] neither step named it."""
    from dataclasses import replace
    from types import SimpleNamespace
    from gpuwm import go_cli, runplan
    from gpuwm.core.streaming import OFF
    bundle = {"layout": "single", "document": tmp_path / "proof.json"}
    plan = SimpleNamespace(run_options={"forecast_tiles": None})
    assert runplan._prepared_launch_tiles(plan, _experiment("on"), bundle).mode == "on"
    assert runplan._prepared_launch_tiles(plan, _experiment("off"), bundle) is None
    go_cli._record_launch_tiles(tmp_path, _experiment("auto"), tmp_path / "run.toml")
    # The copy the bundle publishes names no [tiles] table.
    published = replace(_experiment("off"), tiles=OFF)
    assert runplan._prepared_launch_tiles(plan, published, bundle).mode == "auto"


@pytest.mark.parametrize("mode", ["auto", "on"])
def test_the_receipt_names_the_table_as_the_user_wrote_it(mode):
    """It said mode = "on" and write_mode = "shadow" whatever was configured."""
    from gpuwm.core import streaming
    from gpuwm.prepared_single_domain_forecast import cards_decision_options
    exp = _experiment(mode)
    decision = streaming.decide_over_cards(
        exp, tiles_set_aside(exp.tiles, exp.domains), (0, 1), reason="test",
        machine=streaming.planner_machine(vram_bytes=24 * 2**30, name="test"))
    receipt = streaming.streaming_receipt(cards_decision_options(exp), {1: decision})
    assert receipt["configured_mode"] == mode and receipt["streamed_any"] is True
    entry = streaming.receipt_entry(cards_decision_options(exp), {1: decision})
    assert entry["configured"]["mode"] == mode and entry["configured"]["write_mode"] == "ring"
    assert "over cards [0, 1]" in entry["decisions"]["d01"]["explain"]


@pytest.mark.parametrize("mode", [None, "auto", "on"])
def test_a_chained_hrrr_forecast_without_devices_gets_its_own_tiles_table_only(monkeypatch, tmp_path, mode):
    """Without [devices] the command line names [tiles] when the table is on, word for word, and nothing else."""
    from dataclasses import replace
    from types import SimpleNamespace
    from gpuwm import prepared_single_domain_forecast as runner
    from gpuwm import runplan, stage_cli
    from gpuwm.ingest import boundary_stream
    exp = replace(_experiment("off"), devices=DeviceOptions(), tiles=StreamingOptions(mode=mode or "off"))
    seen = []
    monkeypatch.setattr(runner, "main", lambda argv, observer=None: seen.append(argv) or 0)
    monkeypatch.setattr(stage_cli, "resolve_head_bundle", lambda *_a: {"source_manifest_sha256": None})
    monkeypatch.setattr(boundary_stream, "run_chained", lambda *, forecast, **_k: (None, forecast("0" * 64)))
    observer = SimpleNamespace(events=None, finish_stage=lambda **_k: None, enter_stage=lambda *_a, **_k: None)
    runplan._hrrr_single_chain(prep_root=tmp_path, preparation=None, forecast_dir=tmp_path / "run",
                               exp=exp, observer=observer)
    argv = seen[0]
    assert "--devices-table" not in argv
    want = [] if mode is None else stage_cli.streaming_flags("single", tiles=exp.tiles)
    at = argv.index(want[0]) if want else 0
    assert argv[at:at + len(want)] == want if want else "--tiles" not in argv


@pytest.mark.parametrize("mode", ["on", "auto"])
def test_gpuwm_run_streams_the_domain_over_the_cards_as_it_says(mode, tmp_path, monkeypatch):
    """`gpuwm run` printed that the domain streams over the cards and then
    split it whatever [tiles] said, or refused a split `gpuwm check` had
    admitted as a stream."""
    from dataclasses import replace
    from datetime import timedelta
    from types import SimpleNamespace
    from gpuwm import prepared_single_domain_forecast as route
    from gpuwm import runtime
    from gpuwm.core import streaming
    from gpuwm.ingest import case_store
    from test_runtime import _fixture_pair

    exp, data = _fixture_pair(tmp_path)
    exp = replace(exp, devices=_devices(), tiles=StreamingOptions(mode=mode))
    monkeypatch.setattr(runtime, "experiment_grid", lambda *_a: None)
    monkeypatch.setattr(runtime, "_terrain_acoustics_for_case",
                        lambda exp, *_a, **_k: (exp, (), None, None, None))
    monkeypatch.setattr(runtime, "_terrain_clock_for_case", lambda exp, *_a: (exp, ()))
    monkeypatch.setattr(runtime, "_runtime_input_catalog", lambda _d: SimpleNamespace())
    monkeypatch.setattr(runtime, "forcing_snapshots", lambda *_a: {})
    monkeypatch.setattr(runtime, "forcing_schedule", lambda *_a: tuple(
        exp.start_time + timedelta(hours=i) for i in range(2)))
    monkeypatch.setattr(runtime, "resolved_config_report", lambda *_a, **_k: "")
    monkeypatch.setattr(runtime, "release_backend_memory", lambda *_a: None)
    monkeypatch.setattr(runtime, "CudaPreprocessBackend", lambda: None)
    decision = streaming.StreamingDecision(True, "test", 8, 8, 2, 16, store="host",
                                           cards=(0, 1))
    monkeypatch.setattr(route, "_cards_stream_decision", lambda *_a, **_k: decision)
    monkeypatch.setattr(case_store, "initialization_resources", lambda *_a, **_k: {})
    prepared = SimpleNamespace(initial_result=SimpleNamespace(state=object()), cfg=exp.root.run)
    monkeypatch.setattr(runtime, "prepare_experiment_case", lambda *_a, **_k: prepared)
    monkeypatch.setattr(case_store, "build_case_store", lambda *_a, **_k: (prepared, "bundle"))

    def too_small(*_a):
        raise route.DevicesCardsTooSmall("card 0 REFUSED")
    ranks = SimpleNamespace(
        decision=lambda *_a, **_k: SimpleNamespace(stream=True, store="host"),
        admit_single=too_small, case_request=lambda *_a, **_k: None,
        build_single=lambda *_a, **_k: pytest.fail("the domain was split, not streamed"))

    class Reached(Exception):
        pass

    def make_stepper(_state, _cfg, options, *, decision, build):
        raise Reached(options.mode, decision.cards)
    monkeypatch.setattr(streaming, "make_stepper", make_stepper)
    with pytest.raises(Reached) as reached:
        runtime._run_experiment(exp, data, tmp_path / "out", ranks=ranks)
    assert reached.value.args == (mode, (0, 1))


def test_an_adaptive_clock_streams_over_the_cards_with_the_halo_it_grows_into():
    """The halo was priced at a map factor of 1, so the run stopped where the clock had grown:
    "live time_step_sound=8 needs halo ..., but these tile buffers allocated halo ..."."""
    from dataclasses import replace
    import numpy as np
    from gpuwm.core import streaming
    from gpuwm.core.adaptive_clock import acoustic_step_ceiling
    from gpuwm.static.projection import grids_from_projection_config
    from tilestream.harness import halo_radius
    exp = _experiment("on")
    dx = float(exp.root.run.dx)
    run = replace(exp.root.run, use_adaptive_time_step=True, max_time_step=int(dx / 100.0))
    exp = replace(exp, domains=(replace(exp.root, run=run),))
    (grid,) = grids_from_projection_config(exp)
    factor = float(max(np.max(grid.mapfac_u()), np.max(grid.mapfac_v())))
    reached = acoustic_step_ceiling(run, factor)
    assert reached > acoustic_step_ceiling(run, 1.0), factor
    decision = streaming.decide_over_cards(
        exp, tiles_set_aside(exp.tiles, exp.domains), (0, 1), reason="test",
        machine=streaming.planner_machine(vram_bytes=24 * 2**30, name="test"))
    assert decision.halo >= halo_radius(replace(run, time_step_sound=reached))
