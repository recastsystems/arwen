"""``--tiles-vram-gib GIB`` at every command that takes ``--tiles``: the limit reaches the plan, alone or beside it.

It existed on ``gpuwm run`` for WRF inputs alone and was refused there without ``--tiles``, so a run in about 10 GiB of
card memory had to be written into a ``[tiles]`` table by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import tiles_flags
from gpuwm.cli import build_parser
from gpuwm.core import streaming
from gpuwm.tiles_flags import TilesUse
from test_check_child_config import _check, child  # noqa: F401
from test_downscale_chooses_tiles import _experiment
from tilestream import autoplan
from tilestream.test_ledger_gate import _exp

GIB = 1024 ** 3
TEN = 10 * GIB


def parse(*words):
    return build_parser().parse_args(list(words))


def machine():
    from gpuwm.core.preflight import MEASURED_LOCAL_MEMORY_PROFILE
    return autoplan.Machine(44 * GIB, 256 * GIB, device_profile=MEASURED_LOCAL_MEMORY_PROFILE)


def planned(exp):
    """The decision the run door takes for ``exp`` on a 44 GiB card, and the memory it was priced at."""
    options = streaming.options_for_domain(exp.root, exp.tiles)
    estimate = streaming.cold_single_domain_admission(exp, machine=machine(), options=options)
    decision = streaming.cold_single_domain_decision(exp, machine=machine(), options=options, estimate=estimate)
    return decision, TilesUse.of(exp.root.run, options, decision, machine=machine(), estimate=estimate)


# -- what the two options mean -------------------------------------------------------------------------------------------


def test_every_command_with_tiles_takes_the_limit():
    """Read off the parsers, so that a new command cannot offer one without the other."""
    from gpuwm.supervisor import _parser as supervisor

    def commands(parser, path=()):
        yield path, parser
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                for name, child in action.choices.items():
                    yield from commands(child, (*path, name))

    found = {}
    for path, parser in (*commands(build_parser()), *commands(supervisor(), ("supervisor",))):
        options = parser._option_string_actions
        mode = options.get("--tiles")
        # A prepared run's option takes a mode or the whole table; the static downloader's --tiles is not this one.
        if mode is not None and ("on" in (mode.choices or ()) or mode.metavar == tiles_flags.TABLE_METAVAR):
            found[" ".join(path)] = tiles_flags.FLAG in options
    assert all(found.values()), found
    assert {"run", "resume", "import-namelist", "check", "downscale", "go", "domain", "cyclone-setup", "race",
            "standby", "research create", "supervisor worker", "sim"} <= set(found)


@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf", "some"])
def test_a_limit_is_a_positive_number(bad, capsys):
    with pytest.raises(SystemExit):
        parse("run", "a.toml", "--tiles-vram-gib", bad)
    assert "a finite number above zero" in capsys.readouterr().err


def test_the_limit_alone_turns_tiles_on_and_leaves_a_table_that_names_a_mode():
    whole = streaming.StreamingOptions
    silent, setting = _experiment(), streaming.with_tiles_mode
    alone = setting(silent, None, 10).tiles
    assert (alone.mode, alone.vram_budget_bytes) == ("on", TEN)
    assert setting(silent, "auto", 10).tiles.mode == "auto"
    assert setting(replace(silent, tiles=whole(mode="off")), None, 10).tiles.mode == "on"
    pinned = whole(mode="on", tile_nx=200, tile_ny=160, nbuffers=1, vram_budget_bytes=30 * GIB, host_budget_bytes=GIB)
    assert setting(replace(silent, tiles=pinned), None, 10).tiles == replace(pinned, vram_budget_bytes=TEN)
    assert setting(replace(silent, tiles=whole(mode="auto")), None, 10).tiles.mode == "auto"
    assert setting(silent, None, None) is silent
    with pytest.raises(ValueError, match="give one of the two"):
        setting(silent, "off", 10)


@pytest.mark.parametrize("table,mode", [
    ({}, "on"), ({"mode": "off"}, "on"), ({"mode": "auto"}, "auto"), ("auto", "auto"),
    ({"max_redundancy": False}, "auto"),            # a table without a mode is the planner's
    ({"tile_nx": 200, "tile_ny": 160}, "on"),
])
def test_a_written_table_keeps_what_it_says(table, mode):
    written = tiles_flags.stated_table(table, None, 10)
    assert streaming.table_mode(written) == mode and written["vram_budget_bytes"] == TEN
    kept = {} if isinstance(table, str) else {key: value for key, value in table.items() if key != "mode"}
    assert {key: written[key] for key in kept} == kept


def test_the_limit_alone_bounds_a_domain_that_has_a_table_of_its_own():
    exp = _experiment()
    own = replace(exp, domains=(replace(exp.root, tiles=streaming.StreamingOptions(mode="auto")),))
    held = streaming.with_tiles_mode(own, None, 10)
    assert held.tiles.mode == "off"         # the other domains are not put in tiles
    chosen = streaming.options_for_domain(held.root, held.tiles)
    assert (chosen.mode, chosen.vram_budget_bytes) == ("auto", TEN)


def test_the_limit_reaches_the_table_a_split_run_set_aside():
    from gpuwm.core.devices import override_device_count, tiles_set_aside

    exp = _experiment()
    split = replace(exp, devices=override_device_count(exp.devices, 2, log=lambda line: None),
                    tiles=replace(streaming.OFF, beside_cards=streaming.StreamingOptions(mode="auto")))
    kept = tiles_set_aside(streaming.with_tiles_mode(split, None, 10).tiles)
    assert (kept.mode, kept.vram_budget_bytes) == ("auto", TEN)


# -- the plan, its pool and the start line ------------------------------------------------------------------------------


@pytest.mark.parametrize("gib", [10, 12, 16])
def test_the_plan_and_the_pool_stay_inside_the_limit(gib, monkeypatch):
    exp = streaming.with_tiles_mode(_exp(704, "off"), None, gib)
    decision, use = planned(exp)
    assert decision.stream and use.card_bytes <= gib * GIB == use.limit_bytes
    limits, freed = [0], []
    pool = SimpleNamespace(get_limit=lambda: limits[-1], set_limit=lambda size: limits.append(size),
                           free_all_blocks=lambda: freed.append(True))
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        get_default_memory_pool=lambda: pool,
        cuda=SimpleNamespace(get_allocator=lambda: None, set_allocator=lambda malloc: None)))
    with streaming.tile_pool_scope():
        assert streaming.limit_tile_pool(exp.tiles, decision, outside_bytes=use.outside_pool_bytes) == (gib - 1) * GIB
        streaming.settle_tile_pool()
        # The driver's context, the kernels' own stack and the residual allowance are outside the pool.
        assert limits[-1] + use.outside_pool_bytes == gib * GIB and freed
        assert limits[-1] >= use.card_bytes - use.outside_pool_bytes
        streaming.settle_tile_pool()
        assert len(limits) == 3
    assert limits[-1] == 0


@pytest.mark.parametrize("card, processors", [("GeForce RTX 4060", 24), ("GeForce RTX 5090", 170)])
def test_the_pool_of_a_main_domain_is_what_its_plan_gave_it(card, processors, tmp_path, monkeypatch):
    # Breakage: 450 x 369 x 49 at 3 km under a limit of 5.5 GiB. The plan fills the limit with what the card holds
    # beside the pool and what the pool holds; the pool was then held to the limit less 1 GiB on every card. A 24-SM
    # card holds 0.59 GiB beside it, so its tiles were planned with 0.41 GiB the pool refused; a 170-SM card holds
    # 1.61 GiB, so cached blocks could pass the user's limit by 0.61 GiB.
    import test_root_tile_price as price
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setitem(price.CARDS, card, ("NVIDIA " + card, processors, 1536))
    model = price._model(tmp_path, card, price.THOMPSON, {"radt": 3.0}, (450, 369, 3000.0))
    assert model.root_route
    window = (225, 185)
    terms = model.terms(window[0] * window[1] * model.nz, 1, window)
    limit = terms["vram_bytes"]              # a plan fills its limit: a main domain keeps fields on the card for that
    monkeypatch.setattr(streaming, "streamed_envelope", lambda *a, **k: SimpleNamespace(
        terms=terms, peak_vram_bytes=limit, boundary_table_bytes=0, expected_host_bytes=0, file_copy_bytes=0,
        checkpoint_copy_bytes=0))
    options = streaming.StreamingOptions(mode="on", vram_budget_bytes=limit)
    decision = SimpleNamespace(stream=True, road="tiles", store="host", resident_bytes=limit, cards=(0,))
    use = TilesUse.of(model.cfg, options, decision)
    limits = [0]
    pool = SimpleNamespace(get_limit=lambda: limits[-1], set_limit=lambda size: limits.append(size),
                           free_all_blocks=lambda: None)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        get_default_memory_pool=lambda: pool,
        cuda=SimpleNamespace(get_allocator=lambda: None, set_allocator=lambda malloc: None)))
    with streaming.tile_pool_scope():
        assert streaming.limit_tile_pool(options, decision, outside_bytes=use.outside_pool_bytes) == limit - GIB
        streaming.settle_tile_pool()
        assert limits[-1] == terms["pool_with_headroom_bytes"] == limit - use.outside_pool_bytes
    assert limits[-1] == 0
    # A lower limit somebody set on the pool before is kept.
    limits.append(2 * GIB)
    with streaming.tile_pool_scope():
        streaming.limit_tile_pool(options, decision, outside_bytes=use.outside_pool_bytes)
        streaming.settle_tile_pool()
        assert limits[-1] == 2 * GIB


@pytest.mark.parametrize("outside", [GIB * 6 // 10, GIB * 9 // 4])
def test_the_pool_of_a_tree_is_the_limit_less_what_stands_beside_it(outside, monkeypatch):
    # Breakage: `gpuwm run --met-em ... --tiles auto --tiles-vram-gib 10` plans as a tree of domains, and that door never
    # said what the card holds beside the pool: the pool kept the limit less 1 GiB, so cached blocks could carry the run
    # past the user's limit by all that stands beside the pool above that.  The door may plan twice (after a record of
    # the scheme); the second plan is not held to the first one's figure.
    from gpuwm.core import preflight, streamed_relocation
    exp = SimpleNamespace(tiles=streaming.StreamingOptions(mode="on", vram_budget_bytes=10 * GIB), domains=(None, None))
    decision = streaming.StreamingDecision(True, "why", nbuffers=1, ntiles=2, store="host")
    tree = SimpleNamespace(decided=[(None, decision)], process_overhead_bytes=outside)
    monkeypatch.setattr(streaming, "tree_streams_anywhere", lambda *a, **k: True)
    monkeypatch.setattr(streaming, "decide_tree", lambda *a, **k: tree)
    monkeypatch.setattr(streamed_relocation, "mark_reconstruction_nodes", lambda *a, **k: None)
    monkeypatch.setattr(preflight, "admission_estimate", lambda *a, **k: None)
    limits = [0]
    pool = SimpleNamespace(get_limit=lambda: limits[-1], set_limit=lambda size: limits.append(size),
                           free_all_blocks=lambda: None)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        get_default_memory_pool=lambda: pool,
        cuda=SimpleNamespace(get_allocator=lambda: None, set_allocator=lambda malloc: None)))
    with streaming.tile_pool_scope():
        assert streaming.cold_tree_streaming_decision(exp, []) is tree
        assert streaming.cold_tree_streaming_decision(exp, []) is tree
        assert limits[-1] == 9 * GIB            # the preparation, which starts none of the forecast's kernels
        streaming.settle_tile_pool()
        assert limits[-1] + outside == 10 * GIB
    assert limits[-1] == 0


def test_a_run_without_a_limit_has_no_pool_bound():
    with streaming.tile_pool_scope():
        assert streaming.limit_tile_pool(streaming.StreamingOptions(mode="on"),
                                         streaming.StreamingDecision(True, "why")) is None
        streaming.settle_tile_pool()
    streaming.settle_tile_pool()


def test_the_start_line_says_the_tiles_and_both_memories():
    exp = streaming.with_tiles_mode(_exp(704, "off"), None, 10)
    decision, use = planned(exp)
    line = streaming.tiles_in_plain_words({1: decision}, use)
    assert line.startswith(
        f"d01 runs in {decision.ntiles} tiles of {decision.tile_nx} x {decision.tile_ny} cells, one after another, "
        f"with up to {use.card_bytes / GIB:.2f} GiB of card memory (limit 10.00 GiB) and "
        f"{use.system_bytes / GIB:.2f} GiB of system memory ({use.file_copy_bytes / GIB:.2f} GiB of it to write "
        "history files, only if it is free). Same forecast, slower steps.")
    assert "to write history files and checkpoints, only if" in use._replace(checkpoints=True).words()
    assert "\n" not in line and use.system_bytes > GIB
    unlimited = use._replace(limit_bytes=None)
    assert "(limit" not in unlimited.words() and " on each card and " in use._replace(cards=2, limit_bytes=None).words()
    tree = SimpleNamespace(priced=True, process_overhead_bytes=GIB, vram_spent_bytes=6 * GIB,
                           radiation_transient_bytes=2 * GIB, host_spent_bytes=20 * GIB)
    said = TilesUse.of_tree(exp.tiles, tree).words()
    assert said == ", with up to 9.00 GiB of card memory (limit 10.00 GiB) and 20.00 GiB of system memory"
    assert TilesUse.of_tree(exp.tiles, None) is None


def test_a_cache_without_a_price_is_left_out_under_a_limit(monkeypatch):
    from gpuwm.core import regional_speed

    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "_adjoint_attached", lambda: False)
    monkeypatch.setattr("gpuwm.wrf_exact.ENABLED", False)
    ring = streaming.StreamingDecision(True, "ring", nbuffers=2, ntiles=6, write_mode="ring", store="host")
    chosen = lambda decision: streaming._tile_forcing_mode(SimpleNamespace(specified=True), decision, 6)
    assert chosen(ring) == "domain"
    held = SimpleNamespace(tile_pool_held=True)
    monkeypatch.setattr(streaming, "_pool_scope", SimpleNamespace(get=lambda: held))
    assert chosen(ring) == "sent"
    assert chosen(replace(ring, detail={"forcing_bank_bytes": 1})) == "domain"
    assert chosen(replace(ring, detail={"forcing_bank_bytes": 0, "edge_data": "sent"})) == "sent"


# -- run, its worker, resume, import, check -----------------------------------------------------------------------------


def test_run_config_and_its_worker(tmp_path):
    from gpuwm.supervisor import _parser, _worker_command

    args = parse("run", "a.toml", "--tiles-vram-gib", "10")
    assert (args.tiles, args.tiles_vram_gib) == (None, 10.0)
    command = _worker_command(tmp_path / "a.toml", tmp_path / "b.toml", tmp_path, restart=None, health_debug=False,
                              tiles=args.tiles, tiles_vram_gib=args.tiles_vram_gib)
    assert "--tiles" not in command
    worker = _parser().parse_args(command[3:])
    exp = streaming.with_tiles_mode(_exp(704, "off"), worker.tiles, worker.tiles_vram_gib)
    decision, use = planned(exp)
    assert decision.stream and decision.budget_bytes <= TEN and use.card_bytes <= TEN


def test_run_config_is_no_longer_refused(monkeypatch, tmp_path):
    from gpuwm import capabilities, cli, provenance_gate, supervisor

    monkeypatch.setattr(capabilities, "require_for_command", lambda *a: None)
    monkeypatch.setattr(provenance_gate, "announce", lambda *a: None)
    seen = []
    monkeypatch.setattr(supervisor, "supervise_from_cli", lambda args: seen.append(args) or 0)
    monkeypatch.setattr(cli, "_dispatch_run_config", lambda args: seen.append(args) or 0, raising=False)
    config = tmp_path / "absent.toml"
    code = cli.main(["run", str(config), "--outdir", str(tmp_path / "out"), "--tiles-vram-gib", "10"])
    # The file is absent, so the run stops there: past the options, which used to stop it with a usage error.
    assert code != 0 and not seen


def test_the_wrf_input_doors_take_it_alone(monkeypatch):
    from gpuwm import metem_door, metem_forecast, provenance_gate, wrfinput_forecast, wrfinput_go

    text = metem_door.with_tiles_table("x = 1\n", None, vram_gib=10)
    assert tomllib.loads(text)["tiles"] == {"mode": "on", "vram_budget_bytes": TEN}
    seen = []
    monkeypatch.setattr(provenance_gate, "announce", lambda *a: None)
    monkeypatch.setattr(metem_forecast, "run_metem_forecast", lambda *a, **kw: seen.append(kw) or 0)
    monkeypatch.setattr(wrfinput_forecast, "run_wrf_forecast", lambda *a, **kw: seen.append(kw) or 0)
    assert metem_forecast.main(["--met-em", "m", "--outdir", "o", "--tiles-vram-gib", "10"]) == 0
    assert wrfinput_forecast.main(["--wrfinput", "m", "--outdir", "o", "--tiles-vram-gib", "10"]) == 0
    assert [kw["tiles_vram_gib"] for kw in seen] == [10.0, 10.0]
    args = parse("go", "--wrfinput", "inputs", "--tiles-vram-gib", "10")
    wrfinput_go.validate_controls(args)
    assert wrfinput_go._tiles(args) == {"tiles": "on", "tiles_vram_gib": 10.0}


def test_resume_and_import_take_it():
    assert parse("resume", "a.toml", "--tiles-vram-gib", "10").tiles_vram_gib == 10.0
    assert parse("import-namelist", "namelist.input", "--tiles-vram-gib", "10").tiles is None


def test_resuming_a_go_run_passes_it_on():
    from gpuwm import go_handoff

    args = parse("resume", "a.toml", "--tiles-vram-gib", "10")
    words = go_handoff._go_options(args)
    assert words == ["--tiles-vram-gib", "10.0"]
    # The stopped run's own limit goes on with it; a resume that says "whole" leaves it behind.
    ran = {"forecast_tiles_vram_gib": 12.0}
    assert "--tiles-vram-gib=12.0" in go_handoff._runs_own_words(ran, [])
    assert go_handoff._runs_own_words(ran, words) == []
    assert go_handoff._runs_own_words(ran, ["--tiles", "off"]) == []
    assert go_handoff._runs_own_words({"forecast_tiles": "off"}, words) == []


def test_check_prices_a_configuration_with_it(monkeypatch, tmp_path):
    from gpuwm.core import preflight
    from gpuwm import cli

    priced = []

    def stop(exp):
        priced.append(exp.tiles)
        raise RuntimeError("priced")

    monkeypatch.setattr(preflight, "_load_experiment_any", lambda path: _exp(704, "off"))
    monkeypatch.setattr("gpuwm.spectral_seam.refuse_streamed_spectral_numerics", stop)
    config = tmp_path / "a.toml"
    config.write_text("[experiment]\n")
    args = parse("check", str(config), "--tiles-vram-gib", "10")
    with pytest.raises(ValueError, match="priced"):
        cli.combined_check_main(args) if not hasattr(args, "func") else preflight.check_main(args)
    assert (priced[-1].mode, priced[-1].vram_budget_bytes) == ("on", TEN)


# -- downscale ----------------------------------------------------------------------------------------------------------


def test_downscale_writes_it_and_the_child_reads_it(tmp_path):
    from gpuwm.downscale import _render_child_toml
    from gpuwm.offline_child import resolve_child_streaming_options as resolve

    derived = tomllib.loads(_render_child_toml({}, tiles_vram_gib=10))
    assert derived["tiles"] == {"mode": "on", "vram_budget_bytes": TEN}
    assert tomllib.loads(_render_child_toml({}, tiles_mode="auto", tiles_vram_gib=10))["tiles"]["mode"] == "auto"
    assert "tiles" not in tomllib.loads(_render_child_toml({}))
    from test_offline_child_tiles import _child_toml
    plain = _child_toml(tmp_path / "plain")
    assert resolve(plain, None, 10) == resolve(plain, "on", 10)
    assert (resolve(plain, None, 10).mode, resolve(plain, None, 10).vram_budget_bytes) == ("on", TEN)
    table = '[tiles]\nmode = "on"\ntile_nx = 200\ntile_ny = 160\nnbuffers = 1\nvram_budget_bytes = 32212254720\n'
    pinned = _child_toml(tmp_path / "pinned", tiles_block=table)
    held = resolve(pinned, None, 10)
    assert (held.mode, held.tile_nx, held.nbuffers, held.vram_budget_bytes) == ("on", 200, 1, TEN)
    from gpuwm.offline_child import OfflineChildContractError
    with pytest.raises(OfflineChildContractError, match="give one of the two"):
        resolve(plain, "off", 10)


def test_the_child_plan_is_held_to_it(tmp_path, capsys):
    from gpuwm.cli import main
    from test_offline_child_tiles import _child_toml, _parent_archive, _plan

    namelist = _parent_archive(tmp_path)
    args = ["downscale", str(tmp_path), "--parent-domain", "3", "--parent-namelist", str(namelist), "--ratio", "1",
            "--i-parent-start", "4", "--j-parent-start", "4", "--accept-parent-cadence", "--vram-gib", "24",
            "--out", str(tmp_path / "child-run"), "--dry-run", "--child-config", str(_child_toml(tmp_path / "plain"))]
    assert main([*args, "--tiles", "auto", "--tiles-vram-gib", "10"]) == 0
    plan = _plan(capsys)
    assert plan["tiles"]["mode"] == "auto" and plan["streaming"]["budget_bytes"] <= TEN
    # Alone it means tiles on, which this 12 x 10 child is too small for.
    assert main([*args, "--tiles-vram-gib", "10"]) != 0
    assert "cannot be tiled at all" in capsys.readouterr().err


def test_a_large_child_runs_in_tiles_under_it(child, capsys):
    """The review's sentence is the run's start line."""
    code, out, err = _check(capsys, child(), "--free-gib", "60", "--tiles-vram-gib", "10")
    assert code == 0, err
    said = next(line for line in out.splitlines() if " tiles of " in line)
    assert "(limit 10.00 GiB)" in said and float(said.split("up to ")[1].split(" GiB")[0]) <= 10.0


def test_a_moving_child_carries_it_through_its_segments():
    from gpuwm import moving_downscale

    segment = moving_downscale._segment_args(argparse.Namespace(tiles=None, tiles_vram_gib=10.0), moving_child=True)
    assert segment.tiles_vram_gib == 10.0
    assert "tiles_vram_gib" in moving_downscale.CARRY_ON_MAY_DIFFER


# -- go -----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("table,mode,expected", [
    ("", None, {"mode": "on", "vram_budget_bytes": TEN}),
    ("", "auto", {"mode": "auto", "vram_budget_bytes": TEN}),
    ('\n[tiles]\nmode = "auto"\nvram_budget_bytes = 1\n', None, {"mode": "auto", "vram_budget_bytes": TEN}),
    ('\n[tiles]\nmax_redundancy = false\n', "auto", {"mode": "auto", "vram_budget_bytes": TEN}),
    ('\n[tiles]\nmode = "on"\ntile_nx = 200\ntile_ny = 160\n', None,
     {"mode": "on", "tile_nx": 200, "tile_ny": 160, "vram_budget_bytes": TEN}),
])
def test_go_writes_it_into_the_copy_it_runs(tmp_path, capsys, table, mode, expected):
    from gpuwm import go_cli
    from test_go_tiles_flag import _demo

    config, payload = _demo(tmp_path)
    if table:
        config.write_text(config.read_text(encoding="utf-8") + table, encoding="utf-8")
        payload = tomllib.loads(config.read_text(encoding="utf-8"))
    args = SimpleNamespace(tiles=mode, tiles_vram_gib=10.0, prepared_root=None, restart=None, outdir=tmp_path / "out")
    out, restated = go_cli._at_flag_tiles(args, config, payload)
    assert restated["tiles"] == expected and tomllib.loads(out.read_text(encoding="utf-8"))["tiles"] == expected
    assert "--tiles-vram-gib 10" in capsys.readouterr().out
    assert go_cli._at_flag_tiles(args, out, restated) == (out, restated)    # already so
    args = SimpleNamespace(**{**vars(args), "tiles": "off"})
    with pytest.raises(go_cli.GoRefusal, match="give one of the two"):
        go_cli._at_flag_tiles(args, config, payload)


def test_go_on_a_prepared_bundle(tmp_path):
    from gpuwm import runplan, stage_cli
    from test_go_tiles_flag import _bundle
    from test_go_tiles_flag import _exp as launch

    def table(mode=None, **options):
        plan = SimpleNamespace(run_options={"forecast_tiles": None, "forecast_tiles_vram_gib": 10.0, **options})
        return runplan._prepared_launch_tiles(plan, launch(mode), _bundle(tmp_path))

    flags = stage_cli.streaming_flags("single", tiles=table())
    sent = json.loads(flags[flags.index("--tiles") + 1])
    assert sent["mode"] == "on" and sent["vram_budget_bytes"] == TEN
    assert table("auto").mode == "auto" and table("auto").vram_budget_bytes == TEN
    assert table(forecast_tiles="auto").mode == "auto"
    with pytest.raises(runplan.PlanError, match="give one of the two"):
        table(forecast_tiles="off")
    assert runplan._run_option("forecast_tiles_vram_gib", 10, Path(".")) == 10.0
    with pytest.raises(runplan.PlanError, match="positive number of GiB"):
        runplan._run_option("forecast_tiles_vram_gib", 0, Path("."))


# -- the doors that write a configuration or start one of the above -----------------------------------------------------


def test_the_domain_wizard_writes_it(tmp_path):
    from gpuwm import launchpad_api as api
    from gpuwm.experiment import load_experiment
    from test_launchpad_api import values

    large = {**values(tmp_path), "width": 1500, "height": 1500, "dx": 3}
    made = api.create_draft({**large, "tiles": "", "tiles_vram": 10})
    tiles = load_experiment(Path(made["path"])).tiles
    assert (tiles.mode, tiles.vram_budget_bytes) == ("on", TEN)
    other = tmp_path / "auto"
    other.mkdir()
    made = api.create_draft({**values(other), "tiles": "auto", "tiles_vram": 10})
    assert load_experiment(Path(made["path"])).tiles.vram_budget_bytes == TEN


def test_a_cyclone_setup_writes_it():
    from gpuwm import cyclone_setup

    kw = dict(cycle="2026090900", point=(18., -65.), hours=6)
    text, exp = cyclone_setup.configuration_text(**kw, tiles="on", tiles_vram_gib=10)
    assert tomllib.loads(text)["tiles"] == {"mode": "on", "vram_budget_bytes": TEN}
    assert exp.tiles.vram_budget_bytes == TEN
    # The whole-card layout it is compared with has no tiles to limit.
    assert "vram_budget_bytes" not in cyclone_setup.configuration_text(**kw, tiles="off", tiles_vram_gib=10)[0]


def test_race_passes_it_on(tmp_path):
    from gpuwm import race
    from test_race import arguments

    def words(*tokens):
        args = arguments("--hours", "1", *tokens)
        return race.command_for(args, race.recipe_row("hrrr"), race.cycle_time(args.cycle), tmp_path)[0]

    alone = words("--tiles-vram-gib", "10")
    assert alone[alone.index("--tiles") + 1] == "on" and alone[alone.index("--tiles-vram-gib") + 1] == "10"
    plain = words()
    assert plain[plain.index("--tiles") + 1] == "auto" and "--tiles-vram-gib" not in plain


def test_standby_writes_it_into_the_recipe(tmp_path, monkeypatch):
    from gpuwm import standby_cli

    seen = []

    def stop(document, cycle):
        seen.append(document)
        raise ValueError("planned")

    monkeypatch.setattr(standby_cli, "analysis_plan", stop, raising=False)
    args = parse("standby", "--recipe", "hrrr", "--cycle", "2026-10-21T00", "--hours", "1",
                 "--outdir", str(tmp_path / "out"), "--tiles-vram-gib", "10")
    args.func(args)
    assert seen[-1]["tiles"]["mode"] in ("on", "auto") and seen[-1]["tiles"]["vram_budget_bytes"] == TEN


def test_a_research_workspace_passes_it_to_the_wizard():
    from gpuwm import research_workspaces

    args = parse("research", "create", "r", "--polygon=p.json", "--source=gfs", "--cycle=2026-09-05T18", "--hours=3",
                 "--hardware-class=32", "--out=new.toml", "--tiles-vram-gib=10")
    assert args.tiles is None and args.tiles_vram_gib == 10.0
    import inspect
    assert "--tiles-vram-gib=" in inspect.getsource(research_workspaces)
