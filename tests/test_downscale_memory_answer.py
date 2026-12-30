"""``gpuwm downscale`` answers for memory before anything is fetched, and a refusal leaves nothing behind.

THE BREAKAGE (28 Dec 2026, a 750 x 660 x 49 child at 300 m on a 16 GB card): the dry run ended with exit code 0 and
``"warnings": []`` though its own plan held 34.57 GiB against 15.21 GiB free; the run was refused only after three
minutes of land data; and it left ``downscale-plan.json`` in ``--out``, so the corrected command was refused too.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from gpuwm import downscale, downscale_pricing, offline_child_run
from gpuwm.cli import main as cli_main
from gpuwm.core import streaming
from gpuwm.offline_child import OfflineChildContractError
from test_downscale_cli import _child_door
from test_downscale_pricing import _fake_machine, _refused_child_cfg

GIB = 1024 ** 3


@pytest.fixture(autouse=True)
def _gate_as_shipped(monkeypatch):
    from gpuwm.core.resident_admission import MEMORY_GATE_OVERRIDE_ENV

    monkeypatch.delenv(MEMORY_GATE_OVERRIDE_ENV, raising=False)


def _door(tmp_path, monkeypatch, free_gib, *flags, measured=True, card_gib=16.0):
    """The command's argv on a computer whose card has ``free_gib`` free."""
    import gpuwm.domain_wizard as wizard

    monkeypatch.setattr(wizard, "resolve_sizing_budget", lambda *_, **__: wizard.SizingBudget(
        card_gib, int(free_gib * GIB), None, "test card", measured))
    return [*_child_door(tmp_path), "--render-products", "none", *flags]


def _plan(out: str) -> dict:
    return json.loads(out[out.index("{\n"):])


def test_a_dry_run_says_that_the_run_would_be_refused(tmp_path, monkeypatch, capsys):
    door = _door(tmp_path, monkeypatch, 1.0, "--tiles", "off", "--dry-run")
    assert cli_main(door) == 2
    said = capsys.readouterr()
    plan = _plan(said.out)
    assert plan["would_run"]["how"] == "refused" and plan["would_run"]["exit_code"] == 2
    assert plan["would_run"]["short_of"] == "card"
    assert "the card has 1.00 GiB free" in plan["would_run"]["sentence"]
    assert any("the card has 1.00 GiB free" in json.dumps(row) for row in plan["warnings"])
    # The refusal and its remedy are the last words: the page and other programs show those.
    from gpuwm.gui import runs
    assert "the card has 1.00 GiB free" in runs.last_words(said.err)
    assert "[tiles] mode = 'auto'" in runs.last_remedy(said.err)
    assert said.err.count("the card has 1.00 GiB free") == 1
    # The plan is there to be read, and --out is free for the corrected command.
    assert (tmp_path / "child-run.downscale-plan.json").is_file()
    assert not (tmp_path / "child-run").exists()


def test_a_dry_run_says_that_the_child_fits(tmp_path, monkeypatch, capsys):
    assert cli_main(_door(tmp_path, monkeypatch, 15.0, "--dry-run")) == 0
    out = capsys.readouterr().out
    plan = _plan(out)
    assert plan["would_run"]["how"] == "whole" and plan["would_run"]["exit_code"] == 0
    assert "runs in one piece" in out and "15.00 GiB is free" in plan["would_run"]["sentence"]


def test_a_child_too_big_for_the_card_is_reviewed_as_it_runs():
    cfg = _refused_child_cfg()
    whole = downscale_pricing.price_child(cfg, streaming.OFF, machine=_fake_machine(64.0),
                                          basis=downscale_pricing.MEASURED_BASIS).peak_envelope_bytes / GIB
    small = _fake_machine(whole - 0.6)

    def answer(options, **kw):
        pricing = downscale_pricing.price_child(cfg, options, machine=small, choose_road=True,
                                                basis=downscale_pricing.MEASURED_BASIS)
        return downscale.what_the_run_does(cfg, pricing, small, **kw)

    said, refusal, in_tiles = answer(streaming.OFF)
    assert said["how"] == "tiles" and said["tiles"] > 1 and refusal is None
    assert f"runs in {said['tiles']} tiles" in in_tiles and said["sentence"].endswith(
        "--tiles off refuses such a child instead.")
    said, refusal, _ = answer(streaming.StreamingOptions(mode="off"))
    assert said["how"] == "refused" and refusal is not None
    # Told to start whatever the price says, it starts, and the words say why.
    said, refusal, _ = answer(streaming.StreamingOptions(mode="off"), no_memory_gate=True)
    assert said["how"] == "whole" and refusal is None and "--no-memory-gate" in said["sentence"]


def test_the_run_is_refused_before_it_starts_and_the_folder_is_free_again(tmp_path, monkeypatch, capsys):
    started = []
    monkeypatch.setattr(offline_child_run, "run", lambda ns: started.append(ns) or {"result": "PASS"})
    assert cli_main(_door(tmp_path, monkeypatch, 1.0, "--tiles", "off")) == 2
    assert started == [] and "the card has 1.00 GiB free" in capsys.readouterr().err
    assert not (tmp_path / "child-run").exists()
    # The corrected command, into the same folder.
    assert cli_main(_door(tmp_path, monkeypatch, 15.0)) == 0 and len(started) == 1


def test_a_card_somebody_only_named_is_the_runs_to_read(tmp_path, monkeypatch, capsys):
    """--vram-gib describes a card; with --tiles off the run is admitted on the one it finds."""
    started = []
    monkeypatch.setattr(offline_child_run, "run", lambda ns: started.append(ns) or {"result": "PASS"})
    # A card of 1.9 GiB counts as 1.15 GiB free: too little on the largest one
    # of that size (1.20 GiB), enough on those with fewer processors.
    named = _door(tmp_path, monkeypatch, 1.0, "--tiles", "off", measured=False, card_gib=1.9)
    assert cli_main([*named, "--dry-run"]) == 0 and started == []
    would = _plan(capsys.readouterr().out)["would_run"]
    assert would["how"] == "unknown" and "estimate" in would["sentence"]
    # No card runs it in 0.75 GiB.
    named = _door(tmp_path, monkeypatch, 0.5, "--tiles", "off", measured=False, card_gib=1.5)
    assert cli_main([*named, "--dry-run"]) == 2 and started == []
    assert cli_main(named) == 0 and len(started) == 1
    # So the plan of that run does not say that it was refused.
    assert "would_run" not in json.loads((tmp_path / "child-run" / "downscale-plan.json").read_text())


def _refuses_at_the_start(started, *, before=lambda out: None, accepted=False):
    def run(namespace):
        started.append(namespace)
        before(namespace.outdir)
        if accepted:
            namespace.run_accepted = True
        raise OfflineChildContractError("this computer has no memory free for it now")
    return run


def test_a_run_refused_at_its_start_hands_the_folder_back(tmp_path, monkeypatch, capsys):
    started = []
    door = _door(tmp_path, monkeypatch, 15.0)
    monkeypatch.setattr(offline_child_run, "run", _refuses_at_the_start(started))
    assert cli_main(door) == 2 and cli_main(door) == 2
    assert len(started) == 2, capsys.readouterr().err
    assert not (tmp_path / "child-run").exists()


def test_a_refused_run_keeps_every_file_it_did_not_write(tmp_path, monkeypatch, capsys):
    out = tmp_path / "child-run"
    door = _door(tmp_path, monkeypatch, 15.0)
    monkeypatch.setattr(offline_child_run, "run", _refuses_at_the_start(
        [], before=lambda folder: (folder / "notes.txt").write_text("mine")))
    assert cli_main(door) == 2
    assert (out / "notes.txt").read_text() == "mine"
    # A plan somebody changed meanwhile is theirs as well.
    (out / "notes.txt").unlink()
    for left in list(out.iterdir()):
        left.unlink()
    monkeypatch.setattr(offline_child_run, "run", _refuses_at_the_start(
        [], before=lambda folder: (folder / "downscale-plan.json").write_text('{"mine": 1}')))
    assert cli_main(door) == 2
    assert json.loads((out / "downscale-plan.json").read_text()) == {"mine": 1}


def test_a_run_that_had_started_keeps_its_folder(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(offline_child_run, "run", _refuses_at_the_start([], accepted=True))
    assert cli_main(_door(tmp_path, monkeypatch, 15.0)) == 2
    assert (tmp_path / "child-run" / "downscale-plan.json").is_file()


@pytest.mark.parametrize("short_of", ("nothing", "card", "computer memory"))
def test_the_run_asks_for_memory_before_it_fetches_land_data(tmp_path, monkeypatch, short_of):
    from gpuwm import offline_child_geography
    from gpuwm.core.resident_admission import ResidentMemoryRefused
    from test_downscale_declared_budget import _decide
    from test_downscale_pricing import _Sentinel
    from tilestream.hoststore import HostMemoryExhausted

    fetched = []

    def fetch(*args, **kwargs):
        fetched.append(args)
        raise _Sentinel()

    monkeypatch.setattr(offline_child_geography, "load_child_static_policy",
                        lambda *a, **k: SimpleNamespace(own=True, may_fetch=True, terrain="own"))
    monkeypatch.setattr(offline_child_geography, "build_child_geography", fetch)
    if short_of == "card":
        def refuse(*a, **k):
            raise ResidentMemoryRefused("the card is too small", need_bytes=2, free_bytes=1, terms={}, what="child")
        monkeypatch.setattr(streaming, "admit_resident_road", refuse)
    elif short_of == "computer memory":
        def refuse(*a, **k):
            raise HostMemoryExhausted("the computer has no memory free")
        monkeypatch.setattr(streaming, "admit_pinned_road", refuse)
    if short_of == "nothing":
        _decide(tmp_path, monkeypatch, None)
        assert len(fetched) == 1
        return
    with pytest.raises((ResidentMemoryRefused, OfflineChildContractError)):
        _decide(tmp_path, monkeypatch, None)
    assert fetched == []
