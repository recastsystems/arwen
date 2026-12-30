"""A plan made before a card is asked does not refuse for a cost of the card.

The reference profile has 170 processors. At 80 levels its NSSL stack alone
takes 3.5 GiB, so a nest that cards of 8 GB run in tiles was refused before
the run started. A size alone is priced on the largest card of that size now,
which decides most of these itself; the others are left to the run.
"""
import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm import downscale_pricing as dp
from gpuwm.cli import main as cli_main
from gpuwm.core import moist_tile_price, storm_platform, streaming
from gpuwm.core.arwen_plus import offline_child_scope, settle_child
from gpuwm.core.mynn_pbl_scratch import mynn_pricing_memory
from gpuwm.domain_wizard import card_assumed_free_gib
from gpuwm.downscale import what_the_run_does
from test_check_child_config import child  # noqa: F401
from test_child_workspace import mapped, measured_mode  # noqa: F401
from test_unasked_card_price import ABSENT, APPROVED, GIB, card, door, severe  # noqa: F401
from tilestream import autoplan, hoststore
from tilestream.autoplan import CannotPlan, Machine

SMALL = 7.32421875


@pytest.fixture(autouse=True)
def main_memory(monkeypatch):
    """96 GiB to give: the windows follow the main memory that is free, and the computer of the test would decide."""
    def of(total, free):
        for name, value in dict(_cgroup_memory_limit=None, _cgroup_memory_headroom=None, _host_memtotal=total * GIB,
                                _host_memavailable=free * GIB).items():
            monkeypatch.setattr(autoplan, name, lambda *_, value=value, **__: value)
        monkeypatch.setattr(hoststore, "host_memory", lambda: {**read(), "total": total * GIB, "available": free * GIB})
    read = hoststore.host_memory
    of(125, 96)
    return of


def priced(cfg, profile, gib, *, mode="on", basis=dp.DECLARED_BASIS, **more):
    machine = Machine(int(card_assumed_free_gib(gib) * GIB), 62 * GIB, device_profile=profile)
    options = streaming.OFF if mode == "off" else replace(
        streaming.OFF, mode=mode, store="host", write_mode="ring")
    with offline_child_scope(), mynn_pricing_memory(
            total_bytes=16_652_042_240, free_bytes=int(15.2 * GIB)):
        settle_child(cfg)
        answer = dp.price_child(cfg, options, machine=machine, basis=basis,
                                vram_gib=gib, profile=profile, **more)
        return answer, machine, what_the_run_does(cfg, answer, machine)


def test_a_size_alone_decides_a_deep_nest():
    answer, _, (would, refusal, _) = priced(severe(nz=80), None, SMALL, review=True)
    assert refusal is None and would["how"] == "tiles" and answer.decision.ntiles > 1


@pytest.mark.parametrize("profile", ABSENT)
def test_a_deep_nest_is_left_to_the_run(profile):
    answer, _, (would, refusal, tiles) = priced(severe(nz=80), profile, SMALL, review=True)
    assert answer.decision is None and refusal is None and tiles is None
    assert would["how"] == "unknown" and would["exit_code"] == 0
    assert "estimate" in would["sentence"] and "plans again" in would["sentence"]
    assert answer.plan_entry()["why"] == answer.left_to_the_run == would["sentence"]


@pytest.mark.parametrize("processors", [24, 30, 70])
def test_cards_that_are_read_decide_it(processors):
    answer, _, (would, refusal, _) = priced(severe(nz=80), card(APPROVED, processors), SMALL)
    assert refusal is None and would["how"] == "tiles" and answer.decision.ntiles > 1


def test_the_run_still_refuses_on_the_card_it_reads():
    """The run never asks for a review, and a card that was read is no estimate."""
    with pytest.raises(CannotPlan):
        priced(severe(nz=80), ABSENT[0], SMALL)
    # On a compiler whose storm kernels are read, even the largest card holds it at this size and refuses at a smaller one.
    assert priced(severe(nz=80), card(APPROVED, 170), SMALL, review=True)[0].decision.ntiles > 1
    with pytest.raises(CannotPlan):
        priced(severe(nz=80), card(APPROVED, 170), 4.5, review=True)
    with pytest.raises(CannotPlan):
        priced(severe(nz=80), ABSENT[0], SMALL, review=True, basis=dp.MEASURED_BASIS)


def test_what_no_card_holds_is_refused_at_once():
    """No card has 2 GiB of windows for this nest."""
    with pytest.raises(CannotPlan):
        priced(severe(nz=80), ABSENT[0], 2.5, review=True)
    assert min(c.multiprocessor_count for c in dp.cards_not_read(None, 5.)) == 14


@pytest.mark.parametrize("gib, count", [(SMALL, 24), (10., 18), (12., 15)])
def test_a_plan_that_fits_keeps_its_windows(gib, count):
    answer, _, (would, _, _) = priced(severe(), ABSENT[0], gib, review=True)
    assert would["how"] == "tiles" and answer.decision.ntiles == count
    assert answer.left_to_the_run is None


def test_a_whole_nest_is_not_refused_for_the_reference_stack():
    """Tiles off, ordinary price: the reference needs 6.0 GiB, other cards less."""
    cfg = mapped(diff_opt=2, nx=240, ny=240)
    answer, _, (would, refusal, _) = priced(cfg, ABSENT[0], 6.6, mode="off", review=True)
    assert answer.peak_envelope_bytes > answer.machine_free_bytes
    assert refusal is None and would["how"] == "unknown" and would["exit_code"] == 0
    # The same price on a card that was read is refused as before.
    _, _, (would, refusal, _) = priced(cfg, card(None, 170), 6.6, mode="off", review=True)
    assert refusal is not None and would["how"] == "refused" and would["exit_code"] == 2
    _, _, (would, refusal, _) = priced(cfg, ABSENT[0], 4., mode="off", review=True)
    assert refusal is not None and would["how"] == "refused"


def test_check_answers_a_script(monkeypatch, tmp_path, capsys):
    """Two for a nest the run may hold, 4 for one no card of that size holds."""
    from gpuwm import child_check
    monkeypatch.setattr("gpuwm.offline_child.resolve_child_run_config", lambda path: severe(nz=80))
    monkeypatch.setattr("gpuwm.offline_child.resolve_child_streaming_options", lambda *_: replace(
        streaming.OFF, mode="on", store="host", write_mode="ring"))
    monkeypatch.setattr("gpuwm.offline_child.resolve_child_device_options", lambda *_, **__: SimpleNamespace(enabled=False))
    monkeypatch.setattr("gpuwm.core.devices.tiles_beside_split", lambda devices, tiles: (tiles, None))
    for gib, free, code, how in ((SMALL, None, 0, "tiles"), (32., card_assumed_free_gib(SMALL), 2, "unknown"),
                                 (2.5, None, 4, "refused")):
        args = SimpleNamespace(config=tmp_path / "nest.toml", alloc=False, vram_gib=gib, free_gib=free, budget_gib=None,
                               card=None, json=True)
        assert child_check.child_check_main(args) == code
        report = json.loads(capsys.readouterr().out)
        assert report["exit_code"] == code and report["would_run"]["how"] == how


def test_check_says_that_it_is_an_estimate(child, capsys):  # noqa: F811
    path = child()
    assert cli_main(["check", path, "--free-gib", "60"]) == 0
    assert "this is an estimate, no card was read" in capsys.readouterr().out
    assert cli_main(["check", path, "--free-gib", "60", "--json"]) == 0
    assert "no card was read" in json.loads(capsys.readouterr().out)["estimate"]


@pytest.fixture
def main_domain(tmp_path, main_memory):
    """A 3 km domain of 700 x 630 x 49 with the settings of a shipped file; the storm scheme unless another is named."""
    main_memory(62, 48)
    text = (Path(__file__).resolve().parents[1] / "configs" / "hrrr_native_3km_demo.toml").read_text(encoding="utf-8")
    for key, value in dict(mp_physics=18, nx=700, ny=630).items():
        text, found = re.subn(rf"(?m)^{key} = .*$", f"{key} = {value}", text)
        assert found
    path = tmp_path / "main.toml"

    def check(vram, free, *more, scheme=18):
        path.write_text(text.replace("mp_physics = 18\n", f"mp_physics = {scheme}\n"), encoding="utf-8")
        return cli_main(["check", str(path), "--vram-gib", str(vram), "--free-gib", str(free), "--tiles", "on", *more])
    return check


def test_a_main_domain_is_left_to_the_run(main_domain, capsys):
    # 170 processors do not hold it in that memory, the 80 of the smallest card of 32 GB do.
    assert main_domain(32., 4.2, scheme=6) == 2
    said = capsys.readouterr()
    assert " processors does" in said.out and "only that plan can refuse" in said.out
    assert "REFUSED" not in said.out + said.err and "FAIL" not in said.out and "UNDECIDED (exit 2)" in said.err
    assert main_domain(32., 4.2, "--json", scheme=6) == 2
    report = json.loads(capsys.readouterr().out)
    assert "This is an estimate, no card was read" in report["estimate"] and report["memory_verdict"] == "incomplete"


def test_a_main_domain_no_card_holds_is_refused(main_domain, monkeypatch, capsys):
    asked = []
    monkeypatch.setattr(dp, "cards_not_read", lambda *a, cards=dp.cards_not_read, **k: (
        asked.append(c) or c for c in cards(*a, **k)))
    assert main_domain(4., 2.5) in (1, 4, 6)
    # Each card is a whole report: one is asked, that with the fewest processors and the most checked parts.
    assert [(c.multiprocessor_count, c.compile_platform) for c in asked] == [(6, APPROVED)]
    assert "only that plan can refuse" not in capsys.readouterr().out


def test_a_main_domain_on_a_card_that_was_read_asks_no_other(main_domain, monkeypatch):
    from gpuwm.core import preflight
    monkeypatch.setattr(preflight, "card_local_memory_profile", lambda *_: card(APPROVED, 170))
    monkeypatch.setattr(dp, "cards_not_read", lambda *_, **__: pytest.fail("a card that was read is the one that counts"))
    assert main_domain(4., 2.5) in (1, 4, 6)


def test_the_tile_price_has_no_compiler_list_of_its_own():
    source = open(moist_tile_price.__file__, encoding="utf-8").read()
    assert not any(build in source for _, build in storm_platform.AUDITED_PLATFORMS)
