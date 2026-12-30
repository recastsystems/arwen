"""``gpuwm check`` of a forecast does not refuse for a cost of the reference card.

A named card is priced on a reference with 170 processors. What it refuses for
memory, and another card of that memory holds, is left to the run: the check
reports that card, says that it is an estimate and ends with 2, "could not be
decided". What no card holds is refused at once.
"""
import argparse
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

import gpuwm.core.mynn_pbl_scratch as scratch
from gpuwm import downscale_pricing as dp
from gpuwm.core import preflight as pf
from test_unasked_card_price import ABSENT, APPROVED, card, door, severe  # noqa: F401
from test_whole_nssl_pricing import measured_mode  # noqa: F401
from test_unread_card_never_refuses import priced
from tilestream.autoplan import CannotPlan

CONFIG = (Path(__file__).resolve().parent / "data" / "check_mynn_width"
          / "metem_470x370x49_mynn.toml")
EIGHT = ("--free-gib", "6.57", "--vram-gib", "7.32")
TEN = ("--free-gib", "9.25", "--vram-gib", "10")


@pytest.fixture
def check(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(scratch, "probe_mynn_card", lambda device=None: None)
    monkeypatch.setattr(scratch, "_RESOLVED", {})
    # The tiles of 700 x 630 x 100 live in main memory: a computer without that much free ends with 5 for its own reason.
    monkeypatch.setattr(pf, "host_available_bytes", lambda: 96 << 30)

    def run(nx, ny, *flags, nz=49, mp=18, extra="", explain=False):
        text = CONFIG.read_text(encoding="utf-8")
        for name, value in (("mp_physics", mp), ("nx", nx), ("ny", ny), ("nz", nz)):
            text = re.sub(rf"(?m)^{name} = \d+", f"{name} = {value}", text)
        if nz != 49:
            text = re.sub(r"(?ms)^eta_levels = \[.*?^\]\n", "", text)
        path = tmp_path / "forecast.toml"
        path.write_text(text + extra, encoding="utf-8")
        parser = argparse.ArgumentParser()
        pf.register_cli(parser.add_subparsers(dest="command", required=True))
        args = parser.parse_args(
            ["check", str(path), *([] if explain else ["--json"]),
             "--forcing-interval-s", "10800", *flags])
        args.explain = explain
        code = pf.check_main(args)
        said = capsys.readouterr()
        return code, said.out if explain else json.loads(said.out), said.err

    return run


def reads(monkeypatch, profile):
    monkeypatch.setattr(pf, "declares_the_local_card", lambda total: True)
    monkeypatch.setattr(pf, "live_device_local_memory_profile", lambda: profile)


def left(report, err):
    """The answer for a card nobody has read: an estimate, and no refusal."""
    said = report["estimate"]
    assert "This is an estimate" in said and "only that plan can refuse" in said and "REFUSED" not in err
    assert "UNDECIDED (exit 2)" in err
    return True


def test_a_whole_forecast_is_left_to_the_run(check):
    code, report, err = check(422, 400, *TEN)
    assert code == 2 and left(report, err) and report["memory_verdict"] == "incomplete"
    # The figures are those of the card the sentence names, and it holds them.
    assert report["observed_peak_envelope_exceeds_budget"] is False


def test_deep_tiles_are_left_to_the_run(check):
    code, report, err = check(700, 630, "--free-gib", "4.0", *EIGHT[2:], nz=100, extra='\n[tiles]\nmode = "auto"\n')
    assert code == 2 and left(report, err)


def test_a_split_forecast_is_left_to_the_run(check):
    code, report, err = check(712, 560, *TEN, extra="\n[devices]\ncount = 2\n")
    assert code == report["check_exit_code"] == 2 and report["refuse"] is False and left(report, err)


@pytest.mark.parametrize("processors", [None, 84])
def test_a_split_forecast_the_reference_card_holds_is_admitted(check, monkeypatch, processors):
    """Each half of 640 x 510 needs 8.5 GiB on the reference and, all the pool keeps included, 9.0 on 84 processors."""
    if processors:
        reads(monkeypatch, card(APPROVED, processors))
    code, report, _ = check(640, 510, *TEN, extra="\n[devices]\ncount = 2\n")
    assert code == report["check_exit_code"] == 0 and report["refuse"] is False and "estimate" not in report


@pytest.mark.parametrize("extra, refused", [("", 1), ("\n[devices]\ncount = 2\n", 4)])
def test_what_no_card_holds_is_refused_at_once(check, extra, refused):
    code, report, _ = check(1200, 1000, *EIGHT, extra=extra)
    assert code == refused and "only that plan can refuse" not in str(report.get("estimate"))


def test_a_card_that_was_read_still_refuses(check, monkeypatch):
    reads(monkeypatch, card(None, 170))
    code, report, _ = check(400, 400, *TEN)
    assert code == 1 and "estimate" not in report and report["memory_verdict"] == "fail"


def test_one_of_the_cards_that_hold_it_passes_when_read(check, monkeypatch):
    reads(monkeypatch, card(APPROVED, 14))
    code, report, _ = check(400, 400, *TEN)
    assert code == 0 and "estimate" not in report


def test_what_fits_keeps_its_answer_and_says_that_no_card_was_read(check):
    code, report, _ = check(300, 300, "--free-gib", "14.5", "--vram-gib", "16")
    assert code == 0 and report["estimate"] == dp.ESTIMATE
    code, out, _ = check(300, 300, "--free-gib", "14.5", "--vram-gib", "16", explain=True)
    assert code == 0 and dp.ESTIMATE in out


def test_the_computers_memory_still_refuses(check, monkeypatch):
    monkeypatch.setattr(pf.PhaseMemoryEstimate, "host_preparation_refusal",
                        lambda self, host: "the preparation needs more RAM")
    code, _, _ = check(400, 400, *TEN)
    assert code == 5


def test_the_largest_nest_is_counted_on_the_best_of_the_cards():
    with pytest.raises(CannotPlan) as refused:
        priced(severe(nz=80), ABSENT[0], 3.5, review=True)
    assert "some card with this memory holds" in str(refused.value)
    assert "that is an estimate, no card was read" in str(refused.value)
    nx, ny = refused.value.detail["largest_child"]
    answer, _, _ = priced(severe(nz=80, nx=nx, ny=ny), ABSENT[0], 3.5, review=True)
    assert answer.decision is not None or answer.left_to_the_run
    # On a card that was read the sentence and the count are that card's.
    with pytest.raises(CannotPlan) as read:
        priced(severe(nz=80), card(APPROVED, 170), 3.5, review=True)
    small = read.value.detail["largest_child"]
    assert "some card" not in str(read.value)
    assert small is None or small[0] <= nx
