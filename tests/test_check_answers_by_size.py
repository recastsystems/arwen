"""As the card grows, `gpuwm check` answers "does not fit", then "undecided", then "fits", and never turns back.

A plan in tiles was made for all of the free memory and judged with half a GiB less. Between the two the answer was
that the card needs the memory of the whole domain.
"""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpuwm.cli import main as cli_main
from gpuwm.core import preflight
from tilestream import autoplan

GIB = 1024 ** 3
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
STEPS = {1: "does not fit", 2: "undecided", 0: "fits"}


@pytest.fixture
def answer(monkeypatch, tmp_path, capsys):
    """The exit code of a check in tiles, on a computer with 48 GiB of main memory to give."""
    monkeypatch.setattr(autoplan, "_cgroup_memory_limit", lambda *_, **__: None)
    monkeypatch.setattr(autoplan, "_cgroup_memory_headroom", lambda *_, **__: None)
    monkeypatch.setattr(autoplan, "_host_memtotal", lambda *_, **__: 62 * GIB)
    monkeypatch.setattr(autoplan, "_host_memavailable", lambda *_, **__: 48 * GIB)

    def check(name, free, card=None, **changes):
        text = (CONFIGS / f"{name}.toml").read_text(encoding="utf-8")
        for key, value in changes.items():
            text, found = re.subn(rf"(?m)^{key} = .*$", f"{key} = {value}", text)
            assert found
        path = tmp_path / "forecast.toml"
        path.write_text(text, encoding="utf-8")
        code = cli_main(["check", str(path), "--vram-gib", str(card or free + .75), "--free-gib", str(free), "--tiles", "on"])
        return STEPS[code], capsys.readouterr().out

    return check


def in_order(answers):
    order = list(STEPS.values())
    ranks = [order.index(said) for said in answers]
    return ranks == sorted(ranks)


def test_a_simple_scheme_passes_through_all_three_answers(answer):
    # Of 32 GiB there are cards with 80 to 170 processors, so there is memory that some of them need and others do not.
    said = [answer("hrrr_native_3km_demo", free, 32., mp_physics=6, nx=700, ny=630)[0] for free in (3.4, 4.2, 5.5, 7.)]
    assert in_order(said) and set(said) == set(STEPS.values())


def test_the_storm_scheme_never_turns_back(answer):
    said = [answer("hrrr_native_3km_demo", free, mp_physics=18, nx=700, ny=630) for free in (3.4, 5., 5.4, 7.)]
    assert in_order([word for word, _ in said])
    # 5.4 GiB was the size at which a plan in tiles ended with the price of the whole domain.
    assert [word for word, _ in said[1:]] == ["fits"] * 3
    assert "What fits: resident, the whole tree" not in said[2][1]


@pytest.mark.parametrize("free", [5., 6.])
def test_a_nest_beside_its_parent_is_judged_by_its_own_plan(answer, free):
    word, text = answer("les_nest_250m_km3", free)
    assert word == "fits" and "mixed resident/streamed" in text


def phases(plan, peak):
    return SimpleNamespace(streamed=plan, peak_envelope_bytes=peak)


def test_the_general_reserve_stays_where_no_plan_was_made():
    judged = preflight._budget_of_the_tiles
    planned, declared = SimpleNamespace(plan_budget_bytes=10), SimpleNamespace(plan_budget_bytes=None)
    assert judged(phases(planned, 10), 8, 10) == 10
    assert judged(phases(planned, 11), 8, 10) == 8
    assert judged(phases(declared, 9), 8, 10) == judged(phases(None, 9), 8, 10) == 8
