"""The step records that come with the program: found, named when they are missing or old, made anew from themselves."""
import dataclasses
import json
import tomllib
from pathlib import Path

import pytest

from tests.test_recorded_transfers import _cfg
from tilestream import packed_records as pr
from tilestream import step_record as sr

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def folder(monkeypatch, tmp_path):
    monkeypatch.setattr(sr, "PACKED", tmp_path / "packed")
    monkeypatch.setenv(sr.FOLDER_ENV, str(tmp_path / "own"))
    monkeypatch.setattr(sr, "program", lambda: "this")
    for name, value in dict(GPUWM_FAST_DEFAULTS="1", GPUWM_NUMERICS="fast", GPUWM_OFFLINE="1").items():
        monkeypatch.setenv(name, value)

    def record(cfg, **_):
        key = sr.suite_key(cfg)
        return {"schema": sr.SCHEMA, "suite": key, "key": sr._digest(key), "program": sr.program(), "nz": cfg.nz,
                "forms": [f"{sr.role(cfg)}, {sr._declared or 'cuda 120/13.4.92'}"],
                "carriers": {"state/thp": 196.0}, "kinds": dict.fromkeys(sr.wanted_kinds(cfg), {}), "handed": [],
                "held": sr.held(), "config": {f.name: sr._plain(getattr(cfg, f.name)) for f in dataclasses.fields(cfg)}}

    monkeypatch.setattr(sr, "record", record)
    suites = {pr._which(c): (f"mp {c.mp_physics}", c, sr.held()) for c in (_cfg(mp_physics=8), _cfg(mp_physics=18))}
    monkeypatch.setattr(pr, "defaults", lambda jobs=1: dict(suites))
    import sys
    from types import SimpleNamespace

    def here(command):      # the halves of the cards, each a process of its own
        assert command[1:4] == ["-m", "tilestream.packed_records", "--make"]
        with monkeypatch.context() as patch:
            patch.setattr(pr, "_declare", lambda half: setattr(sr, "_declared", half))
            code = pr.main(command[3:])
        sr._declared = None
        return SimpleNamespace(returncode=code)

    monkeypatch.setattr(pr, "subprocess", SimpleNamespace(run=here))
    pool = SimpleNamespace(free_all_blocks=lambda: None)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(get_default_memory_pool=lambda: pool))
    return sr.PACKED


def test_a_default_suite_without_a_record_is_red_and_named(folder, capsys):
    assert pr.main(["--check"]) == 1
    said = capsys.readouterr().out
    assert "NO RECORD mp 8" in said and "NO RECORD mp 18" in said and "RED: 2 default suites, 2 without a record" in said
    assert pr.main([]) == 0 and len(list(folder.glob("*.json"))) == 2
    assert pr.main(["--check"]) == 0
    said = capsys.readouterr().out
    assert "GREEN: 2 default suites, 0 without a record for every card; 0 old" in said
    for card in ("RTX 30 with NVRTC 12.9.86", "RTX 30 with NVRTC 13.4.92", "RTX 40 with NVRTC 12.9.86", "RTX 40 with NVRTC 13.4.92",
                 "RTX 50 with NVRTC 12.9.86", "RTX 50 with NVRTC 13.4.92", "any other card"):
        assert f"2 of 2 records found on {card}" in said


def test_a_recording_with_ordinary_kernels_is_not_packed(folder, capsys, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (30 Dec 2026): every packed record was made of steps that no forecast takes."""
    made = sr.record
    monkeypatch.setattr(sr, "record", lambda cfg, **kw: {**made(cfg, **kw), "ordinary": ["ARWEN_PLUS_RK3_SLOW: no map factors"]})
    assert pr.main([]) == 1
    said = capsys.readouterr().out
    assert "RED RuntimeError: its steps ran ordinary kernels" in said and "ARWEN_PLUS_RK3_SLOW: no map factors" in said
    assert not list(folder.glob("*.json"))


def test_a_record_of_one_card_is_not_complete(folder, capsys):
    cfg = _cfg(mp_physics=8)
    sr.save({**sr.record(cfg), "name": "one card"}, folder)      # made on this card, for this card
    assert pr.main(["--check"]) == 1
    said = capsys.readouterr().out
    assert "1 of 2 records found on RTX 50 with NVRTC 13.4.92" in said and "0 of 2 records found on RTX 40 with NVRTC 13.4.92" in said
    assert "NO RECORD mp 8 | for " in said and "NO RECORD mp 18 | for every card" in said


def test_several_computers_make_their_shares_of_the_records(folder, capsys):
    """Each suite belongs to one share whatever is made already, and no share takes the others' records for old ones."""
    shares = []
    for share in ("1/3", "2/3", "3/3"):
        assert pr.main(["--list", "--part", share]) == 0
        shares.append(set(capsys.readouterr().out.splitlines()))
    assert pr.main(["--list"]) == 0
    whole = capsys.readouterr().out.splitlines()
    assert sum(map(len, shares)) == len(whole) == 2 and set.union(*shares) == set(whole)
    for share, mine in zip(("1/3", "2/3", "3/3"), shares):
        before = len(list(folder.glob("*.json"))) if folder.is_dir() else 0
        assert pr.main(["--part", share]) == 0 and len(list(folder.glob("*.json"))) == before + len(mine)
        assert pr.main(["--part", share]) == 0 and len(list(folder.glob("*.json"))) == before + len(mine)
    assert pr.main(["--check"]) == 0
    with pytest.raises(SystemExit):
        pr.main(["--part", "4/3"])


def test_a_run_finds_a_packed_record_at_any_spacing_from_its_first_step(folder):
    pr.main([])
    row, why = sr.find(_cfg(mp_physics=8, dx=1000.0, dy=1000.0, nx=700, ny=500, dt=5.0, run_seconds=600.0))
    assert row["name"] == "mp 8" and why is None
    assert sr.find(_cfg(mp_physics=6))[0] is None


def test_an_added_suite_is_made_anew_after_a_change_of_the_engine(folder, tmp_path, monkeypatch, capsys):
    own = sr.save(sr.record(_cfg(mp_physics=6)), tmp_path / "run")       # the record that a run made for itself
    assert pr.main(["--add", f"the nest of a user={own}"]) == 0
    assert len(list(folder.glob("*.json"))) == 3
    monkeypatch.setattr(sr, "program", lambda: "the next")
    capsys.readouterr()
    assert pr.main(["--check"]) == 1
    assert "OLD RECORD" in (said := capsys.readouterr().out) and "the nest of a user" in said
    assert pr.main([]) == 0 and pr.main(["--check"]) == 0
    assert sr.packed(_cfg(mp_physics=6))["name"].startswith("the nest of a user")


def test_the_records_of_the_tree_are_whole_and_come_with_the_package(monkeypatch):
    globs = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]
    assert "step_records/*.json" in globs["tilestream"]
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    for path in sr.PACKED.glob("*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        assert row["key"] == sr._digest(row["suite"]) and path.name == f"{row['key'][:20]}.json", path.name
        assert {half for half in sr.EVERY_CARD if any(form.endswith(half) for form in row["forms"])} == set(sr.EVERY_CARD), path.name
        assert row["name"] and set(row["kinds"]) and set(row["config"]) >= {"mp_physics", "dx", "dt"}, path.name


@pytest.fixture
def as_it_was(monkeypatch):
    """What a door settles stands in the environment and in the module: put both back."""
    from gpuwm.core import arwen_plus
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv("GPUWM_OFFLINE", "1")
    monkeypatch.delenv(arwen_plus.ENV, raising=False)
    before = sr.held()
    yield
    sr.hold(before)


def test_a_suite_is_packed_with_the_steps_that_its_run_settles_on(as_it_was):
    """THE BREAKAGE THIS PREVENTS: the records were made without a run's door, so with the ordinary steps, and no forecast
    of the default suite, which takes the fused ones, found its record."""
    _, _, cfg, steps = pr._asked(["--root-dx", "3", "--source", "gfs", "--cycle", "2026-06-01T12"])[0]      # its children follow
    sr.hold(steps)
    assert steps[0] == "default" and sr.suite_key(cfg)["switches"]["fused"][0] is True
    settled = sr._digest(sr.suite_key(cfg))
    sr.hold((None, ()))
    assert sr._digest(sr.suite_key(cfg)) != settled


def test_the_children_of_a_default_domain_are_packed_as_their_door_settles_them(as_it_was, folder, monkeypatch):
    """THE BREAKAGE THIS PREVENTS: the default storm nest of an HRRR forecast had its settled parts in its key as the text of
    a set, which has another order in each process: every run in tiles recorded its list anew and then did not find it."""
    rows = pr._asked(["--root-dx", "3", "--source", "hrrr", "--cycle", "2026-06-01T12"])
    monkeypatch.setattr(pr, "_declare", lambda half: setattr(sr, "_declared", half))
    children = [(which, cfg, steps) for which, _, cfg, steps in rows if which[1] == "child"]
    assert rows[0][0][1] == "domain" and len(children) == len(pr.CHILDREN) and len({which for which, *_ in children}) >= 4
    for (key, role), cfg, steps in children:
        assert cfg.specified and not cfg.nested and not cfg.use_adaptive_time_step
        with pr._as(role, cfg):
            suite = sr.suite_key(cfg)
            assert sr._digest(suite) == key and "set(" not in json.dumps(suite)
            assert suite["switches"]["child"][0] in ("default", "0")        # settled for itself
        try:
            assert pr.make(sr.EVERY_CARD[0], [("a child", cfg, steps, role)], 0) == 0
        finally:
            sr._declared = None
        assert pr._row((key, role), cfg)["forms"] == [f"child, {sr.EVERY_CARD[0]}"]
        again, roles = pr._rebuilt(pr._row((key, role), cfg))
        assert roles == ["child"] and pr._which(again, "child") == (key, "child")
