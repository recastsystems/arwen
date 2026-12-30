# SPDX-License-Identifier: Apache-2.0
"""One option under one name everywhere, a typo that names the option meant, and the developer commands apart.

What each test prevents: ``gpuwm go --point`` and ``gpuwm domain --center`` stopping on "unrecognized arguments" with
no word of the other name; a southern ``--center`` stopping on "expected one argument"; 98 commands in one unsorted
list; a new command missing from that list."""
from __future__ import annotations

import argparse

import pytest

from gpuwm import cli, cli_help


def parse(*tokens):
    return cli.build_parser().parse_args(cli._join_negative_coordinates(list(tokens)))


def commands():
    parser = cli.build_parser()
    return next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices


@pytest.mark.parametrize("name", ["--center", "--point"])
def test_a_place_is_taken_under_either_name(name):
    assert parse("go", name, "-33.87,151.21").center == "-33.87,151.21"
    assert parse("domain", name, "-33.87,151.21", "--card", "24gb",
                 "--cycle", "2026-05-01T00", "--out", "a.toml").point == "-33.87,151.21"
    assert parse("fetch", "--source", "gfs", name, "-33.87,151.21").point == "-33.87,151.21"


@pytest.mark.parametrize("tokens,name", [
    (("go", "a.toml", "--nest-at", "-33.9,151.2@2026-01-01T06"), "nest_at"),
    (("go", "a.toml", "--section", "-33,150,-34,151"), "render_section"),
    (("go", "a.toml", "--storm-center", "-15.2,130"), "storm_center"),
    (("go", "a.toml", "--storm-merge-grid", "-25,140,0.25,80,80"), "storm_merge_grid"),
    (("downscale", "run", "--out", "o", "--follow-segment", "-33,150,-34,151"), "follow_segment"),
    (("downscale", "run", "--out", "o", "--warm-shift", "-6,3"), "warm_shift"),
    (("render", "run", "--section", "-33,150,-34,151"), "section"),
    (("mesh", "--refine", "-33,150,500,3,200"), "refine"),
    (("sensitivity", "run", "--measure", "T2", "--at", "-33,150"), "at"),
    (("soundings", "run", "--station", "-33,150"), "point"),
])
def test_a_place_south_or_west_of_zero_is_a_value_of_every_option(tokens, name):
    value = getattr(parse(*tokens), name)
    assert (value[-1] if isinstance(value, list) else value) == tokens[-1]


@pytest.mark.parametrize("name", ["--outdir", "--out", "--output", "--output-dir"])
def test_an_output_folder_is_taken_under_either_name(name):
    assert str(parse("go", "a.toml", name, "here").outdir) == "here"
    assert str(parse("fetch", "--source", "gfs", name, "here").out) == "here"


def test_a_spacing_is_taken_under_either_name():
    assert parse("go", "--center", "35,-97", "--root-dx", "3").spacing_km == 3.0


@pytest.mark.parametrize("typed,meant", [
    (["go", "a.toml", "--outdri", "x"], "--outdri: did you mean --outdir?"),
    (["go", "a.toml", "--point-extent-km", "300"], "--point-extent-km: did you mean --extent-km?"),
    (["domain", "--point", "35,-97", "--cycle", "latest", "--out", "a.toml", "--hour-s", "6"], "--hour-s: did you mean --hours?"),
])
def test_a_typo_names_the_option_meant(typed, meant, capsys):
    with pytest.raises(SystemExit) as stop:
        parse(*typed)
    said = capsys.readouterr().err
    assert stop.value.code == 2
    assert "unrecognized arguments" in said and meant in said
    assert f"gpuwm {typed[0]} --help lists its options" in said


def test_a_mistyped_command_names_the_command_meant(capsys):
    with pytest.raises(SystemExit):
        parse("rendr", "wrfout_d01")
    assert "did you mean gpuwm render" in capsys.readouterr().err


def test_every_command_is_in_the_grouped_list_once():
    named = [name for _title, names in cli_help.GROUPS for name in names] + list(cli_help.DEVELOPER) + ["dev"]
    assert len(named) == len(set(named))
    assert set(named) == set(commands()), "put a new command in a group of gpuwm/cli_help.py"
    said = cli_help.all_commands(cli.build_parser())
    assert said.index("Make and run a forecast") < said.index("\n  go ") < said.index("Developer commands")


def test_developer_commands_run_under_dev_and_under_their_own_name(capsys):
    assert cli_help.developer_tokens(["dev", "cases", "--json"]) == ["cases", "--json"]
    assert cli_help.developer_tokens(["dev", "--help"]) == ["dev", "--help"]
    assert cli.main(["dev", "cases"]) == cli.main(["cases"]) == 0
    capsys.readouterr()
    assert cli.main(["dev"]) == 0
    said = capsys.readouterr().out
    for name in cli_help.DEVELOPER:
        assert f"\n  {name} " in said


def test_a_member_launch_of_a_roster_takes_the_place_only_once():
    from gpuwm.ensemble.roster_door import _OWN_FLAGS, _own_name
    assert _own_name("--point") == "--center" and _own_name("--out") == "--outdir" and _own_name("--root-dx") == "--spacing-km"
    assert _own_name("--keep-member-files") == "--keep-member-files" and "--center" in _OWN_FLAGS
