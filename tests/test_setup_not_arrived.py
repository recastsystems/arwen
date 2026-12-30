"""``gpuwm setup`` whose bridges or tables step was refused names what did not arrive.

THE BREAKAGE THIS PREVENTS (3.1.2)
----------------------------------
Without a network it closed with "the estate is already complete ... nothing was missing" while 60 programs, a cloud
physics table and the ocean climatology were not there.  Exit 0 is right: the first run that needs one fetches it.
"""
from __future__ import annotations

import argparse
import dataclasses

import pytest

from gpuwm import doctor, setup_cli
from gpuwm.doctor import Check

COMPLETE = "setup: a step above refused, but the estate is already complete (no blocking gaps); nothing was missing."
HERE = [Check("python", "verified", "3.12"), Check("thompson tables", "verified", "d"),
        Check("ocean climatology", "verified", "d"),
        Check("bridge rw_wrfbatch", "verified", "d", group=doctor._GROUP_ENGINES)]
TABLES = Check("thompson tables", "info", "d", brief="b")
OCEAN = doctor._comes_by_itself(Check("ocean climatology", "missing", "d", action="a", blocking=False), "b")
PROGRAMS = [Check(f"obs front door rw_{k}", "info", "d", brief="b", group=doctor._GROUP_ON_DEMAND, blocking=False)
            for k in range(3)]


@pytest.fixture
def close(monkeypatch, capsys):
    def run(checks, code=2):
        monkeypatch.setattr(setup_cli, "_run_step", lambda module, overrides: (code, "no route to host\n"))
        monkeypatch.setattr(doctor, "collect_checks", lambda: list(checks))
        status = setup_cli.setup_main(argparse.Namespace(with_geog=False, from_dir=None, explain=False))
        out = capsys.readouterr().out
        return status, out[out.index("gpuwm doctor --explain"):].splitlines()[1:]
    return run


@pytest.mark.parametrize("rows,named", [
    ([TABLES], "thompson tables"), ([OCEAN], "ocean climatology"), (PROGRAMS, "3 programs"),
    (PROGRAMS[:1], "1 program"), ([*PROGRAMS, TABLES, OCEAN], "3 programs, thompson tables, ocean climatology")])
def test_what_did_not_arrive_is_named_and_comes_with_the_first_run(close, rows, named):
    names = {row.name for row in rows}
    assert close([check for check in HERE if check.name not in names] + rows) == (0, [
        "setup: a step above refused; no gap blocks a forecast.",
        f"  Not here yet: {named}.  The first run that needs one of them fetches it."])


def test_a_program_no_run_fetches_is_not_promised(close):
    row = Check("obs front door rw_nexrad", "missing", "d", action="a", group=doctor._GROUP_ENGINES, blocking=False,
                severity=doctor.SEVERITY_UNREACHABLE)
    assert close([*HERE, row]) == (0, [
        "setup: a step above refused; no gap blocks a forecast.",
        "  Not here, and no run fetches them: obs front door rw_nexrad.  No forecast needs them."])


def test_an_estate_that_is_whole_keeps_its_sentence(close):
    assert close(HERE) == (0, [COMPLETE])


def test_other_words_in_the_report_change_nothing(close):
    said = close([*HERE[:1], *PROGRAMS, TABLES, OCEAN])
    assert said == close([dataclasses.replace(check, detail="other", brief="other", remedy=None)
                          for check in (*HERE[:1], *PROGRAMS, TABLES, OCEAN)])


def test_a_blocking_gap_still_fails_and_steps_that_ran_say_nothing(close):
    assert close([*HERE, Check("bridge x", "missing", "d", action="a")])[0] == 2
    assert close([*HERE[:1], *PROGRAMS, TABLES, OCEAN], code=0) == (0, [])


def test_the_real_rows_are_the_ones_setup_reads(monkeypatch, tmp_path):
    """The names and states above are what the doctor's own checks give for tables and months that are not there."""
    from gpuwm.ocean.mixed_layer import climatology
    monkeypatch.setattr(climatology, "staged_state", lambda *a, **k: (tmp_path, [], []))
    monkeypatch.setattr("gpuwm.table_assets.auto_stage_applies", lambda: True)
    monkeypatch.setattr("gpuwm.physics_compat.thompson_table_root", lambda: tmp_path)
    monkeypatch.setattr("gpuwm.table_assets.EXTERNALIZED_TABLE_FILENAMES",
                        {asset.filename for asset in __import__("gpuwm.table_assets", fromlist=["x"]).CLASSIC_TABLE_ASSETS})
    rows = [doctor._thompson_tables_check(), doctor._ocean_climatology_check()]
    assert setup_cli._did_not_arrive(rows) == (["thompson tables", "ocean climatology"], [])
