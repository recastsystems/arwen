"""The GEFS files behind a roster's large-scale pairs: the hours read, and whose hour each file is."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from gpuwm.ensemble import roster as R

FIXTURES = Path(__file__).parent / "fixtures" / "ensemble-member-identity" / "gefs.20260817" / "00" / "atmos" / "pgrb2ap5"
CYCLE = datetime(2026, 8, 17, 0)


def _file(member, lead):
    return FIXTURES / f"ge{member}.t00z.pgrb2a.0p50.f{lead:03d}"


def test_the_knots_are_the_hours_gefs_publishes():
    """THE BREAKAGE THIS PREVENTS (24 Dec 2026): the store held every sixth hour, so every second edge time took the
    straight line between two files, 75 to 83 % of the member's wind change."""
    assert R.donor_leads(6, 24) == (6, 9, 12, 15, 18, 21, 24)
    assert R.donor_leads(4, 20) == (3, 6, 9, 12, 15, 18, 21)            # f004 and f020 are not published
    assert R.donor_leads(231, 260) == (231, 234, 237, 240, 246, 252, 258, 264)
    assert R.donor_leads(6, 18, 6) == (6, 12, 18)


def test_a_file_of_another_member_hour_or_run_is_refused():
    check = R.check_gefs_identity
    check(_file("p01", 0), cycle=CYCLE, member="p01", lead=0)
    check(_file("c00", 3), cycle=CYCLE, member="c00", lead=3)
    with pytest.raises(ValueError, match="perturbationNumber 1"):
        check(_file("p01", 0), cycle=CYCLE, member="p02", lead=0)
    with pytest.raises(ValueError, match="f006, but record 0 is from the run of 2026-08-17 00:00:00 at forecast time 0"):
        check(_file("p01", 0), cycle=CYCLE, member="p01", lead=6)
    with pytest.raises(ValueError, match="but record 0 is from the run of 2026-08-17 00:00:00"):
        check(_file("p01", 0), cycle=datetime(2026, 8, 17, 6), member="p01", lead=0)
    with pytest.raises(ValueError, match="STATISTIC"):
        check(_file("avg", 0), cycle=CYCLE, member="p01", lead=0)


def test_the_donor_build_checks_each_file_it_decodes(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_decode_member", lambda files, box: pytest.fail("a file of another hour was decoded"))
    with pytest.raises(ValueError, match="f006"):
        R._decode_to({"a": _file("p01", 0)}, (20, -100, 40, -80), tmp_path / "f006.npy",
                     {"cycle": CYCLE, "member": "p01", "lead": 6})


def test_a_store_with_three_hourly_files_names_the_members_of_the_six_hourly_ones(monkeypatch, tmp_path):
    """The pattern choice reads every sixth hour, so a roster's eof1 to eof3 are the same members as before."""
    asked = []
    monkeypatch.setattr(R, "select_members", lambda store, box, fields, leads, k: asked.append(leads))
    monkeypatch.setattr(R, "DonorStore", lambda path: path)
    from tests.test_fetch_store import _donor_roster
    from types import SimpleNamespace
    for step in (6, 3):
        R.roster_selection(_donor_roster(), SimpleNamespace(leads=R.donor_leads(6, 18, step)))
    assert asked == [(12, 18), (12, 18)]
