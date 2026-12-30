"""``gpuwm check`` of a downscaled child's configuration prices the child.

THE BREAKAGE (28 Dec 2026): ``gpuwm downscale`` wrote ``child.toml`` and ``gpuwm check child.toml`` stopped on
``unknown table(s)/top-level key(s) ['static']``.
"""
from __future__ import annotations

import json
import re

import pytest

from gpuwm.cli import main as cli_main
from test_offline_child_snapshot_price import CHILD_TOML


@pytest.fixture
def child(tmp_path, monkeypatch):
    from gpuwm.core import streaming
    from gpuwm.core.resident_admission import MEMORY_GATE_OVERRIDE_ENV
    from tilestream import autoplan

    monkeypatch.delenv(MEMORY_GATE_OVERRIDE_ENV, raising=False)
    monkeypatch.setattr(autoplan, "this_host_share", lambda total: (autoplan.PINNED_FRACTION, None))
    monkeypatch.setattr("gpuwm.core.build_spill.available_host_bytes", lambda: 100 * 1024 ** 3)

    def write(tiles="auto", host_gib=128):
        monkeypatch.setattr(streaming, "_host_total_bytes", lambda: host_gib * 1024 ** 3)
        # The planner also asks what is free this second, and a busy computer is not what this test is about.
        monkeypatch.setattr(autoplan, "_host_memavailable", lambda: host_gib * 1024 ** 3)
        path = tmp_path / "child.toml"
        text, count = re.subn(r'(?m)^\[tiles\]\nmode = "auto"$', f'[tiles]\nmode = "{tiles}"', CHILD_TOML)
        assert count == 1
        path.write_text(text, encoding="utf-8")
        return str(path)
    return write


def _check(capsys, *argv):
    code = cli_main(["check", *argv])
    said = capsys.readouterr()
    return code, said.out, said.err


def test_a_child_is_priced_whole_in_tiles_or_refused(child, capsys):
    code, out, err = _check(capsys, child(), "--free-gib", "60")
    assert code == 0, err
    assert "is a downscaled child of" in out and "runs in one piece" in out and "60.00 GiB is free" in out
    assert "gpuwm downscale with this file as --child-config and --dry-run" in out

    code, out, err = _check(capsys, child(), "--free-gib", "15.2")
    assert code == 0, err
    assert " cells, one after another, with up to " in out and " GiB of system memory" in out

    code, out, err = _check(capsys, child(tiles="off"), "--free-gib", "15.2")
    assert code == 4 and "15.20 GiB free" in out

    code, out, err = _check(capsys, child(), "--free-gib", "15.2", "--json")
    report = json.loads(out)
    assert code == report["exit_code"] == 0 and report["kind"] == "downscaled_child"
    assert report["would_run"]["how"] == "tiles" and report["would_run"]["tiles"] > 1
    assert report["streaming"]["mode"] == "streamed" and report["peak_envelope_bytes"] > 15.2 * 1024 ** 3


def test_a_child_the_computers_memory_cannot_hold_has_that_exit_code(child, capsys):
    code, out, err = _check(capsys, child(host_gib=8), "--free-gib", "8", "--json")
    report = json.loads(out)
    assert code == 5 and report["would_run"]["how"] == "refused", out
    assert report["would_run"]["short_of"] == "computer memory"


def test_an_option_for_a_forecast_of_its_own_is_refused_by_name(child, capsys):
    code, out, err = _check(capsys, child(), "--free-gib", "15.2", "--column-chunk", "64")
    assert code == 2 and "--column-chunk is for a forecast of its own" in err


def test_any_other_configuration_goes_the_old_way(child, tmp_path):
    from gpuwm.child_check import is_child_config

    assert is_child_config(child())
    plain = tmp_path / "plain.toml"
    assert "\n[static]\n" in CHILD_TOML
    plain.write_text(CHILD_TOML.split("\n[static]\n")[0], encoding="utf-8")
    assert not is_child_config(plain)


def test_a_child_whose_land_maps_stay_with_its_parent_is_refused(child, capsys):
    from pathlib import Path

    path = Path(child())
    text = path.read_text(encoding="utf-8")
    for old, new in (("sf_surface_physics = 2", "sf_surface_physics = 4"), ("opt_run = 3", "opt_run = 5")):
        assert text.count(f"\n{old}\n") == 1
        text = text.replace(f"\n{old}\n", f"\n{new}\n")
    path.write_text(text, encoding="utf-8")
    code, out, err = _check(capsys, str(path), "--free-gib", "60")
    assert code == 2 and "opt_run = 5 needs FDEPTH" in err, out + err
