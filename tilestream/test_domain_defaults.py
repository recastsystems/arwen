"""The configurations ``gpuwm domain`` writes, in tiles.

Each runs on the small mixed domain of :mod:`tilestream.step_record` (all kinds of ground, lakes, sea
ice, forced edges) down the road a forecast takes once its input is prepared.  Two things must hold:
the words are those of the whole domain, and the check of what a step leaves on a buffer names nothing
(``GPUWM_TILES_KEPT=stop``, tests/conftest.py).  A new value shows here and not in a user's log.
"""
from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.gpu

#: Radiation is due every seventh step of the small domain, cumulus every fourth: both run twice.
STEPS = 9


@pytest.mark.parametrize("microphysics", [None, "thompson-mp8", "nssl2-mp18"], ids=["default", "mp 8", "mp 18"])
@pytest.mark.parametrize("km", [12, 3])
def test_a_default_configuration_gives_the_words_of_the_whole_domain(km, microphysics, tmp_path, monkeypatch):
    import cupy as cp

    from gpuwm.cli import main
    from tilestream import suite_gate
    from tilestream.test_same_words import _switches

    # As a user runs it: windows hand results on to each other in fast numerics only.
    _switches(monkeypatch, None, "fast")
    monkeypatch.setenv("GPUWM_TILES_KEPT", "stop")
    config = tmp_path / "area.toml"
    choice = ["--physics-choices", json.dumps({"microphysics": microphysics})] if microphysics else []
    assert main(["domain", "--point=37,-92", "--root-dx", str(km), "--grid", "240x200", "--vram-gib", "31",
                 "--source", "gfs", "--cycle", "2026-12-28T00", "--hours", "1", "--out", str(config), *choice]) == 0
    row = suite_gate.run_forced(str(config), nsteps=STEPS)
    cp.get_default_memory_pool().free_all_blocks()
    assert row["windows"] == 4 and row["differing"] == [] and row["equal"]
