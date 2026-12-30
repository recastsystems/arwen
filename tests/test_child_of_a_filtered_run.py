"""The child of a filtered run says that it runs no digital filter of its own."""
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("selector", [0, 1, 3])
def test_a_child_forecast_says_that_it_runs_no_filter(monkeypatch, selector):
    """Red before: the child of a filtered run took dfi_opt over and started without a filter and without a word."""
    from gpuwm import config, downscale, offline_child
    said = []
    child = SimpleNamespace(dfi_opt=selector, cu_physics=0, shcu_physics=0, dx=3000., dy=3000., tslist="",
                            max_ts_locs=0, specified=False, relax_zone=1, relax_timescale_s=0.)
    monkeypatch.setattr(config, "load_config", lambda *a, **k: child)
    monkeypatch.setattr(downscale, "note_ladder_past_fast_levels", lambda cfg: None)
    monkeypatch.setattr(offline_child, "_warn_resolution_once", lambda action, *, why: said.append(action))
    assert offline_child.resolve_child_run_config("child.toml") is child
    assert [f"dfi_opt = {selector}" in line and "runs no digital filter" in line for line in said] == [True] * bool(selector)
