"""A moving child's host lookahead ends with its chain."""

import pytest

from gpuwm.moving_inputs import moving_inputs
from gpuwm.moving_window import active


def test_nested_scope_restores_the_outer_mode(monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    assert not active()
    with moving_inputs():
        assert active()
        monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0")
        with moving_inputs():
            assert not active()
        assert active()
    assert not active()


@pytest.mark.parametrize("name,value", [
    ("GPUWM_FAST_DEFAULTS", "0"), ("GPUWM_NUMERICS", "strict"),
    ("GPUWM_WRF_EXACT", "1"),
])
def test_strict_and_reference_runs_do_no_lookahead(name, value, monkeypatch):
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.setenv(name, value)
    with moving_inputs():
        assert not active()


@pytest.mark.parametrize("value, ahead", [("off", False), ("0", False), ("", True), ("on", True)])
def test_a_switch_of_its_own_leaves_the_rest_as_it_is(value, ahead, monkeypatch):
    from gpuwm.moving_inputs import history_policy

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    for name in ("GPUWM_WRF_EXACT", "GPUWM_NUMERICS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUWM_FOLLOW_AHEAD", value)
    with moving_inputs():
        assert active() is ahead
        assert history_policy() is not None


def test_verified_map_is_not_prefetched_again(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace
    from gpuwm import child_inputs
    from gpuwm.static import highres_fetch as fetch
    from gpuwm.static.highres_production import HighresStaticConfig

    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "1")
    monkeypatch.delenv("GPUWM_WRF_EXACT", raising=False)
    monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    cfg = HighresStaticConfig(enabled=True, cache_root=tmp_path)
    grid = SimpleNamespace(dx=100., dy=100.)
    source = fetch.landcover_source(cfg.landcover_source)
    path = tmp_path / source.cache_dir / source.file_name
    path.parent.mkdir()
    path.write_bytes(b"first")
    fetch._sidecar(path).write_text("{}")
    first = path.stat()
    monkeypatch.setattr(fetch, "_VERIFIED_DIGESTS", {})
    seen = []
    monkeypatch.setattr(child_inputs, "start_digest",
                        lambda p, algorithm="sha256": seen.append(algorithm))
    with moving_inputs():
        for alg in ("sha256", "md5"):
            fetch._verified_digest(path, alg)
        fetch.prefetch_landcover_digests(cfg, grid)
        assert not seen
        replacement = tmp_path / "changed"
        replacement.write_bytes(b"other")
        os.utime(replacement, ns=(first.st_atime_ns, first.st_mtime_ns))
        replacement.replace(path)
        fetch.prefetch_landcover_digests(cfg, grid)
        assert sorted(seen) == ["md5", "sha256"]


def test_writer_uses_the_same_late_publication_rule_across_moves(monkeypatch):
    from gpuwm.core import regional_speed
    from gpuwm.io import history_pacing
    from gpuwm.io.child_history import ChildHistory
    from gpuwm.io.wrfout import _history_netcdf4_options
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(history_pacing, "enabled", lambda: True)
    monkeypatch.delenv("GPUWM_HISTORY_COMPRESSION_LEVEL", raising=False)
    monkeypatch.delenv("GPUWM_HISTORY_COMPRESSION", raising=False)
    defaults = _history_netcdf4_options()
    with moving_inputs():
        with ChildHistory() as first:
            first.configure_output(None, None, resident=False)
            first._pace.observe(True)
        with ChildHistory() as second:
            second.configure_output(None, None, resident=False)
            with second._pace:
                assert _history_netcdf4_options() == dict(defaults, deflate=1)
    assert _history_netcdf4_options() == defaults
