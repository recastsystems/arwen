"""First-frame speculation must not change acceptance or retain the parent."""
import os
from types import SimpleNamespace

import pytest

from gpuwm import child_inputs, downscale_pricing, moving_inputs, moving_window
from gpuwm import offline_child as child
from gpuwm.core import build_spill, regional_speed


@pytest.mark.parametrize("case", ["good", "replace", "changed", "failed", "low", "strict",
                                  "disabled", "no_context", "new", "discard", "scheme"])
def test_first_parent_is_optional_and_consumed_once(tmp_path, monkeypatch, case):
    source = tmp_path / "parent"
    source.write_bytes(b"first")
    first = SimpleNamespace(path=source, dimensions={"bottom_top": 64})
    cfg = SimpleNamespace(mp_physics=18, use_theta_m=1)
    contract = SimpleNamespace(frames=[first], source_mp_physics=8 if case == "scheme" else 18)
    placement = SimpleNamespace(parent_nx=147, parent_ny=147)
    calls = []

    def decode(path, mp, theta):
        calls.append((mp, theta))
        if case == "failed":
            raise OSError("read failed")
        return path.read_bytes()

    monkeypatch.setattr(child, "_initial_parent_fields", decode)
    monkeypatch.setattr(child_inputs, "_settled", lambda info: case != "new")
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 40 if case == "low" else 1 << 36)
    monkeypatch.setattr(downscale_pricing, "analysis_host_bytes", lambda cfg: 40)
    monkeypatch.setattr(regional_speed, "strict_requested", lambda: case == "strict")
    monkeypatch.setenv("GPUWM_FAST_DEFAULTS", "0" if case == "disabled" else "1")
    with child_inputs.input_reads(), moving_window.window_scope(case != "no_context"):
        donor = moving_inputs.first_parent(contract, placement, cfg)
        if case in ("no_context", "strict", "low", "disabled", "scheme"):
            assert donor is None and not calls
            return
        if case == "discard":
            assert donor.discard_read()
            assert not donor.discard_read()
        if case in ("replace", "changed"):
            assert donor._reader.result() == b"first"
            before = source.stat()
            if case == "replace":
                other = tmp_path / "new"
                other.write_bytes(b"other")
                other.replace(source)
                os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
            else:
                source.write_bytes(b"changed")
        assert donor.ready(source) == (b"first" if case == "good" else None)
        assert donor.state is None and donor.stamp is None
        assert donor.ready(source) is None and donor.take(source) is None
        if case == "new":
            assert not calls
        elif case != "discard":
            assert calls == [(18, 1)]
