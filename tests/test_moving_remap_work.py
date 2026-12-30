"""Speculative edges never replace a fresh, ordered validation."""
from threading import Event, get_ident
from types import SimpleNamespace as NS

import pytest

from gpuwm import child_inputs, moving_terrain_boundaries as edges, moving_window
from gpuwm.core import build_spill, regional_speed
from gpuwm.ingest import cpu_backend, preparation_workers


@pytest.mark.parametrize("mode", ["ok", "changed", "failure", "strict", "budget", "short", "earlier"])
def test_foreground_owns_the_later_frames_and_consumes_each_once(tmp_path, monkeypatch, mode):
    frames = [NS(path=tmp_path / str(index)) for index in range(3)]
    for row in frames:
        row.path.write_bytes(b"history")
    contract = NS(frames=frames, source_mp_physics=18)
    cfg = NS(nx=405, ny=405, nz=64, mp_physics=18, use_theta_m=1,
             spec_bdy_width=5, eta_levels=(1, 0))
    reader = edges._BoundaryReads(contract, cfg, 100)
    solver = get_ident()
    began, finish = Event(), Event()
    calls = []
    monkeypatch.setattr(regional_speed, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(regional_speed, "strict_requested", lambda: mode == "strict")
    monkeypatch.setattr(child_inputs, "_settled", lambda st: True)
    monkeypatch.setattr(build_spill, "available_host_bytes", lambda: 200 if mode == "short" else 1 << 36)
    monkeypatch.setattr(cpu_backend, "automatic_workers", lambda: 2)
    monkeypatch.setattr(preparation_workers, "cpu_budget",
                        lambda: {"available_cpus": 2 if mode == "budget" else 6})

    def remap():
        if mode in ("strict", "short", "budget"):
            assert get_ident() == solver
        else:
            assert get_ident() != solver
            began.set()
            assert finish.wait(5)
        if mode == "earlier":
            raise ValueError("initial")
        return "mapped"

    def prepare(frame, *args, **kwargs):
        calls.append((frame, get_ident()))
        if not began.wait(5):
            raise AssertionError("no remap")
        finish.set()
        if mode in ("earlier", "failure"):
            raise ValueError("later")
        return ("value", frame.path, {})

    monkeypatch.setattr(edges, "terrain_sides", prepare)
    with moving_window.window_scope(True), child_inputs.input_reads():
        def run():
            return reader.during_remap(remap, object(), object(), cfg, "cpu", None)

        if mode == "earlier":
            with pytest.raises(ValueError, match="initial"):
                run()
            return
        assert run() == "mapped"
        if mode in ("strict", "short", "budget"):
            assert not calls
            return
        assert calls and all(thread == solver for _, thread in calls)
        first = frames[1]
        if mode == "changed":
            new = tmp_path / "another"
            new.write_bytes(b"history")
            new.replace(first.path)
        ready = reader.prepared(first)
        assert ready == (("value", first.path, {}) if mode == "ok" else None)
        assert reader.prepared(first) is None
