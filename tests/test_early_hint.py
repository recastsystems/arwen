"""Offline preview uses the planner's numbers without probing CUDA."""
from dataclasses import replace
from types import SimpleNamespace as NS
import subprocess

import pytest
from gpuwm import early_hint as hint, local_gpu
from gpuwm.core import preflight, streaming
from tilestream.autoplan import Machine


@pytest.fixture(autouse=True)
def forbid_devices(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("live device access is forbidden")

    monkeypatch.setattr(Machine, "detect", fail)
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", fail)
    probe = NS(**vars(subprocess))
    probe.run = fail
    monkeypatch.setattr(hint, "subprocess", probe)


def _exp():
    domain = NS(run=NS(nz=49))
    return NS(root=domain, domains=(domain,), tiles=streaming.StreamingOptions(mode="on"))


@pytest.mark.parametrize("visible,expected", [
    ("0", ("86", 2048 << 20)), ("1,0", ("120", 1024 << 20)),
    ("GPU-A1", ("86", 2048 << 20)), ("GPU-A", None), ("GPU-B", None),
    ("", None), ("-1", None), (None, None), ("MIG-part", None),
])
def test_visible_card(visible, expected):
    assert hint._select_card("0, GPU-A1, 8.6, 2048\n1, GPU-A2, 12.0, 1024", visible) == expected


@pytest.mark.parametrize("text", ["", "0, GPU-A, N/A, 200", "0, GPU-A, 12.0, 0",
                                  "0, GPU-A, 12.0, N/A", "0, GPU-A, 12.0"])
def test_malformed_samples(text):
    assert hint._select_card(text, None) is None


def test_host_query_is_bounded_and_clean(monkeypatch):
    calls = []

    def run(command, **options):
        calls.append((command, options))
        return NS(stdout="0, GPU-A, 12.0, 1024")

    monkeypatch.setattr(local_gpu, "no_local_gpu", lambda: False)
    monkeypatch.setattr(hint, "os", NS(environ={"PATH": "", "UNRELATED": "omit"}))
    monkeypatch.setattr(hint.subprocess, "run", run)
    assert hint._host_sample() == ("120", 1024 << 20)
    command, options = calls[0]
    assert "compute_cap,memory.free" in command[1]
    assert 0 < options["timeout"] <= 2
    assert options["env"] == {"PATH": ""}
    assert options["stderr"] == subprocess.DEVNULL


def test_opt_out_and_timeout(monkeypatch):
    monkeypatch.setattr(local_gpu, "no_local_gpu", lambda: True)
    assert hint._host_sample() is None
    monkeypatch.setattr(local_gpu, "no_local_gpu", lambda: False)
    monkeypatch.setattr(hint, "os", NS(environ={"CUDA_VISIBLE_DEVICES": "-1"}))
    assert hint._host_sample() is None

    def expired(*args, **kwargs):
        raise subprocess.TimeoutExpired("probe", 1)
    monkeypatch.setattr(hint.subprocess, "run", expired)
    monkeypatch.setattr(hint, "os", NS(environ={}))
    assert hint._host_sample() is None


def test_reuse_gate_or_report(monkeypatch):
    profile = {"compile_platform": ["120", "build"]}
    gate = {"device_probe": {"profile": profile}, "phases": NS(streamed=NS(window_nx=121, window_ny=94))}
    estimate = {"vram": {"device_profile": profile, "streamed": {"window_nx": 121, "window_ny": 94}}}
    for values in (gate, estimate):
        assert hint.forecast_hint(_exp(), "hrrr", machine=values) == ("120", (49, 94, 121))


def test_skip_unavailable_routes(monkeypatch):
    captured = {"arch": "120", "free_bytes": 8 << 30}
    exp = _exp()
    exp.devices = NS(enabled=True)
    assert hint.forecast_hint(exp, "gfs", machine=captured) is None
    exp = _exp()
    exp.tiles = streaming.OFF
    assert hint.forecast_hint(exp, "gfs", machine=captured) is None
    monkeypatch.setattr(streaming, "planner_machine", lambda **kw: None)
    assert hint.forecast_hint(_exp(), "hrrr", machine=captured) is None


def test_injected_machine_uses_production_decision():
    from test_prepared_tile_memory import experiment, priced

    exp = experiment(nx=628, ny=462)
    machine, _, _ = priced(exp)
    machine = replace(machine, device_profile=replace(
        machine.device_profile, compile_platform=("86", "build")))
    opts = streaming.options_for_domain(exp.root, exp.tiles)
    decision = streaming.cold_single_domain_decision(
        exp, machine=machine, options=opts, cfg=exp.root.run, source="hrrr")
    assert decision.stream
    tile = streaming.tile_specs(exp.root.run, decision)[0]
    assert hint.forecast_hint(exp, "hrrr", machine=machine) == (
        "86", (exp.root.run.nz, tile.cny, tile.cnx))


def test_pinned_uses_balanced_shape_without_live_admission():
    from test_prepared_tile_memory import experiment

    exp = experiment(mode="on", tile_nx=130, tile_ny=91)
    decision = streaming.decide(exp.root.run, exp.tiles)
    tile = streaming.tile_specs(exp.root.run, decision)[0]
    assert hint.forecast_hint(exp, "gfs", machine={"arch": "86"}) == (
        "86", (exp.root.run.nz, tile.cny, tile.cnx))


def test_automatic_preview_without_a_device_profile(monkeypatch):
    from test_prepared_tile_memory import experiment
    exp = experiment(mode="on")
    synthetic = Machine(8 << 30, 64 << 30)
    seen = []

    def planner(**params):
        seen.append(params["vram_bytes"])
        return synthetic

    monkeypatch.setattr(streaming, "planner_machine", planner)
    monkeypatch.setattr(hint, "_host_sample", lambda: ("120", 8 << 30))
    actual = hint.forecast_hint(exp, "hrrr")
    profile = preflight.card_local_memory_profile(8.)
    expected = streaming.cold_single_domain_decision(
        exp, machine=replace(synthetic, device_profile=profile), source="hrrr")
    assert expected.stream
    tile = streaming.tile_specs(exp.root.run, expected)[0]
    assert seen == [8 << 30]
    assert actual == ("120", (exp.root.run.nz, tile.cny, tile.cnx))
    assert synthetic.device_profile is None


def test_resident_decision_does_not_submit_a_tile(monkeypatch):
    card = Machine(8 << 30, 64 << 30)
    monkeypatch.setattr(streaming, "planner_machine", lambda **params: card)
    monkeypatch.setattr(streaming, "cold_single_domain_decision",
                        lambda *a, **kw: NS(stream=False))
    assert hint.forecast_hint(_exp(), "gfs", machine={"arch": "120", "free_bytes": 8 << 30}) is None
