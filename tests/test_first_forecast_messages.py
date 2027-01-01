"""Reproduce the first forecast from an unactivated environment with another grid."""
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gpuwm import cards, cli, doctor, domain_wizard, go_cli, kernel_images, kernel_plan, kernel_prewarm
from gpuwm.ingest import cpu_backend, horiz, lake_state
from test_kernel_plan import _fresh, _loader, _StubCompiler


def test_check_uses_the_same_declared_card_as_domain(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    monkeypatch.setattr(cli, "_check_geography", lambda args: None)
    config = str(tmp_path / "forecast.toml")
    assert cli.main(["domain", "--point=41.5,-94", "--point-extent-km", "900", "--root-dx", "3",
                     "--source", "hrrr", "--cycle", "2024-05-21T18", "--hours", "1",
                     "--card", "16gb", "--out", config]) == 0
    capsys.readouterr()
    assert cli.main(["check", config, "--card", "16gb", "--json"]) == 0
    card = json.loads(capsys.readouterr().out)
    assert card["declared_capacity_bytes"] == 16 * 2**30
    assert card["capacity_source"] == "declared"
    assert "--card" in card["free_bytes_source"]
    free = domain_wizard.resolve_sizing_budget("16gb", None).free_bytes / 2**30
    assert cli.main(["check", config, "--vram-gib", "16", "--free-gib", str(free), "--json"]) == 0
    explicit = json.loads(capsys.readouterr().out)
    for key in ("budget_bytes", "peak_envelope_bytes", "memory_verdict"):
        assert card[key] == explicit[key]
    assert cli.main(["check", config, "--card", "16gb", "--free-gib", "1", "--json"]) != 0
    assert json.loads(capsys.readouterr().out)["budget_bytes"] < card["budget_bytes"]


def test_named_card_and_free_memory_reach_the_child_check():
    from gpuwm.child_check import _card

    args = SimpleNamespace(card="RTX 4070", vram_gib=None, free_gib=7, budget_gib=None, alloc=False)
    free, total, profile, _ = _card(args)
    assert (free, total) == (7 << 30, 12)
    assert profile == domain_wizard.resolve_sizing_budget(args.card, None).device_profile


def test_doctor_recognizes_the_venvs_own_launcher(monkeypatch, tmp_path):
    scripts = tmp_path / ("Scripts" if os.name == "nt" else "bin")
    scripts.mkdir()
    launcher = scripts / ("gpuwm.exe" if os.name == "nt" else "gpuwm")
    launcher.write_bytes(b"launcher")
    launcher.chmod(0o755)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(doctor, "_console_script_dirs", lambda: (scripts,))
    monkeypatch.setenv("PATH", str(tmp_path / "elsewhere"))
    result = doctor._console_scripts_check()
    assert result.status == "info" and not result.blocking
    assert "MISSING" not in doctor.format_brief([result])
    assert "activat" in result.brief and str(scripts) in result.detail


def test_doctor_does_not_invent_a_zero_size_card(monkeypatch):
    monkeypatch.setattr(doctor, "no_local_gpu", lambda: False)
    monkeypatch.setattr(cards, "installed_cards", lambda: (
        cards.Card("Card A", "sm_89", 0, 0), cards.Card("Card B", "sm_120", 16 << 30, 0)))
    monkeypatch.setattr(cards, "driver_version", lambda: "580.95")
    unknown, full = doctor._card_checks()
    assert unknown.status == "info" and "memory unknown" in unknown.detail
    assert "0 GiB" not in unknown.brief and "small" not in unknown.detail
    assert "16 GiB (0.0 free)" in full.brief and "in use" in full.brief


def test_unreadable_legacy_memory_tries_the_new_driver_call():
    def legacy(device, memory):
        memory._obj.total = 1 << 30  # An error invalidates the entire result.
        return 3

    def newer(device, memory):
        assert memory._obj.version >> 24 == 2
        memory._obj.total, memory._obj.free = 16 << 30, 0
        return 0

    driver = SimpleNamespace(nvmlDeviceGetMemoryInfo=legacy, nvmlDeviceGetMemoryInfo_v2=newer)
    got = cards._card_memory(driver, None)
    assert (got.total, got.free) == (16 << 30, 0)
    del driver.nvmlDeviceGetMemoryInfo_v2
    assert cards._card_memory(driver, None).total == 0


def test_lake_access_failure_stays_in_receipt(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GPUWM_LAKE_RECEIPT_DIR", str(tmp_path))
    errors = ["water_temperature: HTTP 403 " * 20, "ice_fraction: HTTP 403"]
    with lake_state._one_start():
        for domain in ("d01", "d02"):
            receipt = lake_state.publish_receipt(dict(status="forcing_fallback", requested="auto",
                                                     source="glsea", domain=domain, errors=errors))
    assert json.loads(Path(receipt["receipt_path"]).read_text())["errors"] == errors
    line = capsys.readouterr().err.strip()
    assert "input" in line and "lake" in line.lower()
    assert "WARNING" not in line and "403" not in line and "\n" not in line and len(line) <= 80


def test_go_reports_automatic_lakes_only_when_the_result_is_known(capsys):
    detail = "go: lake state: automatic request with coverage and source details"
    args = SimpleNamespace(dry_run=False, explain=False)
    go_cli._show_lake_plan(args, True, detail)
    assert capsys.readouterr().out == ""
    args.dry_run = True
    go_cli._show_lake_plan(args, True, detail)
    line = capsys.readouterr().out
    assert "input temperatures" in line and len(line) < 80
    args.explain = True
    go_cli._show_lake_plan(args, True, detail)
    assert capsys.readouterr().out.strip() == detail


def test_coastal_retry_is_counted_without_interrupting_the_user(capsys):
    def match(*args, closed_edges, **kwargs):
        if closed_edges != 15:
            raise cpu_backend.OpenSourceWindowEdge("edge")
        return args[1], np.zeros((1, len(cpu_backend.SURFACE_MATCH_COUNT_KEYS)), dtype=int)

    field = np.zeros((300, 300), dtype=np.float32)
    result, counts = horiz._coastal_surface_match(
        *([field] * 8), native=SimpleNamespace(surface_match=match), closed_edges=0,
        engine=np, workers=1, method="bilinear", chain=())
    assert counts["open_window_edge_retried"] == 1
    assert np.array_equal(result, field)
    assert not capsys.readouterr().err


def test_new_levels_announce_actual_work_once_and_go_relays_it(monkeypatch, tmp_path, capsys):
    from gpuwm import local_gpu, start_ahead

    compiler = _StubCompiler()
    _fresh(monkeypatch, compiler)
    monkeypatch.setenv(kernel_plan.WORKERS_ENVIRONMENT, "1")
    assert kernel_plan.install(plan_dir=tmp_path, tag_text="gpuwm-regional|nx=300;ny=300;nz=56|")
    monkeypatch.setattr(kernel_images, "_SAID", set())
    domain = SimpleNamespace(run=SimpleNamespace(nz=56))
    monkeypatch.setattr(local_gpu, "no_local_gpu", lambda: False)
    monkeypatch.setattr(start_ahead, "begin", lambda exp: None)
    monkeypatch.setattr(kernel_prewarm, "submit_static", lambda *args, **kw: 0)
    assert kernel_prewarm.start_plan(SimpleNamespace(domains=[domain])) is not None
    assert not capsys.readouterr().err
    try:
        load = _loader(compiler, "src:", [])
        assert kernel_plan.ahead(load, "radiation") == "compiled"
        assert kernel_plan.ahead(load, "surface") == "compiled"
    finally:
        kernel_plan.close(wait=True)
    notice = capsys.readouterr().err
    assert "56 levels" in notice and "minutes" in notice and notice.count("\n") == 1
    # In production the parent and its worker each have their own notice set.
    monkeypatch.setattr(kernel_images, "_SAID", set())
    process = SimpleNamespace(stderr=io.StringIO(notice * 2), stdout=io.StringIO(), wait=lambda: None)
    _, logged = go_cli._read_stage_output(process, label="forecast", on_step=lambda _: None)
    assert logged == notice * 2
    assert capsys.readouterr().err == notice
