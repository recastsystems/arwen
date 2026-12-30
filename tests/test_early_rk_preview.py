"""Speculative compiler jobs must respect the live RK stage device gate."""
from types import SimpleNamespace

import pytest

from gpuwm import early_compile, kernel_plan


@pytest.mark.parametrize("arch", ["89", "90", "100", "120"])
@pytest.mark.parametrize("mode", ["wide", "safe"])
def test_preview_only_schedules_fused_rk_on_supported_devices(monkeypatch, arch, mode):
    shape = (49, 630, 700)
    prefix = f"rk_stage_r3_{mode}_49_630_700_"
    fused = [prefix + "stage_a", prefix + "stage_b", "rk_stage_c_aux"]
    shared = ["ordered_stage_init", "rk_thermal", "lbc_state"]
    candidates = [(name, name, {"source": name}) for name in fused + shared]
    monkeypatch.setattr(early_compile, "candidates", lambda exp, shape: candidates)
    monkeypatch.setattr(early_compile, "_covered", lambda *args: False)
    monkeypatch.setattr(kernel_plan.compile_memory, "budget_mib", lambda: 1024)
    monkeypatch.setattr(kernel_plan.compile_memory, "compile_mib", lambda args: 1)
    submitted = []

    def submit(fn, args, target, identity, **kwargs):
        submitted.append((target, args["source"]))

    preview = early_compile.Preview()
    preview.arch, preview.identity = arch, {}
    preview.images, preview.packs = None, ()
    preview.pool = SimpleNamespace(submit=submit)
    preview.initialized.set()
    preview.schedule(None, shape)
    preview.schedule(None, shape)
    expected = fused + shared if arch == "120" else shared
    assert preview.stats["errors"] == 0
    assert submitted == [(arch, name) for name in expected]
    assert preview.seen == set(expected)
