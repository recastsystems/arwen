"""The resident sweep specializes only the audited 4.8 column."""
from types import SimpleNamespace

import pytest

from gpuwm.core import shinhong_storm as fast


@pytest.mark.parametrize("generation", ("wrf_481", "wrf_480"))
def test_storm_unit_keeps_reference_and_replaces_only_the_sweep_sites(generation):
    from gpuwm.core import kernels
    from gpuwm.core.shinhong_generations import shinhong481_source
    ref = kernels.module_source("shinhong_480")
    trial = fast.source(generation)
    if generation == "wrf_481":
        assert trial == shinhong481_source(fast.source("wrf_480")) != fast.source("wrf_480")
    assert "void sh8_sweep(" not in ref
    assert trial.count("sh8_sweep<") == 3
    for count in (1, 2, 3):
        assert trial.count(f"sh8_sweep<{count}>") == 1
    assert "mf[k] = zfacent[k] = 0.0f" in trial
    assert "k < wskp; ++k) q1[k] = 0.0f;" in trial
    assert "k < wskp; ++k) ptke1[k] = 1.0f;" in trial
    assert ref == kernels.module_source("shinhong_480")


@pytest.mark.parametrize("generation", ("wrf_481", "wrf_480"))
def test_the_column_in_a_few_passes_stands_behind_the_ordinary_unit(generation, monkeypatch):
    from gpuwm.core import kernels
    ref, text = kernels.module_source("shinhong_480"), fast.one_pass_source(generation)
    assert text.startswith(ref) and text.count(f"void {fast.ONE_PASS}(SH8_PARAMS)") == 1
    assert text[len(ref):].count(f"#define SHINHONG_481 {int(generation == 'wrf_481')}\n") == 1
    assert "__CUDA_ARCH__" not in text[len(ref):]
    monkeypatch.delenv("GPUWM_SHINHONG_ONE_PASS", raising=False)
    assert fast.one_pass_wanted() and not fast.one_pass_wanted(uoce=object())     # its text has no ocean currents
    monkeypatch.setenv("GPUWM_SHINHONG_ONE_PASS", "0")
    assert not fast.one_pass_wanted()


def test_storm_gate(monkeypatch):
    from gpuwm.core import ad_seams, launch_observer, preflight, regional_speed as rs
    slab = object()
    device = SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92"))
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: device)
    monkeypatch.setattr(ad_seams, "HANDLER", None)
    monkeypatch.setattr(launch_observer, "OBSERVER", None)
    monkeypatch.setattr(rs, "_adjoint_attached", lambda: False)
    monkeypatch.setattr(rs, "_mode_now", lambda: "fast")
    monkeypatch.setattr(rs, "fast_defaults_active", lambda: True)
    monkeypatch.setattr(rs, "wrf_exact_requested", lambda: False)
    monkeypatch.delenv("GPUWM_STORM_SHINHONG", raising=False)
    assert fast.eligible(49, 1, None, slab)
    for good in ((50, 1, None, slab), (49, 1, None, None), (20, 1, None, None), (128, 1, None, None)):
        assert fast.eligible(*good)
    for bad in ((19, 1, None, slab), (129, 1, None, slab), (49, 1, (), slab)):
        assert not fast.eligible(*bad)
    for n in range(8):
        assert fast.eligible(49, n, None, slab) == (n == 1)
    for k, value in (("fast_defaults_active", False), ("_mode_now", "strict"),
                     ("wrf_exact_requested", True), ("_adjoint_attached", True)):
        with monkeypatch.context() as edit:
            edit.setattr(rs, k, lambda: value)
            assert not fast.eligible(49, 1, None, slab)
    with monkeypatch.context() as edit:
        edit.setattr(launch_observer, "OBSERVER", object())
        assert not fast.eligible(49, 1, None, slab)
    with monkeypatch.context() as edit:
        edit.setenv("GPUWM_STORM_SHINHONG", "0")
        assert not fast.eligible(49, 1, None, slab)
    device.compile_platform = ("120", "other")
    assert not fast.eligible(49, 1, None, slab)
