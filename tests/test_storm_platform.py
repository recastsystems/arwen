"""Check the final device gate with stand-ins. No compiler or card access."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gpuwm.core import arwen_plus as ap, les_fast, les_mixing, mixing_ordered, nssl2_fast
from gpuwm.core import nssl2_contract, nssl2_storm, preflight, storm_platform
from gpuwm.core.state import DomainState
from test_les_diagnostic_ccn import _storm
from test_nssl2_storm import _cfg as radar, ready


@pytest.fixture(autouse=True)
def once():
    storm_platform._explain_mismatch.cache_clear()
    yield
    storm_platform._explain_mismatch.cache_clear()


def _state():
    state = object.__new__(DomainState)
    state.has_msf = True
    state.p = SimpleNamespace(shape=(49, 126, 132))
    return state


def test_five_consumers_and_one_diagnostic(ready, monkeypatch, capsys):
    from gpuwm import nvrtc_pairing
    monkeypatch.setattr(nvrtc_pairing, "cupy_cuda_major", lambda: (13, None))
    cfg = _storm()
    monkeypatch.delenv("GPUWM_LES_FAST", raising=False)
    monkeypatch.delenv("GPUWM_LES_ROUTES", raising=False)
    with ap.offline_child_scope():
        for platform, ok in ((("120", "13.4.92"), True), (("120", "13.3.33"), False)):
            # A process reads its card once, so another card is another profile, never the same one with other words.
            device = SimpleNamespace(backend="cuda", compile_platform=platform)
            monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda device=device: device)
            assert les_fast.selected("ROUTES", cfg) is ok
            assert les_mixing._eligible(cfg) is ok
            assert mixing_ordered.qualified(_state(), cfg) is ok
            assert nssl2_storm.eligible(SimpleNamespace(), radar(), nssl2_contract.DEFAULT_MODE) is ok
            assert nssl2_fast.direct_fall(80) == (80 if ok else None)
            if ok:
                assert capsys.readouterr().err == ""
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1
    assert "13.3.33" in lines[0] and "sm_120" in lines[0]
    assert "python -m pip install nvidia-cuda-nvrtc==13.4.92" in lines[0]


def test_the_newest_checked_compiler_is_named(monkeypatch, capsys):
    """The order of the table's lines decides nothing."""
    monkeypatch.setattr(storm_platform, "AUDITED_PLATFORMS", {
        ("120", "13.2.86"): {storm_platform.TRANSPORT}, ("120", "13.10.2"): {storm_platform.TRANSPORT}, ("120", "13.4.92"): {storm_platform.TRANSPORT}})
    storm_platform._explain_mismatch.cache_clear()
    with storm_platform.run_scope(lambda: (13, None)):
        storm_platform._notice(("120", "13.3.33"), storm_platform.TRANSPORT)
    assert "nvidia-cuda-nvrtc==13.10.2" in capsys.readouterr().err


@pytest.mark.parametrize("backend,platform", [
    ("cuda", None), ("cuda", ("120", None)), ("cuda", ("89", "13.3.33")),
    ("hip", ("120", "13.4.92")), ("cpu", ("120", "13.3.33")),
])
def test_irrelevant_devices_stay_quiet(ready, backend, platform, capsys):
    ready.backend, ready.compile_platform = backend, platform
    assert not storm_platform.audited_device(preflight.live_device_local_memory_profile())
    assert capsys.readouterr().err == ""


def test_another_refusal_is_silent(ready, monkeypatch, capsys):
    ready.compile_platform = ("120", "13.3.33")
    c = _storm()
    assert not les_fast.selected("ROUTES", c)  # outside an offline child
    assert not les_mixing._eligible(replace(c, km_opt=4))
    assert not mixing_ordered.qualified(SimpleNamespace(), c)
    assert [nssl2_fast.direct_fall(n) for n in (49, 64, 81)] == [52, 64, None]
    assert not nssl2_storm.eligible(SimpleNamespace(_tile_buffer=True), radar(),
                                     nssl2_contract.DEFAULT_MODE)
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: None)
    assert not storm_platform.audited_device(preflight.live_device_local_memory_profile())
    assert capsys.readouterr().err == ""


def test_platform_module_is_independent_of_forecast_imports():
    import ast
    from pathlib import Path

    tree = ast.parse(Path(storm_platform.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not node.level and not node.module.startswith("gpuwm")
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith("gpuwm") for a in node.names)
    assert storm_platform.audited_device(
        SimpleNamespace(backend="cuda", compile_platform=("120", "13.4.92")))
