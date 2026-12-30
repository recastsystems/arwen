"""Diagnostic CCN must be gathered in mass units and remain private on export."""
from types import SimpleNamespace

import pytest
from gpuwm.core import nssl2_fast as fast, regional_speed


@pytest.mark.parametrize("height", (52, 64))
def test_only_diagnostic_load_changes(height):
    normal = fast._source("nssl2_registry_fall", 8, height)
    diagnostic = fast._source("nssl2_registry_fall", 8, height, diagnostic=True)
    predicted = "state[NSSL2_NN*n + idx] = nn[idx] * air_density[idx];"
    diagnosed = "state[NSSL2_NN*n + idx] = (408163264.0f - nc[idx]) * air_density[idx];"
    assert normal.count(predicted) == diagnostic.count(diagnosed) == 1
    assert normal.replace(predicted, diagnosed) == diagnostic


def test_ordinary_and_clear_exit_skip_external_slot():
    ordinary = fast._source("nssl2_nucond_scatter")
    diagnostic = fast._source("nssl2_nucond_scatter", diagnostic=True)
    store = "    out_qnn[idx] = qnn[idx] / rho;\n"
    assert ordinary.count(store) == 2
    assert ordinary.replace(store, "") == diagnostic
    assert "qnn[idx] = fmaxf(ccn_number" in diagnostic
    assert "if (!predicted_ccn)" in diagnostic
    assert "const float cnuc_w = w_interface[idx]" in diagnostic


def test_launch_caches_do_not_mix_registry_owners(monkeypatch):
    launches = []
    def kernel(unit, name):
        def run(grid, block, args):
            launches.append((unit, int(args[-1])))
        return run
    monkeypatch.setattr(fast, "kernel", kernel)
    for flag in (1, 0, 1):
        scatter = fast.NucondScatter(SimpleNamespace(field=lambda name: name), (), ())
        scatter.launch((1,), (32,), (flag,))
        assert scatter.done
    assert launches == [("nssl2_nucond_scatter", 1),
                        ("nssl2_nucond_scatter_diagnostic_ccn", 0),
                        ("nssl2_nucond_scatter", 1)]


def test_ccn_gate_respects_numerics(monkeypatch):
    monkeypatch.setattr(fast, "enabled", lambda: True)
    monkeypatch.setattr(regional_speed, "_mode_now", lambda: "fast")
    monkeypatch.setattr(regional_speed, "wrf_exact_requested", lambda: False)
    monkeypatch.delenv("GPUWM_NSSL2_DIAGNOSTIC_CCN", raising=False)
    assert fast.diagnostic_ccn_enabled()
    with monkeypatch.context() as m:
        m.setenv("GPUWM_NSSL2_DIAGNOSTIC_CCN", "0")
        assert not fast.diagnostic_ccn_enabled()
    for mod, attr, value in ((fast, "enabled", False),
                             (regional_speed, "_mode_now", "strict"),
                             (regional_speed, "wrf_exact_requested", True)):
        with monkeypatch.context() as m:
            m.setattr(mod, attr, lambda: value)
            assert not fast.diagnostic_ccn_enabled()
