"""The stress arithmetic follows the active profile independently of permission."""
from types import SimpleNamespace

import pytest

from gpuwm.core import mixing_ordered as ordered, preflight, storm_platform as policy


@pytest.mark.parametrize("version,variant", [
    ("13.4.92", None), ("13.2.86", policy.W_PAIRED), ("12.9.86", policy.W_SPLIT)])
def test_w_faces_per_build(monkeypatch, version, variant):
    pair = ("120", version)
    device = SimpleNamespace(backend="cuda", compile_platform=pair)
    monkeypatch.setattr(preflight, "live_device_local_memory_profile", lambda: device)
    assert ordered._w_rounding() == variant
    original = ordered.source()
    actual = ordered.source(variant)
    assert actual.count("void mix_w(") == 1
    assert actual.partition("real mixw_delta4(")[0] == original.partition("real mixw_delta4(")[0]
    assert actual.split("const real divh =")[-1] == original.split("const real divh =")[-1]
    if variant is None:
        assert actual == original and "MixwFace" not in actual
    else:
        assert ("#define GPUWM_MIX_W_SPLIT 1" in actual) == (variant == policy.W_SPLIT)
        assert "__shared__ MixwFace tau_x[512], tau_y[512];" in actual
        assert "tau_x[s] = tau_y[s] = MixwFace{};" in actual
        assert actual.count("mixw_difference(tau_") == 2
        assert "mixw_difference(tau_x, s, 1)" in actual
        assert "mixw_difference(tau_y, s, 16)" in actual
        assert "return __fmaf_rn(lo, minus.shear, __fmul_rn(-hi, plus.shear));" in actual
        assert "__fmaf_rn(-um.mp, um.shear, __fmul_rn(-up.mm, up.shear))" in actual
        assert "__fmaf_rn(-cm.mp, cm.shear, lower_right)" in actual
        assert "__fmaf_rn(-cp.mm, cp.shear, top)" in actual
        assert "__fmaf_rn(d == 1 ? -cm.pm : -cm.mm, cm.shear, third)" in actual
        assert "__fadd_rn(__fadd_rn(top, lower_right), __fmul_rn(-cm.mp, cm.shear))" in actual
        monkeypatch.setitem(policy.AUDITED_PLATFORMS, pair, {variant})
        assert not policy.audited_device(device, policy.MIXING)
        assert ordered._w_rounding() == variant
        monkeypatch.setitem(policy.AUDITED_PLATFORMS, pair, {variant, policy.MIXING})
        assert policy.audited_device(device, policy.MIXING)
        assert ordered._w_rounding() == variant
    device.compile_platform = None
    assert ordered._w_rounding() is None
