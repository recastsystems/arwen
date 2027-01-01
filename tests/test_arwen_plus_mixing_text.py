"""The ArWen+ diffusion module is built with the kernels it hands out, and with nothing else of its text moved."""
import inspect
import re

import pytest

from gpuwm import fp32
from gpuwm.core import arwen_plus_mixing as mixing, kernels
from gpuwm.core.fast_sbm_transport import group_mixing_source

HEAD = re.compile(r'(?m)^extern "C" __global__\s*(?:__launch_bounds__\([^)]*\)\s*)?void\s+(\w+)')


def _whole(index32, section=str):
    defines = (("GPUWM_SMAG_INDEX32", 1),) if index32 else ()
    base = kernels.module_source_int_defines("smag2d", defines) if defines else kernels.module_source("smag2d")
    return base + "\n#define ARWEN_PLUS_SMAG_SECTION 1\n" + section(mixing._CUDA)


@pytest.mark.parametrize("index32", (False, True))
def test_only_the_fused_kernels_stay_and_every_line_left_is_a_line_of_the_whole(index32):
    options = kernels.module_options("smag2d")
    whole = fp32.source_for(_whole(index32), options)
    cut = mixing.fused_only(_whole(index32), options)
    all_of, left = HEAD.findall(whole), HEAD.findall(cut)
    assert left == [k for k in all_of if k.startswith("arwen_plus_")] and len(all_of) - len(left) > 25
    lines = iter(whole.splitlines())
    assert all(any(line == other for other in lines) for line in cut.splitlines())      # in order, none made up
    assert whole.count("{") - whole.count("}") == cut.count("{") - cut.count("}")
    assert fp32.source_for(cut, options) == cut


def test_every_kernel_the_module_hands_out_is_in_the_text():
    asked = set(re.findall(r'get_function\("(\w+)"\)', inspect.getsource(mixing)))
    left = set(HEAD.findall(mixing.fused_only(_whole(True), kernels.module_options("smag2d"))))
    grouped = "arwen_plus_smag_s_group_v4"      # only in the unit whose scalar launch writes into a group of spectral bins
    assert len(asked) > 10 and asked - {grouped} <= left and grouped not in left
    of_groups = set(HEAD.findall(mixing.fused_only(_whole(True, group_mixing_source), kernels.module_options("smag2d"))))
    assert grouped in of_groups and grouped in asked


def test_the_module_is_built_from_the_short_text(monkeypatch):
    cupy = pytest.importorskip("cupy")
    sent = []
    monkeypatch.setattr(mixing, "_MOD_CACHE", {})
    monkeypatch.setattr(kernels, "_load_module_preserving_subnormals", lambda name, src, opts: sent.append((src, opts)) or object())
    monkeypatch.setattr(kernels, "module_options", lambda name: ("--ftz=false",))
    monkeypatch.setattr(cupy.cuda, "Device", lambda *a: type("D", (), {"id": 0})())
    mixing._smag_module(True)
    assert sent == [(mixing.fused_only(_whole(True), ("--ftz=false",)), ("--ftz=false",))]
