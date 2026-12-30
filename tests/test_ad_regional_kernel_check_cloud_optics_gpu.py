# SPDX-License-Identifier: Apache-2.0
"""The per-kernel check differences the cloud optics only where a word stays on its branch.

``rrtmgp_cloud_optics`` divides by ``max(1.1920929e-7, optical depth)`` and reads its tables between two rows picked by
the particle size.  In a trace of cloud a word crosses that floor when the start is moved, and its single-scattering
albedo bends there with a slope of 8e6.  On an RTX 5090 1 to 3 such words of 802816 read as a steady -2.6 % and the check
called it a wrong term.  The check now leaves out, at each size, the words that changed branch, and counts them; a
derivative that is wrong is still found.
"""
from __future__ import annotations

import numpy as np

from conftest import requires_gpu

NAME = "rrtmgp_cloud_optics"


def _check(handler_scale=1.0, *, precision="f32"):
    import cupy as cp
    from gpuwm.ad.regional import gates
    from gpuwm.ad.regional.families.rrtmgp_rad.handlers import JVP_HANDLERS
    from gpuwm.core.kernels import get_kernel
    ncell, nband, nliq, nice, nrgh = 6000, 14, 20, 18, 3
    rng = np.random.default_rng(5)
    f4 = lambda a: cp.asarray(np.asarray(a, dtype=np.float32))
    # A quarter of the cells holds a trace of cloud about the floor, a quarter ordinary cloud, the rest one phase or none.
    kind = rng.integers(0, 4, ncell)
    water = np.where(kind == 0, 10 ** rng.uniform(-7.5, -6.0, ncell), 10 ** rng.uniform(-2, 2, ncell))
    clwp, ciwp = np.where(kind < 3, water, 0.0), np.where((kind == 1) | (kind == 3), water, 0.0)
    reliq, dgice = rng.uniform(2.5, 21.5, ncell), rng.uniform(10.0, 180.0, ncell)
    size = lambda n: np.linspace(1.0, 0.1, n)[:, None]
    liquid = lambda low, high: low + (high - low) * size(nliq) * rng.uniform(0.7, 1.0, (1, nband))
    ice = lambda low, high: (low + (high - low) * size(nice) * rng.uniform(0.7, 1.0, (1, nband)))[..., None] * np.ones(nrgh)
    tables = [liquid(0.02, 1.0), liquid(0.4, 0.99), liquid(0.7, 0.9), ice(0.02, 0.8), ice(0.4, 0.95), ice(0.7, 0.95)]
    out = [cp.zeros(ncell * nband, cp.float32) for _ in range(3)]
    pre = (f4(clwp), f4(ciwp), f4(reliq), f4(dgice), *(f4(t) for t in tables), *out,
           *(np.int32(n) for n in (ncell, nband, nliq, nice, nrgh)),
           np.float32(2.5), np.float32(1.0), np.float32(10.0), np.float32(10.0))
    capture = {"kind": "raw", "launch": get_kernel("rrtmgp_cloud", NAME), "module": "rrtmgp_cloud",
               "meta": {"grid": ((ncell * nband + 255) // 256,), "block": (256,)}, "outputs": [10, 11, 12],
               "floats": list(range(13)), "pre_args": pre, "keys": {}}

    def scaled(meta, args, tangents):
        return {o: v * handler_scale for o, v in JVP_HANDLERS[NAME](meta, args, tangents).items()}
    return gates.kernel_difference_tests({NAME: capture}, {NAME: scaled}, precision=precision)[NAME]


@requires_gpu
def test_words_that_cross_the_floor_are_left_out_and_the_optics_pass(monkeypatch):
    from gpuwm.ad.regional import gates
    row = _check()
    assert row["outcome"] == "pass", row
    assert max(row["switched"]) > row["switched"][-1] > 0, row
    farthest = lambda ratios: max(abs(r - 1.0) for r in ratios)
    monkeypatch.delitem(gates.KERNEL_SWITCHES, NAME)
    whole = _check()
    print("ratios with the words left out", row["ratios"], "and with every word", whole["ratios"], "left out", row["switched"])
    assert farthest(row["ratios"]) < gates.KERNEL_BAND < farthest(whole["ratios"]), (row, whole)


@requires_gpu
def test_a_derivative_three_percent_off_is_still_a_wrong_term():
    assert _check(1.03)["outcome"] == "fail"
    assert _check(0.97)["outcome"] == "fail"
