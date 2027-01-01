"""UW shallow cumulus (shcu_physics = 2) in binary32: its cloud-base root and its plume top, on the processor.

THE BREAKAGE THIS PREVENTS, at the cloud base ('Critical error in mu calculation', WRF's stop): the scheme looks for the smallest cloud-base mu that still reaches the level of free
convection, and stops the model if the root lies below the mu it started from.  Where the two agree the root can come out
below by a rounding.  WRF does this in REAL*8 and never sees it; a default run compiles the scheme in binary32, where one
search in twelve million ended the forecast (a 200 x 200 domain makes millions of searches in three hours).

THE BREAKAGE THIS PREVENTS, at the plume top: WRF writes the plume's equations with terms in 1/D and 1/D**2 that cancel
where the plume takes in little air (D near zero).  In binary32 the top came out wrong by a good part of its layer, and as
NaN once in some hundred of the smallest D, so that a day of 21 May 2024 lost its stability after 13 minutes.
"""
from __future__ import annotations

import re
import subprocess

import numpy as np
import pytest

import _cammgmp_host as host

MAIN = r"""
#include <random>
static bool stops(R8 mu, R8 mumin2) { return @CONDITION@; }
int main() {
    std::mt19937 draw(7); std::uniform_real_distribution<float> U(0.f, 1.f); long searches = 0, stopped = 0;
    for (int n = 0; n < 400000; ++n) {
        R8 mu = R8(0.95f + 2.0f * U(draw));
        R8 e1 = uw_exp(-(mu * mu)) / R8(2.5066f), f1 = uwsc_erfc(mu);
        R8 mulclstar = uw_sqrt(uw_max(R8(0.0f), R8(2.0f) * (e1 * e1) * (R8(1.0f) / (f1 * f1) - R8(UWSC_QRMF2))));
        R8 mulcl = mulclstar * R8(1.0f + 4e-6f * U(draw));     // where the search is hardly needed
        if (!(mulcl > R8(1.e-8f) && mulcl > mulclstar)) continue;
        ++searches; stopped += stops(mu, uwsc_compute_mumin2(mulcl, R8(0.1f), mu));
    }
    printf("%ld %ld %d\n", searches, stopped, (int)stops(R8(1.5f), R8(1.499f)));
}
"""


TOP = r"""
#include <random>
int main() {
    std::mt19937 draw(5); std::uniform_real_distribution<float> U(0.f, 1.f);
    for (int n = 0; n < 300000; ++n) {
        const float dp = 300.f + 2700.f * U(draw), taken = powf(10.f, -10.f + 10.5f * U(draw)), w = U(draw);
        const float bottom = 0.04f * (U(draw) - 0.4f), top = bottom - 0.05f * U(draw), rho = 0.3f + 0.9f * U(draw);
        const R8 r = uwsc_compute_ppen(R8(20.f * w * w), R8(taken / dp), R8(bottom), R8(top), R8(rho), R8(dp));
        const double row[2] = {(double)taken, (double)r.v / dp}; fwrite(row, 8, 2, stdout);
    }
}
"""


def _run(folder, *, default_numerics, main=MAIN):
    from gpuwm import fp32_source
    from gpuwm.core.kernels import module_source
    text = module_source("uwshcu")
    condition = re.search(r"if \((.*)\) \{ \*fatal \|= 2; \}", text).group(1)
    fast = ("-DGPUWM_CAM_FAST=1",) if default_numerics else ()
    if default_numerics:
        text = fp32_source.rewrite(text, ("-std=c++17", "--ftz=false", *fast))
    shim = host.SHIM + "static inline int atomicOr(int* p, int v) { int old = *p; *p |= v; return old; }\n"
    shim += "static inline void __syncwarp() {}\n"
    (folder / "root.cpp").write_text(shim + text + main.replace("@CONDITION@", condition))
    subprocess.run([host.compiler(), "-std=c++17", "-O1", "-ffp-contract=off", "-w", *fast, "-o", str(folder / "root"),
                    str(folder / "root.cpp")], check=True, timeout=300)
    out = subprocess.run([str(folder / "root")], check=True, timeout=120, capture_output=True).stdout
    return [int(word) for word in out.split()] if main is MAIN else np.frombuffer(out, "f8").reshape(-1, 2).T


@pytest.mark.skipif(host.compiler() is None, reason="needs g++")
def test_a_root_equal_to_mu_but_for_rounding_does_not_stop_a_default_run(tmp_path):
    searches, stopped, really_below = _run(tmp_path, default_numerics=True)
    assert searches > 100000
    assert stopped == 0, f"{stopped} of {searches} searches stopped the forecast"
    assert really_below == 1, "a root that does lie below mu must still stop it"


@pytest.mark.skipif(host.compiler() is None, reason="needs g++")
def test_strict_numerics_keep_wrfs_comparison(tmp_path):
    assert _run(tmp_path, default_numerics=False)[2] == 1


@pytest.mark.skipif(host.compiler() is None, reason="needs g++")
def test_the_plume_top_of_a_default_run_is_wrfs_where_the_plume_takes_in_little_air(tmp_path):
    (tmp_path / "wrf").mkdir()
    taken, top = _run(tmp_path, default_numerics=True, main=TOP)
    _, wrf = _run(tmp_path / "wrf", default_numerics=False, main=TOP)
    assert np.isfinite(top).all(), f"{int((~np.isfinite(top)).sum())} plume tops are no number"
    assert (top <= 0).all() and (top >= -1).all()
    # below about 1e-6 WRF's own binary64 form has lost the digits this compares
    seen = (taken > 1e-5) & np.isfinite(wrf)
    assert seen.sum() > 100000
    off = np.abs(top - wrf)[seen]
    assert off.max() < 5e-3 and np.mean(off > 1e-4) < 1e-3, f"off by up to {off.max():.4f} of the layer"
