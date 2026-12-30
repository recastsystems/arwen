# SPDX-License-Identifier: Apache-2.0
"""The generated binary64 TEMPO twin's build target by card class, and its record on one warp of real columns.

THE BREAKAGE (8 Dec 2026, RTX 4090, compute capability 8.9, NVRTC 13.4.92 and 13.5.79): the twin built for the
card's own sm_89 (or for sm_86) at ptxas -O1 or above stopped at its first record with cudaErrorIllegalAddress
(compute-sanitizer: an invalid __local__ write in adt::cloud_fallspeed through its pointer to the caller's
ktop_sedi) when one warp held columns that call the cloud fall speed and columns that do not.  The 16 columns of
``data/tempo_twin_divergent_warp_columns.npz`` (the 60 km hex init of GFS 2026-12-08 00Z, cells 31,360 to 31,960 in
steps of 40, 55 levels) fault together on such a card while each half of them runs alone.  The twin is built
for sm_80 there, which gives the same words where the own build runs.

THE BREAKAGE (28 Dec 2026, RTX 4090): the sm_80 build stopped in the same way, on those 16 columns and on the 18 of
``data/tempo_fast_ad_witness_240km.npz``.  The column now keeps the variables whose address it hands out in its work
struct (generate.CALLER_SLOTS).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import requires_gpu

DATA = Path(__file__).resolve().parent / "data"
COLUMNS = [DATA / "tempo_twin_divergent_warp_columns.npz", DATA / "tempo_fast_ad_witness_240km.npz"]


def test_ampere_and_ada_consumer_cards_build_the_twin_for_sm80():
    from gpuwm.ad.tempo_gfs.runtime import twin_build_arch
    for cap in ("86", "87", "89"):
        assert twin_build_arch(cap) == "80", cap
    for cap in ("70", "75", "80", "90", "100", "120"):
        assert twin_build_arch(cap) is None, cap


_CHILD = r"""
import sys
import numpy as np
import cupy as cp
try:
    from gpuwm.ad.tempo_gfs.phase2 import TempoPhase2, SPECIES
    d = np.load(sys.argv[1])
    q = "q_" if "q_qv" in d else ""
    p2 = TempoPhase2(d["theta"].shape[0], 1200.0 if q else 360.0)
except FileNotFoundError as e:          # TEMPO tables or the TEMPO init library not staged here
    print("SKIP", str(e).splitlines()[0])
    sys.exit(77)
c = lambda a: cp.asarray(np.ascontiguousarray(a))
for _ in range(4):
    o = p2.forward(c(d["theta"]), c(d["pressure"]), c(d["z_interface"]), c(d["w_interface"]),
                   {k: c(d[q + k]) for k in SPECIES})
    g = p2.ad(o, cp.ones(o["theta"].shape), {k: cp.zeros(o["theta"].shape) for k in SPECIES})
    cp.cuda.Stream.null.synchronize()
assert bool(cp.isfinite(g["theta"]).all())
print("OK", type(p2.tw).__name__, float(cp.abs(g["theta"]).sum()))
"""


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("columns", COLUMNS, ids=lambda path: path.stem)
def test_the_twin_records_one_warp_of_divergent_real_columns(columns):
    # its own process: a fault ends the CUDA context, and the rest of the session would inherit it
    env = dict(os.environ, GPUWM_WRF_EXACT="1")
    r = subprocess.run([sys.executable, "-c", _CHILD, str(columns)], env=env, capture_output=True, text=True,
                       timeout=3600)
    if r.returncode == 77:
        pytest.skip(r.stdout.strip())
    assert r.returncode == 0 and "OK TempoGfsTwin" in r.stdout, (r.stdout + r.stderr)[-2000:]
