"""The fast gfs_v17 TEMPO reverse is the transpose of its tangent on the columns where it was not.

Breakage prevented: on the gfs_v17 door's own 240 km columns (x1.10242, GFS 2024-05-21 00Z, one TEMPO call of
1200 s), the fast TEMPO reverse of round 1 (engine 4f11a65a04) read output row q_qg +29,078.86 roundings, input
column q_qs +1,275.03 and z_interface -155.22 on the full set of 10,242 columns, so the whole-step check failed.
These 18 columns carried those gaps: a melting layer where graupel and rain reach the ground inside the step (3884),
melting that uses up the available ice (2392, 7381), Eulerian ice and snow fall over many sub-steps (2115, 9349, 5328,
345), rain remap floors (6700, 4366, 8119), stage-A cotangent sums (5381, 5380) and the default twin's illegal-address
columns (2734, 4261, 8652, 4290, 6395), and 4801 (the largest share of a surface frozen-fraction sum). The fixture
holds phase two's inputs and outputs exactly as the door passed them (tests/data/tempo_fast_ad_witness_240km.npz).

A second fixture holds three columns of the same call (tempo_fast_ad_witness_240km_contraction.npz). With the twin's
multiply-adds contracted, its tangent and its reverse rounded one remap differently: the tangent of graupel was 9 to 25 %
off on one level of 9834 and 6793, and rain number in 9644 was 5e-6 apart, 9.3 of the 11.5 roundings that failed the
whole-step check of 19 Dec 2026. Without contraction the largest of the three gaps is 4e-10.

The check (the fast twin, strict and fast numerics): one random direction
over everything (random, pair and squares forms), every output row and every input column, inside 4 float32
roundings, for two seeds. In fast numerics the 18 columns also need a second pass of the graupel remap with a longer
tape: that pass wrote to scratch memory already given back, and the reverse stopped with an illegal address.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

FIXTURES = [Path(__file__).parent / "data" / f"tempo_fast_ad_witness_240km{part}.npz" for part in ("", "_contraction")]

SCRIPT = r'''
import json, sys
import numpy as np
import cupy as cp
from gpuwm.ad.tempo_gfs.phase2 import TempoPhase2
U = 2.0 ** -23
SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
SURF = ("rain_precip", "ice_liquid_equiv_precip", "snow_liquid_equiv_precip", "graupel_liquid_equiv_precip",
        "frozen_fraction")
INS = ("theta", "pressure", "z_interface", "w_interface") + tuple("q_" + s for s in SPECIES)
OUTS = ("theta",) + tuple("q_" + s for s in SPECIES) + tuple("sfc_" + s for s in SURF)
z = np.load(sys.argv[1])
meta = json.loads(str(z["meta"]))
nz, ncol = z["theta"].shape
X = {k: cp.asarray(z[k]) for k in ("theta", "pressure", "z_interface", "w_interface")}
Q = {s: cp.asarray(z["q_" + s]) for s in SPECIES}
P = TempoPhase2(nz, meta["dt"], inner_seconds=0.0, mp_tend_lim=meta["mp_tend_lim"])
assert P.n_sub == meta["n_sub"], (P.n_sub, meta)
rec = P.forward(X["theta"], X["pressure"], X["z_interface"], X["w_interface"], dict(Q))
out = {"fast_twin": type(P.tw).__name__, "forward_words_differ": {}}
for k in ("theta",) + SPECIES:
    mine = rec["theta"] if k == "theta" else rec["species"][k]
    ref = cp.asarray(z["out_theta" if k == "theta" else "out_q_" + k])
    out["forward_words_differ"][k] = int(cp.sum(mine.view(cp.uint32) != ref.view(cp.uint32)))
def tl(v):
    o = P.tl(rec, v["theta"], v["pressure"], v["z_interface"], v["w_interface"], {k: v["q_" + k] for k in SPECIES})
    r = {"theta": o["theta"]}
    r.update({"q_" + k: o["species"][k] for k in SPECIES})
    r.update({"sfc_" + k: o["surface"][k] for k in SURF})
    return r
def ad(w):
    o = P.ad(rec, w["theta"], {k: w["q_" + k] for k in SPECIES}, {k: w["sfc_" + k] for k in SURF})
    r = {k: o[k] for k in ("theta", "pressure", "z_interface", "w_interface")}
    r.update({"q_" + k: o["species"][k] for k in SPECIES})
    return r
def inval(k):
    return X[k] if k in X else Q[k[2:]]
def dot(a, b, keys):
    return sum(float(cp.sum(a[k].astype(cp.float64) * b[k].astype(cp.float64))) for k in keys)
def absdot(a, b, keys):
    return sum(float(cp.sum(cp.abs(a[k].astype(cp.float64) * b[k].astype(cp.float64)))) for k in keys)
def gap(L, R, scale=None):
    s = max(abs(L), abs(R), 1e-300) if scale is None else max(scale, 1e-300)
    return (L - R) / s / U
for seed in (11, 12):
    rng = np.random.default_rng(seed)
    def rin(only=None):
        return {k: (cp.asarray(rng.standard_normal(inval(k).shape)) * (cp.abs(inval(k).astype(cp.float64))
                + 1e-30 * k.startswith("q_")) if only in (None, k) else cp.zeros(inval(k).shape)) for k in INS}
    def rout(only=None):
        return {k: (cp.asarray(rng.standard_normal((ncol,) if k.startswith("sfc_") else (nz, ncol)))
                if only in (None, k) else cp.zeros((ncol,) if k.startswith("sfc_") else (nz, ncol))) for k in OUTS}
    v, w = rin(), rout()
    tv, aw = tl(v), ad(w)
    L, R = dot(tv, w, OUTS), dot(v, aw, INS)
    tv64 = {k: tv[k].astype(cp.float64) for k in OUTS}
    atv = ad(tv64)
    Ls, Rs = dot(tv, tv64, OUTS), dot(v, atv, INS)
    r = {"random": gap(L, R), "pair": gap(L, R, max(absdot(tv, w, OUTS), absdot(v, aw, INS))),
         "squares": gap(Ls, Rs), "rows": {}, "columns": {}}
    tvin = {i: None for i in INS}; vin = {}
    for i in INS:
        vv = rin(only=i); vin[i] = vv; tvin[i] = tl(vv)
    vall = {i: vin[i][i] for i in INS}
    tvall = {o: sum(tvin[i][o] for i in INS) for o in OUTS}
    wout, awout = {}, {}
    for o in OUTS:
        ww = rout(only=o); wout[o] = ww; awout[o] = ad(ww)
        r["rows"][o] = gap(dot(tvall, ww, (o,)), dot(vall, awout[o], INS))
    wall = {o: wout[o][o] for o in OUTS}
    awall = {i: sum(awout[o][i] for o in OUTS) for i in INS}
    for i in INS:
        r["columns"][i] = gap(dot(tvin[i], wall, OUTS), dot(vin[i], awall, (i,)))
    out[str(seed)] = r
print("RESULT " + json.dumps(out))
'''


def _cuda():
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _cuda(), reason="needs a CUDA card")
@pytest.mark.parametrize("numerics", ("strict", "fast"))
@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda path: path.stem)
def test_fast_tempo_reverse_is_the_transpose_on_the_witness_columns(fixture, numerics):
    env = dict(os.environ, GPUWM_NUMERICS=numerics, GPUWM_HEX_NUMERICS=numerics, GPUWM_GFS_V17_ANALYTICAL_AD="1")
    p = subprocess.run([sys.executable, "-c", SCRIPT, str(fixture)], env=env, capture_output=True, text=True,
                       timeout=3600)
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert p.returncode == 0 and lines, p.stdout[-4000:] + p.stderr[-4000:]
    res = json.loads(lines[-1][len("RESULT "):])
    assert res["fast_twin"] == "Tempo325AnalyticalF32Twin"
    # The forward is not compared word for word with the door's: the fixture was recorded on an sm_89 card and its
    # last words move with the card's architecture. The tangent and the reverse both run on this card's own record.
    print("forward words that differ from the sm_89 record:", res["forward_words_differ"])
    over = []
    for seed in ("11", "12"):
        r = res[seed]
        for form in ("random", "pair", "squares"):
            if abs(r[form]) > 4:
                over.append(f"seed {seed} {form} {r[form]:+.2f}")
        for group in ("rows", "columns"):
            over += [f"seed {seed} {group[:-1]} {k} {x:+.2f}" for k, x in r[group].items() if abs(x) > 4]
    print(json.dumps(res))
    assert not over, "over 4 float32 roundings: " + "; ".join(over)


HEAT = r'''
import json, sys
import numpy as np
import cupy as cp
from gpuwm.ad.tempo_gfs.phase2 import TempoPhase2
SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
z = np.load(sys.argv[1])
nz = z["theta"].shape[0]
p, zi, w = (cp.asarray(z[k][:, :1]) for k in ("pressure", "z_interface", "w_interface"))
P = TempoPhase2(nz, 60.0, inner_seconds=0.0, mp_tend_lim=10.0)
warm = p > 70000.0
theta = (cp.where(warm, 276.15, 240.0) / P._exner(p)).astype(cp.float32)
q = {k: cp.zeros((nz, 1), cp.float32) for k in SPECIES}
q["qv"][:] = cp.where(warm, 4.0e-3, 1.0e-4)
q["qc"][:] = q["qs"][:] = cp.where(warm, 1.0e-3, 0.0)
mine = P.forward(theta, p, zi, w, dict(q))["theta"]
ref = P.forward_runtime(theta, p, zi, w, dict(q))["theta"]
print("RESULT " + json.dumps({"twin": type(P.tw).__name__, "closed": int(P.ctx["rain_snow_closed_flag"][0]),
                              "gap": float(cp.abs(mine - ref).max()), "change": float(cp.abs(ref - theta).max())}))
'''


@pytest.mark.skipif(not _cuda(), reason="needs a CUDA card")
def test_the_twin_warms_a_melting_layer_as_the_forecast_does():
    """Snow collects cloud water at 3 C: closed, that water gives its heat of fusion, in the twin as in the forecast."""
    env = dict(os.environ, GPUWM_NUMERICS="fast", GPUWM_HEX_NUMERICS="fast", GPUWM_GFS_V17_ANALYTICAL_AD="1")
    p = subprocess.run([sys.executable, "-c", HEAT, str(FIXTURES[0])], env=env, capture_output=True, text=True, timeout=3600)
    lines = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert p.returncode == 0 and lines, p.stdout[-4000:] + p.stderr[-4000:]
    res = json.loads(lines[-1][len("RESULT "):])
    print(res)
    assert res["twin"] == "Tempo325AnalyticalF32Twin" and res["closed"] == 2 and res["change"] > 0.05
    assert res["gap"] < 1.0e-3, res
