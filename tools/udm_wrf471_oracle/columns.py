#!/usr/bin/env python3
"""UDM columns on the card beside WRF's Fortran, word by word, for any udm_version.

usage: columns.py make COLUMNS.bin
       columns.py compare COLUMNS.bin REFERENCE.bin RECEIPT.json --version wrf_481

The columns are the NTU referee's (make_columns.py), eight regimes in eight variants, and the same again with their rain
thinned to between 1e-16 and 1e-14 kg/kg, where v4.8.1 and v4.8.0 part.  run_udm (build_columns.sh) writes the reference.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ntu_wrf461_oracle"))
VOLUME = "th q qc qr qi qs qg qh nn nc nr den pii p delz".split()
SURFACE = "rain rainncv snow snowncv graupel graupelncv hail hailncv sr".split()
STEPS, DT, CCN = 3, 18.0, 1.0e8


def make(path, nz=40):
    from make_columns import REGIMES, make_column
    rng = np.random.default_rng(11)
    cols = [make_column(regime, var, nz, rng) for regime in REGIMES for var in range(8)]
    thin = [dict(c) for c in cols]
    for c in thin:
        c["QR"] = np.where(c["QR"] > 0, 10.0 ** rng.uniform(-16, -14, nz), 0.0)
        c["NR"] = np.where(c["QR"] > 0, c["QR"] / 5.0e-10, 0.0)
    cols += thin
    stack = lambda name: np.stack([c[name] for c in cols], axis=1).astype("<f4")
    t = stack("TH") * stack("PII")
    den = stack("P") / (np.float32(287.0) * t * (1 + np.float32(0.61) * stack("QV")))
    names = dict(th="TH", q="QV", qc="QC", qr="QR", qi="QI", qs="QS", qg="QG", qh="QH", nc="NC", nr="NR", pii="PII", p="P", delz="DZ")
    # UDM's droplet and drop numbers are per cubic metre.
    fields = {k: stack(v) for k, v in names.items()} | {"den": den, "nn": np.full_like(den, CCN)}
    fields["nc"], fields["nr"] = fields["nc"] * den, fields["nr"] * den
    with open(path, "wb") as f:
        np.array([len(cols), nz, STEPS], "<i4").tofile(f)
        np.array([DT, CCN], "<f4").tofile(f)
        for name in VOLUME:
            fields[name].astype("<f4").tofile(f)
        np.array([c["XLAND"] for c in cols], "<f4").tofile(f)
        np.zeros(len(cols), "<f4").tofile(f)
    print(len(cols), "columns")


def compare(path, reference, receipt, version):
    import cupy as cp
    from gpuwm import numerics
    from gpuwm.core.udm import launch_driver, scalar_arguments
    with open(path, "rb") as f:
        ncol, nz, steps = (int(v) for v in np.fromfile(f, "<i4", 3))
        dt, ccn = (float(v) for v in np.fromfile(f, "<f4", 2))
        fields = {name: cp.asarray(np.fromfile(f, "<f4", nz * ncol).reshape(nz, 1, ncol)) for name in VOLUME}
        for name in ("xland", "xice"):
            fields[name] = cp.asarray(np.fromfile(f, "<f4", ncol).reshape(1, ncol))
    for name in SURFACE:
        fields[name] = cp.zeros((1, ncol), cp.float32)
    for name in ("re_cloud", "re_ice", "re_snow", "refl_10cm"):
        fields[name] = cp.zeros((nz, 1, ncol), cp.float32)
    words, at, rows = np.fromfile(reference, "<f4"), 0, {}
    for step in range(1, steps + 1):
        launch_driver(fields, scalar_arguments(dt, ccn), first=step == 1, radar=True, version=version)
        for name in VOLUME[:11] + ["refl_10cm"] + SURFACE:
            got = cp.asnumpy(fields[name])
            want = words[at:at + got.size].reshape(got.shape)
            at += got.size
            both = np.isfinite(got) & np.isfinite(want)
            rows[f"step{step}.{name}"] = dict(words=got.size, different=int((got.view("u4") != want.view("u4")).sum()),
                                             largest_gap=float(np.abs(got[both].astype("f8") - want[both]).max(initial=0)),
                                             largest_value=float(np.abs(want[both]).max(initial=0)))
    assert at == words.size
    result = dict(version=version, numerics=numerics.mode(), columns=ncol, words=sum(r["words"] for r in rows.values()),
                  different=sum(r["different"] for r in rows.values()), fields=rows)
    Path(receipt).write_text(json.dumps(result, indent=1) + "\n")
    print(version, result["numerics"], "words", result["words"], "different", result["different"], {k: r["different"] for k, r in rows.items() if r["different"]})
    return int(result["numerics"] == "strict" and result["different"] > 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=("make", "compare"))
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--version", default="wrf_481")
    args = ap.parse_args()
    sys.exit(make(args.paths[0]) if args.what == "make" else compare(*args.paths[:3], args.version))
