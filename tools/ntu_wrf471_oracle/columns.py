#!/usr/bin/env python3
"""NTU column batches on the card beside WRF's Fortran, word by word, for any ntu_version.

usage: columns.py BATCH_DIR REFERENCE_DIR RECEIPT.json --version wrf_481 [--quiet] [--batch A ...]

BATCH_DIR is make_columns.py's.  REFERENCE_DIR/NAME.bin is run_ntu's output of ntu_batch_NAME.bin, with NAME.bin.echo
(REFL_10CM and the effective radii) at v4.8.1.  Strict numerics must give WRF's words; a default run reports how far it is.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ntu_wrf461_oracle"))
from compare import INIT, OUT, S2  # noqa: E402
from run_gpu import ENGINE, MASS  # noqa: E402

SURFACE = ("rainnc", "rainncv", "snownc", "snowncv", "graupelnc", "graupelncv", "hailnc", "hailncv", "sr")
ECHO = ("REFL_10CM", "RE_CLOUD", "RE_ICE", "RE_SNOW")


def forecast(path, version, quiet=False):
    """Every output word of one batch: {name: array}, in the reference's order."""
    import cupy as cp
    from gpuwm.core import ntu
    with open(path, "rb") as f:
        _, ncol, nz, steps, ccnty, restart, _, _ = (int(v) for v in np.fromfile(f, "<i4", 8))
        dt = float(np.fromfile(f, "<f4", 1)[0])
        read = lambda levels: cp.asarray(np.fromfile(f, "<f4", levels * ncol).reshape(levels, 1, ncol))
        dev = {name: read(nz) for name in MASS} | {name: read(nz + 1) for name in ("W", "PHB", "PH")}
        rain, snow, graupel, hail, _ = (read(1)[0] for _ in range(5))
    ntu.launch_init(dev["PHB"], dev["PH"], dev["P"], cp.zeros_like(dev["P"]), dev["ALT"], dev["QV"],
                    [dev[name] for name in INIT], ccnty=ccnty, restart=bool(restart), version=version)
    fields = {ENGINE[name]: dev[name] for name in ENGINE} | {"w": dev["W"], "rho_dry": 1.0 / dev["ALT"]}
    zero = lambda: cp.zeros((1, ncol), cp.float32)
    surface = dict(zip(SURFACE, (rain, zero(), snow, zero(), graupel, zero(), hail, zero(), zero())))
    own = version == "wrf_481"
    echo = [cp.full((nz, 1, ncol), -999.0, cp.float32) for _ in ECHO] if own else [None] * 4
    out = {f"init.{name}": cp.asnumpy(dev[name]) for name in INIT}
    for step in range(1, steps + 1):
        ntu.launch(fields, surface, dt, ccnty=ccnty, version=version, refl=None if quiet else echo[0], radii=tuple(echo[1:]))
        out |= {f"step{step}.{name}": cp.asnumpy(dev[name]) for name in OUT}
        out |= {f"step{step}.{name}": cp.asnumpy(surface[key]) for name, key in zip(S2, SURFACE)}
        if own:
            out |= {f"step{step}.{name}": cp.asnumpy(a) for name, a in zip(ECHO, echo)}
    return out


def reference(path, names, like, version):
    main = np.fromfile(path, "<f4")
    echo = np.fromfile(str(path) + ".echo", "<f4") if version == "wrf_481" else None
    at = {id(main): 0, id(echo): 0}
    out = {}
    for name in names:
        source = echo if name.split(".")[1] in ECHO else main
        size = like[name].size
        out[name] = source[at[id(source)]:at[id(source)] + size].reshape(like[name].shape)
        at[id(source)] += size
    assert at[id(main)] == main.size
    return out


def compare(got, want):
    rows = {}
    for name, a in got.items():
        b = want[name]
        words = int((a.view(np.uint32) != b.view(np.uint32)).sum())
        both = np.isfinite(a) & np.isfinite(b)
        gap = np.abs(a[both].astype("f8") - b[both])
        rows[name] = dict(words=int(a.size), different=words, nonfinite_card=int((~np.isfinite(a)).sum()), nonfinite_wrf=int((~np.isfinite(b)).sum()),
                          largest_gap=float(gap.max(initial=0.0)), largest_value=float(np.abs(b[both]).max(initial=0.0)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("batches", type=Path)
    ap.add_argument("reference", type=Path)
    ap.add_argument("receipt", type=Path)
    ap.add_argument("--version", default="wrf_481")
    ap.add_argument("--quiet", action="store_true", help="a step without output")
    ap.add_argument("--batch", action="append")
    ap.add_argument("--save", type=Path, help="write the card's words here as .npz")
    args = ap.parse_args()
    from gpuwm import numerics
    meta = json.loads((args.batches / "ntu_batches.json").read_text())
    result = dict(version=args.version, numerics=numerics.mode(), quiet=args.quiet, batches={})
    for name in args.batch or list(meta):
        got = forecast(args.batches / f"ntu_batch_{name}.bin", args.version, args.quiet)
        want = reference(args.reference / f"{name}{'-quiet' if args.quiet else ''}.bin", list(got), got, args.version)
        rows = compare(got, want)
        result["batches"][name] = rows
        print(name, "words", sum(r["words"] for r in rows.values()), "different", sum(r["different"] for r in rows.values()),
              {k: (r["different"], r["largest_gap"]) for k, r in rows.items() if r["different"]} if numerics.mode() == "strict" else
              {k: r["largest_gap"] for k, r in rows.items() if k.split(".")[1] in ECHO}, flush=True)
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.save / f"{name}.npz", **{f"card.{k}": v for k, v in got.items()}, **{f"wrf.{k}": v for k, v in want.items()})
    result["words"] = sum(r["words"] for rows in result["batches"].values() for r in rows.values())
    result["different"] = sum(r["different"] for rows in result["batches"].values() for r in rows.values())
    args.receipt.write_text(json.dumps(result, indent=1) + "\n")
    return 1 if numerics.mode() == "strict" and result["different"] else 0


if __name__ == "__main__":
    sys.exit(main())
