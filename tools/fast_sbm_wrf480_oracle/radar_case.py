"""Columns to and from WRF's own radar call (run_radar.F90), and how the ported operator is compared with it."""
from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np

FIELDS = ("dz8w", "rho", "p", "pii", "th", "th_old", "qv", "qv_old", "u", "v")
CLASSES = ("Drops", "Hail", "Freezing_D", "Graupel", "Plates", "Dendrites", "Snow", "Columns", "Total")
ROWS = ("zh", "zv", "zdr", "ldr", "kdp", "crs")


def run(folder, case, *, dt, step=2, dx=3000.0):
    """WRF's answer to ``case``: each FIELDS name [ncol, nz], w [ncol, nz + 1], xland [ncol], bins [ncol, nz, 142]."""
    folder = Path(folder)
    ncol, nz = case["th"].shape
    flat = lambda a: np.asarray(a, dtype="<f4").tobytes(order="F")
    with open(folder / "case.in", "wb") as out:
        out.write(np.array([ncol, nz, step], dtype="<i4").tobytes() + np.array([dt, dx, dx], dtype="<f4").tobytes())
        for name in ("xland", *FIELDS, "w", "bins"):
            out.write(flat(case[name]))
    done = subprocess.run(["./run_radar", "case.in", "case.out"], cwd=folder, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(done.stderr[-2000:])
    raw = np.fromfile(folder / "case.out", dtype="<f4")
    out, at = {}, 0
    for name, shape in (("th", (ncol, nz)), ("qi", (ncol, nz)), ("qs", (ncol, nz)), ("bins", (ncol, nz, 142)), ("radar", (ncol, nz, 54))):
        size = int(np.prod(shape))
        out[name] = raw[at:at + size].reshape(shape, order="F")
        at += size
    return out


def cells(case, answer):
    """The operator's inputs and WRF's rows, one column of each array a cell: bins [99, n], rho, temperature, radar [54, n].

    ``kept`` marks the cells whose bins are what WRF's operator read.  FAST_SBM works the radar rows out first and then,
    where the snow above bin 18 is under 1e-13 kg/kg, clears all 33 snow bins, the cloud ice of bins 1 to 18 with them
    (module_mp_fast_sbm.F:5291).
    """
    return {"bins": answer["bins"][..., :99].reshape(-1, 99).T, "rho": case["rho"].ravel(),
            "temperature": (answer["th"] * case["pii"]).ravel(), "radar": answer["radar"].reshape(-1, 54).T,
            "kept": ((answer["qs"] >= 1e-13) | (answer["qi"] == 0)).ravel()}


def wrf_rows(radar, name):
    at = 6 * CLASSES.index(name)
    return radar[at:at + 6]
