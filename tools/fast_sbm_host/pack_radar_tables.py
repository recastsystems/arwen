"""Pack the scattering amplitudes WRF's Fast SBM radar operator can read (sbm_diagnostics = 1).

    python -m tools.fast_sbm_host.pack_radar_tables SBM_scatter_amplit.tgz

NCAR's archive holds 15,514 files; the call in module_mp_fast_sbm.F can reach 153 of them (PROVENANCE.md, "The radar
operator's scattering amplitudes").  Each becomes one temperature row of ``radar-tables.npz``: 33 bins of 8 numbers, in
the order of a file's line, read as Fortran reads 9E13.5 into REAL*8.
"""
from pathlib import Path
import hashlib
import json
import sys
import tarfile

import numpy as np

from .host import REPO_ROOT

DATA = REPO_ROOT / "gpuwm/data/fast_sbm"
URL = "https://www2.mmm.ucar.edu/wrf/src/wrf_files/SBM_scatter_amplit.tgz"
ARCHIVE_SHA256 = "fb745aa23ec9fc3cdd815692b37cfc1e554051bd6cf69d9da01026e2bc8848ab"
FOLDER = "scattering_tables_2layer_high_quad_1dT_1%fw_110"
BINS = 33
#: class -> (file name, warmest table temperature, water percentage of the files WRF's call reaches)
CLASSES = {"drops": ("RAIN", 40, 100), "snow": ("SNOW", 10, 0), "hail": ("HAIL", 40, 1)}


def member(cls, celsius):
    name, _, water = CLASSES[cls]
    return f"{FOLDER}/{name}_{celsius:+03d}C_{water:03d}fvw.sct"


def amplitudes(text):
    """The 8 amplitudes of the first 33 bins of one file (two header lines, then 9E13.5)."""
    rows = [[float(line[i:i + 13]) for i in range(0, 117, 13)] for line in text.splitlines()[2:2 + BINS]]
    return np.array(rows, dtype=np.float64)[:, 1:]


def pack(archive, out=DATA):
    archive, out = Path(archive), Path(out)
    found = hashlib.sha256(archive.read_bytes()).hexdigest()
    if found != ARCHIVE_SHA256:
        raise SystemExit(f"{archive}: SHA-256 {found} is not the archive's {ARCHIVE_SHA256}")
    sources = {}
    arrays = {}
    with tarfile.open(archive) as tar:
        for cls, (_, warmest, _) in CLASSES.items():
            rows = []
            for celsius in range(-20, warmest + 1):
                name = member(cls, celsius)
                raw = tar.extractfile(name).read()
                sources[name] = hashlib.sha256(raw).hexdigest()
                rows.append(amplitudes(raw.decode("ascii")))
            arrays[cls] = np.stack(rows)
    mass = (DATA / "SBM_input_33/BLKD_SDC.dat").read_text().splitlines()[:BINS]
    arrays["bin_mass"] = np.array([float(line.split()[0].replace("D", "E")) for line in mass])
    path = out / "radar-tables.npz"
    np.savez_compressed(path, **arrays)
    receipt = {"url": URL, "archive_sha256": ARCHIVE_SHA256, "source_files": sources,
               "outputs": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}}
    (out / "radar-manifest.json").write_text(json.dumps(receipt, indent=1) + "\n", newline="\n")


if __name__ == "__main__":
    pack(sys.argv[1])
