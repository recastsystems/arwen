"""The gate of the built packages: an installed gpuwm and gpuwm-native must fit each other and draw maps, on Linux and on Windows.

    python -I tools/release/package_gate.py --out DIR

Run with the python of an environment that holds the built wheels and nothing else of the project.  No card and no network.
Red when gpuwm asks for another gpuwm-native than the one installed; when a program or library of the package's list is missing or
was built from an older checkout; when a library does not load or lacks a function the engine calls; when a program that is asked
for its contract line answers another; when a map, one with its own colour range or one from a CF file is not drawn.
THE BREAKAGE THIS PREVENTS: an engine released beside the native package of the version before it.  Its programs lacked what the
engine asks of them, so `gpuwm check` and `gpuwm run` refused every start and no map was drawn.
"""
from __future__ import annotations

import argparse
import datetime
import importlib
import importlib.metadata as metadata
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

#: The programs that are started and asked for their line, by the engine's own check of each.
CHECKS = {
    "rw_wrfbatch": "gpuwm.rustwx:probe_renderer", "rw_verify": "gpuwm.rustwx:probe_verification_binary",
    "rw_compare": "gpuwm.rustwx_lanes:probe_compare_bin", "rw_nowcast_frames": "gpuwm.rustwx_lanes:probe_nowcast_frames_bin",
    "rw_ensbatch": "gpuwm.rustwx_lanes:probe_ensemble_bin", "rw_obsgrid": "gpuwm.rustwx_lanes:probe_obsgrid_bin",
    "rw_fetch": "gpuwm.rustwx_fetch:probe_fetch_bin", "rw_static": "gpuwm.rustwx_static:probe_static_bin",
    "rw_nexrad": "gpuwm.obs.nexrad:probe_nexrad_bin", "rw_soundings": "gpuwm.soundings:probe",
    "rw_scoreboard": "gpuwm.scoreboard:probe",
}
#: Fewer programs asked than this: the table above no longer fits the package.
LEAST_ASKED = 6
#: A drawn map is larger than this many bytes.
LEAST_MAP = 20_000


class Gate:
    def __init__(self):
        self.reds = []

    def red(self, line):
        self.reds.append(line)
        print("RED ", line, flush=True)


def pair(gate) -> None:
    """The engine asks for exactly the native package that is installed; whether that one is new enough, its files say."""
    asked = [row for row in metadata.requires("gpuwm") or () if re.match(r"gpuwm(?:-|_)native\b", row)]
    pins = {found.group(1) for row in asked for found in [re.search(r"==\s*([0-9][^\s;,]*)", row)] if found}
    engine, native = metadata.version("gpuwm"), metadata.version("gpuwm-native")
    print(f"gpuwm {engine} asks for gpuwm-native {sorted(pins)}, installed {native}", flush=True)
    if pins != {native}:
        gate.red(f"gpuwm asks for gpuwm-native {sorted(pins)} and the installed one is {native}")


def package(gate) -> dict[str, Path]:
    """Every program and library of the list is there, was built from this release and has what the engine calls."""
    from gpuwm import bridge_assets, bridges, native_package
    from gpuwm.netcdf_bridge import reader_abi_problem

    state, platform, found = native_package.installed(), bridge_assets.host_platform(), {}
    if state is None or state.problem:
        gate.red(f"native package: {state.problem if state else 'not installed'}")
        return found
    for row in bridge_assets.wheel_artifacts():
        path = Path(state.directory) / bridge_assets.artifact_filename(row, platform)
        if not path.is_file():
            gate.red(f"{row.name}: {path.name} is not in the package")
            continue
        found[row.name] = path
        fits, why = bridges.bridge_abi_matches(row.name, path)
        if not fits:
            gate.red(f"{row.name}: {why}")
        for check in (bridge_assets.verify_contract_marker, bridges.checked_library):
            if check is bridges.checked_library and not (row.kind == "library" and row.name in bridge_assets.LIBRARY_ABI):
                continue
            try:
                check(row.name, path)
            except Exception as error:  # noqa: BLE001 - every reason a library cannot be used is one line of the gate
                gate.red(f"{row.name}: {str(error)[:300]}")
    why = reader_abi_problem(found["rw_netcdf"]) if "rw_netcdf" in found else None
    if why:
        gate.red(f"rw_netcdf: {why}")
    print(f"{len(found)} programs and libraries read", flush=True)
    return found


def programs(gate, found) -> None:
    """Each program is started and asked for its contract line."""
    answered = 0
    for name, where in CHECKS.items():
        if name not in found:
            continue
        module, function = where.split(":")
        try:
            fits, why = getattr(importlib.import_module(module), function)(found[name])
        except Exception as error:  # noqa: BLE001 - as above
            fits, why = False, f"{type(error).__name__}: {error}"
        answered += bool(fits)
        if not fits:
            gate.red(f"{name}: {str(why)[:400]}")
    print(f"{answered} programs started and asked for their line", flush=True)
    if answered < LEAST_ASKED:
        gate.red(f"only {answered} programs were asked: the table of this gate no longer fits the package")


def small_frame(path: Path) -> Path:
    """One history frame, 64 x 48 points at 3 km, written by the engine: a storm in the middle of a quiet field."""
    import numpy as np

    from gpuwm.io.wrfout import WrfoutWriter, wrf_global_attrs

    nz, ny, nx = 4, 48, 64
    grid = SimpleNamespace(truelat1=38.5, truelat2=39.5, stand_lon=-96.5, ref_lat=39.0, ref_lon=-96.5)
    start = datetime.datetime(2024, 5, 21, 18)
    attrs = wrf_global_attrs(grid, start, grid_id=1, parent_id=1, i_parent_start=1, j_parent_start=1, parent_grid_ratio=1, dt=18.0)
    y, x = np.mgrid[0:ny, 0:nx].astype(np.float32)
    storm = np.exp(-((x - nx / 2) ** 2 + (y - ny / 2) ** 2) / 90.0).astype(np.float32)
    flat = np.ones((ny, nx), np.float32)
    fields = {
        "T": np.zeros((nz, ny, nx), np.float32), "MU": 0 * flat, "REFL_10CM": np.stack([75 * storm - 15 - 3 * k for k in range(nz)]),
        "T2": 292 + 6 * x / nx - 5 * storm, "Q2": 0.008 + 0.004 * storm, "PSFC": 97000 * flat, "U10": 5 + 8 * storm, "V10": 3 * flat,
        "RAINC": 0 * flat, "RAINNC": 20 * storm, "XLAT": 38.3 + 0.027 * y, "XLONG": -97.6 + 0.035 * x, "HGT": 300 * flat,
        "SINALPHA": 0 * flat, "COSALPHA": flat,
    }
    with WrfoutWriter(path, nx=nx, ny=ny, nz=nz, dx=3000.0, dy=3000.0, global_attrs=attrs) as writer:
        writer.write_frame("2024-05-21_21:00:00", {name: np.ascontiguousarray(a, np.float32) for name, a in fields.items()})
    return path


def small_cf(path: Path) -> Path:
    """A CF file with one wind field."""
    import numpy as np

    from gpuwm.io import ncdata

    ny, nx = 60, 80
    with ncdata.Dataset(str(path), "w") as f:
        f.Conventions = "CF-1.8"
        for name, size in (("time", 1), ("latitude", ny), ("longitude", nx)):
            f.createDimension(name, size)
        rows = (("time", "hours since 2024-05-21 18:00:00", np.zeros(1)), ("latitude", "degrees_north", np.linspace(35, 41, ny)),
                ("longitude", "degrees_east", np.linspace(-100, -92, nx)))
        for name, units, values in rows:
            axis = f.createVariable(name, "f8", (name,))
            axis.units, axis.standard_name = units, name
            axis[:] = values
        wind = f.createVariable("ws10m", "f4", ("time", "latitude", "longitude"))
        wind.units, wind.standard_name = "m s-1", "wind_speed"
        y, x = np.mgrid[0:ny, 0:nx]
        wind[0] = (12 + 10 * np.sin(x / 9.0) * np.cos(y / 7.0)).astype(np.float32)
    return path


def maps(gate, out: Path, frame: Path, cf: Path) -> None:
    """A map of a frame, the same with a colour range of its own, and one of a CF file."""
    base = [str(frame), "--engine", "rust", "--products", "composite_reflectivity"]
    drawn = {}
    for name, options in {"map": base, "range": [*base, "--range", "composite_reflectivity=0:70:10"],
                          "cf": ["--cf", str(cf), "--variable", "ws10m"]}.items():
        target = out / name
        target.mkdir(exist_ok=True)
        said = subprocess.run([sys.executable, "-m", "gpuwm", "render", *options, "--out", str(target)], cwd=out, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=900)
        found = sorted(target.rglob("*.png"))
        size = sum(path.stat().st_size for path in found)
        print(f"{name}: exit {said.returncode}, {len(found)} maps, {size} bytes", flush=True)
        if said.returncode or not found or size < LEAST_MAP:
            gate.red(f"{name}: exit {said.returncode}, {len(found)} maps: {(said.stderr or said.stdout)[-600:]}")
        drawn[name] = found
    if drawn["map"] and drawn["range"] and drawn["map"][0].read_bytes() == drawn["range"][0].read_bytes():
        gate.red("--range: the map is the same as without it")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="a new folder for the files and maps of the gate")
    parser.add_argument("--frame", type=Path, help="a history frame of a real run, in place of the small one the gate writes")
    args = parser.parse_args(argv)
    os.environ.setdefault("GPUWM_NO_LOCAL_GPU", "1")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    import gpuwm

    gate = Gate()
    if "site-packages" not in Path(gpuwm.__file__).parts:
        gate.red(f"gpuwm is read from {Path(gpuwm.__file__).parent}, not from an installed wheel")
    pair(gate)
    programs(gate, package(gate))
    try:
        frame = args.frame.resolve() if args.frame else small_frame(out / "wrfout_d01_2024-05-21_21_00_00")
        cf = small_cf(out / "cf.nc")
    except Exception as error:  # noqa: BLE001 - the native writer is part of what is tried
        gate.red(f"no file could be written: {type(error).__name__}: {str(error)[:400]}")
    else:
        maps(gate, out, frame, cf)
    print(f"PACKAGE-GATE {'RED' if gate.reds else 'GREEN'} {len(gate.reds)}", flush=True)
    return bool(gate.reds)


if __name__ == "__main__":
    raise SystemExit(main())
