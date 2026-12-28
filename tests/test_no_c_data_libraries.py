"""No C data library in a run, and none in the package but where a user names it.

The owner's rule of 27 December 2026: a plain run reads and writes its files in Rust or on the card.  Three checks:

* the package imports a C data library in the places of :data:`ALLOWED` and nowhere else;
* everything a preparation, a forecast, a downscale and the maps import comes up with those libraries impossible to
  import, and so does the library that reads and writes the files;
* the Rust programs and libraries that ship are linked against none of them.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import gpuwm
from gpuwm.io import nc_writer_bridge

PACKAGE = Path(gpuwm.__file__).resolve().parent
REPO = PACKAGE.parent

#: Python packages that wrap a C or C++ data library (netCDF, HDF5, eccodes, PROJ, GDAL, GEOS and their kin).
C_DATA = {"netCDF4", "h5py", "h5netcdf", "pyhdf", "eccodes", "gribapi", "cfgrib", "pygrib", "xarray", "pyproj",
          "rasterio", "osgeo", "fiona", "tables", "zarr", "numcodecs", "cartopy", "shapely", "ncepbufr"}

#: file -> why it may.  A new line here is a decision, not a formality.
ALLOWED = {
    "gpuwm/io/netcdf_serialization.py": "the old netCDF4 writers, by name only (GPUWM_WRFOUT_WRITER=python and its two "
                                        "siblings)",
    "gpuwm/static/highres.py": "the old geography bodies, by name only (GPUWM_STATIC_PYTHON=1)",
    "gpuwm/static/highres_fetch.py": "the old geography bodies, by name only (GPUWM_STATIC_PYTHON=1)",
    "mpas_cycle_bridge/anchor_codec.py": "the anchors of the MPAS cycle, read by a worker that may not import gpuwm: NumPy "
                                         "archives, and netCDF4 where the installation has it",
    "gpuwm/earth2_diagnose_runner.py": "run by the Earth2Studio interpreter, whose data API is xarray",
    "gpuwm/earth2_diagnostic_runner.py": "run by the Earth2Studio interpreter, whose data API is xarray",
}

#: The old writers: module -> the variable that names them.
OLD_WRITERS = {
    "gpuwm/io/wrfout.py": "GPUWM_WRFOUT_WRITER",
    "gpuwm/obs/grid_product.py": "GPUWM_OBS_GRID_WRITER",
    "gpuwm/wrf_direct.py": "GPUWM_WRFINPUT_WRITER",
}


def _imports(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8", errors="replace"))):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
        elif (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str)
              and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("import_module", "__import__")):
            found.add(node.args[0].value.split(".")[0])
    return found & C_DATA


def _package_files():
    for top in (PACKAGE, REPO / "mpas_cycle_bridge"):
        yield from sorted(top.rglob("*.py"))


def test_the_package_imports_a_c_data_library_only_where_it_is_allowed():
    found = {path.relative_to(REPO).as_posix(): sorted(hits) for path in _package_files() if (hits := _imports(path))}
    assert {k: v for k, v in found.items() if k not in ALLOWED} == {}
    assert sorted(ALLOWED) == sorted(found), "an entry of ALLOWED no longer imports one: take it out"


_BLOCK = '''
import sys
import tomllib
class No:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in %r:
            raise ImportError("no C data library in a run: " + name)
sys.meta_path.insert(0, No())
''' % (sorted(C_DATA),)

_RUN_PATH = _BLOCK + '''
import json, os
import numpy as np
import gpuwm.runplan, gpuwm.regional_preparation, gpuwm.experiment, gpuwm.go_cli, gpuwm.stage_reuse
import gpuwm.core.preflight, gpuwm.wrf_direct, gpuwm.downscale, gpuwm.moving_downscale, gpuwm.offline_child
import gpuwm.offline_child_run, gpuwm.io.wrfout, gpuwm.io.restart, gpuwm.core.rrtmgp, gpuwm.gfs_direct
import gpuwm.era5_direct, gpuwm.mapped_direct, gpuwm.native_domain_artifacts, gpuwm.native_hierarchy, gpuwm.render
import gpuwm.soundings, gpuwm.simulated_radar, gpuwm.static.highres, gpuwm.static.highres_fetch
import gpuwm.ingest.preflight, gpuwm.ingest.lake_state, gpuwm.ingest.snow_analysis, gpuwm.ingest.land_state
from gpuwm import cli
cli.build_parser()
from gpuwm.io import ncdata
path = sys.argv[1]
with ncdata.Dataset(path, "w") as ds:
    ds.createDimension("x", 3); ds.createVariable("v", "f4", ("x",))[:] = [1, 2, 3]
with ncdata.Dataset(path) as ds:
    assert ds["v"][:].tolist() == [1, 2, 3]
from gpuwm.io import npfiles
npfiles.savez(path + ".npz", a=np.arange(3))
assert npfiles.load(path + ".npz")["a"].tolist() == [0, 1, 2]
maps = open("/proc/self/maps").read() if os.path.exists("/proc/self/maps") else ""
print(json.dumps(sorted({line.split()[-1] for line in maps.splitlines() if ".so" in line})))
'''

#: Shared libraries that would show one of them in a process, whatever loaded it.
C_LIBRARY_FILE = re.compile(r"lib(netcdf|hdf5|hdf5_hl|eccodes|grib_api|proj|gdal|geos|geos_c|udunits2|jasper|openjp2|"
                            r"aec|sz|df|mfhdf|blosc)[-_.0-9a-f]*\\.so", re.IGNORECASE)


def test_a_run_comes_up_without_them(tmp_path):
    if nc_writer_bridge.unavailable_reason() is not None:
        pytest.skip(nc_writer_bridge.unavailable_reason())
    child = subprocess.run([sys.executable, "-c", _RUN_PATH, str(tmp_path / "f.nc")], capture_output=True, text=True,
                           timeout=600, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)})
    assert child.returncode == 0, child.stderr[-4000:]
    mapped = json.loads(child.stdout.strip().splitlines()[-1])
    assert [m for m in mapped if C_LIBRARY_FILE.search(os.path.basename(m))] == []


#: Words that are inside a program only when the C library is linked into it (a mapped-library list does not show it).
LINKED = (b"H5Dopen2", b"H5FD_sec2_init", b"nc_inq_libvers", b"NetCDF: Unknown file format", b"grib_handle_new",
          b"codes_handle_new", b"proj_create_crs_to_crs", b"GDALOpen", b"GEOSversion")


#: What prepares river routing and NextGen catchments carries PROJ, built with it (tools/hydro_proj), for grids given in any
#: map projection.  No forecast, child, resumed run or map starts one of them.
RIVER_PREPARATION = {"rw_hydro_world", "rw_hydro_init", "rw_hydrofabric", "libnextgen_hydrofabric"}


def _shipped_programs():
    from gpuwm import bridges

    out = {}
    for name in sorted(getattr(bridges, "BRIDGE_ABI_MARKERS", {})):
        try:
            path = bridges.resolve_bridge(name) if hasattr(bridges, "resolve_bridge") else None
        except Exception:  # noqa: BLE001 -- not built here
            path = None
        if path:
            out[name] = Path(path)
    library = nc_writer_bridge.resolve_ncwrite_bridge()
    if library is not None:
        out["netcdf_writer"] = Path(library)
    for path in list(out.values()):
        for neighbour in path.parent.iterdir():
            if neighbour.is_file() and neighbour.suffix in ("", ".so", ".dll", ".exe") and os.access(neighbour, os.X_OK):
                out.setdefault(neighbour.name, neighbour)
    return out


def test_no_shipped_program_has_one_inside():
    programs = _shipped_programs()
    if not programs:
        pytest.skip("no Rust program is built here")
    inside = {}
    for name, path in programs.items():
        raw = path.read_bytes()
        hits = [word.decode() for word in LINKED if word in raw
                and not (word == b"proj_create_crs_to_crs" and Path(name).stem in RIVER_PREPARATION)]
        if hits:
            inside[name] = hits
    assert inside == {}


@pytest.mark.parametrize("module,variable", sorted(OLD_WRITERS.items()))
def test_an_old_writer_is_reached_by_name_only(module, variable, monkeypatch):
    import importlib

    monkeypatch.delenv(variable, raising=False)
    loaded = importlib.import_module(module[:-3].replace("/", "."))
    resolvers = [value for key, value in vars(loaded).items()
                 if key.startswith("resolve_") and key.endswith("_engine") and value.__module__ == loaded.__name__]
    assert resolvers and all(resolve() == "rust" for resolve in resolvers)
    monkeypatch.setenv(variable, "python")
    assert all(resolve() == "python" for resolve in resolvers)


def _python_file_readers():
    """NumPy's own file calls in the package: Python code moving field data between a file and memory."""
    names, out = {"load", "savez", "savez_compressed", "save", "fromfile", "loadtxt", "genfromtxt"}, {}
    for path in sorted((REPO / "gpuwm").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in names \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in ("np", "numpy"):
                out.setdefault(path.relative_to(REPO).as_posix(), []).append(node.func.attr)
    return out


#: Files of a few numbers that a person writes or reads: not field data.
SMALL_TEXT_FILES = {"gpuwm/core/ruc.py": "WRF's saturation table tbq.csv, a text file of the package"}
#: Sources whose bytes a sealed word proof names (tests/data/assembled_legacy_proofs): they read that proof's fixtures.
SEALED_PROOFS = {f"gpuwm/verify/smallstep_{name}oracle.py" for name in ("", "horizontal_", "bookkeeping_")}


def test_no_module_reads_or_writes_array_files_in_python():
    found = _python_file_readers()
    assert set(found) - SMALL_TEXT_FILES.keys() == SEALED_PROOFS


def test_a_missing_geography_library_stops_and_says_so(monkeypatch):
    from gpuwm.static import rust_bridge

    monkeypatch.delenv(rust_bridge.STATIC_PYTHON_ENV, raising=False)
    monkeypatch.setattr(rust_bridge, "unavailable_reason", lambda: "no library here")
    with pytest.raises(RuntimeError, match="Rust static-fields library.*no library here"):
        rust_bridge.route("terrain")
    monkeypatch.setenv(rust_bridge.STATIC_PYTHON_ENV, "1")
    assert rust_bridge.route("terrain") is None


@pytest.mark.parametrize("command", [
    ["--help"], ["fetch-bridges", "--help"], ["fetch-geog", "--help"], ["doctor", "--help"],
    ["go", "--help"], ["prep", "--help"], ["downscale", "--help"]])
def test_the_command_line_comes_up_without_the_library(command, tmp_path):
    """The commands that name and fetch a missing library must not need it."""
    environment = {**os.environ, "GPUWM_NCWRITE_BRIDGE": str(tmp_path / "missing.so"),
                   "GPUWM_PREPROCESS_CPU_BRIDGE": str(tmp_path / "missing-too.so")}
    done = subprocess.run([sys.executable, "-m", "gpuwm.cli", *command], env=environment, cwd=REPO,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "usage" in done.stdout.lower()


def test_the_doctor_names_a_missing_library(tmp_path):
    environment = {**os.environ, "GPUWM_NCWRITE_BRIDGE": str(tmp_path / "missing.so")}
    done = subprocess.run([sys.executable, "-m", "gpuwm.cli", "doctor"], env=environment, cwd=REPO,
                          capture_output=True, text=True, timeout=600)
    assert "Traceback" not in done.stderr, done.stderr[-2000:]
    assert "MISSING NetCDF writer" in done.stdout, done.stdout


def test_the_stated_size_of_a_part_is_the_block_tables():
    from gpuwm import geog_area, geog_assets
    seen = 0
    for archive in geog_assets.GEOG_ARCHIVES:
        for part, download, unpacked in archive.part_bytes:
            tiles = geog_area.table(archive.filename)
            names = geog_assets._child_members(archive, part)
            assert download == geog_area.download_bytes(tiles, names)
            assert unpacked == sum(tiles.members[name][1] for name in names)
            seen += 1
        assert {tuple(row[1]) for row in archive.children_for} == {row[0] for row in archive.part_bytes}
    assert seen


#: Crates that compile or bind a C data or compression library.
C_CRATES = {"netcdf-sys", "hdf5-sys", "hdf5-metno-sys", "eccodes-sys", "proj-sys", "gdal-sys", "geos-sys", "bzip2-sys",
            "libz-sys", "libz-ng-sys", "zstd-sys", "lz4-sys", "libdeflate-sys", "blosc-src", "lzma-sys", "libaec-sys",
            "snappy_src", "openssl-sys"}
#: Crates of this project that build a C library themselves (tools/hydro_proj: PROJ and SQLite, from their archives).
OWN_C_CRATES = {"hydro-proj"}
#: What is left of them, by workspace.  No line may be added; a line whose crate is gone fails and is deleted.
C_CRATES_LEFT = {
    "tools/rustwx": {"zstd-sys": "the outside witness of rw-zstd's tests; no program links it"},
    "tools/rw_icechunk": {"zstd-sys": "icechunk (cloud stores named by the user)"},
    # The hydrology tools read a parent grid in any reference system the user's file names; no weather run starts them.
    "tools/hydro_world": {"hydro-proj": "the reference system of the user's parent grid"},
    "tools/hydro_world_init": {"hydro-proj": "through hydro_world"},
    "tools/hydro_world_params": {"hydro-proj": "through hydro_world"},
    "tools/hydro_world_calibration": {"hydro-proj": "through hydro_world"},
    "tools/nextgen_verify": {"hydro-proj": "through hydro_world"},
    "tools/nextgen_hydrofabric": {"hydro-proj": "the reference system of the user's hydrofabric"},
}


def test_no_workspace_compiles_a_c_data_library_beyond_those_named():
    found = {}
    for lock in sorted((REPO / "tools").rglob("Cargo.lock")):
        inside = lock.relative_to(REPO).parts
        if "vendor" in inside or "target" in inside:
            continue
        packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
        # A path dependency has no source: crates/bzip2-sys, libdeflate-sys, blosc-src, zstd and libz-sys are this project's
        # stand-ins, in Rust.
        names = {package["name"] for package in packages if "source" in package} & C_CRATES
        names |= {package["name"] for package in packages} & OWN_C_CRATES
        if names:
            found[lock.parent.relative_to(REPO).as_posix()] = names
    assert found == {place: set(left) for place, left in C_CRATES_LEFT.items()}


def test_import_and_a_grid_need_no_program(tmp_path):
    """Importing a module reads no table, and a grid is described, with none of our libraries on the machine.

    The import sweep that gates a release runs from a plain checkout, before anything is built.
    """
    nowhere = str(tmp_path / "none")
    script = "\n".join((
        "import gpuwm.core.thompson_aerosol, gpuwm.da.moments, gpuwm.ingest.closure_device, gpuwm.verify.thompson_entry",
        "from gpuwm.core import thompson_aerosol_contract as contract",
        "from gpuwm.static.lambert import LambertGrid",
        "assert 'T_NC' not in vars(contract)",
        "LambertGrid(39.5, -84.0, 38.0, 41.0, -84.0, 9000.0, 9000.0, 52, 45).ij_to_latlon(3.0, 4.0)",
        "try:",
        "    contract.T_NC",
        "except Exception as error:",
        "    assert 'GPUWM_NCWRITE_BRIDGE' in str(error) or 'NetCDF' in str(error), error",
        "else:",
        "    raise AssertionError('the table was read without the library')",
    ))
    environment = {**os.environ, "GPUWM_NCWRITE_BRIDGE": nowhere, "GPUWM_CPU_PREPROCESS_BRIDGE": nowhere,
                   "GPUWM_STATIC_BRIDGE": nowhere, "PYTHONPATH": str(REPO)}
    done = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
