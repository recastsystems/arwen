"""The gate that keeps an engine and a native package of another version apart (tools/release/package_gate.py)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("package_gate", ROOT / "tools/release/package_gate.py")
package_gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(package_gate)


def _versions(monkeypatch, asked, engine, native):
    monkeypatch.setattr(package_gate.metadata, "requires", lambda name: [f'gpuwm-native=={asked}; extra == "all"', "numpy"])
    monkeypatch.setattr(package_gate.metadata, "version", {"gpuwm": engine, "gpuwm-native": native}.__getitem__)


def test_the_engine_asks_for_the_package_that_is_installed(monkeypatch):
    gate = package_gate.Gate()
    _versions(monkeypatch, "3.1.4", "3.1.4", "3.1.4")
    package_gate.pair(gate)
    assert not gate.reds
    _versions(monkeypatch, "3.1.4", "3.1.4", "3.1.2")
    package_gate.pair(gate)
    assert len(gate.reds) == 1 and "3.1.2" in gate.reds[0]


def test_a_program_missing_and_one_from_an_older_release_are_named(monkeypatch, tmp_path):
    from gpuwm import bridge_assets, bridges, native_package, netcdf_bridge

    platform = bridge_assets.host_platform()
    rows = {row.name: row for row in bridge_assets.wheel_artifacts()}
    for row in rows.values():
        if row.name != "rw_verify":
            (tmp_path / bridge_assets.artifact_filename(row, platform)).write_bytes(b"built before this release")
    monkeypatch.setattr(native_package, "installed", lambda: SimpleNamespace(problem=None, directory=str(tmp_path)))
    monkeypatch.setattr(netcdf_bridge, "reader_abi_problem", lambda path: "lacks reader capability dump_window_v1")
    gate = package_gate.Gate()
    found = package_gate.package(gate)
    said = "\n".join(gate.reds)
    assert "rw_verify" not in found and "rw_verify: " in said and "is not in the package" in said
    assert "rw_netcdf: lacks reader capability" in said
    for name in ("rw_cu99_launch", "netcdf_writer"):    # one with a contract line, one that is loaded and asked
        assert name in bridges.BRIDGE_ABI_MARKERS or name in bridge_assets.LIBRARY_ABI
        assert f"{name}: " in said


def test_too_few_programs_asked_is_red(monkeypatch):
    gate = package_gate.Gate()
    package_gate.programs(gate, {})
    assert "no longer fits the package" in gate.reds[0]


def test_every_check_of_the_table_exists():
    import importlib

    from gpuwm import bridge_assets

    names = {row.name for row in bridge_assets.wheel_artifacts()}
    assert len(names & set(package_gate.CHECKS)) >= package_gate.LEAST_ASKED
    for where in package_gate.CHECKS.values():
        module, function = where.split(":")
        assert callable(getattr(importlib.import_module(module), function))


def test_the_gate_writes_its_own_files(tmp_path):
    from gpuwm.io import ncdata

    try:
        frame = package_gate.small_frame(tmp_path / "wrfout_d01_2024-05-21_21_00_00")
    except (RuntimeError, OSError) as error:
        pytest.skip(f"the native writer is not here: {error}")
    cf = package_gate.small_cf(tmp_path / "cf.nc")
    with ncdata.Dataset(str(frame)) as f:
        assert float(f.variables["REFL_10CM"][0].max()) > 50
    with ncdata.Dataset(str(cf)) as f:
        assert f.variables["ws10m"].shape == (1, 60, 80)


def test_the_release_runs_the_gate_on_both_systems():
    smoke = (ROOT / "tools/promote_prepared_release.py").read_text(encoding="utf-8").split("def smoke(", 1)[1].split("\ndef ", 1)[0]
    assert "tools/release/package_gate.py" in smoke
    steps = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    qualify = steps.split("\n  qualify:", 1)[1].split("\n  assets:", 1)[0]
    assert "linux-x86_64" in qualify and "win-x86_64" in qualify and "promote_prepared_release.py smoke" in qualify
