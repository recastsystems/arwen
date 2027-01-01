"""The gate that installs the wheels of a release as a user does (tools/release/clean_install_gate.py)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("fcntl", reason="the gate installs a release on Linux")
ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("clean_install_gate", ROOT / "tools/release/clean_install_gate.py")
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def test_nothing_of_our_shell_reaches_the_new_installation(tmp_path):
    """THE BREAKAGE: GPUWM_RW_NETCDF gave every proof a newer reader than the one that was installed."""
    mine = {"GPUWM_RW_NETCDF": "/built/here", "GPUWM_NUMERICS": "strict", "ARWEN_PLUS": "0", "PYTHONPATH": "/tree", "LD_LIBRARY_PATH": "/x",
            "HOME": "/mine", "PATH": "/tree/bin", "CUDA_VISIBLE_DEVICES": "1", "LANG": "C.UTF-8"}
    env = gate.clean(mine, tmp_path / "home", tmp_path / "env/bin")
    assert env.pop("PATH").split(":") == [str(tmp_path / "env/bin"), "/usr/local/bin", "/usr/bin", "/bin"]
    assert env == {"HOME": str(tmp_path / "home"), "CUDA_VISIBLE_DEVICES": "1", "LANG": "C.UTF-8"}
    assert "bridges" not in gate.ASSETS


def test_every_package_of_the_release_comes_from_the_folder_once(tmp_path):
    for name in gate.PACKAGES:
        (tmp_path / f"{name}-3.1.4-py3-none-any.whl").touch()
    assert len(gate.wheels(tmp_path)) == 4
    (tmp_path / "gpuwm_native-3.1.2-py3-none-any.whl").touch()
    with pytest.raises(SystemExit, match="2 wheels of gpuwm_native"):
        gate.wheels(tmp_path)


def test_a_domain_that_stops_early_is_named(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text("[experiment]\nstart_time = 2025-07-29T18:00:00\nrun_seconds = 3600.0\n[[domain]]\nnx = 9\n[[domain]]\nnx = 9\n")
    (tmp_path / "run").mkdir()
    for name in ("wrfout_d01_2025-07-29_18_00_00", "wrfout_d01_2025-07-29_19_00_00", "wrfout_d02_2025-07-29_18_00_00"):
        (tmp_path / "run" / name).touch()
    assert gate.last_frames(config, tmp_path / "run") == ["d02 ends at 20250729180000, not 20250729190000"]


def test_the_five_settings():
    assert [name for name, *_ in gate.SETTINGS] == ["default", "thompson", "nssl", "nest", "tiles"]
