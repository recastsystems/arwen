"""RCON's 381 MB table file is built from WRF's source, not asked of the user."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from gpuwm import rcon_tables, tables
from gpuwm.core import rcon
from gpuwm.table_assets import MissingTableAssets, TableAssetError


@pytest.fixture
def small_pin(tmp_path, monkeypatch):
    """The door's own path with a file small enough to write in a test."""
    data = np.arange(64, dtype=np.uint64).tobytes()
    monkeypatch.setenv("GPUWM_RCON_TABLE_ROOT", str(tmp_path / "rcon"))
    pin = (len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(rcon, "TABLE_BYTES", pin[0])
    monkeypatch.setattr(rcon, "TABLE_SHA256", pin[1])
    monkeypatch.setattr(rcon_tables, "RCON_TABLE_ASSET",
                        rcon_tables.TableAsset(rcon.TABLE_FILENAME, *pin))
    return data


def test_a_run_builds_the_missing_table(small_pin, monkeypatch):
    def build(work, log_path):
        work.mkdir()
        (work / rcon.TABLE_FILENAME).write_bytes(small_pin)
        return work / rcon.TABLE_FILENAME
    monkeypatch.setattr(rcon_tables, "why_not_here", lambda: None)
    monkeypatch.setattr(rcon_tables, "build_rcon_tables", build)
    report = tables._ensure_for_load({"mp_physics": 29})
    assert [item.path.name for item in report.present if item.scheme == "rcon"] == [rcon.TABLE_FILENAME]
    root = rcon.table_root()
    assert [path.name for path in root.iterdir() if path.suffix != ".lock"
            and not path.name.startswith(".gpuwm")] == [rcon.TABLE_FILENAME]
    # The builder installs by replacement. Mirror it so this same-length substitution
    # gets a new inode even on a filesystem that records both writes in one clock tick.
    other = root / "replacement"
    other.write_bytes(bytes(len(small_pin)))
    other.replace(root / rcon.TABLE_FILENAME)
    with pytest.raises(TableAssetError, match="other bytes"):
        rcon_tables.ensure_rcon_tables()
    assert (root / rcon.TABLE_FILENAME).read_bytes() == bytes(len(small_pin))


def test_a_machine_that_cannot_build_it_is_told_what_it_lacks(small_pin, monkeypatch):
    monkeypatch.setattr("gpuwm.thompson_density_tables.linux_build_gap",
                        lambda: "GNU Fortran (gfortran) and dpkg-deb")
    with pytest.raises(MissingTableAssets, match="this machine needs GNU Fortran") as refusal:
        tables.ensure({"mp_physics": 29})
    assert "gpuwm fetch-tables --schemes rcon" in str(refusal.value)


@pytest.fixture
def windows_with_wsl(monkeypatch):
    """WSL is installed with the build tools on its default distribution only."""
    import os
    import subprocess
    from types import SimpleNamespace
    from gpuwm import thompson_density_tables as builder

    monkeypatch.delenv("GPUWM_OFFLINE", raising=False)
    monkeypatch.delenv("GPUWM_THOMPSON_FORK_WSL_DISTRO", raising=False)
    monkeypatch.setattr(builder, "os", SimpleNamespace(name="nt", environ=os.environ))
    monkeypatch.setattr(builder, "shutil", SimpleNamespace(which=lambda name: name))

    def probe(cmd, **kwargs):
        assert cmd[0] == "wsl.exe"
        return subprocess.CompletedProcess(cmd, int("-d" in cmd))

    def convert(cmd, **kwargs):
        if "-d" in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return "/mnt/build/" + Path(cmd[-1]).name + "\n"

    monkeypatch.setattr(builder, "subprocess", SimpleNamespace(
        run=probe, check_output=convert, SubprocessError=subprocess.SubprocessError, DEVNULL=subprocess.DEVNULL))
    return builder


def test_rcon_build_uses_a_working_default_wsl_distribution(windows_with_wsl, tmp_path):
    command = windows_with_wsl.linux_build_command(tmp_path / "build.sh", tmp_path, 2, "RCON")
    assert command == ["wsl.exe", "--", "bash", "/mnt/build/build.sh", "/mnt/build/" + tmp_path.name, "2"]


def test_missing_selected_wsl_distribution_stops_before_fetch(small_pin, windows_with_wsl, monkeypatch):
    monkeypatch.setenv("GPUWM_THOMPSON_FORK_WSL_DISTRO", "absent")
    monkeypatch.setattr(rcon_tables, "ensure_rcon_tables", lambda: pytest.fail("started a build"))
    with pytest.raises(MissingTableAssets, match="absent") as refusal:
        tables.ensure({"mp_physics": 29})
    assert "gpuwm fetch-tables --schemes rcon" in str(refusal.value)
    assert "gfortran" in str(refusal.value)


def test_the_shares_join_into_one_stream(tmp_path):
    whole = np.random.default_rng(29).random(90)
    files = []
    for share in range(3):
        part = np.zeros_like(whole)
        part[:10] = whole[:10]                       # computed by every process
        part[10 + share::3] = whole[10 + share::3]   # one process's share
        files.append(tmp_path / str(share))
        part.tofile(files[-1])
    assert rcon_tables.join_shares(files).tobytes() == whole.tobytes()


def test_the_program_writes_the_tables_in_the_order_the_loader_reads():
    source = (Path(rcon_tables.__file__).parent
              / "data/rcon/table-build/generate_rcon_tables.F90").read_text(encoding="utf-8")
    written = [name.strip() for line in source.splitlines() if line.strip().startswith("write(71)")
               for name in line.split("write(71)")[1].split(",")]
    assert written == [name.lower() for name in sorted(rcon.table_schema())]
