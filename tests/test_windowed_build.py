"""An optional compiler image is a wheel input only. The source build remains usable."""
import base64
import csv
import hashlib
import io
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[1]
NAME = "windowed-" + "a" * 64 + ".json.xz"
MEMBER = "gpuwm/kernel-packs/" + NAME


def test_wheel_limit_is_strict(monkeypatch):
    import setuptools

    monkeypatch.setattr(setuptools, "setup", lambda **kw: None)
    module = runpy.run_path(str(ROOT / "setup.py"))
    check = module["_check_wheel_size"]
    wheel = SimpleNamespace(name="candidate.whl")
    wheel.stat = lambda: SimpleNamespace(st_size=99_999_999)
    check(wheel)
    wheel.stat = lambda: SimpleNamespace(st_size=100_000_000)
    with pytest.raises(SystemExit, match="100000000"):
        check(wheel)


def test_reject_bad_selections_before_touching_staged_files(monkeypatch, tmp_path):
    import setuptools

    monkeypatch.setattr(setuptools, "setup", lambda **kw: None)
    stage = runpy.run_path(str(ROOT / "setup.py"))["_stage_windowed_pack"]
    wheel = tmp_path / "build"
    staged = wheel / MEMBER
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"stale")
    good = tmp_path / NAME
    good.write_bytes(b"image")
    duplicate = tmp_path / "other" / NAME
    duplicate.parent.mkdir()
    duplicate.write_bytes(b"other")
    bad = tmp_path / "windowed-short.json.xz"
    bad.touch()
    for entry, message in [(duplicate, "Duplicate"), (bad, "Invalid"), ("", "Invalid"),
                           (tmp_path / "missing" / NAME, "Invalid")]:
        value = os.pathsep.join((str(good), str(entry)))
        monkeypatch.setenv("GPUWM_WINDOWED_PACK", value)
        with pytest.raises(SystemExit, match=message):
            stage(wheel)
        assert staged.read_bytes() == b"stale"
    monkeypatch.setenv("GPUWM_WINDOWED_PACK", str(staged))
    with pytest.raises(SystemExit, match="outside wheel staging"):
        stage(wheel)
    monkeypatch.delenv("GPUWM_WINDOWED_PACK")
    stage(wheel)
    assert not staged.exists()


@pytest.mark.parametrize("multiple", [False, True])
def test_only_wheel_takes_the_supplied_files(tmp_path, multiple):
    # Exercise the real sdist and wheel commands with a tiny independent project.
    source = tmp_path / "src"
    (source / "gpuwm").mkdir(parents=True)
    for name in ("setup.py", "gpuwm/own_folders.py", "gpuwm/native_forwarders.py",
                 "gpuwm/data_assets.py"):
        shutil.copyfile(ROOT / name, source / name)
    (source / "gpuwm/__init__.py").touch()
    (source / "pyproject.toml").write_text(
        '[project]\nname="gpuwm"\nversion="1.0"\n[tool.setuptools]\npackages=["gpuwm"]\n')
    pack = tmp_path / NAME
    pack.write_bytes(b"opaque windowed archive")
    packs = [pack]
    if multiple:
        second = tmp_path / ("windowed-" + "b" * 64 + ".json.xz")
        second.write_bytes(b"archive for another compiler")
        packs.append(second)
    # Even an explicit source manifest entry cannot include the pack.
    staged = source / MEMBER
    staged.parent.mkdir(parents=True)
    staged.write_bytes(b"stale")
    (source / "MANIFEST.in").write_text("include " + MEMBER + "\n")
    env = dict(os.environ, GPUWM_WINDOWED_PACK=os.pathsep.join(map(str, packs)),
               GPUWM_ALLOW_UNPINNED_WHEEL="1")
    command = [sys.executable, "-B", "setup.py", "-q"]
    subprocess.run(command + ["sdist", "--formats=gztar", "bdist_wheel"],
                   cwd=source, env=env, check=True)
    with zipfile.ZipFile(next((source / "dist").glob("*.whl"))) as wheel:
        record = next(n for n in wheel.namelist() if n.endswith(".dist-info/RECORD"))
        rows = list(csv.reader(io.StringIO(wheel.read(record).decode())))
        assert len([n for n in wheel.namelist() if n.endswith(".json.xz")]) == len(packs)
        for image in packs:
            member = "gpuwm/kernel-packs/" + image.name
            assert wheel.namelist().count(member) == 1
            assert wheel.read(member) == image.read_bytes()
            row, = [r for r in rows if r[0] == member]
            digest = base64.urlsafe_b64encode(hashlib.sha256(image.read_bytes()).digest())
            assert row[1:] == ["sha256=" + digest.decode().rstrip("="), str(image.stat().st_size)]
    assert staged.read_bytes() == b"stale"
    extracted = tmp_path / "unpacked"
    with tarfile.open(next((source / "dist").glob("*.tar.gz"))) as archive:
        assert not any(n.endswith(".json.xz") for n in archive.getnames())
        for entry in archive:
            if entry.isfile():
                path = extracted / entry.name
                assert path.resolve().is_relative_to(extracted)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.extractfile(entry).read())
    env.pop("GPUWM_WINDOWED_PACK")
    checkout, = extracted.iterdir()
    subprocess.run(command + ["bdist_wheel"], cwd=checkout, env=env, check=True)
    with zipfile.ZipFile(next((checkout / "dist").glob("*.whl"))) as wheel:
        assert not any(n.endswith(".json.xz") for n in wheel.namelist())
