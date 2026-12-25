"""A SOURCE archive never carries one platform's native programs.

On the 2.5.0 Linux shakeout ``python -m build`` after
``tools/stage_wheel_bridges.py --platform linux-x86_64`` swept 18 staged ELF
files into gpuwm's source archive, 95,236,252 B up to 114,906,421 B.  The
programs are staged into ``gpuwm-native`` now, so two things hold it:

* ``MANIFEST.in`` prunes ``gpuwm-native`` from gpuwm's source archive.
* ``gpuwm-native`` has no source archive: ``python -m build gpuwm-native``
  without ``--wheel`` would build its wheel from one, with no program in it.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

import pytest

pytest.importorskip("setuptools")

REPO_ROOT = Path(__file__).resolve().parents[1]
SETUP = REPO_ROOT / "setup.py"
MANIFEST = REPO_ROOT / "MANIFEST.in"
PYPROJECT = REPO_ROOT / "pyproject.toml"
NATIVE = REPO_ROOT / "gpuwm-native"

#: Where the staging tool puts the programs.  Spelled here rather than
#: imported so the test still means something if the package cannot be imported.
STAGED_PREFIX = "gpuwm-native/gpuwm_native/bridges"


def _require_source_tree() -> None:
    if not (SETUP.is_file() and PYPROJECT.is_file() and NATIVE.is_dir()):
        pytest.skip("the source archive's shape needs the source tree")


def _pyproject() -> dict:
    with PYPROJECT.open("rb") as stream:
        return tomllib.load(stream)


def _declared_packages() -> list[str]:
    from setuptools.config import expand

    find = _pyproject()["tool"]["setuptools"]["packages"]["find"]
    return expand.find_packages(
        include=find.get("include", ["*"]),
        exclude=find.get("exclude", []),
        root_dir=str(REPO_ROOT),
    )


@pytest.fixture()
def staged_tree(tmp_path) -> Path:
    """The real repository, with artifact-shaped bytes staged in it.

    Removed afterwards; a directory that already exists is somebody's staged
    build and is not touched.  The files have names no program is looked up
    by: a test in another process reads the same tree while they lie there.
    """

    _require_source_tree()
    staged = REPO_ROOT / STAGED_PREFIX
    if staged.exists():
        pytest.skip(f"{staged} already exists; this tree is really staged "
                    "and the fixture must not delete somebody's artifacts")
    staged.mkdir(parents=True)
    try:
        (staged / "stand-in-list.json").write_text(
            '{"schema": "gpuwm-wheel-bridge-bundle-v1", '
            '"platform": "linux-x86_64", "artifacts": []}\n',
            encoding="utf-8")
        (staged / "stand_in_program").write_bytes(b"\x7fELF" + b"\x00" * 512)
        (staged / "libstand_in.so").write_bytes(b"\x7fELF" + b"\x00" * 512)
        yield staged
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def _sdist_file_list(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """Every file setuptools would put in the archive, MANIFEST.in applied.

    ``_add_defaults_python`` folds ``package_data`` into the source archive and
    ``read_template`` is where ``MANIFEST.in`` takes files back out.  Running
    both reads the archive's membership without a full build.
    """

    import setuptools
    from setuptools.command.sdist import sdist

    from distutils.filelist import FileList

    config = _pyproject()["tool"]["setuptools"]
    distribution = setuptools.dist.Distribution({
        "name": "gpuwm",
        "version": _pyproject()["project"]["version"],
        "packages": _declared_packages(),
        "package_data": config["package-data"],
        "exclude_package_data": config.get("exclude-package-data", {}),
    })
    distribution.script_name = "setup.py"
    command = sdist(distribution)
    command.finalize_options()
    command.filelist = FileList()
    monkeypatch.chdir(REPO_ROOT)
    command._add_defaults_python()
    # setuptools' version-control plugins offer every tracked file; a staged
    # program offered that way has to be pruned too.
    command.filelist.extend(
        str(path.relative_to(REPO_ROOT))
        for path in NATIVE.rglob("*") if path.is_file())
    command.read_template()
    return {name.replace(os.sep, "/") for name in command.filelist.files}


def test_the_source_archive_carries_nothing_of_the_native_package(
        staged_tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    listed = _sdist_file_list(monkeypatch)
    smuggled = sorted(name for name in listed
                      if name.startswith(("gpuwm-native/", "gpuwm_native/")))
    assert not smuggled, (
        f"{len(smuggled)} file(s) of gpuwm-native would ship inside gpuwm's "
        "source archive:\n  " + "\n  ".join(smuggled))


def test_the_prune_does_not_take_the_rest_of_the_package_with_it(
        staged_tree: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A prune written one directory too wide is silent until a cut."""

    listed = _sdist_file_list(monkeypatch)
    for needed in ("gpuwm/__init__.py",
                   "gpuwm/bridges.py",
                   "gpuwm/native_package.py",
                   "gpuwm/data/bridges/bridge-pins.json"):
        assert needed in listed, (
            f"{needed} would be absent from the source archive; the prune of "
            "gpuwm-native is too wide")


def test_the_manifest_prunes_the_native_package() -> None:
    """The line itself, readable without setuptools."""

    _require_source_tree()
    directives = [
        line.split("#", 1)[0].strip()
        for line in MANIFEST.read_text(encoding="utf-8").splitlines()
    ]
    assert "prune gpuwm-native" in directives, (
        "MANIFEST.in no longer prunes gpuwm-native, so a source archive built "
        "from a staged tree carries that platform's native programs")


def test_the_native_package_refuses_a_source_archive(tmp_path: Path) -> None:
    """Driven through the real gpuwm-native/setup.py in a copy of its folder."""

    _require_source_tree()
    tree = tmp_path / "tree"
    (tree / "licenses").mkdir(parents=True)
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(REPO_ROOT / name, tree / name)
    project = tree / "gpuwm-native"
    shutil.copytree(NATIVE, project, ignore=shutil.ignore_patterns(
        "bridges", "build", "dist", "*.egg-info", "licenses", "__pycache__"))
    completed = subprocess.run(
        [sys.executable, "setup.py", "sdist"], cwd=str(project),
        capture_output=True, text=True, errors="replace", timeout=900)
    output = completed.stdout + completed.stderr
    assert completed.returncode != 0, output
    assert "python -m build --wheel gpuwm-native" in output, output
    assert not list(project.glob("dist/*.tar.gz")), "an archive was written anyway"
